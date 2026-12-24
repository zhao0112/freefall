"""Regression tests for corrupt-audio edge cases in live PCM resampling and MiniCPM Float32 decoding."""

from __future__ import annotations

import array
import asyncio
import base64
import json
import struct
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.live import LiveAgent, Resolver
from freefall.live import minicpm as mc
from freefall.live.base import resample_pcm16
from freefall.types import Frame


class _StubMapSocket:
    def __init__(self, post_events: list[dict] = ()):
        self.sent: list[dict] = []
        self.q: asyncio.Queue[str | None] = asyncio.Queue()
        self._post = list(post_events)
        self.q.put_nowait(json.dumps({"type": "session.queue_done"}))

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg.get("type") == "session.init":
            self.q.put_nowait(json.dumps({"type": "session.created", "session_id": "sess_reg"}))
            for ev in self._post:
                self.q.put_nowait(json.dumps(ev))

    async def recv(self) -> str:
        item = await self.q.get()
        if item is None:
            from websockets.exceptions import ConnectionClosed
            from websockets.frames import Close

            raise ConnectionClosed(Close(1000, ""), None)
        return item


def _connector(sock: _StubMapSocket):
    def _connect(_url: str, **_kw):
        class _CM:
            async def __aenter__(self):
                return sock

            async def __aexit__(self, *_a):
                return None

        return _CM()

    return _connect


def _make_agent(backend: mc.MiniCPMRealtimeBackend) -> tuple[LiveAgent, SimpleNamespace]:
    s = SimpleNamespace(
        ring=FrameRing(),
        clock=SessionClock(),
        live=None,
        emit=AsyncMock(),
        emit_media=AsyncMock(),
        live_act=AsyncMock(return_value=["ok"]),
        live_turn=contextmanager(lambda: (yield True)),
        tasks=SimpleNamespace(add=lambda *_a: None, recent=lambda _n: [], get=lambda _i: None),
        describe=lambda _t: {},
        job=None,
        stop=AsyncMock(),
    )
    agent = LiveAgent(s, backend, Resolver(None, None, s.ring.newest), None, speak=True)
    s.live = agent
    return agent, s


def test_odd_byte_pcm_does_not_crash_resample_or_live_audio_pump():
    assert resample_pcm16(b"\x00", 24000, 16000) == b""

    async def run() -> None:
        sock = _StubMapSocket()
        mb = mc.MiniCPMRealtimeBackend(
            "minicpm-o5-realtime",
            api_key="sk-regression-test-key",
            unit_s=0.05,
            first_unit_coalesce_s=0.0,
            connector=_connector(sock),
        )
        agent, _ = _make_agent(mb)
        await agent.start()
        try:
            buf = BytesIO()
            Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, "JPEG")
            await mb.send_frame(Frame(buf.getvalue(), 64, 64, 1.0, seq=1))

            # Truncated 1-byte PCM chunk must not crash LiveAgent._audio()
            agent.feed_audio(b"\x00")
            await asyncio.sleep(0.03)
            assert not agent.loops[2].done(), f"_audio task crashed: {agent.loops[2].exception()!r}"

            # Subsequent valid audio still reaches input.append
            agent.feed_audio(array.array("h", [4000] * 480).tobytes())
            await asyncio.sleep(0.08)
            assert any(m.get("type") == "input.append" for m in sock.sent)
        finally:
            await agent.close()

    asyncio.run(run())


@pytest.mark.parametrize("bad_val", [float("inf"), float("-inf")])
def test_non_finite_float32_audio_does_not_crash_normalize_or_live_events_pump(bad_val: float):
    raw = struct.pack("<ff", bad_val, 0.25)
    pcm16 = mc.f32le_to_pcm16(raw)
    assert len(pcm16) == 4
    assert len(mc.normalize_out_audio(raw, 24000)) == 4

    async def run() -> None:
        post = [
            {
                "type": "response.spoken.delta",
                "audio": base64.b64encode(raw).decode("ascii"),
                "sample_rate": 24000,
            },
            {
                "type": "response.spoken.delta",
                "steps": [{"kind": "text", "text": "still alive"}],
            },
        ]
        sock = _StubMapSocket(post_events=post)
        mb = mc.MiniCPMRealtimeBackend(
            "minicpm-o5-realtime",
            api_key="sk-regression-test-key",
            unit_s=0.5,
            connector=_connector(sock),
        )
        agent, _ = _make_agent(mb)
        await agent.start()
        try:
            await asyncio.sleep(0.06)
            assert not agent.loops[0].done(), f"_events task crashed: {agent.loops[0].exception()!r}"
            assert "still alive" in agent.agent_text
        finally:
            await agent.close()

    asyncio.run(run())
