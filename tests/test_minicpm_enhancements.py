"""Milestone 3 offline deterministic tests for MiniCPM-o 5.5 showcase enhancements."""

from __future__ import annotations

import array
import asyncio
import base64
import json
import time
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.live import TOOLS, LiveAgent, LiveEvent, Resolver
from freefall.live import interactions as ia
from freefall.live import minicpm as mc
from freefall.live.agent import BARGED_IN, LiveMetrics
from freefall.types import Frame

KEY = "sk-modelbest-enhancements-test-key"


def make_jpeg_frame(w: int = 320, h: int = 200, seq: int = 1) -> Frame:
    buf = BytesIO()
    Image.new("RGB", (w, h), (30, 80, 150)).save(buf, "JPEG", quality=75)
    return Frame(buf.getvalue(), w, h, 1.0, seq=seq)


def pcm16(samples: int, amplitude: int) -> bytes:
    return array.array("h", [amplitude] * samples).tobytes()


class FakeMapSocket:
    """Offline MAP Realtime WebSocket stub."""

    def __init__(self, post_init_events=()):
        self.sent: list[dict] = []
        self.q: asyncio.Queue = asyncio.Queue()
        self._post_init = list(post_init_events)
        self.q.put_nowait(json.dumps({"type": "session.queue_done"}))

    async def send(self, raw: str):
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg.get("type") == "session.init":
            self.q.put_nowait(json.dumps({"type": "session.created", "session_id": "sess_m3_001"}))
            for ev in self._post_init:
                self.q.put_nowait(json.dumps(ev) if ev is not None else None)

    async def recv(self):
        item = await self.q.get()
        if item is None:
            from websockets.exceptions import ConnectionClosed
            from websockets.frames import Close

            raise ConnectionClosed(Close(1000, ""), None)
        return item


class Connector:
    def __init__(self, *sockets):
        self.sockets = list(sockets)

    def __call__(self, _url: str, **_kw):
        sock = self.sockets.pop(0)

        class CM:
            async def __aenter__(self_inner):
                return sock

            async def __aexit__(self_inner, *_a):
                return None

        return CM()


def test_backend_duplex_barge_in_and_burst_capabilities():
    mb = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY)
    assert mb.local_barge_in is True
    assert mb.burst_fps == 6.0

    gb = ia.GeminiInteractionsBackend("gemini-live-duplex-1", api_key=KEY)
    assert getattr(gb, "local_barge_in", False) is False

    assert LiveEvent("transcript_in", text="hi").who == "user"
    assert LiveEvent("activity", who="agent", active=True).who == "agent"


def test_audio_gated_fast_first_unit_without_full_one_second_sleep(monkeypatch):
    monkeypatch.setenv("MINICPM_FIRST_UNIT_COALESCE_S", "0.02")

    async def run():
        sock = FakeMapSocket()
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=1.0, connector=Connector(sock))
        await b.connect("sys", TOOLS)
        try:
            await b.send_frame(make_jpeg_frame())
            await asyncio.sleep(0.03)
            # Must still wait for audio before emitting input_000000 (preserves opening speech alignment)
            assert [m for m in sock.sent if m["type"] == "input.append"] == []

            t0 = time.monotonic()
            await b.send_audio(pcm16(960, 10000), 24000)  # 40 ms @ 24 kHz -> 640 samples @ 16 kHz
            for _ in range(40):
                if any(m["type"] == "input.append" for m in sock.sent):
                    break
                await asyncio.sleep(0.01)
            elapsed = time.monotonic() - t0
        finally:
            await b.close()

        appends = [m for m in sock.sent if m["type"] == "input.append"]
        assert len(appends) >= 1
        assert elapsed < 0.35
        first = appends[0]["input"]
        assert first["input_id"] == "input_000000"
        assert len(first["video_frames"]) == 1
        floats = array.array("f")
        floats.frombytes(base64.b64decode(first["audio_base64"]))
        assert len(floats) == 3200  # 0.20 s reactive min unit (no 920 ms fake silence gap)
        assert max(abs(x) for x in floats[:640]) > 0.1

    asyncio.run(run())


def test_pure_python_tts_wav_fallback_without_say(monkeypatch, tmp_path):
    raw_wav = mc.make_synthetic_tts_wav(0.25)
    assert mc.validate_16k_mono_wav(raw_wav) is True

    monkeypatch.delenv("MINICPM_TTS_WAV", raising=False)
    monkeypatch.delenv("FREEFALL_MINICPM_TTS", raising=False)
    orig_is_file = Path.is_file

    def fake_is_file(self: Path) -> bool:
        if str(self) == "/usr/bin/say":
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", fake_is_file)

    b64 = mc.load_or_make_tts_wav(cache_dir=str(tmp_path))
    assert b64 is not None
    assert mc.validate_16k_mono_wav(base64.b64decode(b64)) is True

    async def run():
        sock = FakeMapSocket()
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, speak=True, connector=Connector(sock))
        await b.connect("sys", TOOLS)
        await b.close()
        init_payload = sock.sent[0]["payload"]
        assert init_payload["generate_audio"] is True
        tts = init_payload["tts_prompt_audio"]
        assert tts["format"] == "wav"
        assert mc.validate_16k_mono_wav(base64.b64decode(tts["data"])) is True

        monkeypatch.setenv("FREEFALL_MINICPM_TTS", "0")
        assert mc.load_or_make_tts_wav(cache_dir=str(tmp_path)) is None
        sock_off = FakeMapSocket()
        b_off = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, speak=True, connector=Connector(sock_off))
        await b_off.connect("sys", TOOLS)
        await b_off.close()
        assert sock_off.sent[0]["payload"]["generate_audio"] is False

    asyncio.run(run())


def _make_agent(backend, *, release_tool: asyncio.Event | None = None):
    started = asyncio.Event()

    async def live_act(lines):
        started.set()
        if release_tool is not None:
            await release_tool.wait()
        return [f"{lines[-1]} (ok)"]

    @contextmanager
    def live_turn():
        yield True

    s = SimpleNamespace(
        ring=FrameRing(),
        clock=SessionClock(),
        live=None,
        emit=AsyncMock(),
        emit_media=AsyncMock(),
        live_act=live_act,
        live_turn=live_turn,
        tasks=SimpleNamespace(add=lambda *_a: None, recent=lambda _n: [], get=lambda _i: None),
        describe=lambda _t: {"state": "done", "notes": ["finished"]},
        job=None,
    )
    resolver = Resolver(None, None, s.ring.newest)
    agent = LiveAgent(s, backend, resolver, None, speak=True, barge_in_chunks=2, barge_in_threshold=0.03)
    agent._resolve_line = AsyncMock(side_effect=lambda line: (line, None))
    s.live = agent
    s.stop = AsyncMock(side_effect=lambda *_a, **_k: agent.cancel_tools())
    return agent, s, started


async def _settle(n: int = 20):
    for _ in range(n):
        await asyncio.sleep(0.005)


def test_debounced_local_barge_in_rejects_single_click_and_flushes_on_sustained_speech():
    async def run():
        release = asyncio.Event()
        sock = FakeMapSocket()
        mb = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        agent, s, started = _make_agent(mb, release_tool=release)
        await agent.start()
        try:
            # Put agent into active playback + running tool state
            agent.user_text = "keep me"
            out_pcm = pcm16(24000, 3000)  # 1.0 s @ 24 kHz
            sock.q.put_nowait(
                json.dumps(
                    {
                        "type": "response.spoken.delta",
                        "audio": base64.b64encode(out_pcm).decode("ascii"),
                        "audio_format": "pcm16",
                        "sample_rate": 24000,
                    }
                )
            )
            sock.q.put_nowait(
                json.dumps(
                    {
                        "type": "response.tool_call.done",
                        "tool_call_id": "tc_slow",
                        "call": {"name": "act", "arguments": json.dumps({"lines": ['click @"Submit"']})},
                    }
                )
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)
            await _settle()
            assert agent.metrics.first_audio_ms is not None
            assert agent.metrics.interrupts == 0

            # Single transient voiced chunk followed by silence must NOT barge in
            loud = pcm16(960, 12000)  # 40 ms @ 24 kHz, RMS ~0.37 > 0.03
            quiet = pcm16(960, 0)
            agent.feed_audio(loud)
            agent.feed_audio(quiet)
            await _settle()
            assert agent.metrics.interrupts == 0
            assert not any(
                c.args == ("live.activity",) and c.kwargs.get("interrupted") for c in s.emit.await_args_list
            )

            # Two consecutive voiced chunks MUST barge in immediately
            agent.feed_audio(loud)
            agent.feed_audio(loud)
            await _settle()

            assert agent.metrics.interrupts == 1
            assert agent.metrics.barge_in_flush_ms is not None
            assert agent.metrics.barge_in_flush_ms >= 0.0
            interrupt_emits = [
                c
                for c in s.emit.await_args_list
                if c.args == ("live.activity",) and c.kwargs == {"who": "agent", "active": False, "interrupted": True}
            ]
            assert len(interrupt_emits) == 1
            cancelled = next(
                m for m in sock.sent if m.get("type") == "input.tool_result" and m.get("tool_call_id") == "tc_slow"
            )
            assert json.loads(cancelled["content"]) == {"ok": False, "error": BARGED_IN}
            summary = agent.summary()
            assert summary["barge_in_flush_ms"] == agent.metrics.barge_in_flush_ms
        finally:
            release.set()
            await agent.close()

    asyncio.run(run())


def test_gemini_duplex_ignores_local_barge_in_preserving_parity():
    async def run():
        sock = AsyncMock()
        sock.sent = []
        sock.q = asyncio.Queue()
        sock.q.put_nowait(json.dumps({"event_type": "interaction.created", "interaction_id": "int_1"}))
        sock.send = AsyncMock(side_effect=lambda raw: sock.sent.append(json.loads(raw)))
        sock.recv = sock.q.get

        class GConn:
            def __call__(self, *_a, **_kw):
                class CM:
                    async def __aenter__(self_inner):
                        return sock

                    async def __aexit__(self_inner, *_x):
                        return None

                return CM()

        gb = ia.GeminiInteractionsBackend("gemini-live-duplex-1", api_key=KEY, connector=GConn())
        agent, s, _ = _make_agent(gb)
        await agent.start()
        try:
            sock.q.put_nowait(
                json.dumps({"event_type": "output.audio.append", "data": base64.b64encode(pcm16(24000, 3000)).decode()})
            )
            await _settle()
            loud = pcm16(960, 12000)
            agent.feed_audio(loud)
            agent.feed_audio(loud)
            agent.feed_audio(loud)
            await _settle()
            assert agent.metrics.interrupts == 0
            assert not any(
                c.args == ("live.activity",) and c.kwargs.get("interrupted") for c in s.emit.await_args_list
            )
        finally:
            await agent.close()

    asyncio.run(run())


def test_think_and_tool_call_delta_emit_agent_activity_without_polluting_transcript_or_barge_in():
    async def run():
        post_events = [
            {"type": "response.think.begin"},
            {"type": "response.think.delta", "delta": "internal thought"},
            {"type": "response.tool_call.begin", "tool_call_id": "tc_1", "name": "act"},
            {"type": "response.tool_call.delta", "tool_call_id": "tc_1", "delta": '{"lines":'},
            {"type": "response.think.end"},
            {"type": "session.closed", "reason": "done"},
        ]
        sock = FakeMapSocket(post_init_events=post_events)
        mb = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        await mb.connect("sys", TOOLS)
        evs = [ev async for ev in mb.events()]
        await mb.close()

        assert not any(ev.kind == "transcript_out" for ev in evs)
        acts = [ev for ev in evs if ev.kind == "activity"]
        assert [(e.who, e.active, e.text) for e in acts] == [
            ("agent", True, "response.think.begin"),
            ("agent", True, "response.think.delta"),
            ("agent", True, "response.tool_call.begin"),
            ("agent", True, "response.tool_call.delta"),
            ("agent", False, "response.think.end"),
        ]

        # Drive through LiveAgent._on_event: must not clear user_text or trigger barge-in
        sock2 = FakeMapSocket()
        mb2 = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock2))
        agent, s, _ = _make_agent(mb2)
        agent.user_text = "open Safari"
        agent.playing_until = s.clock.now() + 5.0
        for ev in acts:
            await agent._on_event(ev)

        assert agent.user_text == "open Safari"
        assert agent.metrics.interrupts == 0
        # Deduplicated: one active=True, then one active=False
        emitted = [c.kwargs for c in s.emit.await_args_list if c.args == ("live.activity",)]
        assert emitted == [{"who": "agent", "active": True}, {"who": "agent", "active": False}]

    asyncio.run(run())


def test_live_metrics_latency_and_dropped_text_tracking():
    async def run():
        # MiniCPM delivers send_text via input.standalone_event -> dropped_text == 0
        sock = FakeMapSocket()
        mb = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        agent, s, _ = _make_agent(mb)
        await agent.start()
        try:
            sock.q.put_nowait(
                json.dumps(
                    {
                        "type": "response.spoken.delta",
                        "audio": base64.b64encode(pcm16(240, 2000)).decode("ascii"),
                        "audio_format": "pcm16",
                        "sample_rate": 24000,
                    }
                )
            )
            sock.q.put_nowait(
                json.dumps(
                    {
                        "type": "response.tool_call.done",
                        "tool_call_id": "tc_fast",
                        "call": {"name": "act", "arguments": json.dumps({"lines": ['click @"OK"']})},
                    }
                )
            )
            await _settle()
            await agent._watch_delegate(1)
            await _settle()

            assert isinstance(agent.metrics, LiveMetrics)
            assert agent.metrics.first_audio_ms is not None and agent.metrics.first_audio_ms >= 0.0
            assert agent.metrics.first_action_ms is not None and agent.metrics.first_action_ms >= 0.0
            assert agent.metrics.dropped_text == 0
            assert any(m["type"] == "input.standalone_event" for m in sock.sent)
            summary = agent.summary()
            assert summary["first_audio_ms"] == agent.metrics.first_audio_ms
            assert summary["first_action_ms"] == agent.metrics.first_action_ms
            assert summary["dropped_text"] == 0
        finally:
            await agent.close()

        # A backend that drops send_text increments LiveMetrics.dropped_text
        class DropTextBackend:
            name = "gemini-duplex:gemini-live-duplex-1"
            model = "gemini-live-duplex-1"
            max_fps = 1.0
            audio_rate = 16000
            prefers_crops = False
            full_duplex = True
            local_barge_in = False

            async def connect(self, _system, _tools):
                return None

            async def send_audio(self, _pcm, _rate):
                return None

            async def send_frame(self, _frame, _note=""):
                return False

            async def send_text(self, _text):
                return False

            async def send_tool_result(self, _cid, _name, _result):
                return None

            async def events(self):
                if False:
                    yield LiveEvent("closed")
                await asyncio.sleep(0.2)

            async def close(self):
                return None

        drop_agent, _, _ = _make_agent(DropTextBackend())
        await drop_agent.start()
        try:
            await drop_agent._watch_delegate(2)
            assert drop_agent.metrics.dropped_text == 1
            assert drop_agent.summary()["dropped_text"] == 1
        finally:
            await drop_agent.close()

    asyncio.run(run())


def test_post_tool_reactive_flush_wakes_unit_pump_immediately_on_changed_frame():
    async def run():
        sock = FakeMapSocket()
        b = mc.MiniCPMRealtimeBackend(
            "minicpm-o5-realtime",
            api_key=KEY,
            unit_s=1.0,
            first_unit_coalesce_s=0.02,
            connector=Connector(sock),
        )
        await b.connect("sys", TOOLS)
        try:
            await b.send_frame(make_jpeg_frame(320, 200, seq=1))
            await b.send_audio(pcm16(960, 8000), 24000)
            for _ in range(30):
                if b.units_sent >= 1:
                    break
                await asyncio.sleep(0.01)
            assert b.units_sent == 1

            # Simulate `act` completing and a changed UI frame arriving right after:
            # pump must wake in well under 250 ms instead of sleeping the 1.0 s cycle.
            t_tool = time.monotonic()
            await b.send_tool_result("tc_1", "act", {"ok": True, "done": ["click 10 10 (ok)"]})
            buf = BytesIO()
            Image.new("RGB", (320, 200), (200, 40, 60)).save(buf, "JPEG", quality=75)
            changed_frame = Frame(buf.getvalue(), 320, 200, 2.0, seq=2)
            await b.send_frame(changed_frame)
            for _ in range(30):
                if b.units_sent >= 2:
                    break
                await asyncio.sleep(0.01)
            wake_ms = (time.monotonic() - t_tool) * 1000
        finally:
            await b.close()

        assert b.units_sent >= 2
        assert wake_ms < 250.0
        appends = [m for m in sock.sent if m["type"] == "input.append"]
        assert appends[1]["input"]["video_frames"][0] != appends[0]["input"]["video_frames"][0]

    asyncio.run(run())


def test_mid_sentence_proactive_tool_survives_same_utterance_and_trailing_role_folds():
    async def run():
        release = asyncio.Event()
        sock = FakeMapSocket()
        mb = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        agent, s, started = _make_agent(mb, release_tool=release)
        # Restore real _resolve_line with a stubbed resolver to verify trailing role folding
        agent._resolve_line = LiveAgent._resolve_line.__get__(agent, LiveAgent)
        from freefall.live.resolve import Found

        seen_targets: list[str] = []

        async def fake_find(desc: str, wait_s: float = 0.0):
            seen_targets.append(desc)
            return Found(120, 80, desc, "ax", 1.0)

        agent.resolver.find = fake_find  # type: ignore[method-assign]
        s.ring.push(make_jpeg_frame(320, 200))
        await agent.start()
        try:
            loud = pcm16(960, 12000)
            # User begins speaking Clause 1
            agent.feed_audio(loud)
            agent.feed_audio(loud)
            await _settle()

            # Model acts proactively mid-sentence (`click @"Search" button` with trailing `button`)
            sock.q.put_nowait(
                json.dumps(
                    {
                        "type": "response.tool_call.done",
                        "tool_call_id": "tc_proactive",
                        "call": {"name": "act", "arguments": json.dumps({"lines": ['click @"Search" button']})},
                    }
                )
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)
            assert seen_targets == ["Search button"]

            # User continues Clause 2 of the SAME sentence (silent agent): must NOT self-cancel tc_proactive
            agent.feed_audio(loud)
            agent.feed_audio(loud)
            agent.feed_audio(loud)
            await _settle()
            assert agent.metrics.interrupts == 0

            release.set()
            await _settle()
            res = next(
                m for m in sock.sent if m.get("type") == "input.tool_result" and m.get("tool_call_id") == "tc_proactive"
            )
            assert json.loads(res["content"])["ok"] is True
        finally:
            release.set()
            await agent.close()

    asyncio.run(run())
