"""Offline tests for the ModelBest / OpenBMB MiniCPM-o 5.5 native full-duplex
realtime backend (`minicpm:minicpm-o5-realtime`) and `modelbest:` provider."""

from __future__ import annotations

import array
import asyncio
import base64
import io
import json
import wave
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from freefall.cli import (
    APP_PROVIDERS,
    DEFAULT_PING_MODELS,
    KEY_ENV_FOR,
    _key_vendor,
    _ping_specs,
    _vendor_has_key,
)
from freefall.commands import NORM1000
from freefall.config import Config
from freefall.live import TOOLS, LiveAgent, Resolver, make_backend
from freefall.live import minicpm as mc
from freefall.providers import _http, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.providers.modelbest import DEFAULT_BASE_URL as MODELBEST_DEFAULT_BASE_URL
from freefall.providers.modelbest import ModelBestProvider
from freefall.server.dispatch import VENDOR_NAMES, MissingKey
from freefall.types import Frame

KEY = "sk-modelbest-secret-key-999"


def make_jpeg_frame(w: int = 320, h: int = 200, color: tuple[int, int, int] = (40, 90, 160)) -> Frame:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=75)
    return Frame(buf.getvalue(), w, h, 1.0, seq=1)


def make_16k_wav(samples: int = 1600) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(array.array("h", [500] * samples).tobytes())
    return buf.getvalue()


class FakeMapSocket:
    """Simulates ModelBest's MAP Realtime WebSocket gateway (`map.realtime`)."""

    def __init__(self, post_init_events=(), *, queued=True, fail_before_init=None):
        self.sent: list[dict] = []
        self.q: asyncio.Queue = asyncio.Queue()
        self._post_init = list(post_init_events)
        if fail_before_init is not None:
            self.q.put_nowait(json.dumps(fail_before_init))
        else:
            if queued:
                self.q.put_nowait(json.dumps({"type": "session.queued", "position": 1, "estimated_wait_s": 0.1}))
            self.q.put_nowait(json.dumps({"type": "session.queue_done"}))

    async def send(self, raw: str):
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg.get("type") == "session.init":
            self.q.put_nowait(json.dumps({"type": "session.created", "session_id": "sess_o5_001"}))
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
    def __init__(self, *sockets: FakeMapSocket):
        self.sockets = list(sockets)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, **kw):
        self.calls.append((url, kw))
        sock = self.sockets.pop(0)

        class CM:
            async def __aenter__(self_inner):
                return sock

            async def __aexit__(self_inner, *a):
                return None

        return CM()


def test_build_realtime_url_variants():
    assert (
        mc.build_realtime_url("https://api.modelbest.cn", "minicpm-o5-realtime")
        == "wss://api.modelbest.cn/v1/realtime?mode=video&model=minicpm-o5-realtime"
    )
    assert (
        mc.build_realtime_url("https://api.modelbest.cn/v1", "minicpm-o5-realtime")
        == "wss://api.modelbest.cn/v1/realtime?mode=video&model=minicpm-o5-realtime"
    )
    assert (
        mc.build_realtime_url("http://127.0.0.1:8080/v1", "minicpm-o5-realtime", mode="audio")
        == "ws://127.0.0.1:8080/v1/realtime?mode=audio&model=minicpm-o5-realtime"
    )


def test_make_backend_and_modelbest_provider_registration(monkeypatch):
    monkeypatch.setenv("MODELBEST_API_KEY", KEY)
    cfg = Config()
    assert _vendor_has_key(cfg, "minicpm:minicpm-o5-realtime") is True
    assert _vendor_has_key(cfg, "modelbest:MiniCPM-V-4.7-35B-A3B") is True

    b = make_backend("minicpm:minicpm-o5-realtime", cfg, silence_ms=300)
    assert isinstance(b, mc.MiniCPMRealtimeBackend)
    assert b.name == "minicpm:minicpm-o5-realtime"
    assert b.full_duplex is True
    assert b.url == "wss://api.modelbest.cn/v1/realtime?mode=video&model=minicpm-o5-realtime"

    b2 = make_backend("modelbest:minicpm-o5-realtime", cfg)
    assert isinstance(b2, mc.MiniCPMRealtimeBackend)

    p = get_provider("modelbest:MiniCPM-V-4.7-35B-A3B", cfg)
    assert isinstance(p, ModelBestProvider)
    assert p.base_url == "https://api.modelbest.cn/v1"
    assert p.headers()["authorization"] == f"Bearer {KEY}"

    monkeypatch.delenv("MODELBEST_API_KEY")
    monkeypatch.delenv("MINICPM_API_KEY", raising=False)
    assert _vendor_has_key(Config(), "minicpm:minicpm-o5-realtime") is False
    with pytest.raises(ProviderError, match="MODELBEST_API_KEY"):
        make_backend("minicpm:minicpm-o5-realtime", Config())


def test_queue_handshake_o5_v5_init_and_clean_close():
    async def run():
        sock = FakeMapSocket()
        conn = Connector(sock)
        wav_b64 = base64.b64encode(make_16k_wav()).decode("ascii")
        b = mc.MiniCPMRealtimeBackend(
            "minicpm-o5-realtime",
            api_key=KEY,
            unit_s=0.05,
            tts_wav_b64=wav_b64,
            connector=conn,
        )
        await b.connect("act immediately", TOOLS)
        assert b.session_id == "sess_o5_001"
        await b.close()

        url, kw = conn.calls[0]
        assert url == "wss://api.modelbest.cn/v1/realtime?mode=video&model=minicpm-o5-realtime"
        assert kw["additional_headers"] == {"Authorization": f"Bearer {KEY}"}
        assert kw["subprotocols"] == ["map.realtime"]
        assert KEY not in json.dumps(sock.sent)

        init_msg = sock.sent[0]
        assert init_msg["type"] == "session.init"
        payload = init_msg["payload"]
        assert payload["fc_duplex"] is True
        assert payload["protocol_version"] == "5"
        assert payload["generate_audio"] is True
        assert payload["tts_prompt_audio"] == {"source": "base64", "format": "wav", "data": wav_b64}
        assert payload["config"]["auto_execute_tools"] is False
        assert payload["system"]["segments"] == [{"kind": "text", "text": "act immediately"}]
        assert [t["function"]["name"] for t in payload["system"]["tools"]] == [t.name for t in TOOLS]
        assert sock.sent[-1] == {"type": "session.close", "reason": "client_closed"}

    asyncio.run(run())


def test_setup_error_scrubs_secret_key():
    async def run():
        sock = FakeMapSocket(
            fail_before_init={"type": "error", "error": {"code": "invalid_api_key", "message": f"rejected {KEY}"}}
        )
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, connector=Connector(sock))
        with pytest.raises(ProviderError) as exc:
            await b.connect("sys", TOOLS)
        assert "invalid_api_key" in str(exc.value)
        assert KEY not in str(exc.value)

    asyncio.run(run())


def test_synchronized_audio_video_units_and_silence_padding():
    async def run():
        sock = FakeMapSocket()
        b = mc.MiniCPMRealtimeBackend(
            "minicpm-o5-realtime",
            api_key=KEY,
            unit_s=0.05,  # 50 ms unit = 800 samples @ 16 kHz = 3200 float32 bytes
            connector=Connector(sock),
        )
        await b.connect("sys", TOOLS)
        try:
            frame = make_jpeg_frame()
            await b.send_frame(frame)
            # Feed 25 ms of 24 kHz PCM16 (600 samples -> 400 samples @ 16 kHz);
            # the remaining 25 ms in the 50 ms unit should be zero-padded.
            pcm_24k = array.array("h", [16384] * 600).tobytes()
            await b.send_audio(pcm_24k, 24000)
            await asyncio.sleep(0.14)
        finally:
            await b.close()

        appends = [m for m in sock.sent if m["type"] == "input.append"]
        assert len(appends) >= 2
        first = appends[0]["input"]
        assert first["input_id"] == "input_000000"
        assert first["sample_rate"] == 16000
        assert len(first["video_frames"]) == 1
        assert base64.b64decode(first["video_frames"][0]) == frame.jpeg

        raw_f32 = base64.b64decode(first["audio_base64"])
        assert len(raw_f32) == 800 * 4
        floats = array.array("f")
        floats.frombytes(raw_f32)
        assert floats[0] == pytest.approx(0.5, abs=0.02)
        assert floats[-1] == 0.0  # padded silence tail

        # Second unit with no new mic input is pure 0.0f silence + latest screen frame
        second = appends[1]["input"]
        assert second["video_frames"] == first["video_frames"]
        assert base64.b64decode(second["audio_base64"]) == bytes(800 * 4)

    asyncio.run(run())


def test_downlink_spoken_delta_tool_call_and_standalone_events():
    async def run():
        # 240 samples of 24 kHz Float32 audio at amplitude 0.5
        out_f32 = array.array("f", [0.5] * 240).tobytes()
        post_events = [
            {
                "type": "response.spoken.delta",
                "steps": [{"kind": "text", "text": "Opening Safari"}],
                "audio": base64.b64encode(out_f32).decode("ascii"),
                "sample_rate": 24000,
            },
            {
                "type": "response.tool_call.done",
                "tool_call_id": "tc_42",
                "call": {"name": "act", "arguments": json.dumps({"lines": ['click @"Safari"']})},
            },
            {
                "type": "response.spoken.end",
                "reason": "turn_eos",
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 30,
                    "total_tokens": 150,
                    "input_tokens_details": {"audio_tokens": 50, "vision_tokens": 60},
                    "output_tokens_details": {"audio_tokens": 20},
                },
            },
            {"type": "session.closed", "reason": "done"},
        ]
        sock = FakeMapSocket(post_init_events=post_events)
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        await b.connect("sys", TOOLS)

        collected = []
        async for ev in b.events():
            collected.append(ev)
            if ev.kind == "tool_call":
                await b.send_tool_result(ev.call_id, ev.name, {"ok": True, "ran": 1})
                await b.send_text("Background job finished")
        await b.close()

        kinds = [e.kind for e in collected]
        assert "transcript_out" in kinds
        assert "audio_out" in kinds
        assert "tool_call" in kinds
        assert "turn_complete" in kinds
        assert "usage" in kinds
        assert kinds[-1] == "closed"

        txt_ev = next(e for e in collected if e.kind == "transcript_out")
        assert txt_ev.text == "Opening Safari"

        aud_ev = next(e for e in collected if e.kind == "audio_out")
        s16 = array.array("h")
        s16.frombytes(aud_ev.audio)
        assert len(s16) == 240
        assert s16[0] == pytest.approx(16383, abs=2)

        tc_ev = next(e for e in collected if e.kind == "tool_call")
        assert tc_ev.call_id == "tc_42"
        assert tc_ev.name == "act"
        assert tc_ev.args == {"lines": ['click @"Safari"']}

        usage_ev = next(e for e in collected if e.kind == "usage")
        assert usage_ev.usage.in_audio == 50
        assert usage_ev.usage.in_image == 60
        assert usage_ev.usage.in_text == 10
        assert usage_ev.usage.out_audio == 20
        assert usage_ev.usage.out_text == 10

        tool_res = next(m for m in sock.sent if m["type"] == "input.tool_result")
        assert tool_res == {
            "type": "input.tool_result",
            "tool_call_id": "tc_42",
            "content": json.dumps({"ok": True, "ran": 1}),
        }
        standalone = next(m for m in sock.sent if m["type"] == "input.standalone_event")
        assert standalone == {"type": "input.standalone_event", "content": "Background job finished"}

    asyncio.run(run())


def test_live_agent_executes_minicpm_tool_call_end_to_end():
    """Verify LiveAgent drives MiniCPMRealtimeBackend and returns tool results."""

    async def run():
        post_events = [
            {
                "type": "response.tool_call.done",
                "tool_call_id": "tc_say_1",
                "call": {"name": "say", "arguments": '{"text": "Hello from MiniCPM-o 5.5"}'},
            }
        ]
        sock = FakeMapSocket(post_init_events=post_events)
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.05, connector=Connector(sock))

        emitted: list[tuple[str, dict]] = []
        frame = make_jpeg_frame()

        class DummyRing:
            def newest(self):
                return frame

            async def wait_for(self, pred, timeout=5):
                f = frame
                if pred(f):
                    return f
                await asyncio.sleep(0.05)
                return None

        async def emit(kind, **kw):
            emitted.append((kind, kw))

        session = SimpleNamespace(
            clock=SimpleNamespace(now=lambda: 1.0),
            ring=DummyRing(),
            live=None,
            emit=emit,
            emit_media=lambda *a: asyncio.sleep(0),
            live_stop=lambda **kw: asyncio.sleep(0),
        )
        resolver = Resolver(None, None, session.ring.newest)
        agent = LiveAgent(session, b, resolver, decider=None, speak=False)
        session.live = agent

        await agent.start()
        try:
            for _ in range(30):
                if any(m.get("type") == "input.tool_result" for m in sock.sent):
                    break
                await asyncio.sleep(0.02)
        finally:
            await agent.close()

        assert any(k == "say" and kw.get("text") == "Hello from MiniCPM-o 5.5" for k, kw in emitted)
        reply = next(m for m in sock.sent if m.get("type") == "input.tool_result")
        assert reply["tool_call_id"] == "tc_say_1"
        assert json.loads(reply["content"]) == {"ok": True}

    asyncio.run(run())


def _sse_response(events: list[dict]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})


def test_modelbest_provider_rest_streaming_and_errors(monkeypatch):
    assert ModelBestProvider.vendor == "modelbest"
    assert MODELBEST_DEFAULT_BASE_URL == "https://api.modelbest.cn/v1"

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _sse_response(
            [
                {"choices": [{"delta": {"content": "click 500 "}}]},
                {"choices": [{"delta": {"content": "250\n"}}], "usage": {"prompt_tokens": 14, "completion_tokens": 4}},
            ]
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(_http, "client", lambda base_url="": client)
    monkeypatch.setenv("MODELBEST_API_KEY", KEY)

    p = get_provider("modelbest:MiniCPM-V-4.7-35B-A3B", Config())
    assert isinstance(p, ModelBestProvider)
    assert p.base_url == MODELBEST_DEFAULT_BASE_URL
    assert p.coordinate_space == NORM1000

    frame = make_jpeg_frame(64, 48)
    msgs = [Message("system", "sys"), Message("user", "click the button")]

    async def collect():
        return [c async for c in p.stream(msgs, images=(frame,), max_tokens=64)]

    chunks = asyncio.run(collect())
    assert "".join(chunks) == "click 500 250\n"
    assert len(seen) == 1
    req = seen[0]
    assert str(req.url) == "https://api.modelbest.cn/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(req.content)
    assert body["model"] == "MiniCPM-V-4.7-35B-A3B"
    assert body["stream"] is True
    assert body["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert (p.timing.input_tokens, p.timing.output_tokens) == (14, 4)

    # Missing key raises ProviderError without touching the network
    seen.clear()
    monkeypatch.delenv("MODELBEST_API_KEY")
    monkeypatch.delenv("MINICPM_API_KEY", raising=False)
    no_key = get_provider("modelbest:MiniCPM-V-4.7-35B-A3B", Config())
    with pytest.raises(ProviderError, match="MODELBEST_API_KEY"):
        asyncio.run(collect_with(no_key, msgs))
    assert seen == []

    # HTTP errors are sanitized and never leak the bearer key
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"invalid key {KEY}", "code": "invalid_api_key"}})

    err_client = httpx.AsyncClient(transport=httpx.MockTransport(err_handler))
    monkeypatch.setattr(_http, "client", lambda base_url="": err_client)
    monkeypatch.setenv("MODELBEST_API_KEY", KEY)
    err_provider = get_provider("modelbest:MiniCPM-V-4.7-35B-A3B", Config())
    with pytest.raises(ProviderError) as exc:
        asyncio.run(collect_with(err_provider, msgs))
    assert KEY not in str(exc.value)
    assert "401" in str(exc.value)


async def collect_with(provider: ModelBestProvider, msgs: list[Message]) -> list[str]:
    return [c async for c in provider.stream(msgs, images=(), max_tokens=32)]


def test_missing_key_formats_modelbest_vendor_name(monkeypatch):
    assert VENDOR_NAMES["modelbest"] == "ModelBest"
    monkeypatch.delenv("FREEFALL_APP_KEYS", raising=False)
    err = MissingKey("modelbest", "MODELBEST_API_KEY")
    assert str(err).startswith("No key for ModelBest.")
    assert "MODELBEST_API_KEY" in str(err)

    monkeypatch.setenv("FREEFALL_APP_KEYS", "")
    app_err = MissingKey("modelbest", "MODELBEST_API_KEY")
    assert str(app_err) == "No key for ModelBest. Paste it in Settings > Models."


def test_cli_registers_modelbest_key_app_provider_and_ping_model(monkeypatch):
    assert KEY_ENV_FOR["modelbest"] == "MODELBEST_API_KEY"
    assert APP_PROVIDERS["modelbest"] == "modelbest"
    assert DEFAULT_PING_MODELS["modelbest"] == "modelbest:MiniCPM-V-4.7-35B-A3B"
    assert _key_vendor("modelbest:MiniCPM-V-4.7-35B-A3B") == "modelbest"
    assert _key_vendor("minicpm:minicpm-o5-realtime") == "modelbest"
    assert _key_vendor("minicpm-o:minicpm-o5-realtime") == "modelbest"

    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MODELBEST_API_KEY", KEY)
    assert _ping_specs(Config()) == [DEFAULT_PING_MODELS["modelbest"]]


def test_o5_v5_config_overrides_and_max_slice_nums():
    frame_init = mc.build_session_init_frame(
        "minicpm-o5-realtime",
        "sys",
        TOOLS,
        temperature=0.35,
        max_tokens=512,
        max_kv_tokens=4096,
        config_overrides={"top_p": 0.9, "auto_execute_tools": True},
    )
    cfg_payload = frame_init["payload"]["config"]
    assert cfg_payload["decoding_policy"] == "constrained_decoding"
    assert cfg_payload["temperature"] == 0.35
    assert cfg_payload["max_tokens"] == 512
    assert cfg_payload["max_kv_tokens"] == 4096
    assert cfg_payload["top_p"] == 0.9
    assert cfg_payload["auto_execute_tools"] is False  # never overridden by caller

    no_tools_init = mc.build_session_init_frame("minicpm-o5-realtime", "sys", [])
    assert "decoding_policy" not in no_tools_init["payload"]["config"]
    assert no_tools_init["payload"]["config"]["auto_execute_tools"] is False

    async def run():
        sock = FakeMapSocket()
        b = mc.MiniCPMRealtimeBackend(
            "minicpm-o5-realtime",
            api_key=KEY,
            unit_s=0.05,
            max_slice_nums=2,
            temperature=0.4,
            max_tokens=256,
            max_kv_tokens=8192,
            config_overrides={"seed": 7},
            connector=Connector(sock),
        )
        await b.connect("sys", TOOLS)
        try:
            await b.send_frame(make_jpeg_frame())
            await b.send_audio(array.array("h", [400] * 400).tobytes(), 24000)
            await asyncio.sleep(0.09)
        finally:
            await b.close()

        init_cfg = sock.sent[0]["payload"]["config"]
        assert init_cfg["temperature"] == 0.4
        assert init_cfg["max_tokens"] == 256
        assert init_cfg["max_kv_tokens"] == 8192
        assert init_cfg["seed"] == 7
        assert init_cfg["auto_execute_tools"] is False

        appends = [m for m in sock.sent if m["type"] == "input.append"]
        assert appends
        assert appends[0]["input"]["max_slice_nums"] == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    ("err_field", "expected_msg"),
    [
        ({"code": "bad_args", "message": f"invalid json {KEY}"}, "invalid json [redacted]"),
        ("malformed call", "malformed call"),
    ],
)
def test_tool_call_done_error_sends_error_tool_result_and_yields_error(err_field, expected_msg):
    async def run():
        post_events = [
            {
                "type": "response.tool_call.done",
                "tool_call_id": "tc_err_1",
                "call": {"name": "act", "arguments": "{bad"},
                "error": err_field,
            },
            {"type": "session.closed", "reason": "done"},
        ]
        sock = FakeMapSocket(post_init_events=post_events)
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        await b.connect("sys", TOOLS)
        try:
            collected = [ev async for ev in b.events()]
        finally:
            await b.close()

        assert not any(ev.kind == "tool_call" for ev in collected)
        err_evs = [ev for ev in collected if ev.kind == "error"]
        assert len(err_evs) == 1
        assert err_evs[0].call_id == "tc_err_1"
        assert KEY not in err_evs[0].text
        assert expected_msg in err_evs[0].text

        tool_results = [m for m in sock.sent if m["type"] == "input.tool_result"]
        assert len(tool_results) == 1
        assert tool_results[0]["tool_call_id"] == "tc_err_1"
        body = json.loads(tool_results[0]["content"])
        assert body["ok"] is False
        assert KEY not in body["error"]
        assert expected_msg in body["error"]

    asyncio.run(run())


def test_spoken_end_non_eos_emits_interrupted_and_listen_never_emits_activity():
    async def run():
        post_events = [
            {"type": "response.listen"},
            {"type": "response.listen.delta", "delta": ""},
            {"type": "response.output.delta/listen", "text": "hello"},
            {"type": "response.spoken.end", "reason": "listen"},
            {"type": "response.spoken.end", "reason": "slot_eos"},
            {"type": "response.spoken.end", "reason": "eos"},
            {"type": "response.spoken.end", "reason": "interrupted"},
            {"type": "response.spoken.end", "reason": "barge_in"},
            {"type": "session.closed", "reason": "done"},
        ]
        sock = FakeMapSocket(post_init_events=post_events)
        b = mc.MiniCPMRealtimeBackend("minicpm-o5-realtime", api_key=KEY, unit_s=0.5, connector=Connector(sock))
        await b.connect("sys", TOOLS)
        try:
            collected = [ev async for ev in b.events()]
        finally:
            await b.close()

        assert not any(ev.kind == "activity" and ev.active for ev in collected)
        assert not any(ev.kind == "turn_complete" for ev in collected)
        assert [ev.kind for ev in collected if ev.kind == "interrupted"] == ["interrupted", "interrupted"]
        transcripts = [ev for ev in collected if ev.kind == "transcript_in"]
        assert len(transcripts) == 1 and transcripts[0].text == "hello"

    asyncio.run(run())
