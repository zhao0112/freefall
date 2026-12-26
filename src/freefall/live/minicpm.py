"""ModelBest / OpenBMB MiniCPM-o 5.5 native full-duplex realtime backend.

Implements the MAP Realtime v5 (`fc_duplex`, `minicpm-o5-realtime`) wire
protocol directly over `websockets` (no vendor SDK conflict with Freefall's
pinned dependencies), verified against `openbmb-realtime==0.2.0`:

    wss://api.modelbest.cn/v1/realtime?mode=video&model=minicpm-o5-realtime
    Subprotocol: map.realtime, Header: Authorization: Bearer $MODELBEST_API_KEY

    <- session.queued {...}                 (optional while waiting for a GPU)
    <- session.queue_done                   (worker assigned: send session.init)
    -> session.init {payload: {fc_duplex: true, protocol_version: "5", ...}}
    <- session.created {session_id}
    -> input.append {input: {input_id, audio_base64, sample_rate: 16000, video_frames: [jpeg_b64]}}
    <- response.spoken.delta {steps: [{kind: "text", text}], audio, sample_rate}
    <- response.tool_call.done {tool_call_id, call: {name, arguments}}
    -> input.tool_result {tool_call_id, content}
    -> input.standalone_event {content}
    -> session.close {reason: "client_closed"}

Key protocol constraints handled here:
- Every video-mode `o5_v5` Unit MUST bundle both 16 kHz mono Float32LE PCM audio
  and at least one JPEG screen frame; sending a video frame without audio (or
  audio without a frame in `mode=video`) is rejected by the server.
- Continuous audio is required for full-duplex time-division multiplexing: when
  the microphone sends nothing, zero Float32 PCM is padded into each 1 s Unit.
- Enabling cloud TTS (`generate_audio: true`) in `o5_v5` requires a 16 kHz mono
  WAV reference prompt (`tts_prompt_audio`). When `speak` is off, `generate_audio`
  stays false (text + tool calls still stream in full-duplex, and Freefall's
  macOS local speech can read replies); when `speak` is enabled, `MINICPM_TTS_WAV`
  or a cached 16 kHz mono macOS `say` reference WAV is loaded automatically.
"""

from __future__ import annotations

import array
import asyncio
import base64
import io
import json
import math
import os
import ssl
import subprocess
import sys
import time
import wave
from contextlib import suppress
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..providers.base import ProviderError
from ..redact import redact
from ..types import Frame, ToolSpec
from .agent import voiced
from .base import LiveEvent, Usage, resample_pcm16
from .interactions import MAX_EDGE, fit_frame

DEFAULT_MODEL = "minicpm-o5-realtime"
DEFAULT_BASE_URL = "https://api.modelbest.cn/v1"
IN_RATE = 16_000
OUT_RATE = 24_000
DEFAULT_UNIT_S = 1.0
DEFAULT_FIRST_UNIT_COALESCE_S = 0.08
DEFAULT_MIN_UNIT_S = 0.20
DEFAULT_SPEECH_PAUSE_S = 0.16
MAX_AUDIO_BUFFER_S = 4.0


def build_realtime_url(base_url: str, model: str, mode: str = "video") -> str:
    """Turn an HTTP/WS ModelBest base URL into the MAP Realtime WebSocket URL."""
    raw = (base_url or DEFAULT_BASE_URL).rstrip("/")
    parsed = urlsplit(raw)
    scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme or "wss")
    path = parsed.path.rstrip("/")
    if not path.endswith("/realtime"):
        path = f"{path}/realtime" if path.endswith("/v1") else f"{path}/v1/realtime"
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update({"mode": mode, "model": model})
    return urlunsplit((scheme, parsed.netloc, path, urlencode(query, quote_via=quote), ""))


def is_o5_v5_model(model: str) -> bool:
    low = model.lower()
    return "o5" in low or "5.5" in low or "5_5" in low


def pcm16_to_f32le(pcm16: bytes) -> bytes:
    """Convert mono PCM16LE bytes to IEEE-754 Float32LE bytes (-1.0..1.0)."""
    if not pcm16:
        return b""
    samples = array.array("h")
    samples.frombytes(pcm16[: len(pcm16) // 2 * 2])
    if sys.byteorder != "little":
        samples.byteswap()
    floats = array.array("f", (s / 32768.0 for s in samples))
    if sys.byteorder != "little":
        floats.byteswap()
    return floats.tobytes()


def f32le_to_pcm16(raw: bytes) -> bytes:
    """Convert mono Float32LE bytes (-1.0..1.0) to PCM16LE bytes."""
    n = len(raw) // 4 * 4
    if not n:
        return b""
    floats = array.array("f")
    floats.frombytes(raw[:n])
    if sys.byteorder != "little":
        floats.byteswap()
    out = array.array(
        "h",
        (max(-32768, min(32767, int(round((0.0 if not math.isfinite(v) else v) * 32767.0)))) for v in floats),
    )
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def normalize_out_audio(raw: bytes, sample_rate: int = OUT_RATE, fmt: str | None = None) -> bytes:
    """Normalize server audio (WAV, Float32LE or PCM16LE) to 24 kHz mono PCM16LE."""
    if not raw:
        return b""
    if len(raw) >= 12 and raw[:4] in (b"RIFF", b"RF64") and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                rate = wf.getframerate() or sample_rate
                width = wf.getsampwidth()
                channels = wf.getnchannels()
                frames = wf.readframes(wf.getnframes())
            if width == 2:
                pcm16 = frames
            elif width == 4:
                pcm16 = f32le_to_pcm16(frames)
            else:
                return b""
            if channels > 1:
                s = array.array("h")
                s.frombytes(pcm16[: len(pcm16) // (2 * channels) * (2 * channels)])
                pcm16 = array.array("h", s[0::channels]).tobytes()
            return resample_pcm16(pcm16, rate, OUT_RATE)
        except Exception:
            return b""
    if fmt == "pcm16":
        pcm16 = raw[: len(raw) // 2 * 2]
    else:
        pcm16 = f32le_to_pcm16(raw)
    return resample_pcm16(pcm16, sample_rate if sample_rate > 0 else OUT_RATE, OUT_RATE)


def validate_16k_mono_wav(wav_bytes: bytes) -> bool:
    """Check that `wav_bytes` is a 16 kHz mono WAV accepted by o5_v5 `session.init`."""
    if len(wav_bytes) < 44 or wav_bytes[:4] not in (b"RIFF", b"RF64") or wav_bytes[8:12] != b"WAVE":
        return False
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            return wf.getnchannels() == 1 and wf.getframerate() == IN_RATE and wf.getnframes() > 0
    except Exception:
        return False


def make_synthetic_tts_wav(duration_s: float = 0.5) -> bytes:
    """Build a deterministic 16 kHz mono RIFF WAV fallback accepted by o5_v5."""
    frames = max(160, int(round(IN_RATE * duration_s)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(IN_RATE)
        wf.writeframes(bytes(frames * 2))
    return buf.getvalue()


def load_or_make_tts_wav(tts_wav_path: str | None = None, cache_dir: str | None = None) -> str | None:
    """Return Base64 of a 16 kHz mono WAV reference voice, or None if disabled."""
    candidate = tts_wav_path or os.environ.get("MINICPM_TTS_WAV", "").strip()
    if candidate:
        p = Path(candidate).expanduser()
        if not p.is_file():
            raise ProviderError(f"MINICPM_TTS_WAV file not found: {p}")
        data = p.read_bytes()
        if not validate_16k_mono_wav(data):
            raise ProviderError("MINICPM_TTS_WAV must be a 16 kHz mono WAV file")
        return base64.b64encode(data).decode("ascii")

    if os.environ.get("FREEFALL_MINICPM_TTS", "1").strip() == "0":
        return None

    if sys.platform == "darwin" and Path("/usr/bin/say").is_file():
        folder = Path(cache_dir).expanduser() if cache_dir else (Path.home() / ".freefall")
        target = folder / "minicpm-voice-16k.wav"
        try:
            if target.is_file() and validate_16k_mono_wav(target.read_bytes()):
                return base64.b64encode(target.read_bytes()).decode("ascii")
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "/usr/bin/say",
                    "-o",
                    str(target),
                    "--data-format=LEI16@16000",
                    "Hello, I am ready to help you on your Mac.",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4.0,
            )
            data = target.read_bytes()
            if validate_16k_mono_wav(data):
                return base64.b64encode(data).decode("ascii")
        except Exception:
            pass
    # Empirically verified in Milestone 2: o5_v5 accepts synthetic 16 kHz mono WAV
    # and synthesizes normal 24 kHz speech audio even when /usr/bin/say is absent.
    return base64.b64encode(make_synthetic_tts_wav()).decode("ascii")


def build_session_init_frame(
    model: str,
    system: str,
    tools: Sequence[ToolSpec],
    *,
    tts_wav_b64: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_kv_tokens: int | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build `session.init` for o5_v5 (`fc_duplex`) or o4.5 ordinary duplex."""
    if is_o5_v5_model(model):
        generate_audio = bool(tts_wav_b64)
        config: dict[str, Any] = {
            "auto_execute_tools": False,
        }
        if tools:
            config["decoding_policy"] = "constrained_decoding"
        if temperature is not None:
            config["temperature"] = float(temperature)
        if max_tokens is not None:
            config["max_tokens"] = int(max_tokens)
        if max_kv_tokens is not None:
            config["max_kv_tokens"] = int(max_kv_tokens)
        if config_overrides:
            config.update(config_overrides)
        config["auto_execute_tools"] = False
        payload: dict[str, Any] = {
            "fc_duplex": True,
            "protocol_version": "5",
            "system": {
                "segments": [{"kind": "text", "text": system}] if system else [],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        },
                    }
                    for t in tools
                ],
            },
            "generate_audio": generate_audio,
            "config": config,
        }
        if tts_wav_b64:
            payload["tts_prompt_audio"] = {"source": "base64", "format": "wav", "data": tts_wav_b64}
        return {"type": "session.init", "payload": payload}

    payload = {}
    if system:
        payload["system_prompt"] = system
    payload["config"] = {"tts_enabled": bool(tts_wav_b64)}
    return {"type": "session.init", "payload": payload}


def usage_from(u: dict[str, Any]) -> Usage:
    in_det = u.get("input_tokens_details") or u.get("input_token_details") or {}
    out_det = u.get("output_tokens_details") or u.get("output_token_details") or {}
    prompt = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
    comp = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
    in_audio = int(in_det.get("audio_tokens") or 0)
    in_image = int(in_det.get("vision_tokens") or in_det.get("image_tokens") or 0)
    out_audio = int(out_det.get("audio_tokens") or 0)
    in_text = max(0, prompt - in_audio - in_image)
    out_text = max(0, comp - out_audio)
    return Usage(in_text=in_text, in_audio=in_audio, in_image=in_image, out_text=out_text, out_audio=out_audio)


class MiniCPMRealtimeBackend:
    max_fps = 1.0
    burst_fps = 6.0
    audio_rate = IN_RATE
    prefers_crops = False  # video stream expects whole screen frames
    full_duplex = True
    local_barge_in = True

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        mode: str = "video",
        unit_s: float | None = None,
        first_unit_coalesce_s: float | None = None,
        speak: bool = False,
        tts_wav_b64: str | None = None,
        tts_wav_path: str | None = None,
        max_slice_nums: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_kv_tokens: int | None = None,
        config_overrides: dict[str, Any] | None = None,
        connect_timeout: float = 45.0,
        clock: Callable[[], float] = time.monotonic,
        connector=connect,
    ):
        if not api_key or not api_key.strip():
            raise ProviderError("no ModelBest API key (set MODELBEST_API_KEY)")
        self.model = model or DEFAULT_MODEL
        self.name = f"minicpm:{self.model}"
        self._key = api_key.strip()
        self.mode = mode
        self.url = build_realtime_url(base_url, self.model, mode=mode)
        if unit_s is None:
            env_unit = os.environ.get("MINICPM_UNIT_S", "").strip()
            resolved_unit = float(env_unit) if env_unit else DEFAULT_UNIT_S
        else:
            resolved_unit = float(unit_s)
        self.unit_s = max(0.05, resolved_unit)
        if first_unit_coalesce_s is not None:
            self._first_unit_coalesce_s = max(0.0, float(first_unit_coalesce_s))
        else:
            env_coal = os.environ.get("MINICPM_FIRST_UNIT_COALESCE_S", "").strip()
            self._first_unit_coalesce_s = (
                max(0.0, float(env_coal)) if env_coal else min(DEFAULT_FIRST_UNIT_COALESCE_S, self.unit_s * 0.5)
            )
        self.speak = speak
        self._tts_wav_b64 = tts_wav_b64
        self._tts_wav_path = tts_wav_path
        self.max_slice_nums = int(max_slice_nums) if max_slice_nums is not None else None
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_kv_tokens = max_kv_tokens
        self._config_overrides = dict(config_overrides) if config_overrides else None
        self._cache_dir: str | None = None
        self._connect_timeout = connect_timeout
        self._clock = clock
        self._connect = connector

        self._cm = None
        self._ws = None
        self._lock = asyncio.Lock()
        self._unit_task: asyncio.Task | None = None
        self._frame_ready = asyncio.Event()
        self._audio_ready = asyncio.Event()
        self._wake_pump = asyncio.Event()
        self._reactive_flush = False
        self._awaiting_post_tool_frame = False
        self._audio_buf = bytearray()
        self._latest_frame_b64: str | None = None
        self._last_sent_frame_b64: str | None = None
        self._last_audio_at = -1e9
        self._last_voiced_at = -1e9
        self._min_unit_s = min(DEFAULT_MIN_UNIT_S, self.unit_s)
        self._seq = 0
        self._closed = False
        self.session_id = ""
        self.frames_sent = 0
        self.units_sent = 0
        self.reconnects = 0
        self._pending: list[dict[str, Any]] = []
        self._usage_seen = Usage()
        self._o5_v5 = is_o5_v5_model(self.model)

    @property
    def idle_s(self) -> float:
        return 0.0  # continuous 1 s Units keep the session active

    def enable_voice(self, cache_dir: str | None = None) -> None:
        """Called by Session.live_start when spoken replies (`speak=True`) are requested."""
        self.speak = True
        self._cache_dir = cache_dir

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self._closed = False
        self._seq = 0
        self._audio_buf.clear()
        self._latest_frame_b64 = None
        self._last_sent_frame_b64 = None
        self._reactive_flush = False
        self._awaiting_post_tool_frame = False
        self._last_audio_at = -1e9
        self._last_voiced_at = -1e9
        self._frame_ready.clear()
        self._audio_ready.clear()
        self._wake_pump.clear()

        tts_b64 = self._tts_wav_b64
        if tts_b64 is None and (self.speak or self._tts_wav_path or os.environ.get("MINICPM_TTS_WAV")):
            tts_b64 = load_or_make_tts_wav(self._tts_wav_path, self._cache_dir)

        init_frame = build_session_init_frame(
            self.model,
            system,
            tools,
            tts_wav_b64=tts_b64,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            max_kv_tokens=self._max_kv_tokens,
            config_overrides=self._config_overrides,
        )

        ctx = ssl.create_default_context(cafile=certifi.where()) if self.url.startswith("wss://") else None
        self._cm = self._connect(
            self.url,
            ssl=ctx,
            additional_headers={"Authorization": f"Bearer {self._key}"},
            subprotocols=["map.realtime"],
            max_size=128 << 20,
            proxy=ws_proxy(self.url),
        )
        self._ws = await self._cm.__aenter__()
        try:
            await self._handshake(init_frame)
        except BaseException:
            await self.close()
            raise
        self._unit_task = asyncio.create_task(self._unit_pump())

    async def _handshake(self, init_frame: dict[str, Any]) -> None:
        """Wait for `session.queue_done`, send `session.init`, and await `session.created`."""
        init_sent = False
        async with asyncio.timeout(self._connect_timeout):
            while True:
                try:
                    raw = await self._ws.recv()
                except ConnectionClosed as exc:
                    raise self._closed_error(exc) from None
                ev = self._decode_one(raw)
                if ev is None:
                    continue
                kind = ev.get("type", "")
                if kind in ("session.queued", "queued", "session.queue_update"):
                    continue
                if kind in ("session.queue_done", "queue_done"):
                    if not init_sent:
                        init_sent = True
                        await self._send(init_frame)
                    continue
                if kind == "session.created":
                    self.session_id = str(ev.get("session_id") or "")
                    return
                if kind == "error":
                    raise ProviderError(f"MiniCPM Realtime setup error: {self._error_text(ev)}")
                if kind == "session.closed":
                    reason = redact(str(ev.get("reason") or "closed"), (self._key,))
                    raise ProviderError(f"MiniCPM Realtime closed before ready: {reason}")
                self._pending.append(ev)

    def _closed_error(self, exc: ConnectionClosed) -> ProviderError:
        close = exc.rcvd or exc.sent
        code = close.code if close is not None else 1006
        reason = redact((close.reason or "").strip(), (self._key,)) if close is not None else ""
        return ProviderError(f"MiniCPM Realtime WebSocket closed (code={code}{', reason=' + reason if reason else ''})")

    def _error_text(self, ev: dict[str, Any]) -> str:
        raw_err = ev.get("error")
        if isinstance(raw_err, dict):
            code = str(raw_err.get("code") or "")
            msg = str(raw_err.get("message") or "")
            text = f"{code}: {msg}".strip(": ")
        elif isinstance(raw_err, str) and raw_err:
            text = raw_err
        else:
            text = str(ev.get("message") or "error")
        return redact(text or "error", (self._key,))[:300]

    @staticmethod
    def _decode_one(raw: str | bytes) -> dict[str, Any] | None:
        try:
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8")
            obj = json.loads(raw)
        except Exception:
            return None
        return obj if isinstance(obj, dict) else None

    async def _send(self, payload: dict[str, Any]) -> None:
        if self._ws is None or self._closed:
            raise ProviderError("MiniCPM Realtime WebSocket is not connected")
        async with self._lock:
            await self._ws.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        """Buffer incoming mic PCM16LE as 16 kHz Float32LE for the Unit muxer."""
        if not pcm or self._closed:
            return
        now = self._clock()
        self._last_audio_at = now
        pcm16_16k = resample_pcm16(pcm, rate, IN_RATE)
        if voiced(pcm16_16k):
            self._last_voiced_at = now
        f32 = pcm16_to_f32le(pcm16_16k)
        self._audio_buf.extend(f32)
        max_bytes = int(IN_RATE * MAX_AUDIO_BUFFER_S) * 4
        if len(self._audio_buf) > max_bytes:
            del self._audio_buf[: len(self._audio_buf) - max_bytes]
        self._audio_ready.set()
        unit_bytes = max(4, int(round(IN_RATE * self.unit_s)) * 4)
        if len(self._audio_buf) >= unit_bytes:
            self._wake_pump.set()

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        """Cache the latest downscaled screen JPEG and wake immediately on post-tool UI change."""
        if self._closed:
            return False
        jpeg = fit_frame(frame, MAX_EDGE)
        b64 = base64.b64encode(jpeg).decode("ascii")
        changed = b64 != self._last_sent_frame_b64
        self._latest_frame_b64 = b64
        self._frame_ready.set()
        self.frames_sent += 1
        if self._awaiting_post_tool_frame and changed:
            self._awaiting_post_tool_frame = False
            self._reactive_flush = True
            self._wake_pump.set()
        return True

    def _speech_still_flowing(self, unit_bytes: int) -> bool:
        """True when partial (<1 s) voiced speech is actively arriving from the mic.

        Never pad 900 ms of artificial zero-silence onto the first 80 ms syllable
        of an ongoing utterance; wait either for a full 1.0 s contiguous speech
        block or for a natural speech pause / stream gap.
        """
        if not self._audio_buf or len(self._audio_buf) >= unit_bytes:
            return False
        now = self._clock()
        stream_active = (now - self._last_audio_at) < max(0.06, self._first_unit_coalesce_s)
        recently_voiced = (now - self._last_voiced_at) < DEFAULT_SPEECH_PAUSE_S
        return stream_active and recently_voiced

    async def _unit_pump(self) -> None:
        """Emit synchronized (16 kHz Float32 audio + latest screen JPEG) Units.

        - Steady state (idle / continuous speech): 1.0 s Units (`unit_s`) to keep
          vision token usage low and preserve unbroken 1.0 s speech waveforms.
        - End-of-utterance tail: flushes sub-second buffered speech once the user
          pauses (`_speech_still_flowing` becomes False), padding only to
          `_min_unit_s` (0.20 s) rather than injecting 0.9 s of fake silence
          into active speech.
        - Post-tool reactive visual reflex: after `send_tool_result` arms
          `_awaiting_post_tool_frame`, the first changed screen frame wakes the
          pump immediately (`_reactive_flush`) and dispatches a compact sub-second
          Unit (`>= _min_unit_s`) so multi-step UI chains do not wait 1.0 s per click.
        """
        unit_bytes = max(4, int(round(IN_RATE * self.unit_s)) * 4)
        min_bytes = min(unit_bytes, max(4, int(round(IN_RATE * self._min_unit_s)) * 4))
        if self.mode == "video":
            await self._frame_ready.wait()
            if len(self._audio_buf) > unit_bytes:
                del self._audio_buf[: len(self._audio_buf) - unit_bytes]
        if self._closed or self._ws is None:
            return

        # Opening unit: wait up to `unit_s` for initial audio, then wait while
        # active voiced speech is still filling the first 1.0 s block.
        if not self._audio_buf:
            with suppress(TimeoutError):
                async with asyncio.timeout(self.unit_s):
                    await self._audio_ready.wait()
        if self._closed or self._ws is None:
            return
        if self._audio_buf and len(self._audio_buf) < unit_bytes and self._first_unit_coalesce_s > 0:
            await asyncio.sleep(self._first_unit_coalesce_s)
        while not self._closed and self._ws is not None and self._speech_still_flowing(unit_bytes):
            await asyncio.sleep(0.04)
        if self._closed or self._ws is None:
            return

        next_tick = self._clock()
        first_unit = True
        while not self._closed and self._ws is not None:
            reactive = False
            if first_unit:
                first_unit = False
                reactive = len(self._audio_buf) < unit_bytes and bool(self._audio_buf)
            else:
                next_tick += self.unit_s
                while not self._closed and self._ws is not None:
                    if self._reactive_flush or len(self._audio_buf) >= unit_bytes:
                        break
                    if self._audio_buf and not self._speech_still_flowing(unit_bytes):
                        break
                    delay = next_tick - self._clock()
                    if delay <= 0:
                        break
                    self._wake_pump.clear()
                    if self._reactive_flush or len(self._audio_buf) >= unit_bytes:
                        break
                    with suppress(TimeoutError):
                        async with asyncio.timeout(min(delay, 0.08)):
                            await self._wake_pump.wait()

                if self._closed or self._ws is None:
                    return
                # If woken by timer while voiced speech is mid-word (<1 s), let the 1 s block finish.
                while (
                    not self._closed
                    and self._ws is not None
                    and not self._reactive_flush
                    and self._speech_still_flowing(unit_bytes)
                ):
                    await asyncio.sleep(0.04)
                if self._closed or self._ws is None:
                    return
                reactive = self._reactive_flush or (0 < len(self._audio_buf) < unit_bytes)
                self._reactive_flush = False
                next_tick = self._clock()

            if len(self._audio_buf) >= unit_bytes:
                chunk = bytes(self._audio_buf[:unit_bytes])
                del self._audio_buf[:unit_bytes]
            elif self._audio_buf:
                raw_len = (len(self._audio_buf) // 4) * 4
                target_len = max(min_bytes, raw_len) if reactive else unit_bytes
                chunk = bytes(self._audio_buf[:raw_len])
                self._audio_buf.clear()
                if len(chunk) < target_len:
                    chunk += bytes(target_len - len(chunk))
            else:
                target_len = min_bytes if reactive else unit_bytes
                chunk = bytes(target_len)  # IEEE-754 0.0f silence keepalive

            audio_b64 = base64.b64encode(chunk).decode("ascii")
            frames = [self._latest_frame_b64] if (self.mode == "video" and self._latest_frame_b64) else None
            if frames:
                self._last_sent_frame_b64 = frames[-1]
            if self._o5_v5:
                inp: dict[str, Any] = {
                    "input_id": f"input_{self._seq:06d}",
                    "audio_base64": audio_b64,
                    "sample_rate": IN_RATE,
                }
                if frames:
                    inp["video_frames"] = frames
                if self.max_slice_nums is not None:
                    inp["max_slice_nums"] = self.max_slice_nums
                frame_msg = {"type": "input.append", "input": inp}
            else:
                inp = {"audio": audio_b64}
                if frames:
                    inp["video_frames"] = frames
                frame_msg = {"type": "input.append", "input": inp}

            self._seq += 1
            try:
                await self._send(frame_msg)
                self.units_sent += 1
            except Exception:
                return

    async def send_text(self, text: str) -> bool:
        """Inject external progress or notes mid-conversation via `input.standalone_event`."""
        if not text or self._closed or not self._o5_v5:
            return False
        await self._send({"type": "input.standalone_event", "content": text})
        return True

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if not call_id or self._closed:
            return
        if name in ("act", "find", "draw"):
            self._awaiting_post_tool_frame = True
        await self._send(
            {
                "type": "input.tool_result",
                "tool_call_id": call_id,
                "content": json.dumps(result, ensure_ascii=False),
            }
        )

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            if self._pending:
                ev = self._pending.pop(0)
            else:
                ws = self._ws
                if ws is None:
                    yield LiveEvent("closed")
                    return
                try:
                    raw = await ws.recv()
                except ConnectionClosed as exc:
                    if not self._closed:
                        yield LiveEvent("error", text=str(self._closed_error(exc)))
                    yield LiveEvent("closed")
                    return
                ev = self._decode_one(raw)
                if ev is None:
                    continue
            for out in self._map(ev):
                if ev.get("type") == "response.tool_call.done" and out.kind == "error" and out.call_id:
                    with suppress(Exception):
                        await self.send_tool_result(
                            out.call_id,
                            out.name,
                            {"ok": False, "error": out.text},
                        )
                yield out
                if out.kind == "closed":
                    return

    def _map(self, ev: dict[str, Any]) -> list[LiveEvent]:
        out: list[LiveEvent] = []
        top_usage = ev.get("usage")
        if isinstance(top_usage, dict):
            out.append(LiveEvent("usage", usage=self._delta_usage(usage_from(top_usage))))

        kind = ev.get("type", "")
        if kind == "response.spoken.delta":
            steps = ev.get("steps")
            if isinstance(steps, list):
                text = "".join(
                    s["text"]
                    for s in steps
                    if isinstance(s, dict) and s.get("kind") == "text" and isinstance(s.get("text"), str)
                )
                if text:
                    out.append(LiveEvent("transcript_out", text=text))
            audio_b64 = ev.get("audio")
            if isinstance(audio_b64, str) and audio_b64:
                try:
                    raw_audio = base64.b64decode(audio_b64)
                except Exception:
                    raw_audio = b""
                rate = ev.get("sample_rate")
                sr = rate if isinstance(rate, int) and not isinstance(rate, bool) and rate > 0 else OUT_RATE
                fmt = ev.get("audio_format") if isinstance(ev.get("audio_format"), str) else None
                pcm16 = normalize_out_audio(raw_audio, sr, fmt=fmt)
                if pcm16:
                    out.append(LiveEvent("audio_out", audio=pcm16))
            return out

        if kind in ("response.think.begin", "response.think.delta", "response.think.end"):
            out.append(
                LiveEvent(
                    "activity",
                    who="agent",
                    active=(kind != "response.think.end"),
                    text=kind,
                )
            )
            return out

        if kind in ("response.tool_call.begin", "response.tool_call.delta"):
            raw_id = ev.get("tool_call_id")
            call_id = raw_id if isinstance(raw_id, str) else ""
            out.append(LiveEvent("activity", who="agent", active=True, text=kind, call_id=call_id))
            return out

        if kind == "response.tool_call.done":
            raw_id = ev.get("tool_call_id")
            call_id = raw_id if isinstance(raw_id, str) else ""
            call = ev.get("call") if isinstance(ev.get("call"), dict) else {}
            name = call.get("name") if isinstance(call.get("name"), str) else ""
            if ev.get("error"):
                err_msg = self._error_text({"error": ev.get("error"), "message": ev.get("message")})
                out.append(LiveEvent("error", text=err_msg, call_id=call_id, name=name))
                return out
            if not call_id or not name:
                return out
            raw_args = call.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError:
                    args = {"_raw": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if not isinstance(args, dict):
                args = {"_value": args}
            out.append(LiveEvent("tool_call", call_id=call_id, name=name, args=args))
            return out

        if kind == "response.spoken.end":
            reason = ev.get("reason")
            if reason == "turn_eos":
                out.append(LiveEvent("turn_complete"))
            elif isinstance(reason, str) and reason.strip().lower() not in (
                "",
                "listen",
                "slot_eos",
                "eos",
                "turn_eos",
            ):
                out.append(LiveEvent("interrupted"))
            return out

        if kind in ("response.output_audio.delta", "response.output.delta/audio") or (
            kind == "response.output.delta" and ev.get("kind") == "audio"
        ):
            audio_val = ev.get("audio") or ev.get("delta")
            if isinstance(audio_val, str) and audio_val:
                with suppress(Exception):
                    pcm16 = normalize_out_audio(base64.b64decode(audio_val), OUT_RATE)
                    if pcm16:
                        out.append(LiveEvent("audio_out", audio=pcm16))
            return out

        if kind in ("response.output_text.delta", "response.output.delta/text") or (
            kind == "response.output.delta" and ev.get("kind") not in ("audio", "listen")
        ):
            txt = ev.get("text") if isinstance(ev.get("text"), str) else ev.get("delta")
            if isinstance(txt, str) and txt:
                out.append(LiveEvent("transcript_out", text=txt))
            return out

        if kind in (
            "response.listen",
            "response.listen.delta",
            "response.output.delta/listen",
            "user.transcript",
            "input_audio_transcription.completed",
            "conversation.item.input_audio_transcription.completed",
            "transcription.completed",
        ):
            txt = ev.get("text") or ev.get("transcript") or ev.get("delta")
            if isinstance(txt, str) and txt.strip():
                out.append(LiveEvent("transcript_in", text=txt.strip(), final=True))
            return out

        if kind == "response.done":
            resp = ev.get("response")
            if isinstance(resp, dict) and isinstance(resp.get("usage"), dict) and not isinstance(top_usage, dict):
                out.append(LiveEvent("usage", usage=usage_from(resp["usage"])))
            out.append(LiveEvent("turn_complete"))
            return out

        if kind == "error":
            out.append(LiveEvent("error", text=self._error_text(ev)))
            return out

        if kind == "session.closed":
            out.append(LiveEvent("closed"))
            return out

        return out

    def _delta_usage(self, total: Usage) -> Usage:
        d = Usage()
        for k in total.__dataclass_fields__:
            v = max(0, getattr(total, k) - getattr(self._usage_seen, k))
            setattr(d, k, v)
        self._usage_seen = total
        return d

    async def close(self) -> None:
        self._closed = True
        self._frame_ready.set()
        self._audio_ready.set()
        self._wake_pump.set()
        if self._unit_task is not None:
            self._unit_task.cancel()
            await asyncio.gather(self._unit_task, return_exceptions=True)
            self._unit_task = None
        if self._ws is not None:
            reason = "client_closed" if self._o5_v5 else "user_stop"
            with suppress(Exception):
                async with asyncio.timeout(2.0):
                    await self._ws.send(json.dumps({"type": "session.close", "reason": reason}))
        cm, self._cm, self._ws = self._cm, None, None
        if cm is not None:
            with suppress(Exception):
                await cm.__aexit__(None, None, None)


def create(model: str, config, **kw) -> MiniCPMRealtimeBackend:
    kw.pop("silence_ms", None)  # native full-duplex turn-taking
    return MiniCPMRealtimeBackend(
        model or DEFAULT_MODEL,
        api_key=config.api_key("modelbest"),
        base_url=config.base_url("modelbest") or DEFAULT_BASE_URL,
        **kw,
    )
