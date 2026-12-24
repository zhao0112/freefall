# Upstream Pull Request Draft: ModelBest Provider & MiniCPM-o 5.5 Native Full-Duplex Live Backend

- **Source Branch**: `feat/minicpm-o5-provider` (`888ebda`, cleanly branched from upstream `main` `75d63e7`)
- **Target**: `walidboulanouar/freefall:main`
- **PR Title**: `feat: add ModelBest provider and MiniCPM-o 5.5 full-duplex live engine`

---

## Summary

Adds first-class support for **ModelBest** (`modelbest:`) and **MiniCPM-o 5.5** (`minicpm:minicpm-o5-realtime`) across Freefall's Python brain, macOS Swift app, and Rust client core — using `httpx` and `websockets` directly with zero vendor SDK dependencies, following every rule in `CONTRIBUTING.md`:

1. **REST Provider (`src/freefall/providers/modelbest.py`, `src/freefall/providers/__init__.py`)**:
   - Adds `ModelBestProvider` subclassing `OpenAICompatibleProvider` (`DEFAULT_BASE_URL = "https://api.modelbest.cn/v1"`, `coordinate_space = NORM1000`, `MODELBEST_API_KEY` / `MINICPM_API_KEY`).
   - Registers `modelbest` and `minicpm` vendor aliases in `VENDORS`.

2. **Native MAP Realtime v5 Live Backend (`src/freefall/live/minicpm.py`, `src/freefall/live/__init__.py`, `src/freefall/live/base.py`)**:
   - Implements `MiniCPMRealtimeBackend` over `websockets` (`wss://api.modelbest.cn/v1/realtime?mode=video&model=minicpm-o5-realtime`, subprotocol `map.realtime`, `Authorization: Bearer ...` header).
   - Handles `session.queued` / `session.queue_done` -> `session.init` (`fc_duplex: true`, `protocol_version: "5"`, `auto_execute_tools: false`) -> `session.created` handshake.
   - Synchronized 16 kHz mono Float32LE PCM + JPEG `input.append` Units with silence keepalive padding, `max_slice_nums` pass-through, and `o5_v5` `options.config` overrides (`temperature`, `max_tokens`, `max_kv_tokens`).
   - Decodes `response.spoken.delta` (WAV / Float32LE / PCM16LE -> 24 kHz mono PCM16LE), `response.tool_call.done` (with async `send_tool_result({"ok": False, "error": ...})` recovery on server tool parse errors), `response.spoken.end` (ignoring normal `listen` / `slot_eos` per-Unit boundaries, mapping `turn_eos` -> `turn_complete` and interruption reasons -> `interrupted`), `input.tool_result`, and `input.standalone_event`.
   - Scrubs credentials on all errors via `redact()`.

3. **CLI, Config, & Server Wiring (`src/freefall/config.py`, `src/freefall/cli.py`, `src/freefall/server/dispatch.py`, `src/freefall/server/session.py`)**:
   - Registers `modelbest` in `DEFAULT_KEY_ENVS`, `DEFAULT_BASE_URLS`, `KEY_ENV_FOR`, `APP_PROVIDERS`, `DEFAULT_PING_MODELS` (`modelbest:MiniCPM-V-4.7-35B-A3B`), `doctor` key checks, and `VENDOR_NAMES`.
   - Wires `speak` -> `backend.enable_voice(cfg.data_dir)` in `Session.live_start`.

4. **macOS Swift & Rust Cross-Client Parity (`app/`, `clients/core/src/disclosure.rs`)**:
   - `BrainLaunch.swift`, `Disclosure.swift`, `Protocol.swift`, `KeyCheck.swift` (`case "ModelBest"` -> `https://api.modelbest.cn/v1/models` with Bearer auth).
   - `OnboardingAgentStep.swift` (`("ModelBest", "ModelBest")` in `manualProviders`), `OnboardingStyle.swift` (pure-SwiftUI wrapping `OBWrapLayout` in `OBSegments` so 7 providers fit inside the 720 px onboarding sheet without clipping or bare `@State`), `AppState.swift` (re-checks `Disclosure.Consent` for `"ModelBest"` on `liveProvider` changes and across session restarts/disconnects), and `SettingsView.swift` (`Live model` field + `.onSubmit`).
   - `clients/core/src/disclosure.rs`: maps `modelbest`, `minicpm`, `minicpm-o` -> `"ModelBest"` (and `gemini-duplex` -> `"Google"`).

5. **Offline Tests (`tests/test_live_minicpm.py`, `app/Tests/`, `clients/core/`)**:
   - Full offline unit coverage with fake sockets and `httpx.MockTransport` (zero network calls, zero real OS input).

---

## Verification Checklist (`CONTRIBUTING.md` Parity)

- [x] `.venv/bin/pytest -p no:cacheprovider --cov=freefall --cov-fail-under=80.11` (all Python tests passing above coverage floor)
- [x] `swift build --package-path app && app/scripts/test.sh` (all Swift tests passing, zero bare `@State`)
- [x] `cargo fmt --manifest-path clients/Cargo.toml --all --check && cargo test --locked --manifest-path clients/Cargo.toml -p freefall-client-core` (all Rust core tests passing)
- [x] `.venv/bin/pytest -p no:cacheprovider tests/test_protocol_spec.py` (protocol schema tests passing)
- [x] `python3 scripts/ci/gate.py leaks && python3 scripts/ci/gate.py conflicts` (clean: no secrets, no user paths, no merge conflicts)
- [x] Verified empirically against live ModelBest endpoints (`GET /v1/models`, `POST /v1/chat/completions`, `WSS /v1/realtime?mode=video&model=minicpm-o5-realtime`) without committing any credentials.

> Note per `CONTRIBUTING.md`: Outside pull requests are reviewed and ported by the maintainer into the upstream tree rather than merged directly; `feat/minicpm-o5-provider` is kept cleanly isolated from showcase/benchmark additions so every commit is straightforward to review and port.
