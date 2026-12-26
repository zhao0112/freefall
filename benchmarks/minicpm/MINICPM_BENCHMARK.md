# MiniCPM-o 5.5 vs Freefall Baselines — Comparative Benchmark

- **Mode**: `offline` | **Runs per cell**: `10` | **Seed**: `42`
- **Machine**: `Apple M1 Pro, Darwin 25.5.0, Python 3.13.7`
- **Offline Fairness Invariant**: All three live simulator backends (`baseline-live-openai`, `baseline-live-gemini-duplex`, `enhanced-minicpm-o5`) share identical base model TTFT (`140 ms` ±12%), token-generation rate (`90 tok/s`), tool-planning latency (`55 ms` ±12%), and UI execution (`12 ms`), isolating strictly architectural protocol mechanics (`server_vad` + `response.create` + `max_fps=0.5`/`burst_fps=2.5` vs `send_text` dropping + server-transcript barge-in + `max_fps=1.0` vs adaptive TDM `unit_s=1.0 s`, post-tool reactive sub-second flush `min_unit_s=0.20 s`, `first_unit_coalesce_s=0.08 s`, `input.tool_result`, `input.standalone_event`, utterance-aware `local_barge_in`, and `burst_fps=6.0`).
- **Simulator Parameters**: Real-time `CHUNK_S = 0.04 s` (40 ms audio chunk cadence in `barge_in_redirect`), production MiniCPM defaults (`DEFAULT_UNIT_S = 1.0 s`, `DEFAULT_FIRST_UNIT_COALESCE_S = 0.08 s`), and content-deduplicated frame detection in `SimLiveSocket` so repeated stale frames in periodic Units never advance fresh-frame counters.

## Scenario Results (p50 / p95)

### `multi_step_search_open`

| System | First Action p50 / p95 (ms) | Verified p50 / p95 (ms) | Tool Overhead p50 (ms) | Success | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| `baseline-planner` | 340.1 / 361.6 | 619.2 / 652.2 | 204.7 | 100% | 980.0 |
| `baseline-live-openai` | 454.6 / 469.6 | 643.6 / 661.7 | 121.1 | 100% | 2015.0 |
| `baseline-live-gemini-duplex` | 147.2 / 164.3 | 336.5 / 359.0 | 13.7 | 100% | 345.0 |
| `enhanced-minicpm-o5` | 272.5 / 296.3 | 459.9 / 492.0 | 13.9 | 100% | 487.0 |

### `barge_in_redirect`

| System | Barge-In Flush p50 / p95 (ms) | Stale Action Bleed | Recovery Success |
|---|---:|---:|---:|
| `baseline-planner` | - | 10 | 0% |
| `baseline-live-openai` | 122.8 / 125.2 | 10 | 0% |
| `baseline-live-gemini-duplex` | 343.0 / 345.4 | 10 | 0% |
| `enhanced-minicpm-o5` | 42.7 / 43.7 | 0 | 100% |

### `async_delegate_mid_stream`

| System | Notes Delivered | Notes Dropped | Stream Continuity | Success |
|---|---:|---:|---:|---:|
| `baseline-planner` | 0 | 10 | 0% | 0% |
| `baseline-live-openai` | 10 | 0 | 100% | 100% |
| `baseline-live-gemini-duplex` | 0 | 10 | 100% | 0% |
| `enhanced-minicpm-o5` | 10 | 0 | 100% | 100% |

### `rapid_ui_chain`

| System | Frame-to-Tool p50 (ms) | Total Chain p50 / p95 (ms) | Multi-Step Accuracy | Avg Tokens |
|---|---:|---:|---:|---:|
| `baseline-planner` | 203.6 | 810.5 / 862.7 | 100% | 1650.0 |
| `baseline-live-openai` | 400.0 | 1009.7 / 1041.0 | 100% | 3200.0 |
| `baseline-live-gemini-duplex` | 1000.0 | 2100.8 / 2118.7 | 100% | 705.0 |
| `enhanced-minicpm-o5` | 166.7 | 592.5 / 613.3 | 100% | 725.0 |

## Overall Summary & Token / Cost Accounting

| System | Overall Success | Avg Tokens / Run | Avg Cost USD (Published Rates) |
|---|---:|---:|---:|
| `baseline-planner` | 50% | 1042.5 | $0.00052 |
| `baseline-live-openai` | 75% | 2089.5 | $0.03040 |
| `baseline-live-gemini-duplex` | 50% | 435.0 | $0.00255 |
| `enhanced-minicpm-o5` | 100% | 550.0 | $0.00000 (preview: no static USD rate) |
