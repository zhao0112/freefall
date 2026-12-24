# MiniCPM-o 5.5 vs Freefall Baselines — Comparative Benchmark

- **Mode**: `offline` | **Runs per cell**: `10` | **Seed**: `42`
- **Machine**: `Apple M1 Pro, Darwin 25.5.0, Python 3.13.7`
- **Offline Fairness Invariant**: All three live simulator backends (`baseline-live-openai`, `baseline-live-gemini-duplex`, `enhanced-minicpm-o5`) share identical base model TTFT (`140 ms` ±12%), token-generation rate (`90 tok/s`), tool-planning latency (`55 ms` ±12%), and UI execution (`12 ms`), isolating strictly architectural protocol mechanics (`server_vad` + `response.create` + `max_fps=0.5` vs `send_text` dropping + server-transcript barge-in vs TDM `input.tool_result` + `input.standalone_event` + opt-in `local_barge_in` + `burst_fps=2.0`).

## Scenario Results (p50 / p95)

### `multi_step_search_open`

| System | First Action p50 / p95 (ms) | Verified p50 / p95 (ms) | Tool Overhead p50 (ms) | Success | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| `baseline-planner` | 340.1 / 361.3 | 627.4 / 654.8 | 204.7 | 100% | 980.0 |
| `baseline-live-openai` | 454.1 / 468.3 | 638.2 / 659.0 | 121.1 | 100% | 2015.0 |
| `baseline-live-gemini-duplex` | 145.8 / 164.9 | 334.5 / 362.0 | 13.7 | 100% | 345.0 |
| `enhanced-minicpm-o5` | 191.4 / 209.7 | 380.9 / 408.4 | 13.9 | 100% | 585.0 |

### `barge_in_redirect`

| System | Barge-In Flush p50 / p95 (ms) | Stale Action Bleed | Recovery Success |
|---|---:|---:|---:|
| `baseline-planner` | - | 10 | 0% |
| `baseline-live-openai` | 122.7 / 126.0 | 10 | 0% |
| `baseline-live-gemini-duplex` | 342.4 / 343.8 | 10 | 0% |
| `enhanced-minicpm-o5` | 16.2 / 17.4 | 0 | 100% |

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
| `baseline-planner` | 203.6 | 798.3 / 857.3 | 100% | 1650.0 |
| `baseline-live-openai` | 400.0 | 1003.8 / 1029.9 | 100% | 3200.0 |
| `baseline-live-gemini-duplex` | 1000.0 | 2096.1 / 2106.3 | 100% | 705.0 |
| `enhanced-minicpm-o5` | 500.0 | 634.4 / 647.9 | 100% | 725.0 |

## Overall Summary & Token / Cost Accounting

| System | Overall Success | Avg Tokens / Run | Avg Cost USD (Published Rates) |
|---|---:|---:|---:|
| `baseline-planner` | 50% | 1042.5 | $0.00052 |
| `baseline-live-openai` | 75% | 2108.1 | $0.03065 |
| `baseline-live-gemini-duplex` | 50% | 435.0 | $0.00254 |
| `enhanced-minicpm-o5` | 100% | 630.5 | $0.00000 (preview: no static USD rate) |

## Live ModelBest Endpoint Verification (Redacted)

- **REST (`MiniCPM-V-4.7-35B-A3B`)**: HTTP 200, TTFB `594.5 ms`, total `596.1 ms`, tokens `812 in / 2 out`.
- **Realtime WS (`minicpm-o5-realtime`)**: handshake `554.8 ms`, first audio `1399.4 ms`, first text `3259.3 ms`, tool calls `1`.
