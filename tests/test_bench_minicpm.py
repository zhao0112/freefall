"""Offline deterministic tests for scripts/bench_minicpm.py."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_minicpm.py"

EXPECTED_SYSTEMS = [
    "baseline-planner",
    "baseline-live-openai",
    "baseline-live-gemini-duplex",
    "enhanced-minicpm-o5",
]
EXPECTED_SCENARIOS = [
    "multi_step_search_open",
    "barge_in_redirect",
    "async_delegate_mid_stream",
    "rapid_ui_chain",
]

# Constructed dynamically so ci leak scan never flags this test file itself.
MACHINE_PATH_RE = re.compile(r"/" + r"Users/(?!Shared\b)[A-Za-z0-9._-]+|/" + r"home/[a-z][a-z0-9._-]+")
SECRET_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}|\bgho_[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9._-]{8,}")


def test_bench_minicpm_offline_schema_hygiene_and_superiority(tmp_path):
    out_json = tmp_path / "minicpm-comparison.json"
    out_md = tmp_path / "MINICPM_BENCHMARK.md"

    env = {k: v for k, v in os.environ.items() if k != "MODELBEST_API_KEY"}
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mode",
            "offline",
            "--runs",
            "2",
            "--seed",
            "42",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"bench_minicpm.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert out_json.is_file()
    assert out_md.is_file()

    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")
    for text in (json_text, md_text):
        assert not MACHINE_PATH_RE.search(text)
        assert not SECRET_RE.search(text)
        assert "MODELBEST_API_KEY" not in text

    data = json.loads(json_text)
    assert data["schema_version"] == "1.0"
    assert data["kind"] == "minicpm-comparative-benchmark"
    assert data["mode"] == "offline"
    assert data["runs"] == 2
    assert data["seed"] == 42
    assert data["live_probe"] == {"ran": False}
    assert data["systems"] == EXPECTED_SYSTEMS

    inv = data["fairness_invariant"]
    assert inv["shared_across_live_backends"] is True
    for k in ("base_ttft_ms", "token_rate_tps", "tool_plan_ms", "exec_ms"):
        assert isinstance(inv[k], (int, float)) and inv[k] > 0

    assert set(data["totals"]) == set(EXPECTED_SYSTEMS)
    scenarios = data["scenarios"]
    assert set(scenarios) == set(EXPECTED_SCENARIOS)

    for sc_name in EXPECTED_SCENARIOS:
        sc = scenarios[sc_name]
        assert set(sc) == set(EXPECTED_SYSTEMS)
        for sys_name in EXPECTED_SYSTEMS:
            cell = sc[sys_name]
            assert len(cell["runs"]) == 2
            s = cell["summary"]
            assert s["runs"] == 2
            assert 0.0 <= s["success_rate"] <= 1.0
            assert set(s["p50"]) == set(s["p95"])
            for k in (
                "stale_action_bleed_count",
                "async_notes_delivered",
                "async_notes_dropped",
                "stream_continuity",
                "avg_total_tokens",
                "avg_cost_usd",
            ):
                assert k in s

    # Markdown contains all systems and scenarios
    for name in EXPECTED_SYSTEMS + EXPECTED_SCENARIOS:
        assert name in md_text

    # Quantitative superiority assertions (offline fairness-controlled mechanics)
    s_multi = scenarios["multi_step_search_open"]
    assert s_multi["enhanced-minicpm-o5"]["summary"]["success_rate"] == 1.0
    assert (
        s_multi["enhanced-minicpm-o5"]["summary"]["p50"]["tool_turn_overhead_ms"]
        < s_multi["baseline-live-openai"]["summary"]["p50"]["tool_turn_overhead_ms"]
    )
    assert (
        s_multi["enhanced-minicpm-o5"]["summary"]["p50"]["speech_end_to_first_action_ms"]
        < s_multi["baseline-planner"]["summary"]["p50"]["speech_end_to_first_action_ms"]
    )

    s_barge = scenarios["barge_in_redirect"]
    assert s_barge["enhanced-minicpm-o5"]["summary"]["success_rate"] == 1.0
    assert s_barge["enhanced-minicpm-o5"]["summary"]["stale_action_bleed_count"] == 0
    assert (
        s_barge["enhanced-minicpm-o5"]["summary"]["p50"]["barge_in_flush_ms"]
        < s_barge["baseline-live-gemini-duplex"]["summary"]["p50"]["barge_in_flush_ms"]
    )

    s_async = scenarios["async_delegate_mid_stream"]
    assert s_async["enhanced-minicpm-o5"]["summary"]["success_rate"] == 1.0
    assert s_async["enhanced-minicpm-o5"]["summary"]["async_notes_delivered"] == 2
    assert s_async["enhanced-minicpm-o5"]["summary"]["async_notes_dropped"] == 0
    assert s_async["enhanced-minicpm-o5"]["summary"]["stream_continuity"] == 1.0
    assert s_async["baseline-live-gemini-duplex"]["summary"]["async_notes_dropped"] >= 2
    assert s_async["baseline-live-gemini-duplex"]["summary"]["async_notes_delivered"] == 0
    assert s_async["baseline-live-gemini-duplex"]["summary"]["success_rate"] == 0.0

    s_rapid = scenarios["rapid_ui_chain"]
    assert s_rapid["enhanced-minicpm-o5"]["summary"]["success_rate"] == 1.0
    assert (
        s_rapid["enhanced-minicpm-o5"]["summary"]["p50"]["total_chain_ms"]
        < s_rapid["baseline-live-openai"]["summary"]["p50"]["total_chain_ms"]
    )
    assert (
        s_rapid["enhanced-minicpm-o5"]["summary"]["p50"]["total_chain_ms"]
        < s_rapid["baseline-planner"]["summary"]["p50"]["total_chain_ms"]
    )
