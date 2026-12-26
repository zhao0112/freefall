"""Offline deterministic tests for scripts/bench_minicpm.py and committed benchmarks/minicpm/ outputs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_minicpm.py"
COMMITTED_JSON = ROOT / "benchmarks" / "minicpm" / "minicpm-comparison.json"
COMMITTED_MD = ROOT / "benchmarks" / "minicpm" / "MINICPM_BENCHMARK.md"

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


def _assert_clean_and_valid(
    json_text: str,
    md_text: str,
    *,
    expected_runs: int,
    expected_seed: int,
    expect_offline_probe: bool = True,
) -> dict:
    for text in (json_text, md_text):
        assert not MACHINE_PATH_RE.search(text)
        assert not SECRET_RE.search(text)
        assert "MODELBEST_API_KEY" not in text

    data = json.loads(json_text)
    assert data["schema_version"] == "1.0"
    assert data["kind"] == "minicpm-comparative-benchmark"
    assert data["mode"] == "offline"
    assert data["runs"] == expected_runs
    assert data["seed"] == expected_seed
    if expect_offline_probe:
        assert data["live_probe"] == {"ran": False}
    else:
        assert isinstance(data["live_probe"], dict) and isinstance(data["live_probe"].get("ran"), bool)
    assert data["systems"] == EXPECTED_SYSTEMS

    inv = data["fairness_invariant"]
    assert inv["shared_across_live_backends"] is True
    assert inv["chunk_s"] == 0.04
    assert inv["minicpm_unit_s"] == 1.0
    assert inv["minicpm_first_unit_coalesce_s"] == 0.08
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
            assert len(cell["runs"]) == expected_runs
            s = cell["summary"]
            assert s["runs"] == expected_runs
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

    for name in EXPECTED_SYSTEMS + EXPECTED_SCENARIOS:
        assert name in md_text

    # Overall success superiority
    assert data["totals"]["enhanced-minicpm-o5"]["overall_success_rate"] == 1.0
    for base in ("baseline-planner", "baseline-live-openai", "baseline-live-gemini-duplex"):
        assert (
            data["totals"]["enhanced-minicpm-o5"]["overall_success_rate"]
            > data["totals"][base]["overall_success_rate"]
        )

    # Multi-step search + open: zero-halt input.tool_result without response.create overhead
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

    # Barge-in redirect: fast debounced flush, zero stale bleed, full recovery
    s_barge = scenarios["barge_in_redirect"]
    assert s_barge["enhanced-minicpm-o5"]["summary"]["success_rate"] == 1.0
    assert s_barge["enhanced-minicpm-o5"]["summary"]["stale_action_bleed_count"] == 0
    assert s_barge["enhanced-minicpm-o5"]["summary"]["p50"]["barge_in_flush_ms"] < 150.0
    assert (
        s_barge["enhanced-minicpm-o5"]["summary"]["p50"]["barge_in_flush_ms"]
        < s_barge["baseline-live-gemini-duplex"]["summary"]["p50"]["barge_in_flush_ms"]
    )

    # Async delegate mid-stream: standalone_event delivers notes without dropping or stalling
    s_async = scenarios["async_delegate_mid_stream"]
    assert s_async["enhanced-minicpm-o5"]["summary"]["success_rate"] == 1.0
    assert s_async["enhanced-minicpm-o5"]["summary"]["async_notes_delivered"] == expected_runs
    assert s_async["enhanced-minicpm-o5"]["summary"]["async_notes_dropped"] == 0
    assert s_async["enhanced-minicpm-o5"]["summary"]["stream_continuity"] == 1.0
    assert s_async["baseline-live-gemini-duplex"]["summary"]["async_notes_dropped"] >= expected_runs
    assert s_async["baseline-live-gemini-duplex"]["summary"]["async_notes_delivered"] == 0
    assert s_async["baseline-live-gemini-duplex"]["summary"]["success_rate"] == 0.0
    assert s_async["baseline-planner"]["summary"]["stream_continuity"] == 0.0
    assert s_async["baseline-planner"]["summary"]["success_rate"] == 0.0

    # Rapid UI chain: post-tool reactive Unit flush + burst_fps=6.0 outperforms all baselines with 4x fewer tokens
    s_rapid = scenarios["rapid_ui_chain"]
    mc_rapid = s_rapid["enhanced-minicpm-o5"]["summary"]
    assert mc_rapid["success_rate"] == 1.0
    assert mc_rapid["p50"]["frame_to_tool_ms"] < s_rapid["baseline-live-gemini-duplex"]["summary"]["p50"]["frame_to_tool_ms"]
    assert mc_rapid["p50"]["total_chain_ms"] < s_rapid["baseline-planner"]["summary"]["p50"]["total_chain_ms"]
    assert mc_rapid["p50"]["total_chain_ms"] < s_rapid["baseline-live-openai"]["summary"]["p50"]["total_chain_ms"]
    assert mc_rapid["p50"]["total_chain_ms"] >= 2 * mc_rapid["p50"]["frame_to_tool_ms"]
    assert mc_rapid["avg_total_tokens"] < s_rapid["baseline-live-openai"]["summary"]["avg_total_tokens"]
    return data


def test_committed_benchmark_reports_exist_under_benchmarks_minicpm():
    assert COMMITTED_JSON.is_file()
    assert COMMITTED_MD.is_file()
    _assert_clean_and_valid(
        COMMITTED_JSON.read_text(encoding="utf-8"),
        COMMITTED_MD.read_text(encoding="utf-8"),
        expected_runs=10,
        expected_seed=42,
        expect_offline_probe=False,
    )


def test_bench_minicpm_offline_cli_runs_and_matches_schema(tmp_path):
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

    _assert_clean_and_valid(
        out_json.read_text(encoding="utf-8"),
        out_md.read_text(encoding="utf-8"),
        expected_runs=2,
        expected_seed=42,
    )
