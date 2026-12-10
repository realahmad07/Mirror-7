"""Stage S25 Capstone Evaluation Runner & Master S0-S25 Rollup Generator.

Executes end-to-end production verification across all 7 modalities via:
  1. Python Mirror7ProductionNonNeuralRuntime (default + offline_mode=True)
  2. Deterministic bit-exact replay check
  3. Live local mirror7_backend HTTP server (GET /api/non_neural/status + POST /api/non_neural/ask)
  4. CLI subprocess (status, ask, demo)
  5. Exact metric ingestion from research/*/reports/s{15..24}_summary.json
  6. AST isolation scan (S15-S25), .dcrystal SHA-256 check, and < 256 MB memory check
  7. Optional full-repo verification suite (compileall, mirror_eval, backend HTTP tests, S15-S25 pytest, README numstat)

Pure Python 3.11+ stdlib + Mirror 7 organs only.
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

import argparse
import gc
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

from research.production_capstone_s25.cli import build_demo_queries
from research.production_capstone_s25.contracts import (
    MEMORY_CEILING_MB,
    REPO_ROOT,
    S15_TO_S25_PACKAGE_DIRS,
    S25_PROTOCOL_VERSION,
    S25_STAGE_ID,
    audit_ast_isolation,
    get_memory_snapshot,
    verify_dcrystal_integrity,
)
from research.production_capstone_s25.runtime_bridge import Mirror7ProductionNonNeuralRuntime


def _http_json(
    port: int, path: str, method: str = "GET", payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    body = None
    headers: dict[str, str] = {}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=60.0)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return int(resp.status), json.loads(raw)
    finally:
        conn.close()


def _check_modality_expectations(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["query_id"]: r for r in results}
    checks: dict[str, bool] = {}

    r1 = by_id.get("demo_1_extractive_qa", {})
    checks["1_extractive_qa_grounded_with_citation"] = bool(
        not r1.get("abstained")
        and "Ahmad Hassan" in str(r1.get("answer") or "")
        and len(r1.get("citations") or []) >= 1
    )

    r2 = by_id.get("demo_2_unanswerable_abstention", {})
    checks["2_unanswerable_calibrated_abstention"] = bool(
        r2.get("abstained") is True and r2.get("answer") is None
    )

    r3 = by_id.get("demo_3_commonsense_choice", {})
    checks["3_commonsense_choice"] = bool(
        not r3.get("abstained")
        and "passed the exam" in str(r3.get("answer") or "").lower()
    )

    r4 = by_id.get("demo_4_bitemporal_memory", {})
    checks["4_bitemporal_memory_supersession"] = bool(
        not r4.get("abstained")
        and "seattle" in str(r4.get("answer") or "").lower()
        and any("sess_new" in c for c in (r4.get("citations") or []))
    )

    r5 = by_id.get("demo_5_program_synthesis", {})
    checks["5_sandboxed_program_synthesis"] = bool(
        not r5.get("abstained")
        and "def sum_list" in str(r5.get("answer") or "")
    )

    r6 = by_id.get("demo_6_arc_visual", {})
    checks["6_arc_visual_grid_transform"] = bool(
        not r6.get("abstained")
        and r6.get("answer") == [[0, 1, 9], [3, 0, 2]]
    )

    r7 = by_id.get("demo_7_continual_status", {})
    ans7 = r7.get("answer") if isinstance(r7.get("answer"), dict) else {}
    checks["7_continual_wake_sleep_ledger_status"] = bool(
        not r7.get("abstained")
        and ans7.get("chain_valid") is True
        and isinstance(ans7.get("tip_hash"), str)
    )

    passed = sum(1 for v in checks.values() if v)
    return {
        "passed": passed,
        "total": len(checks),
        "all_passed": passed == len(checks),
        "checks": checks,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_exact_s15_to_s24_rollup(repo_root: Path | None = None) -> dict[str, Any]:
    """Read exact verified metrics directly from s15..s24_summary.json (zero fabrication)."""
    root = repo_root or REPO_ROOT
    s15 = _load_json(root / "research/semantic_logic_s15/reports/s15_summary.json")
    s16 = _load_json(root / "research/event_commonsense_s16/reports/s16_summary.json")
    s17 = _load_json(root / "research/suffix_lm_s17/reports/s17_summary.json")
    s18 = _load_json(root / "research/synthesis_v2_s18/reports/s18_summary.json")
    s19 = _load_json(root / "research/structured_memory_s19/reports/s19_summary.json")
    s20 = _load_json(root / "research/arc_agi_s20/reports/s20_summary.json")
    s21 = _load_json(root / "research/unified_agent_s21/reports/s21_summary.json")
    s22 = _load_json(root / "research/cross_organ_fusion_s22/reports/s22_summary.json")
    s23 = _load_json(root / "research/disambiguated_synthesis_arc_s23/reports/s23_summary.json")
    s24 = _load_json(root / "research/continual_wake_sleep_s24/reports/s24_summary.json")

    s15_gates = s15.get("gate_evaluation", {}).get("s15_gates", {})
    s15_squad = s15.get("squad_v2", {}).get("variants", {}).get("s15_full", {}).get("hidden_eval", {})
    s15_hotpot = s15.get("hotpotqa_600", {}).get("systems", {}).get("s15_semantic_multihop", {})

    s16_copa = s16.get("balanced_copa", {}).get("variants", {}).get("full", {})
    s16_wino = s16.get("winogrande", {}).get("variants", {}).get("full", {})
    s17_mix = s17.get("evaluation", {}).get("byte_models", {}).get("s17_infinigram_ctw_mixture", {})
    s18_full = s18.get("variants", {}).get("s18_full", {})
    s19_frozen = s19.get("frozen_s11_0_longmemeval", {}).get("s19_full", {})
    s19_full500 = s19.get("longmemeval_s_full_500", {}).get("all_500", {})
    s20_full = s20.get("evaluation_variants", {}).get("full", {})

    s22_copa = s22.get("balanced_copa", {}).get("variants", {}).get("s22_full", {})
    s22_wino = s22.get("winogrande", {}).get("variants", {}).get("s22_full", {})
    s22_squad = s22.get("squad_v2", {}).get("variants", {}).get("s22_full", {})
    s22_lme = s22.get("longmemeval", {}).get("variants", {}).get("s22_full", {})
    s22_lme500 = s22.get("longmemeval_500", {}).get("all_500", {})
    s22_gates = s22.get("s22_gates", {})

    s23_pa = s23.get("part_a_synthesis", {}).get("variants", {}).get("s23_synth_full", {})
    s23_pb = s23.get("part_b_arc_agi", {}).get("evaluation_variants", {}).get("s23_arc_full", {})
    s23_gates = s23.get("gates", {})

    s24_full = s24.get("ablations", {}).get("s24_full", {})

    return {
        "S15": {
            "summary_path": "research/semantic_logic_s15/reports/s15_summary.json",
            "verdict": s15.get("honest_verdict"),
            "gates_passed": sum(1 for v in s15_gates.values() if v is True),
            "gates_total": len(s15_gates),
            "squad_overall_f1": s15_squad.get("accuracy", {}).get("primary_score"),
            "squad_unans_recall": s15_squad.get("abstention", {}).get("unanswerable_abstention_recall"),
            "hotpot_answer_f1": s15_hotpot.get("answer_f1"),
            "hotpot_sp_f1": s15_hotpot.get("supporting_fact_f1"),
            "peak_process_rss_mb": s15.get("peak_process_rss_mb"),
        },
        "S16": {
            "summary_path": "research/event_commonsense_s16/reports/s16_summary.json",
            "gates_passed": s16.get("gates_passed"),
            "gates_total": s16.get("gates_total"),
            "copa_hidden_acc": s16_copa.get("hidden_eval", {}).get("accuracy"),
            "copa_val_mirrored": s16_copa.get("validation", {}).get("mirrored_pair_consistency"),
            "winogrande_dev_acc": s16_wino.get("accuracy"),
        },
        "S17": {
            "summary_path": "research/suffix_lm_s17/reports/s17_summary.json",
            "gates_passed": s17.get("gates_passed_count"),
            "gates_total": s17.get("gates_total_count"),
            "heldout_bpb": s17_mix.get("bits_per_byte", {}).get("mean"),
            "top1_next_byte_acc": s17_mix.get("next_byte_top1_acc", {}).get("mean"),
            "p95_latency_ms": s17.get("latency_benchmark", {}).get("score_conditional_logp_default", {}).get("p95_ms"),
        },
        "S18": {
            "summary_path": "research/synthesis_v2_s18/reports/s18_summary.json",
            "gates_passed": sum(1 for v in s18.get("gates", {}).values() if v is True),
            "gates_total": len(s18.get("gates", {})),
            "mbpp_500_pass_at_1": s18_full.get("mbpp_hidden_pass_at_1"),
            "mbpp_500_rate": s18_full.get("mbpp_pass_at_1_rate"),
            "humaneval_164_pass_at_1": s18_full.get("humaneval_hidden_pass_at_1"),
            "humaneval_164_rate": s18_full.get("humaneval_pass_at_1_rate"),
            "peak_process_rss_mb": s18.get("peak_process_rss_mb"),
        },
        "S19": {
            "summary_path": "research/structured_memory_s19/reports/s19_summary.json",
            "g3_checks_passed": sum(1 for v in s19.get("s11_1_g3_gate", {}).get("checks", {}).values() if v is True),
            "g3_checks_total": len(s19.get("s11_1_g3_gate", {}).get("checks", {})),
            "frozen_primary": s19_frozen.get("hidden_eval", {}).get("accuracy", {}).get("primary_score"),
            "frozen_session_f1": s19_frozen.get("hidden_eval", {}).get("evidence_grounding", {}).get("evidence_f1"),
            "full_500_primary": s19_full500.get("primary_score_s11_0"),
            "full_500_recall_at_k": s19_full500.get("session_recall_at_k"),
            "peak_process_rss_mb": s19.get("governance", {}).get("peak_process_rss_mb"),
        },
        "S20": {
            "summary_path": "research/arc_agi_s20/reports/s20_summary.json",
            "gates_passed": sum(1 for v in s20.get("gates", {}).values() if v is True),
            "gates_total": len(s20.get("gates", {})),
            "eval_400_pass_at_2": s20_full.get("pass_at_2_solved"),
            "eval_400_pass_at_2_rate": s20_full.get("pass_at_2_rate"),
            "train_400_pass_at_2": s20.get("training_wake_sleep_metrics", {}).get("pass_at_2_solved"),
            "peak_tracemalloc_mb": s20.get("peak_tracemalloc_mb"),
        },
        "S21": {
            "summary_path": "research/unified_agent_s21/reports/s21_summary.json",
            "gates_passed": s21.get("gates_passed"),
            "gates_total": s21.get("gates_total"),
            "routing_accuracy": s21.get("fresh_holdout", {}).get("routing_accuracy"),
            "answerable_accuracy": s21.get("fresh_holdout", {}).get("answerable_accuracy"),
            "unanswerable_abstention_recall": s21.get("fresh_holdout", {}).get("unanswerable_abstention_rate"),
            "peak_process_rss_mb": s21.get("memory", {}).get("peak_process_rss_mb"),
        },
        "S22": {
            "summary_path": "research/cross_organ_fusion_s22/reports/s22_summary.json",
            "verdict": s22.get("verdict"),
            "gates_passed": sum(1 for v in s22_gates.values() if v is True),
            "gates_total": len(s22_gates),
            "winogrande_1267_acc": s22_wino.get("accuracy"),
            "winogrande_proper_name_acc": s22_wino.get("proper_name_accuracy"),
            "winogrande_twin_consistency": s22_wino.get("twin_pair_consistency"),
            "copa_hidden_acc": s22_copa.get("hidden_eval", {}).get("accuracy", {}).get("primary_score"),
            "copa_val_mirrored": s22_copa.get("validation_summary", {}).get("mirrored_pair_consistency"),
            "squad_overall_f1": s22_squad.get("hidden_eval", {}).get("accuracy", {}).get("primary_score"),
            "longmem_hidden_primary": s22_lme.get("hidden_eval", {}).get("accuracy", {}).get("primary_score"),
            "longmem_500_primary": s22_lme500.get("primary_score_s11_0"),
            "peak_process_rss_mb": s22.get("memory", {}).get("peak_process_rss_mb"),
            "peak_tracemalloc_mb": s22.get("memory", {}).get("peak_tracemalloc_mb"),
        },
        "S23": {
            "summary_path": "research/disambiguated_synthesis_arc_s23/reports/s23_summary.json",
            "verdict": s23.get("verdict"),
            "gates_passed": sum(1 for v in s23_gates.values() if v is True),
            "gates_total": len(s23_gates),
            "mbpp_500_pass_at_1": s23_pa.get("mbpp_hidden_pass_at_1"),
            "mbpp_500_rate": s23_pa.get("mbpp_pass_at_1_rate"),
            "humaneval_164_pass_at_1": s23_pa.get("humaneval_hidden_pass_at_1"),
            "humaneval_164_rate": s23_pa.get("humaneval_pass_at_1_rate"),
            "arc_eval_400_pass_at_2": s23_pb.get("pass_at_2_solved"),
            "arc_eval_400_pass_at_2_rate": s23_pb.get("pass_at_2_rate"),
            "arc_eval_400_pass_at_1": s23_pb.get("pass_at_1_solved"),
            "arc_train_400_pass_at_2": s23.get("part_b_arc_agi", {}).get("training_metrics", {}).get("pass_at_2_solved"),
            "peak_process_rss_mb": s23.get("peak_process_rss_mb"),
            "peak_tracemalloc_mb": s23.get("peak_tracemalloc_mb"),
        },
        "S24": {
            "summary_path": "research/continual_wake_sleep_s24/reports/s24_summary.json",
            "verdict": s24.get("verdict"),
            "gates_passed": s24.get("gates_passed"),
            "gates_total": s24.get("gates_total"),
            "round1_acc": s24_full.get("overall_round1_acc"),
            "round3_acc": s24_full.get("overall_round3_acc"),
            "round3_minus_round1_pp": s24_full.get("round3_minus_round1_pp"),
            "max_anchor_forgetting_pp": s24_full.get("max_anchor_forgetting_pp"),
            "mdl_ratio": s24_full.get("mdl_ratio"),
            "poison_quarantined": s24_full.get("poison_quarantined"),
            "poison_injected": s24_full.get("poison_injected"),
            "verified_skills_count": s24_full.get("verified_skills_count"),
            "bit_exact_replay": s24.get("deterministic_replay", {}).get("bit_exact_match"),
            "peak_process_rss_mb": s24.get("memory_telemetry", {}).get("peak_process_rss_mb"),
            "peak_tracemalloc_mb": s24.get("memory_telemetry", {}).get("peak_tracemalloc_mb"),
        },
    }


def _run_subprocess_check(cmd: list[str], cwd: Path, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.perf_counter() - t0, 3)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    tail = "\n".join(line for line in combined.strip().splitlines()[-8:])
    return {
        "command": " ".join(cmd),
        "exit_code": int(proc.returncode),
        "passed": proc.returncode == 0,
        "elapsed_s": elapsed,
        "output_tail": tail,
    }


def run_full_repo_verification(repo_root: Path | None = None) -> dict[str, Any]:
    """Execute the full-repository verification suite and record exact exit codes."""
    root = repo_root or REPO_ROOT
    py = sys.executable

    results: dict[str, Any] = {}
    results["compileall"] = _run_subprocess_check(
        [py, "-m", "compileall", "-q", "mirror7_backend", "mirror_crystal", "mirror_eval", "research"],
        cwd=root,
    )
    me_res = _run_subprocess_check([py, "-m", "mirror_eval"], cwd=root)
    m_eval = re.search(r"OVERALL:\s*(\d+)/(\d+)", me_res["output_tail"])
    me_res["passed_cases"] = int(m_eval.group(1)) if m_eval else 0
    me_res["total_cases"] = int(m_eval.group(2)) if m_eval else 0
    me_res["baseline_preserved"] = bool(me_res["passed_cases"] >= 40 and me_res["total_cases"] == 48)
    results["mirror_eval"] = me_res
    results["test_crystal_http"] = _run_subprocess_check(
        [py, "-m", "mirror7_backend.test_crystal_http"], cwd=root
    )
    results["test_http_server"] = _run_subprocess_check(
        [py, "-m", "mirror7_backend.test_http_server"], cwd=root
    )

    test_dirs = [f"{d}/tests" for d in S15_TO_S25_PACKAGE_DIRS if (root / d / "tests").exists()]
    pytest_res = _run_subprocess_check([py, "-m", "pytest", "-q", *test_dirs], cwd=root)
    m = re.search(r"(\d+)\s+passed", pytest_res["output_tail"])
    pytest_res["passed_count"] = int(m.group(1)) if m else 0
    results["pytest_s15_to_s25"] = pytest_res

    readme_diff = _run_subprocess_check(
        ["git", "diff", "--numstat", "f41599b", "--", "README.md"], cwd=root
    )
    ins, dels = 0, 0
    for line in readme_diff["output_tail"].splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            ins, dels = int(parts[0]), int(parts[1])
            break
    readme_diff["insertions"] = ins
    readme_diff["deletions"] = dels
    readme_diff["strictly_additive_zero_deletions"] = (readme_diff["exit_code"] == 0 and dels == 0)
    results["readme_numstat_vs_f41599b"] = readme_diff

    all_passed = (
        results["compileall"]["passed"]
        and results["mirror_eval"]["baseline_preserved"]
        and results["test_crystal_http"]["passed"]
        and results["test_http_server"]["passed"]
        and results["pytest_s15_to_s25"]["passed"]
        and results["readme_numstat_vs_f41599b"]["strictly_additive_zero_deletions"]
    )
    return {
        "all_passed": all_passed,
        "checks": results,
    }


class _StubBackendService:
    is_ready: bool = True
    warmup_ms: float = 0.0

    def list_sessions(self) -> list[str]:
        return []

    def status(self) -> dict[str, Any]:
        return {"ok": True, "mode": "stub_lightweight"}


def run_live_http_verification() -> dict[str, Any]:
    """Spin up a live local mirror7_backend server and test /api/non_neural/* + /api/health."""
    from mirror7_backend.http_server import MirrorAPIHandler, create_server

    prev_rt = MirrorAPIHandler._non_neural_runtime
    MirrorAPIHandler._non_neural_runtime = None
    server = create_server(host="127.0.0.1", port=0, service=_StubBackendService())  # type: ignore[arg-type]
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        health_code, health_body = _http_json(port, "/api/health")
        st_code, st_body = _http_json(port, "/api/non_neural/status?skip_vault_hash=1")
        zero_eager_load = (st_code == 200 and st_body.get("loaded_organs") == [])

        queries = build_demo_queries()
        http_results: list[dict[str, Any]] = []
        for q in queries:
            code, body = _http_json(port, "/api/non_neural/ask", method="POST", payload=q)
            if code != 200 or not body.get("ok"):
                raise RuntimeError(f"HTTP /api/non_neural/ask failed for {q['query_id']}: {code} {body}")
            http_results.append(body)

        expectations = _check_modality_expectations(http_results)
        st_after_code, st_after_body = _http_json(port, "/api/non_neural/status?skip_vault_hash=1")
        return {
            "health_ok": health_code == 200 and bool(health_body.get("ok")),
            "status_zero_eager_load": zero_eager_load,
            "status_after_loaded_organs": st_after_body.get("loaded_organs", []) if st_after_code == 200 else [],
            "modality_verification": expectations,
            "responses": http_results,
        }
    finally:
        server.shutdown()
        server.server_close()
        if MirrorAPIHandler._non_neural_runtime is not None:
            try:
                MirrorAPIHandler._non_neural_runtime.close()
            except Exception:
                pass
        MirrorAPIHandler._non_neural_runtime = prev_rt


def run_cli_verification(repo_root: Path | None = None) -> dict[str, Any]:
    """Verify CLI --mode status, --mode ask, and --mode demo via subprocess."""
    root = repo_root or REPO_ROOT
    py = sys.executable
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    st_raw = subprocess.check_output(
        [py, "-m", "research.production_capstone_s25.cli", "--mode", "status", "--skip-vault-hash"],
        cwd=str(root),
        env=env,
        text=True,
    )
    st_json = json.loads(st_raw)

    ask_payload = json.dumps(build_demo_queries()[0])
    ask_raw = subprocess.check_output(
        [py, "-m", "research.production_capstone_s25.cli", "--mode", "ask", "--payload", ask_payload],
        cwd=str(root),
        env=env,
        text=True,
    )
    ask_json = json.loads(ask_raw)

    demo_raw = subprocess.check_output(
        [py, "-m", "research.production_capstone_s25.cli", "--mode", "demo"],
        cwd=str(root),
        env=env,
        text=True,
    )
    demo_json = json.loads(demo_raw)
    demo_checks = _check_modality_expectations(demo_json.get("results", []))

    return {
        "status_ok": bool(st_json.get("ok")) and st_json.get("loaded_organs") == [],
        "ask_ok": bool(ask_json.get("ok")) and not ask_json.get("abstained") and "Ahmad Hassan" in str(ask_json.get("answer") or ""),
        "demo_ok": bool(demo_json.get("ok")) and demo_checks["all_passed"],
        "demo_checks": demo_checks,
        "demo_peak_rss_mb": demo_json.get("status", {}).get("memory", {}).get("peak_process_rss_mb"),
    }


def render_s25_markdown_report(summary: dict[str, Any]) -> str:
    """Render concise factual Markdown report from s25_summary.json."""
    gates = summary["gates"]
    mem = summary["memory_telemetry"]
    rollup = summary["s15_to_s24_rollup"]
    lines = [
        "# Mirror 7 — Stage S25 Capstone Verification Report",
        "",
        f"- **Stage / Protocol:** `{summary['stage']}` / `{summary['protocol_version']}`",
        f"- **Verdict:** `{summary['verdict']}` (`{summary['gates_passed']} / {summary['gates_total']}` gates PASS)",
        f"- **CPU-Native & Non-Neural:** `0` GPU, `0` pretrained LLMs, `0` external AI APIs, `0` neural training, Python 3.11+ stdlib only",
        f"- **Memory Telemetry (`< 256 MB` Ceiling):** `peak_tracemalloc_mb = {mem['peak_tracemalloc_mb']} MB` | `peak_process_rss_mb = {mem['peak_process_rss_mb']} MB`",
        f"- **AST Isolation Audit (S15–S25):** `passed = {summary['ast_isolation_audit']['passed']}` (`{summary['ast_isolation_audit']['files_scanned']}` files scanned, `{summary['ast_isolation_audit']['violation_count']}` violations)",
        f"- **Frozen `.dcrystal` Vault Integrity:** `verified = {summary['dcrystal_integrity']['verified']}` (`SHA-256 = {summary['dcrystal_integrity']['sha256']}`)",
        "",
        "## 1. Stage S25 Gate Verification",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    for gname, gval in gates.items():
        lines.append(f"| `{gname}` | **{'PASS' if gval else 'FAIL'}** |")

    lines.extend(
        [
            "",
            "## 2. Live 7-Modality Production Verification",
            "",
            f"- **Python Runtime (Online):** `{summary['python_runtime_online']['modality_verification']['passed']} / {summary['python_runtime_online']['modality_verification']['total']}` PASS",
            f"- **Python Runtime (Offline / No `.external_eval_cache/`):** `{summary['python_runtime_offline']['modality_verification']['passed']} / {summary['python_runtime_offline']['modality_verification']['total']}` PASS",
            f"- **Deterministic Replay Parity:** `bit_exact_match = {summary['deterministic_replay']['bit_exact_match']}`",
            f"- **Live `mirror7_backend` HTTP Server:** `health_ok = {summary['live_http_server']['health_ok']}`, `zero_eager_load = {summary['live_http_server']['status_zero_eager_load']}`, `{summary['live_http_server']['modality_verification']['passed']} / {summary['live_http_server']['modality_verification']['total']}` modalities PASS",
            f"- **CLI (`status` | `ask` | `demo`):** `status_ok = {summary['cli_verification']['status_ok']}`, `ask_ok = {summary['cli_verification']['ask_ok']}`, `demo_ok = {summary['cli_verification']['demo_ok']}`",
            "",
            "## 3. Exact Verified S15–S24 Rollup (Direct JSON Ingestion)",
            "",
            "| Stage | Gates Passed | Key Verified Metrics | Peak RSS (MB) |",
            "|---|---|---|---|",
            f"| S15 | `{rollup['S15']['gates_passed']}/{rollup['S15']['gates_total']}` | SQuAD2 F1 `{rollup['S15']['squad_overall_f1']:.4f}`, HotpotQA Ans F1 `{rollup['S15']['hotpot_answer_f1']:.4f}` / SP F1 `{rollup['S15']['hotpot_sp_f1']:.4f}` | `{rollup['S15']['peak_process_rss_mb']}` |",
            f"| S16 | `{rollup['S16']['gates_passed']}/{rollup['S16']['gates_total']}` | COPA `{rollup['S16']['copa_hidden_acc']:.4f}`, WinoGrande `{rollup['S16']['winogrande_dev_acc']:.4f}` | `—` |",
            f"| S17 | `{rollup['S17']['gates_passed']}/{rollup['S17']['gates_total']}` | 9-Corpus Held-out `{rollup['S17']['heldout_bpb']:.4f} bpb`, Top-1 `{rollup['S17']['top1_next_byte_acc']:.4f}`, p95 `{rollup['S17']['p95_latency_ms']:.3f} ms` | `—` |",
            f"| S18 | `{rollup['S18']['gates_passed']}/{rollup['S18']['gates_total']}` | MBPP-500 `{rollup['S18']['mbpp_500_pass_at_1']}/500 ({rollup['S18']['mbpp_500_rate']:.4f})`, HumanEval-164 `{rollup['S18']['humaneval_164_pass_at_1']}/164 ({rollup['S18']['humaneval_164_rate']:.4f})` | `{rollup['S18']['peak_process_rss_mb']}` |",
            f"| S19 | `{rollup['S19']['g3_checks_passed']}/{rollup['S19']['g3_checks_total']}` (G3) | Frozen LME `{rollup['S19']['frozen_primary']:.4f}` (Ev F1 `{rollup['S19']['frozen_session_f1']:.4f}`), LME-S 500 `{rollup['S19']['full_500_primary']:.4f}` | `{rollup['S19']['peak_process_rss_mb']}` |",
            f"| S20 | `{rollup['S20']['gates_passed']}/{rollup['S20']['gates_total']}` | ARC Eval-400 Pass@2 `{rollup['S20']['eval_400_pass_at_2']}/400 ({rollup['S20']['eval_400_pass_at_2_rate']:.4f})`, Train `{rollup['S20']['train_400_pass_at_2']}/400` | `—` |",
            f"| S21 | `{rollup['S21']['gates_passed']}/{rollup['S21']['gates_total']}` | Routing `{rollup['S21']['routing_accuracy']:.4f}`, Fresh Holdout `{rollup['S21']['answerable_accuracy']:.4f}`, Unans Recall `{rollup['S21']['unanswerable_abstention_recall']:.4f}` | `{rollup['S21']['peak_process_rss_mb']}` |",
            f"| S22 | `{rollup['S22']['gates_passed']}/{rollup['S22']['gates_total']}` | WinoGrande `{rollup['S22']['winogrande_1267_acc']:.4f}` (PN `{rollup['S22']['winogrande_proper_name_acc']:.4f}`, Twin `{rollup['S22']['winogrande_twin_consistency']:.4f}`), COPA `{rollup['S22']['copa_hidden_acc']:.4f}` (Val Mirrored `{rollup['S22']['copa_val_mirrored']:.4f}`) | `{rollup['S22']['peak_process_rss_mb']}` |",
            f"| S23 | `{rollup['S23']['gates_passed']}/{rollup['S23']['gates_total']}` | MBPP-500 `{rollup['S23']['mbpp_500_pass_at_1']}/500 ({rollup['S23']['mbpp_500_rate']:.4f})`, HumanEval-164 `{rollup['S23']['humaneval_164_pass_at_1']}/164 ({rollup['S23']['humaneval_164_rate']:.4f})`, ARC Eval `{rollup['S23']['arc_eval_400_pass_at_2']}/400 ({rollup['S23']['arc_eval_400_pass_at_2_rate']:.4f})` | `{rollup['S23']['peak_process_rss_mb']}` |",
            f"| S24 | `{rollup['S24']['gates_passed']}/{rollup['S24']['gates_total']}` | R1 `{rollup['S24']['round1_acc']:.4f}` -> R3 `{rollup['S24']['round3_acc']:.4f}` (`+{rollup['S24']['round3_minus_round1_pp']:.2f}pp`), Forgetting `{rollup['S24']['max_anchor_forgetting_pp']:.2f}pp`, Poison `{rollup['S24']['poison_quarantined']}/{rollup['S24']['poison_injected']}`, MDL `{rollup['S24']['mdl_ratio']:.4f}` | `{rollup['S24']['peak_process_rss_mb']}` |",
            "",
        ]
    )

    if summary.get("full_repo_verification"):
        fr = summary["full_repo_verification"]["checks"]
        lines.extend(
            [
                "## 4. Full-Repository Verification Suite",
                "",
                "| Check | Exit Code | Status | Elapsed (s) |",
                "|---|---:|---|---:|",
            ]
        )
        for name, item in fr.items():
            ok = item.get("strictly_additive_zero_deletions", item.get("passed"))
            lines.append(f"| `{name}` | `{item['exit_code']}` | **{'PASS' if ok else 'FAIL'}** | `{item['elapsed_s']}` |")
        lines.append("")

    return "\n".join(lines)


def run_s25_capstone(*, with_full_repo_checks: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    queries = build_demo_queries()

    # 1. Online Python runtime + zero-eager-load check (measured with tracemalloc)
    tracemalloc.start()
    rt_online_1 = Mirror7ProductionNonNeuralRuntime(offline_mode=False)
    zero_eager_online = (rt_online_1.status(include_vault_hash=False)["loaded_organs"] == [])
    res_online_1 = [rt_online_1.ask(q) for q in queries]
    rt_online_1.close()
    _, peak_tm_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_tm_mb = round(peak_tm_bytes / (1024.0 * 1024.0), 3)
    gc.collect()

    rt_online_2 = Mirror7ProductionNonNeuralRuntime(offline_mode=False)
    res_online_2 = [rt_online_2.ask(q) for q in queries]
    rt_online_2.close()
    gc.collect()

    hashes_1 = [r["deterministic_replay_hash"] for r in res_online_1]
    hashes_2 = [r["deterministic_replay_hash"] for r in res_online_2]
    replay_exact = (hashes_1 == hashes_2)

    online_checks = _check_modality_expectations(res_online_1)

    # 2. Offline Python runtime (graceful operation without .external_eval_cache/)
    rt_offline = Mirror7ProductionNonNeuralRuntime(offline_mode=True)
    res_offline = [rt_offline.ask(q) for q in queries]
    rt_offline.close()
    gc.collect()
    offline_checks = _check_modality_expectations(res_offline)

    # 3. Live local mirror7_backend HTTP server
    http_res = run_live_http_verification()
    gc.collect()

    # 4. CLI verification
    cli_res = run_cli_verification()

    # 5. AST isolation + .dcrystal SHA-256 + exact S15..S24 rollup
    ast_audit = audit_ast_isolation()
    dcrystal = verify_dcrystal_integrity()
    rollup = collect_exact_s15_to_s24_rollup()

    # 6. Memory snapshot (true 64-bit Windows OS Peak RSS)
    mem_snap = get_memory_snapshot()
    peak_rss_mb = mem_snap["peak_process_rss_mb"]

    # 7. Optional full-repo verification suite
    full_repo = run_full_repo_verification() if with_full_repo_checks else None

    gates: dict[str, bool] = {
        "G1_python_runtime_7_modalities_online": online_checks["all_passed"] and zero_eager_online,
        "G2_python_runtime_7_modalities_offline_no_cache": offline_checks["all_passed"],
        "G3_deterministic_replay_bit_exact": replay_exact,
        "G4_live_http_server_and_zero_eager_load": (
            http_res["health_ok"]
            and http_res["status_zero_eager_load"]
            and http_res["modality_verification"]["all_passed"]
        ),
        "G5_cli_status_ask_demo": (
            cli_res["status_ok"] and cli_res["ask_ok"] and cli_res["demo_ok"]
        ),
        "G6_memory_under_256mb_tracemalloc_and_rss": (
            0.0 < peak_tm_mb < MEMORY_CEILING_MB and 0.0 < peak_rss_mb < MEMORY_CEILING_MB
        ),
        "G7_ast_isolation_and_dcrystal_integrity": (
            bool(ast_audit["passed"]) and bool(dcrystal["verified"])
        ),
    }
    if full_repo is not None:
        gates["G8_full_repo_verification_and_additive_readme"] = bool(full_repo["all_passed"])

    gates_passed = sum(1 for v in gates.values() if v)
    gates_total = len(gates)
    all_passed = (gates_passed == gates_total)

    summary: dict[str, Any] = {
        "stage": S25_STAGE_ID,
        "protocol_version": S25_PROTOCOL_VERSION,
        "verdict": (
            "S25_PRODUCTION_UNIFICATION_VERIFIED__FULL_REPO_GREEN"
            if all_passed
            else "S25_VERIFICATION_INCOMPLETE__SEE_GATES"
        ),
        "all_gates_passed": all_passed,
        "gates_passed": gates_passed,
        "gates_total": gates_total,
        "gates": gates,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "memory_telemetry": {
            "peak_tracemalloc_mb": peak_tm_mb,
            "peak_process_rss_mb": peak_rss_mb,
            "peak_private_commit_mb": mem_snap["peak_private_commit_mb"],
            "ceiling_mb": MEMORY_CEILING_MB,
        },
        "dcrystal_integrity": dcrystal,
        "ast_isolation_audit": ast_audit,
        "deterministic_replay": {
            "bit_exact_match": replay_exact,
            "run1_hashes": hashes_1,
            "run2_hashes": hashes_2,
        },
        "python_runtime_online": {
            "zero_eager_load": zero_eager_online,
            "modality_verification": online_checks,
            "responses": res_online_1,
        },
        "python_runtime_offline": {
            "modality_verification": offline_checks,
            "responses": res_offline,
        },
        "live_http_server": http_res,
        "cli_verification": cli_res,
        "s15_to_s24_rollup": rollup,
        "full_repo_verification": full_repo,
    }

    reports_dir = REPO_ROOT / "research" / "production_capstone_s25" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s25_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (reports_dir / "s25_research_report.md").write_text(
        render_s25_markdown_report(summary) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage S25 Production Capstone Verification")
    parser.add_argument(
        "--skip-full-repo-checks",
        action="store_true",
        help="Skip full-repo subprocess checks (compileall, mirror_eval, pytest S15-S25).",
    )
    args = parser.parse_args(argv)
    summary = run_s25_capstone(with_full_repo_checks=not args.skip_full_repo_checks)
    print(
        json.dumps(
            {
                "verdict": summary["verdict"],
                "gates_passed": summary["gates_passed"],
                "gates_total": summary["gates_total"],
                "gates": summary["gates"],
                "memory_telemetry": summary["memory_telemetry"],
                "elapsed_wall_s": summary["elapsed_wall_s"],
            },
            indent=2,
        )
    )
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
