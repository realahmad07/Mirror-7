"""Stage S25 Production Capstone Test Suite.

Tests:
  1. Zero eager loading on runtime.status() & GET /api/non_neural/status
  2. Live 7-modality queries (online + offline_mode=True without external cache)
  3. Bi-temporal memory supersession AND unanswerable memory abstention
  4. Deterministic bit-exact replay across independent runtime instances
  5. Live local mirror7_backend HTTP server (/api/non_neural/status, /api/non_neural/ask, /api/health)
  6. CLI execution (--mode status, --mode ask, --mode demo)
  7. AST isolation audit (S15-S25, 0 violations), .dcrystal SHA-256 integrity, and < 256 MB memory ceiling
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import tracemalloc

from research.production_capstone_s25.cli import build_demo_queries
from research.production_capstone_s25.contracts import (
    MEMORY_CEILING_MB,
    REPO_ROOT,
    audit_ast_isolation,
    get_peak_process_rss_mb,
    verify_dcrystal_integrity,
)
from research.production_capstone_s25.runtime_bridge import (
    Mirror7ProductionNonNeuralRuntime,
    get_production_runtime_status,
)


def _http_json(port: int, path: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=60.0)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return int(resp.status), json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def test_zero_eager_loading_and_status_manifest() -> None:
    st = get_production_runtime_status(include_vault_hash=False)
    assert st["ok"] is True
    assert st["cpu_native"] is True
    assert st["zero_gpu"] is True
    assert st["zero_pretrained_llm"] is True
    assert st["zero_external_ai_api"] is True
    assert st["zero_neural_training"] is True
    assert st["loaded_organs"] == []
    assert len(st["organ_manifest"]) >= 8


def test_seven_modalities_online_and_deterministic_replay() -> None:
    queries = build_demo_queries()
    rt1 = Mirror7ProductionNonNeuralRuntime(offline_mode=False)
    rt2 = Mirror7ProductionNonNeuralRuntime(offline_mode=False)
    try:
        assert rt1.loaded_organs == ()
        res1 = [rt1.ask(q) for q in queries]
        res2 = [rt2.ask(q) for q in queries]
    finally:
        rt1.close()
        rt2.close()

    assert len(res1) == 7
    assert [r["deterministic_replay_hash"] for r in res1] == [
        r["deterministic_replay_hash"] for r in res2
    ]

    by_id = {r["query_id"]: r for r in res1}
    assert not by_id["demo_1_extractive_qa"]["abstained"]
    assert "Ahmad Hassan" in str(by_id["demo_1_extractive_qa"]["answer"])
    assert len(by_id["demo_1_extractive_qa"]["citations"]) >= 1

    assert by_id["demo_2_unanswerable_abstention"]["abstained"] is True
    assert by_id["demo_2_unanswerable_abstention"]["answer"] is None

    assert not by_id["demo_3_commonsense_choice"]["abstained"]
    assert "passed the exam" in str(by_id["demo_3_commonsense_choice"]["answer"]).lower()

    assert not by_id["demo_4_bitemporal_memory"]["abstained"]
    assert "seattle" in str(by_id["demo_4_bitemporal_memory"]["answer"]).lower()

    assert not by_id["demo_5_program_synthesis"]["abstained"]
    assert "def sum_list" in str(by_id["demo_5_program_synthesis"]["answer"])

    assert not by_id["demo_6_arc_visual"]["abstained"]
    assert by_id["demo_6_arc_visual"]["answer"] == [[0, 1, 9], [3, 0, 2]]

    assert not by_id["demo_7_continual_status"]["abstained"]
    assert by_id["demo_7_continual_status"]["answer"]["chain_valid"] is True


def test_graceful_offline_mode_and_bitemporal_abstention() -> None:
    queries = build_demo_queries()
    rt = Mirror7ProductionNonNeuralRuntime(offline_mode=True)
    try:
        results = [rt.ask(q) for q in queries]
        unans_mem = rt.ask(
            {
                "query_id": "test_unans_mem",
                "modality": "long_memory_qa",
                "question": "What is my passport number in Zurich?",
                "question_date": "2026-06-01",
                "sessions": [
                    {
                        "session_id": "s_only",
                        "session_date": "2026-01-01",
                        "turns": [{"role": "user", "content": "I enjoy drinking green tea."}],
                    }
                ],
            }
        )
    finally:
        rt.close()

    by_id = {r["query_id"]: r for r in results}
    assert not by_id["demo_1_extractive_qa"]["abstained"]
    assert by_id["demo_2_unanswerable_abstention"]["abstained"] is True
    assert not by_id["demo_3_commonsense_choice"]["abstained"]
    assert "passed the exam" in str(by_id["demo_3_commonsense_choice"]["answer"]).lower()
    assert not by_id["demo_4_bitemporal_memory"]["abstained"]
    assert not by_id["demo_5_program_synthesis"]["abstained"]
    assert by_id["demo_6_arc_visual"]["answer"] == [[0, 1, 9], [3, 0, 2]]
    assert by_id["demo_7_continual_status"]["answer"]["chain_valid"] is True
    assert unans_mem["abstained"] is True


def test_live_http_server_non_neural_endpoints() -> None:
    from mirror7_backend.http_server import MirrorAPIHandler, create_server

    class _StubService:
        is_ready = True
        warmup_ms = 0.0

        def list_sessions(self):
            return []

        def status(self):
            return {"ok": True}

    prev_rt = MirrorAPIHandler._non_neural_runtime
    MirrorAPIHandler._non_neural_runtime = None
    server = create_server(host="127.0.0.1", port=0, service=_StubService())  # type: ignore[arg-type]
    port = int(server.server_address[1])
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        h_code, h_body = _http_json(port, "/api/health")
        assert h_code == 200 and h_body["ok"] is True

        s_code, s_body = _http_json(port, "/api/non_neural/status?skip_vault_hash=1")
        assert s_code == 200 and s_body["ok"] is True
        assert s_body["loaded_organs"] == []

        for q in build_demo_queries():
            a_code, a_body = _http_json(port, "/api/non_neural/ask", method="POST", payload=q)
            assert a_code == 200 and a_body["ok"] is True
            assert "organ" in a_body and "confidence" in a_body and "citations" in a_body
    finally:
        server.shutdown()
        server.server_close()
        if MirrorAPIHandler._non_neural_runtime is not None:
            MirrorAPIHandler._non_neural_runtime.close()
        MirrorAPIHandler._non_neural_runtime = prev_rt


def test_cli_status_and_ask() -> None:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    st_out = subprocess.check_output(
        [sys.executable, "-m", "research.production_capstone_s25.cli", "--mode", "status", "--skip-vault-hash"],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
    )
    st = json.loads(st_out)
    assert st["ok"] is True and st["loaded_organs"] == []

    payload = json.dumps(build_demo_queries()[0])
    ask_out = subprocess.check_output(
        [sys.executable, "-m", "research.production_capstone_s25.cli", "--mode", "ask", "--payload", payload],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
    )
    ask = json.loads(ask_out)
    assert ask["ok"] is True and not ask["abstained"]
    assert "Ahmad Hassan" in str(ask["answer"])


def test_ast_isolation_dcrystal_and_memory_ceiling() -> None:
    audit = audit_ast_isolation()
    vault = verify_dcrystal_integrity()
    assert audit["passed"] is True, f"AST violations: {audit['violations']}"
    assert audit["violation_count"] == 0
    assert vault["verified"] is True

    # Measure S25's own clean-process peak tracemalloc & OS RSS across all 7 modalities
    probe = (
        "import json, tracemalloc; "
        "from research.production_capstone_s25.cli import build_demo_queries; "
        "from research.production_capstone_s25.contracts import get_peak_process_rss_mb; "
        "from research.production_capstone_s25.runtime_bridge import Mirror7ProductionNonNeuralRuntime; "
        "tracemalloc.start(); "
        "rt = Mirror7ProductionNonNeuralRuntime(offline_mode=False); "
        "[rt.ask(q) for q in build_demo_queries()]; "
        "rt.close(); "
        "_, peak_tm = tracemalloc.get_traced_memory(); "
        "tracemalloc.stop(); "
        "print(json.dumps({'peak_tm_mb': round(peak_tm / (1024*1024), 3), 'peak_rss_mb': get_peak_process_rss_mb()}))"
    )
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    out = subprocess.check_output([sys.executable, "-c", probe], cwd=str(REPO_ROOT), env=env, text=True)
    mem = json.loads(out)
    assert 0.0 < mem["peak_tm_mb"] < MEMORY_CEILING_MB
    assert 0.0 < mem["peak_rss_mb"] < MEMORY_CEILING_MB
