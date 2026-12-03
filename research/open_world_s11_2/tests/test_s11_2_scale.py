"""Stage S11.2 tests — AST isolation, streaming JSON parser, and offline smoke scale checks."""
from __future__ import annotations

import json
from pathlib import Path

from research.open_world_s11_2.contracts import stream_json_array_items
from research.open_world_s11_2.evaluation.run_s11_2_scale_eval import (
    audit_s11_2_isolation,
    run_s11_2_evaluation,
)


def test_s11_2_isolation_zero_llm_gpu_api() -> None:
    res = audit_s11_2_isolation()
    assert res["passed"] is True, res["violations"]


def test_s11_2_streaming_json_array_reader(tmp_path: Path) -> None:
    p = tmp_path / "tiny.json"
    rows = [{"id": i, "text": f"item_{i}"} for i in range(15)]
    p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    out = list(stream_json_array_items(p, max_items=10, chunk_size=37))
    assert len(out) == 10
    assert [r["id"] for r in out] == list(range(10))


def test_s11_2_offline_smoke_scale_evaluation(tmp_path: Path) -> None:
    summary = run_s11_2_evaluation(reports_dir=tmp_path, offline_smoke=True)
    assert summary["all_gates_passed"] is True, summary["gates"]
    assert summary["hotpotqa"]["s11_2_multihop_learner"]["supporting_fact_f1"] > summary["hotpotqa"]["single_hop_bm25_baseline"]["supporting_fact_f1"]
    assert summary["longmemeval_s_full_haystack"]["s11_2_streaming_solver"]["abstention_f1"] >= 0.99
    assert (tmp_path / "s11_2_summary.json").exists()
