"""Stage S14 tests — AST isolation, streaming ingestion, bi-temporal rollback, CTW BPB, and truth-locked discourse."""
from __future__ import annotations

from pathlib import Path

from research.autonomous_discourse_s14.contracts import audit_s14_isolation
from research.autonomous_discourse_s14.evaluation.run_s14_discourse_eval import run_s14_evaluation


def test_s14_isolation_zero_llm_gpu_api() -> None:
    res = audit_s14_isolation()
    assert res["passed"] is True, res["violations"]


def test_s14_offline_smoke_streaming_rollback_ctw_and_truth_lock(tmp_path: Path) -> None:
    summary = run_s14_evaluation(reports_dir=tmp_path, offline_smoke=True)
    assert summary["all_gates_passed"] is True, summary["gates"]
    assert summary["discourse_evaluation"]["total_hallucinated_claims"] == 0
    assert summary["bitemporal_revision_audit"]["exact_rollback_verified"] is True
    assert summary["ctw_byte_lm"]["heldout_ctw_bits_per_byte"] < summary["ctw_byte_lm"]["heldout_order2_ngram_bits_per_byte"]
    assert (tmp_path / "s14_summary.json").exists()
