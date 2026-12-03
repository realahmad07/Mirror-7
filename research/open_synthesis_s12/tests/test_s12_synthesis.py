"""Automated tests for Stage S12 Open-Ended Program Synthesis & Library Invention."""
from __future__ import annotations

from pathlib import Path

from research.open_synthesis_s12.evaluation.run_s12_synthesis_eval import (
    audit_s12_isolation,
    run_s12_evaluation,
)


def test_s12_isolation_zero_llm_gpu_api():
    audit = audit_s12_isolation()
    assert audit["passed"] is True, audit["violations"]


def test_s12_offline_smoke_synthesis_and_ablations(tmp_path: Path):
    res = run_s12_evaluation(reports_dir=tmp_path, offline_smoke=True)
    assert res["all_gates_passed"] is True, res["gates"]
    assert (tmp_path / "s12_summary.json").is_file()
    assert (tmp_path / "s12_research_report.md").is_file()
