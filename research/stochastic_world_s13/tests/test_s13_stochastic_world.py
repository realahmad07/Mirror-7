"""Automated tests for Stage S13 Stochastic Interactive Worlds & Grounded Tool Use."""
from __future__ import annotations

from pathlib import Path

from research.stochastic_world_s13.evaluation.run_s13_stochastic_eval import (
    audit_s13_isolation,
    run_s13_evaluation,
)


def test_s13_ast_isolation_and_zero_hardcoded_domain_literals():
    audit = audit_s13_isolation()
    assert audit["passed"] is True, audit["violations"]
    assert audit["scanned_learner_files"] >= 2


def test_s13_5seed_stochastic_world_and_alien_transfer(tmp_path: Path):
    summary = run_s13_evaluation(reports_dir=tmp_path)
    assert summary["all_gates_passed"] is True, summary["gates"]
    assert summary["verdict"] == "S13_STOCHASTIC_INTERACTIVE_LEARNING_AND_TOOL_USE_PASSED"
    assert (tmp_path / "s13_summary.json").is_file()
    assert (tmp_path / "s13_research_report.md").is_file()
