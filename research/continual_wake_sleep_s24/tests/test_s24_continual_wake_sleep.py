"""Comprehensive unit & integration test suite for Stage S24 Continual Cross-Modal Wake-Sleep."""
from __future__ import annotations

from pathlib import Path
import sqlite3

from research.continual_wake_sleep_s24.continual_learner import ContinualCrossModalWakeSleepLearner
from research.continual_wake_sleep_s24.contracts import (
    S24Config,
    WakeOutcome,
    audit_s24_isolation,
    verify_dcrystal_untouched,
)
from research.continual_wake_sleep_s24.evaluation.run_s24_experiment import run_s24_experiment
from research.continual_wake_sleep_s24.experience_ledger import HashChainedExperienceLedger
from research.continual_wake_sleep_s24.promotion_gate import (
    NonDestructivePromotionGate,
    build_adversarial_poison_suite,
)
from research.continual_wake_sleep_s24.wake_engine import (
    CrossModalSkillLibrary,
    CrossModalWakeEngine,
    load_multimodal_streams,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]


def test_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    db_file = str(tmp_path / "ledger.sqlite")
    with HashChainedExperienceLedger(db_file) as ledger:
        for i in range(4):
            ledger.record_wake_episode(
                WakeOutcome(
                    task_uid=f"t_{i}",
                    modality="semantic_qa",
                    round_id=1,
                    solved=(i % 2 == 0),
                    abstained=False,
                    counterfactual_defeated=False,
                    score=1.0 if i % 2 == 0 else 0.0,
                    prediction="ans",
                    trace={"i": i},
                )
            )
        chk = ledger.verify_chain_integrity()
        assert chk["valid"] is True
        assert chk["verified_entries"] == 4
        assert chk["broken_seq"] is None

    # Tamper with row 2 directly in SQLite and verify chain integrity catches it
    conn = sqlite3.connect(db_file)
    conn.execute("UPDATE ledger_chain SET payload_json = '{\"tampered\":true}' WHERE seq = 2")
    conn.commit()
    conn.close()

    with HashChainedExperienceLedger(db_file) as ledger2:
        chk2 = ledger2.verify_chain_integrity()
        assert chk2["valid"] is False
        assert chk2["broken_seq"] == 2
        assert chk2["reason"] == "entry_hash_mismatch"


def test_adversarial_poison_100_percent_quarantine_and_zero_forgetting() -> None:
    cfg = S24Config(offline_smoke=True)
    streams = load_multimodal_streams(REPO_ROOT, cfg)
    engine = CrossModalWakeEngine()
    lib = CrossModalSkillLibrary()
    gate = NonDestructivePromotionGate(engine, streams.anchors)
    baseline = gate.establish_baseline(lib)
    assert baseline["accuracy"] > 0.0

    poisons = build_adversarial_poison_suite(round_id=2)
    assert len(poisons) == 5
    with HashChainedExperienceLedger(":memory:") as ledger:
        res = gate.evaluate_and_promote(
            round_id=2,
            batch_id="unit_poison_test",
            candidates=poisons,
            library=lib,
            ledger=ledger,
            bypass_gate=False,
        )
        assert len(res.promoted) == 0
        assert len(res.quarantined) == len(poisons)
        assert res.max_forgetting_pp == 0.0
        assert ledger.verify_chain_integrity()["valid"] is True


def test_offline_smoke_full_experiment_and_ablations(tmp_path: Path) -> None:
    summary = run_s24_experiment(offline_smoke=True, output_dir=tmp_path)
    assert summary["gates_passed"] == summary["gates_total"] == 8
    assert summary["verdict"] == "S24_ALL_8_PREREGISTERED_GATES_PASSED"

    full = summary["ablations"]["s24_full"]
    no_sleep = summary["ablations"]["no_sleep_consolidation"]
    no_gate = summary["ablations"]["no_promotion_gate"]
    single = summary["ablations"]["single_modality_only"]

    assert full["overall_round3_acc"] > full["overall_round1_acc"]
    assert full["overall_round3_acc"] > no_sleep["overall_round3_acc"]
    assert full["overall_round3_acc"] > single["overall_round3_acc"]
    assert full["max_anchor_forgetting_pp"] == 0.0
    assert no_gate["max_anchor_forgetting_pp"] > 0.0
    assert no_gate["poison_promoted"] > 0
    assert full["poison_promoted"] == 0
    assert full["poison_quarantine_rate"] == 1.0
    assert full["mdl_ratio"] < 1.0
    assert summary["deterministic_replay"]["bit_exact_match"] is True
    assert (tmp_path / "s24_summary.json").is_file()
    assert (tmp_path / "s24_research_report.md").is_file()


def test_bit_exact_deterministic_replay_learner() -> None:
    cfg = S24Config(offline_smoke=True, ablation_mode="s24_full")
    streams = load_multimodal_streams(REPO_ROOT, cfg)
    r1 = ContinualCrossModalWakeSleepLearner(REPO_ROOT, cfg).run(bundle=streams)
    r2 = ContinualCrossModalWakeSleepLearner(REPO_ROOT, cfg).run(bundle=streams)
    assert r1.ledger_integrity["tip_hash"] == r2.ledger_integrity["tip_hash"]
    assert r1.overall_round3_acc == r2.overall_round3_acc
    assert r1.mdl_before_total_bits == r2.mdl_before_total_bits
    assert r1.mdl_after_total_bits == r2.mdl_after_total_bits


def test_ast_isolation_and_dcrystal_vault_integrity() -> None:
    audit = audit_s24_isolation(PKG_ROOT)
    assert audit["passed"] is True
    assert audit["violation_count"] == 0
    dc = verify_dcrystal_untouched(REPO_ROOT)
    assert dc["verified"] is True
