"""Unit and integration tests for Stage S21 Unified Multi-Organ CPU Agent."""
from __future__ import annotations

import json
from pathlib import Path

from research.arc_agi_s20.contracts import ArcPair, ArcTask
from research.open_world.contracts import ConversationSession, ConversationTurn
from research.synthesis_v2_s18.contracts import PublicIOExample, PublicSynthesisTask
from research.unified_agent_s21.evaluation.run_s21_unified_eval import (
    EXPECTED_VAULT_REL,
    EXPECTED_VAULT_SHA256,
    REPO_ROOT,
    audit_whole_tree_s15_to_s21,
    evaluate_fresh_holdout,
    sha256_file,
    verify_phase_manifests,
)
from research.unified_agent_s21.router import (
    Mirror7UnifiedCPUAgent,
    UnifiedQuery,
    detect_modality,
)


def test_detect_modality_all_six_organs_and_unknown() -> None:
    assert detect_modality(UnifiedQuery("q1", question="Who?", sentences=("Alice ran.",))) == "extractive_qa"
    assert detect_modality(UnifiedQuery("q2", premise="Rain fell.", choices=("Wet", "Dry"))) == "causal_choice"
    assert detect_modality(UnifiedQuery("q3", coref_sentence="The cup hit the table so _ broke.", choices=("cup", "table"))) == "coref"
    assert detect_modality(UnifiedQuery("q4", premise="Hello", continuation="world")) == "lm_score"
    assert detect_modality(UnifiedQuery("q5", synthesis_task={"entry_point": "f"})) == "program_synthesis"
    assert detect_modality(UnifiedQuery("q6", question="Where?", sessions=({"session_id": "s1", "turns": ()},))) == "long_memory_qa"
    assert detect_modality(UnifiedQuery("q7", arc_task={"train": (), "test": ()})) == "arc_grid"
    assert detect_modality(UnifiedQuery("q8")) == "unknown"


def test_lazy_organ_loading_and_global_abstention() -> None:
    agent = Mirror7UnifiedCPUAgent(offline_mode=True)
    try:
        assert agent.loaded_organs == ()
        # Unroutable query must abstain globally without loading any organ
        r_empty = agent.route_and_answer(UnifiedQuery("empty"))
        assert r_empty.abstained is True
        assert r_empty.organ_id == "NONE"
        assert r_empty.answer is None
        assert agent.loaded_organs == ()

        # Routing an ARC task loads only S20
        arc_q = UnifiedQuery(
            query_id="lazy_arc",
            arc_task=ArcTask(
                task_id="lazy_arc",
                split="test",
                train=(
                    ArcPair(input=((1, 2), (3, 4)), output=((2, 1), (4, 3))),
                    ArcPair(input=((3, 1), (4, 2)), output=((1, 3), (2, 4))),
                ),
                test=(ArcPair(input=((5, 6), (7, 8)), output=None),),
            ),
        )
        r_arc = agent.route_and_answer(arc_q)
        assert r_arc.organ_id == "S20"
        assert r_arc.abstained is False
        assert r_arc.answer == ((6, 5), (8, 7))
        assert agent.loaded_organs == ("S20",)

        # Global threshold override can force abstention
        r_strict = agent.route_and_answer(
            UnifiedQuery(
                query_id="strict_arc",
                arc_task=arc_q.arc_task,
                abstain_threshold=0.99,
            )
        )
        assert r_strict.abstained is True
        assert r_strict.answer is None
    finally:
        agent.close()


def test_s18_and_s19_router_integration_offline() -> None:
    agent = Mirror7UnifiedCPUAgent(offline_mode=True)
    try:
        synth_q = UnifiedQuery(
            query_id="test_synth",
            synthesis_task=PublicSynthesisTask(
                task_id="test_synth",
                benchmark_id="unit",
                prompt_text="Reverse string s",
                entry_point="rev_s",
                arg_names=("s",),
                public_examples=(
                    PublicIOExample(args=("abc",), expected="cba"),
                    PublicIOExample(args=("xyz",), expected="zyx"),
                ),
            ),
        )
        r_s18 = agent.route_and_answer(synth_q)
        assert r_s18.organ_id == "S18"
        assert r_s18.abstained is False
        assert "def rev_s" in str(r_s18.answer)

        mem_q = UnifiedQuery(
            query_id="test_mem",
            question="Where do I currently live?",
            question_date="2025/09/01 (Mon) 10:00",
            sessions=(
                ConversationSession(
                    session_id="ms1",
                    session_date="2025/01/01 (Wed) 09:00",
                    turns=(ConversationTurn("t1", "ms1", 0, "user", "I live in Oslo."),),
                ),
                ConversationSession(
                    session_id="ms2",
                    session_date="2025/05/01 (Thu) 09:00",
                    turns=(ConversationTurn("t2", "ms2", 0, "user", "I live in Vienna now after relocating."),),
                ),
            ),
        )
        r_s19 = agent.route_and_answer(mem_q)
        assert r_s19.organ_id == "S19"
        assert r_s19.abstained is False
        assert "vienna" in str(r_s19.answer).lower()
    finally:
        agent.close()


def test_fresh_holdout_suite_offline_routing_and_abstention() -> None:
    res = evaluate_fresh_holdout(offline_mode=True)
    assert res["total_tasks"] == 12
    assert res["routing_accuracy"] == 1.0
    assert res["unanswerable_abstention_rate"] == 1.0


def test_whole_tree_ast_isolation_and_py311_audit() -> None:
    audit = audit_whole_tree_s15_to_s21(REPO_ROOT)
    assert audit["passed"] is True
    assert audit["import_violations"] == []
    assert audit["py311_violations"] == []
    assert audit["scanned_python_files"] >= 50


def test_phase_manifests_and_vault_integrity() -> None:
    manifests = verify_phase_manifests(REPO_ROOT)
    assert manifests["all_6_manifests_verified"] is True
    assert set(manifests["phases"].keys()) == {"S15", "S16", "S17", "S18", "S19", "S20"}

    vault_path = REPO_ROOT / EXPECTED_VAULT_REL
    assert vault_path.exists()
    assert sha256_file(vault_path) == EXPECTED_VAULT_SHA256

    s21_summary_path = REPO_ROOT / "research/unified_agent_s21/reports/s21_summary.json"
    if s21_summary_path.exists():
        data = json.loads(s21_summary_path.read_text(encoding="utf-8"))
        assert data["all_gates_passed"] is True
        assert data["memory"]["peak_process_rss_mb"] < 256.0
