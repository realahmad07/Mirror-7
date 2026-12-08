"""Comprehensive pytest suite for Stage S16 (Quotient Event Commonsense + Latent-Fluent ITL)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.open_world.contracts import (
    EvidenceSentence,
    OpenWorldObservation,
    OpenWorldTrainingExample,
    SolverFrozenError,
)
from research.event_commonsense_s16.contracts import (
    DEFAULT_KB_SQLITE_PATH,
    REPORTS_DIR,
    audit_s16_isolation,
    bootstrap_ci95,
    measure_os_memory_mb,
)
from research.event_commonsense_s16.copa_solver import (
    EventCommonsenseCOPASolver,
    S16COPAAblationConfig,
)
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.quotient_bsc import (
    QuotientEventCanonicalizer,
    canonical_stem,
    extract_negation_scoped_tokens,
)
from research.event_commonsense_s16.run_s16_experiment import run_s16_experiment
from research.event_commonsense_s16.winogrande_solver import (
    EventCommonsenseWinoSolver,
    WinoItem,
    parse_wino_structure,
)


def test_s16_ast_isolation_py311_and_zero_binaries() -> None:
    audit = audit_s16_isolation()
    assert audit["passed"], f"S16 isolation violations: {audit['violations']}"
    assert audit["scanned_python_files"] >= 7
    assert audit["binary_files_in_pkg"] == []


def test_quotient_egraph_and_bsc_10240_invariants() -> None:
    canon = QuotientEventCanonicalizer(
        synonym_pairs=[
            ("rude", "impolite"),
            ("angry", "furious"),
            ("speed", "race"),
            ("happy", "glad"),
        ]
    )
    assert canon.quotient_rep("rude") == canon.quotient_rep("impolite")
    assert canon.quotient_rep("angry") == canon.quotient_rep("furious")

    hv_a = canon.encode_event_hv("The clerk acted rude and angry.", use_quotient=True)
    hv_b = canon.encode_event_hv("The clerk acted impolite and furious.", use_quotient=True)
    hv_c = canon.encode_event_hv("The garden looked sunny and quiet.", use_quotient=True)

    sim_para = canon.cosine_sim(hv_a, hv_b)
    sim_unrel = canon.cosine_sim(hv_a, hv_c)
    assert sim_para > sim_unrel + 0.15

    # Negation binding must separate affirmative from negated predicate
    hv_pos = canon.encode_event_hv("Everyone voted for the candidate.")
    hv_neg = canon.encode_event_hv("No one voted for the candidate.")
    assert canon.cosine_sim(hv_pos, hv_neg) < 0.50

    # Exact 1,280-byte round-trip serialization (10,240 bits)
    buf = canon.hv_to_bytes(hv_a)
    assert len(buf) == 1280
    assert canon.bytes_to_hv(buf) == hv_a


def test_contrastive_latent_fluent_polarity_flip() -> None:
    fl = ContrastiveLatentFluentITL(num_axes=4)
    info = fl.discover_from_graphs(
        antonym_map={
            "win": {"lose": 3.0}, "lose": {"win": 3.0},
            "succeed": {"fail": 3.0}, "fail": {"succeed": 3.0},
            "happy": {"sad": 3.0, "angry": 3.0}, "sad": {"happy": 3.0}, "angry": {"happy": 3.0},
            "tall": {"short": 3.0}, "short": {"tall": 3.0},
        },
        synonym_map={
            "win": {"succeed": 2.5}, "succeed": {"win": 2.5},
            "lose": {"fail": 2.5}, "fail": {"lose": 2.5},
            "sad": {"angry": 2.0}, "angry": {"sad": 2.0},
        },
    )
    assert info["num_axes_discovered"] >= 1
    same_pole = fl.score_clause_polarity_match("He won the match.", "She succeeded in the game.")
    opp_pole = fl.score_clause_polarity_match("He won the match.", "She lost the game.")
    neg_flip = fl.score_clause_polarity_match("He did not win the match.", "She lost the game.")
    assert same_pole > opp_pole
    assert neg_flip > opp_pole


def test_copa_solver_freeze_lock_and_zero_post_freeze_writes() -> None:
    obs = OpenWorldObservation(
        task_id="unit_1",
        benchmark_id="balanced_copa",
        split="train",
        task_kind="causal_choice",
        prompt_text="The glass fell on the floor.",
        question_text="What happened as a RESULT?",
        candidate_choices=("The glass shattered.", "The glass floated."),
        evidence_units=(
            EvidenceSentence("unit_1:premise", "The glass fell on the floor."),
            EvidenceSentence("unit_1:choice_0", "The glass shattered."),
            EvidenceSentence("unit_1:choice_1", "The glass floated."),
        ),
        relation_direction="effect",
    )
    ex = OpenWorldTrainingExample(
        observation=obs,
        target_choice_index=0,
        target_answer="The glass shattered.",
        is_unanswerable=False,
        supporting_evidence_ids=("unit_1:premise", "unit_1:choice_0"),
    )
    solver = EventCommonsenseCOPASolver(config=S16COPAAblationConfig())
    solver.fit("balanced_copa", (ex,))
    solver.calibrate("balanced_copa", (ex,))
    solver.freeze()

    with pytest.raises(SolverFrozenError):
        solver.fit("balanced_copa", (ex,))
    with pytest.raises(SolverFrozenError):
        solver.calibrate("balanced_copa", (ex,))

    pred = solver.predict(obs)
    assert pred.memory_writes == 0
    assert pred.predicted_choice_index in (0, 1)
    assert 0.5 <= pred.confidence <= 1.0
    assert abs((pred.confidence + pred.uncertainty) - 1.0) < 1e-5
    fp = solver.memory_footprint()
    assert fp.serialized_bytes > 0


def test_winogrande_structural_parser_and_role_binding() -> None:
    s_comp = parse_wino_structure(
        WinoItem("g1-1", "g1", "Ian sat outside longer than Aaron because _ wanted to watch birds.", "Ian", "Aaron")
    )
    assert s_comp.is_proper_pair is True
    assert s_comp.role_kind == "comparative"
    assert s_comp.aff_opt == 1
    assert s_comp.conn_sign > 0

    s_cont = parse_wino_structure(
        WinoItem("g2-1", "g2", "Erin was warm unlike Cynthia because _ had a thick coat.", "Erin", "Cynthia")
    )
    assert s_cont.role_kind == "contrast_split"
    assert s_cont.aff_opt == 1

    s_ft = parse_wino_structure(
        WinoItem("g3-1", "g3", "The cook added salt from the bottle to the pan, so the _ was heavier.", "bottle", "pan")
    )
    assert s_ft.is_proper_pair is False
    assert s_ft.role_kind == "from_to"
    assert s_ft.aff_opt == 1  # bottle is SOURCE

    s_fit = parse_wino_structure(
        WinoItem("g4-1", "g4", "The trophy did not fit into the suitcase because _ was too big.", "trophy", "suitcase")
    )
    assert s_fit.role_kind == "fit_container"
    assert s_fit.aff_opt == 1  # trophy is ITEM


def test_offline_smoke_end_to_end_pipeline() -> None:
    summary = run_s16_experiment(offline_smoke=True)
    assert summary["mode"] == "offline_smoke"
    assert summary["isolation_audit"]["passed"] is True
    assert summary["dcrystal_vaults_untouched"] is True
    assert summary["gates"]["isolation_zero_llm_gpu_api_py311"] is True
    assert summary["gates"]["freeze_locks_and_zero_post_freeze_writes"] is True
    assert summary["gates"]["winogrande_zero_leakage_verified"] is True
    assert summary["gates"]["peak_ram_under_256mb"] is True
    assert 0.0 < summary["memory"]["os_peak_rss_mb"] < 256.0
    assert 0.0 < summary["memory"]["eval_peak_tracemalloc_mb"] < 256.0


def test_live_kb_and_reports_integrity_if_present() -> None:
    if not DEFAULT_KB_SQLITE_PATH.is_file():
        pytest.skip("Compiled S16 EventualityKB SQLite not present")
    from research.event_commonsense_s16.event_kb import EventualityKB

    with EventualityKB(DEFAULT_KB_SQLITE_PATH) as kb:
        assert int(kb.meta["dir_edges_count"]) > 1_000_000
        assert int(kb.meta["event_heads_count"]) > 20_000
        heads = kb.retrieve_matching_heads("The driver was speeding on the highway", top_k=5)
        assert len(heads) >= 1

    summary_path = REPORTS_DIR / "s16_summary.json"
    if summary_path.is_file():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        assert s["isolation_audit"]["passed"] is True
        assert s["dcrystal_vaults_untouched"] is True
        assert s["memory"]["os_peak_private_commit_mb"] > 0.0
        assert 0.0 < s["memory"]["eval_peak_tracemalloc_mb"] < 256.0
        assert s["gates"]["peak_ram_under_256mb"] == (
            (0.0 < s["memory"]["eval_peak_tracemalloc_mb"] < 256.0)
            and (0.0 < s["memory"]["os_peak_private_commit_mb"] < 256.0)
        )
