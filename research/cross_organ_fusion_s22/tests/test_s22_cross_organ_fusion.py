"""Pytest Verification Suite for Stage S22 Cross-Organ Fusion & S11.1 Gate Closure Re-Audit."""
from __future__ import annotations

from pathlib import Path
import pytest

from research.cross_organ_fusion_s22.contracts import (
    EXPECTED_VAULT_SHA256,
    S22AblationConfig,
    audit_s22_isolation,
    bootstrap_ci95,
    clear_shared_hv_caches,
    measure_os_memory_mb,
    paired_bootstrap_delta_ci,
    verify_vault_sha256,
)
from research.cross_organ_fusion_s22.discourse_binder import (
    DynamicDiscourseBinder,
    S22DiscourseWinoSolver,
)
from research.cross_organ_fusion_s22.evaluation.run_s22_experiment import (
    run_s22_experiment,
)
from research.cross_organ_fusion_s22.memory_fusion import (
    CrossOrganLongMemEvalSolver,
)
from research.cross_organ_fusion_s22.mirrored_copa import (
    ContrastiveChoiceDeltaCOPASolver,
    extract_polar_event_tokens,
)
from research.cross_organ_fusion_s22.squad_fusion import (
    CrossOrganSquadV2Solver,
)
from research.event_commonsense_s16.winogrande_solver import WinoItem
from research.open_world.contracts import (
    ConversationSession,
    ConversationTurn,
    EvidenceSentence,
    OpenWorldObservation,
    OpenWorldTrainingExample,
    SolverFrozenError,
)


def test_ast_isolation_and_vault_sha256() -> None:
    iso = audit_s22_isolation()
    assert iso["passed"] is True, f"AST isolation failed: {iso}"
    assert iso["violations"] == []
    assert iso["py311_violations"] == []
    assert iso["binary_files_in_pkg"] == []
    assert iso["scanned_python_files"] >= 7

    vault = verify_vault_sha256()
    assert vault["untouched"] is True
    assert vault["actual_sha256"] == EXPECTED_VAULT_SHA256


def test_os_memory_measurement_non_vacuous_and_under_256mb() -> None:
    clear_shared_hv_caches()
    mem = measure_os_memory_mb()
    assert 0.0 < mem["peak_rss_mb"] < 256.0
    assert 0.0 < mem["rss_mb"] < 256.0

    ci = bootstrap_ci95([1.0, 0.0, 1.0, 1.0], n_resamples=200, seed=42)
    assert 0.0 <= ci.ci95_low <= ci.mean <= ci.ci95_high <= 1.0
    dci = paired_bootstrap_delta_ci([1.0, 1.0, 0.0], [0.0, 1.0, 0.0], n_resamples=200)
    assert round(dci.mean, 4) == round(1.0 / 3.0, 4)


def test_discourse_binder_multi_sentence_ellipsis_and_proper_neutralization() -> None:
    binder = DynamicDiscourseBinder()

    # 1. Two-sentence boundary with VP ellipsis ("while Y almost always does. _ is ...")
    it_ellip = WinoItem(
        item_id="t_ellip",
        twin_group_id="tg_ellip",
        sentence="Kyle doesn't wear warm mittens outside, while Logan almost always does. _ lives in a freezing climate.",
        option1="Kyle",
        option2="Logan",
    )
    dc = binder.decompose_wino_item(it_ellip)
    assert "Logan" in dc.antecedent_clause
    assert "Logan" not in dc.blank_clause
    assert dc.structural_frame == "parallel_subclause"
    assert dc.frame1.clause_polarity == -1.0
    assert dc.frame2.clause_polarity == 1.0
    # Zero proper-name leakage in neutralized clauses
    assert "kyle" not in dc.frame1.neutralized_clause.casefold()
    assert "logan" not in dc.frame2.neutralized_clause.casefold()
    assert "kyle" not in dc.neutral_blank_clause.casefold()

    # 2. Epistemic ask + because vs but flip
    it_because = WinoItem(
        item_id="t_ask_1",
        twin_group_id="tg_ask",
        sentence="Kenneth asked Dennis what time the concert started, because _ had forgotten.",
        option1="Kenneth",
        option2="Dennis",
    )
    it_but = WinoItem(
        item_id="t_ask_2",
        twin_group_id="tg_ask",
        sentence="Kenneth asked Dennis what time the concert started, but _ had forgotten.",
        option1="Kenneth",
        option2="Dennis",
    )
    solver = S22DiscourseWinoSolver()
    assert solver.predict(it_because) == "1"
    assert solver.predict(it_but) == "2"

    # 3. Possession transfer surplus vs lack
    it_give1 = WinoItem(
        item_id="t_give_1",
        twin_group_id="tg_give",
        sentence="Dennis gave his wrench to Robert so he could fix the pipe. _ had plenty of wrenches.",
        option1="Dennis",
        option2="Robert",
    )
    it_give2 = WinoItem(
        item_id="t_give_2",
        twin_group_id="tg_give",
        sentence="Dennis gave his wrench to Robert so he could fix the pipe. _ had no wrenches.",
        option1="Dennis",
        option2="Robert",
    )
    assert solver.predict(it_give1) == "1"
    assert solver.predict(it_give2) == "2"


def test_paragraph_coreference_definite_np_ellipsis_and_acronyms() -> None:
    binder = DynamicDiscourseBinder()
    sents = (
        "In 2004, authorities enacted a French competition law to regulate retail pricing.",
        "The aim of the law was to prevent predatory pricing across small towns.",
        "A qualified pharmacy technician (PhT) oversees inventory compliance.",
        "In the region, a PhT must renew certification every two years.",
        "Setanta acquired two of the six broadcast packages.",
        "Sky picked up the remaining four for a record fee.",
    )
    res = binder.resolve_paragraph_coreference(sents)
    assert any("french competition law" in e.casefold() for e in res.sentence_inferred_entities[1])
    assert res.acronym_map.get("pht") == "pharmacy technician"
    assert any("pharmacy technician" in e.casefold() for e in res.sentence_inferred_entities[3])
    assert "packages" in res.resolved_sentences[5].casefold()


def test_mirrored_copa_polar_particles_single_item_and_freeze_lock() -> None:
    st_on, _, neg_on = extract_polar_event_tokens("The man turned on the faucet.")
    st_off, _, neg_off = extract_polar_event_tokens("The man turned off the faucet.")
    assert "on" in st_on and "off" in st_off
    assert neg_on is False and neg_off is True

    solver = ContrastiveChoiceDeltaCOPASolver()
    train_exs = [
        OpenWorldTrainingExample(
            observation=OpenWorldObservation(
                task_id="c_tr1", benchmark_id="balanced_copa", split="train", task_kind="causal_choice",
                prompt_text="The politician lost the election.", question_text="What was the cause?",
                candidate_choices=("No one voted for him.", "Everyone cheered for him."),
                relation_direction="cause",
            ),
            target_choice_index=0,
        ),
        OpenWorldTrainingExample(
            observation=OpenWorldObservation(
                task_id="c_tr2", benchmark_id="balanced_copa", split="train", task_kind="causal_choice",
                prompt_text="The politician won the election.", question_text="What was the cause?",
                candidate_choices=("No one voted for him.", "Everyone cheered for him."),
                relation_direction="cause",
            ),
            target_choice_index=1,
        ),
    ]
    solver.fit("balanced_copa", train_exs)
    solver.calibrate("balanced_copa", ())
    solver.freeze()

    with pytest.raises(SolverFrozenError):
        solver.fit("balanced_copa", ())

    p1 = solver.predict(train_exs[0].observation)
    p2 = solver.predict(train_exs[1].observation)
    assert p1.memory_writes == 0 and p2.memory_writes == 0
    assert p1.predicted_choice_index == 0
    assert p2.predicted_choice_index == 1


def test_cross_organ_squad_coref_rescue_and_defeaters() -> None:
    solver = CrossOrganSquadV2Solver(offline_mode=True)
    sents = (
        "The Rankine cycle is a thermodynamic vapor power cycle used in power plants.",
        "In the cycle, water is heated within a boiler operating at a high pressure.",
    )
    assess_ans, feats_ans = solver.assess_question(
        "At what pressure is water heated in the Rankine cycle?", sents
    )
    assert feats_ans["coref_entity_rescue"] == 1.0
    assert feats_ans["sent_entity_splice_flag"] == 0.0
    assert "high" in assess_ans.span_candidate.span.casefold()

    # Unanswerable: 2-hop synonym-expanded antonym ("short" vs "lengthy") + missing monetary span
    sents_unans = (
        "Following a lengthy legal battle with regulators, the broadcaster revised its contract in 1995.",
    )
    _, feats_ant = solver.assess_question(
        "Which broadcaster had a short legal battle with regulators?", sents_unans
    )
    assert feats_ant["syn_expanded_antonym_flag"] == 1.0

    _, feats_money = solver.assess_question(
        "How much money did the broadcaster pay in 1995?", sents_unans
    )
    assert feats_money["strict_wh_unit_viol_flag"] == 1.0


def test_cross_organ_longmemeval_hook_presuppositions() -> None:
    solver = CrossOrganLongMemEvalSolver(offline_mode=True)

    def _sess(sid: str, dt: str, txt: str) -> ConversationSession:
        return ConversationSession(
            session_id=sid,
            session_date=dt,
            turns=(ConversationTurn(f"{sid}::t0", sid, 0, "user", txt),),
        )

    # 1. Compound modifier conflict ("egg tarts" vs "fruit tart") -> must abstain!
    obs_egg = OpenWorldObservation(
        task_id="lm_egg", benchmark_id="longmemeval", split="hidden_eval", task_kind="long_memory_qa",
        prompt_text="2024/05/10", question_text="How many times did I bake egg tarts last month?",
        sessions=(_sess("s1", "2024/04/15", "I baked a fresh fruit tart for Sunday dinner."),),
        question_date="2024/05/10",
    )
    p_egg = solver.predict(obs_egg)
    assert p_egg.abstained is True
    assert p_egg.memory_writes == 0

    # 2. Prospective-only false premise ("How much did I pay for my ukulele?" vs "considering buying a ukulele")
    obs_prosp = OpenWorldObservation(
        task_id="lm_prosp", benchmark_id="longmemeval", split="hidden_eval", task_kind="long_memory_qa",
        prompt_text="2024/05/10", question_text="How much did I pay for my ukulele?",
        sessions=(_sess("s2", "2024/04/20", "I am considering buying a ukulele after trying one for $120."),),
        question_date="2024/05/10",
    )
    p_prosp = solver.predict(obs_prosp)
    assert p_prosp.abstained is True

    # 3. Genuine completed fact ("Where do I currently live?" -> Kyoto) must NOT abstain!
    obs_ok = OpenWorldObservation(
        task_id="lm_ok", benchmark_id="longmemeval", split="hidden_eval", task_kind="long_memory_qa",
        prompt_text="2024/09/01", question_text="Where do I currently live?",
        sessions=(
            _sess("s3", "2024/01/10", "I live in Lisbon right now."),
            _sess("s4", "2024/06/15", "I moved and I live in Kyoto now."),
        ),
        question_date="2024/09/01",
    )
    p_ok = solver.predict(obs_ok)
    assert p_ok.abstained is False
    assert "kyoto" in (p_ok.predicted_answer or "").casefold()


def test_offline_smoke_end_to_end_experiment(tmp_path: Path) -> None:
    summary = run_s22_experiment(reports_dir=tmp_path, offline_smoke=True)
    assert summary["mode"] == "offline_smoke"
    assert summary["isolation_audit"]["passed"] is True
    assert summary["vault_integrity"]["untouched"] is True
    assert 0.0 < summary["memory"]["peak_process_rss_mb"] < 256.0
    assert 0.0 < summary["memory"]["peak_tracemalloc_mb"] < 256.0
    assert (tmp_path / "s22_summary.json").is_file()
    assert (tmp_path / "s22_research_report.md").is_file()
