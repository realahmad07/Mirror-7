"""Comprehensive Unit, Natural-Logic Proof, Counterfactual Defeat, Offline Smoke & AST Isolation Tests for Stage S15."""
from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

from mirror_crystal.quotient_egraph_resonator import QuotientEGraph, hamming_distance10240
from research.open_world.contracts import (
    EvidenceSentence,
    OpenWorldObservation,
    OpenWorldTrainingExample,
    SolverFrozenError,
)
from research.open_world_s11_2.contracts import PublicHotpotItem
from research.semantic_logic_s15 import (
    MicroEGraphParser,
    Monotonicity,
    NatLogRel,
    NaturalLogicAligner,
    S15AblationConfig,
    S15HotpotMultiHopSolver,
    S15SquadV2Solver,
    SemanticLexicon,
    SemanticNaturalLogicEngine,
    TwinEGraphCounterfactualDefeater,
    compose_relation_chain,
    join_relations,
    project_monotonicity,
    quantifier_relation,
)
from research.semantic_logic_s15.parser import SEMANTIC_REWRITE_RULES

PKG_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch", "tensorflow", "keras", "jax", "transformers", "sentence_transformers",
        "openai", "anthropic", "google.genai", "litellm", "langchain",
        "sklearn", "scikit_learn", "numpy", "scipy", "spacy", "nltk", "xgboost", "lightgbm",
    }
)
FORBIDDEN_CORE_EVAL_IMPORTS: frozenset[str] = frozenset(
    {
        "research.open_world.evaluator",
        "research.open_world.evaluator.hidden_eval",
        "research.open_world.evaluator.oracle",
        "research.open_world.datasets.loader",
    }
)
FORBIDDEN_PY312_CALLS: tuple[str, ...] = (
    "itertools.batched",
    "math.sumprod",
    "datetime.UTC",
    ".walk(",
)


# ---------------------------------------------------------------------------
# 1. Strict AST Isolation, Zero LLM/GPU/Neural & Python 3.11 Compatibility
# ---------------------------------------------------------------------------


def test_ast_isolation_zero_forbidden_imports_and_py311_compat() -> None:
    py_files = sorted(PKG_ROOT.rglob("*.py"))
    assert len(py_files) >= 6
    core_files = [
        p for p in py_files
        if "tests" not in p.parts and "evaluation" not in p.parts
    ]
    for py in py_files:
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & FORBIDDEN_IMPORTS), f"{py.name}: forbidden import {alias.name}"
                    if py in core_files:
                        for fe in FORBIDDEN_CORE_EVAL_IMPORTS:
                            assert not (alias.name == fe or alias.name.startswith(fe + ".")), (
                                f"{py.name}: core module imports evaluator {alias.name}"
                            )
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert not (parts & FORBIDDEN_IMPORTS), f"{py.name}: forbidden import {node.module}"
                if py in core_files:
                    for fe in FORBIDDEN_CORE_EVAL_IMPORTS:
                        assert not (node.module == fe or node.module.startswith(fe + ".")), (
                            f"{py.name}: core module imports evaluator {node.module}"
                        )
        # Ensure zero Python 3.12+ API calls via AST attribute inspection (avoids false positives on audit string tables)
        if py.name != Path(__file__).name:
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    if node.attr in ("batched", "sumprod", "UTC", "walk") and isinstance(node.value, ast.Name):
                        if (node.value.id, node.attr) in {
                            ("itertools", "batched"),
                            ("math", "sumprod"),
                            ("datetime", "UTC"),
                            ("Path", "walk"),
                        }:
                            raise AssertionError(f"{py.name}: Python 3.12+ API {node.value.id}.{node.attr} found")

    # Verify zero hardcoded SQuAD/Hotpot task IDs in core modules
    hex24_re = re.compile(r"['\"](?:sq2_)?[0-9a-f]{24}['\"]")
    for py in core_files:
        src = py.read_text(encoding="utf-8")
        assert not hex24_re.search(src), f"{py.name}: hardcoded benchmark task ID detected"


# ---------------------------------------------------------------------------
# 2. Exact MacCartney Natural-Logic Algebra & QuotientEGraph Invariance Proofs
# ---------------------------------------------------------------------------


def test_maccartney_monotonicity_projection_and_join_table() -> None:
    # Upward monotonicity is identity
    for r in NatLogRel:
        assert project_monotonicity(r, Monotonicity.UPWARD) == r

    # Downward monotonicity flips FORWARD <-> REVERSE and ALTERNATION <-> COVER
    assert project_monotonicity(NatLogRel.FORWARD, Monotonicity.DOWNWARD) == NatLogRel.REVERSE
    assert project_monotonicity(NatLogRel.REVERSE, Monotonicity.DOWNWARD) == NatLogRel.FORWARD
    assert project_monotonicity(NatLogRel.ALTERNATION, Monotonicity.DOWNWARD) == NatLogRel.COVER
    assert project_monotonicity(NatLogRel.COVER, Monotonicity.DOWNWARD) == NatLogRel.ALTERNATION
    assert project_monotonicity(NatLogRel.NEGATION, Monotonicity.DOWNWARD) == NatLogRel.NEGATION

    # Non-monotone collapses FORWARD/REVERSE to INDEPENDENCE
    assert project_monotonicity(NatLogRel.EQUIV, Monotonicity.NON_MONOTONE) == NatLogRel.EQUIV
    assert project_monotonicity(NatLogRel.FORWARD, Monotonicity.NON_MONOTONE) == NatLogRel.INDEPENDENCE
    assert project_monotonicity(NatLogRel.REVERSE, Monotonicity.NON_MONOTONE) == NatLogRel.INDEPENDENCE

    # Exact join table axioms
    assert join_relations(NatLogRel.NEGATION, NatLogRel.NEGATION) == NatLogRel.EQUIV
    assert join_relations(NatLogRel.FORWARD, NatLogRel.FORWARD) == NatLogRel.FORWARD
    assert join_relations(NatLogRel.FORWARD, NatLogRel.ALTERNATION) == NatLogRel.ALTERNATION
    assert join_relations(NatLogRel.NEGATION, NatLogRel.ALTERNATION) == NatLogRel.REVERSE
    assert join_relations(NatLogRel.FORWARD, NatLogRel.REVERSE) == NatLogRel.INDEPENDENCE
    assert compose_relation_chain([NatLogRel.EQUIV, NatLogRel.FORWARD, NatLogRel.EQUIV]) == NatLogRel.FORWARD

    # Quantifier scope monotonicity ("all" entails "some", "some" does NOT entail "all" or "only")
    assert quantifier_relation("ALL", "SOME") == NatLogRel.FORWARD
    assert quantifier_relation("SOME", "ALL") == NatLogRel.REVERSE
    assert quantifier_relation("SOME", "ONLY") == NatLogRel.REVERSE
    assert quantifier_relation("NO", "SOME") == NatLogRel.NEGATION
    assert quantifier_relation("ALL", "NO") == NatLogRel.ALTERNATION


def test_quotient_egraph_passive_possessive_double_neg_invariance() -> None:
    eg = QuotientEGraph()
    c_act = eg.add_expr(("active", "develop", "savery", "pump"))
    c_pas = eg.add_expr(("passive", "develop", "pump", "savery"))
    c_poss = eg.add_expr(("poss", "aristotle", "view"))
    c_of = eg.add_expr(("of_rel", "view", "aristotle"))
    c_dneg = eg.add_expr(("not", ("not", ("active", "develop", "savery", "pump"))))
    eg.saturate(SEMANTIC_REWRITE_RULES, max_iters=4, max_nodes=256)

    assert eg.equivalent(c_act, c_pas)
    assert eg.equivalent(c_poss, c_of)
    assert eg.equivalent(c_act, c_dneg)
    assert hamming_distance10240(eg.project_eclass_hv(c_act), eg.project_eclass_hv(c_pas)) == 0
    assert hamming_distance10240(eg.project_eclass_hv(c_poss), eg.project_eclass_hv(c_of)) == 0


# ---------------------------------------------------------------------------
# 3. Natural-Logic & Twin-E-Graph Counterfactual Role-Swap Defeat Proofs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def offline_engine() -> SemanticNaturalLogicEngine:
    return SemanticNaturalLogicEngine(offline_mode=True)


def test_counterfactual_role_swap_directional_from_to(offline_engine: SemanticNaturalLogicEngine) -> None:
    verdict = offline_engine.verify_claim_entailment(
        hypothesis="Who moved his court from Warsaw to Krakow in 1596?",
        premise="Warsaw became the capital when King Sigismund III Vasa moved his court from Kraków to Warsaw in 1596.",
    )
    assert verdict.defeated is True
    assert verdict.defeat_type == "role_swap"
    assert verdict.contradicted is True
    assert verdict.counterfactual_proof is not None
    assert verdict.counterfactual_proof.do_intervention_changed_entails is True
    assert verdict.counterfactual_proof.jtms_entails_value is False


def test_counterfactual_role_swap_asymmetric_rebrand(offline_engine: SemanticNaturalLogicEngine) -> None:
    verdict = offline_engine.verify_claim_entailment(
        hypothesis="What was Pick TV later rebranded as?",
        premise="However, this was replaced by Sky Three on 31 October 2005, which was itself later re-branded as 'Pick TV' in 2011.",
    )
    assert verdict.defeated is True
    assert verdict.defeat_type == "role_swap"
    assert verdict.contradicted is True


def test_counterfactual_predicate_and_scalar_antonym_defeat(offline_engine: SemanticNaturalLogicEngine) -> None:
    v1 = offline_engine.verify_claim_entailment(
        hypothesis="Who is the UK's smallest digital subscription television company?",
        premise="Formed in November 1990, BSkyB became the UK's largest digital subscription television company.",
    )
    assert v1.defeated is True
    assert v1.defeat_type == "predicate_antonym"
    assert v1.contradicted is True

    v2 = offline_engine.verify_claim_entailment(
        hypothesis="The referendum to establish a devolved assembly succeeded in what year?",
        premise="The 1979 Scottish devolution referendum to establish a devolved Scottish Assembly failed.",
    )
    assert v2.contradicted is True
    assert v2.defeated is True


def test_counterfactual_negation_and_implicative_defeat(offline_engine: SemanticNaturalLogicEngine) -> None:
    v1 = offline_engine.verify_claim_entailment(
        hypothesis="What company no longer trades as Sky?",
        premise="The United Kingdom operations changed the company name to Sky UK Limited, still trading as Sky.",
    )
    assert v1.contradicted is True
    assert v1.defeated is True

    v2 = offline_engine.verify_claim_entailment(
        hypothesis="What was not the main executive body of the European Union?",
        premise="The European Commission is the main executive body of the European Union.",
    )
    assert v2.contradicted is True
    assert v2.defeated is True
    assert v2.defeat_type == "polarity_flip"

    v3 = offline_engine.verify_claim_entailment(
        hypothesis="How much did BSkyB pay to give up their rights for Premier League?",
        premise="BSkyB paid £304m for the Premier League rights to keep a monopoly of live matches.",
    )
    assert v3.contradicted is True
    assert v3.defeated is True


def test_counterfactual_date_month_and_entity_substitution_defeat(offline_engine: SemanticNaturalLogicEngine) -> None:
    v_date = offline_engine.verify_claim_entailment(
        hypothesis="The meeting of the parliament took place on 12 March 1999?",
        premise="The first meeting of the new Parliament took place on 12 May 1999.",
    )
    assert v_date.contradicted is True
    assert v_date.defeated is True
    assert v_date.defeat_type == "time_location_mismatch"

    v_planet = offline_engine.verify_claim_entailment(
        hypothesis="The rotational inertia of planet Mars fixes the length of what?",
        premise="The rotational inertia of planet Earth fixes the constancy of the length of a day.",
    )
    assert v_planet.contradicted is True
    assert v_planet.defeated is True


def test_taxonomic_containment_reverse_entailment_does_not_entail(offline_engine: SemanticNaturalLogicEngine) -> None:
    # "Sicily" does NOT entail "city in Sicily", and "Warsaw" does NOT entail "Warsaw Palace"
    rel_sicily, _ = offline_engine.aligner.compare_phrases("Sicily", "city in Sicily")
    assert rel_sicily == NatLogRel.REVERSE

    rel_palace, _ = offline_engine.aligner.compare_phrases("Warsaw", "Warsaw Palace")
    assert rel_palace == NatLogRel.REVERSE

    v_palace = offline_engine.verify_claim_entailment(
        hypothesis="When was Warsaw Palace completely razed to the ground by bombing raids?",
        premise="During the Second World War, Warsaw was razed to the ground by bombing raids.",
    )
    assert not v_palace.entails
    assert v_palace.alignment.taxonomic_violations


def test_positive_control_true_entailment_and_role_span_extraction(offline_engine: SemanticNaturalLogicEngine) -> None:
    q = "Who developed the first commercial steam-powered device?"
    e = "The first commercial steam-powered device was a water pump, developed in 1698 by Thomas Savery."
    v = offline_engine.verify_claim_entailment(q, e)
    assert v.defeated is False
    assert v.contradicted is False

    cand = offline_engine.extract_role_answer(q, [e])
    assert "Thomas Savery" in cand.span

    # Pre-nominal modifier extraction ("What kind of company...")
    cand_mod = offline_engine.extract_role_answer(
        "What kind of company is Sky UK Limited?",
        ["Sky UK Limited is a British telecommunications company serving the United Kingdom."],
    )
    assert "telecommunications" in cand_mod.span.casefold()

    # Year extraction
    cand_yr = offline_engine.extract_role_answer(
        "What year did the Cobalt River bridge open?",
        ["Cobalt River flows north across Veridia.", "Its bridge opened in 1984."],
    )
    assert "1984" in cand_yr.span


def test_century_contains_year_and_standalone_month_mismatch(offline_engine: SemanticNaturalLogicEngine) -> None:
    # Positive forward entailment: 1672 ⊑ 17th century (no date mismatch!)
    v_cent = offline_engine.verify_claim_entailment(
        hypothesis="Who published the optical treatise in the 17th century?",
        premise="Isaac Newton published the optical treatise in 1672.",
    )
    assert not v_cent.alignment.date_mismatches
    assert not v_cent.defeated

    # Standalone month mismatch: July != December -> ALTERNATION + counterfactual defeat!
    v_mo = offline_engine.verify_claim_entailment(
        hypothesis="There is increased wind from what direction in July?",
        premise="In December, increased wind blows from the southeast.",
    )
    assert v_mo.alignment.date_mismatches
    assert v_mo.contradicted
    assert v_mo.defeated


def test_quantifier_scope_all_vs_some_and_double_negation_equivalence(offline_engine: SemanticNaturalLogicEngine) -> None:
    # Quantifier scope defeat: "some" does NOT entail "all" (NatLogRel.REVERSE)
    v_q = offline_engine.verify_claim_entailment(
        hypothesis="Do all private schools receive public funding?",
        premise="Some private schools receive public funding.",
    )
    assert v_q.alignment.quantifier_relation == NatLogRel.REVERSE
    assert not v_q.entails

    # Positive control: "not only ... but also" is affirmative, NOT a negation contradiction!
    v_no = offline_engine.verify_claim_entailment(
        hypothesis="Did the treaty expand trade routes?",
        premise="The treaty not only expanded trade routes but also lowered tariffs.",
    )
    assert v_no.alignment.polarity_relation == NatLogRel.EQUIV
    assert not v_no.contradicted

    # MacCartney double-negation equivalence: "prohibits" ≡ "does not permit"
    v_dn = offline_engine.verify_claim_entailment(
        hypothesis="Which charter prohibits commercial fishing in the reserve?",
        premise="The Marine Charter does not permit commercial fishing in the reserve.",
    )
    assert v_dn.alignment.polarity_relation == NatLogRel.EQUIV
    assert not v_dn.alignment.antonym_conflicts


def test_cross_sentence_entity_splice_counterfactual_defeat(offline_engine: SemanticNaturalLogicEngine) -> None:
    # Cross-sentence entity splice: TRANSPAC appears in sentence 1, while sentence 2 discusses DATAPAC clones!
    sents = [
        "Early packet-switched public networks expanded rapidly in the late 1970s.",
        "France deployed the TRANSPAC packet network in 1978.",
        "Northern Telecom sold several DATAPAC clones to foreign PTTs including the Deutsche Bundespost.",
    ]
    assess = offline_engine.align_and_verify("Who did Northern Telecom sell TRANSPAC clones to?", sents)
    assert assess.best_evidence_index == 2
    assert assess.alignment.sent_entity_splice_flag is True
    assert assess.counterfactual_proof is not None
    assert assess.counterfactual_proof.defeated is True
    assert assess.counterfactual_proof.do_intervention_changed_entails is True


# ---------------------------------------------------------------------------
# 4. HotpotQA Multi-Hop Bridge & Comparison Unit Tests
# ---------------------------------------------------------------------------


def test_hotpot_multihop_bridge_and_comparison_offline() -> None:
    lex = SemanticLexicon(offline_mode=True)
    solver = S15HotpotMultiHopSolver(lexicon=lex)

    # 1. Comparison YES (same nationality)
    hp_yes = PublicHotpotItem(
        "test_hp_yes",
        "Were Scott Derrickson and Ed Wood of the same nationality?",
        (
            ("Scott Derrickson", ("Scott Derrickson is an American director and screenwriter.",)),
            ("Ed Wood", ("Edward Davis Wood Jr. was an American filmmaker and actor.",)),
            ("Distractor", ("Distractor is a village in France.",)),
        ),
    )
    r_yes = solver.predict(hp_yes)
    assert r_yes["answer"] == "yes"
    assert set(r_yes["cited_titles"]) == {"Scott Derrickson", "Ed Wood"}

    # 2. Comparison NO (different nationalities)
    hp_no = PublicHotpotItem(
        "test_hp_no",
        "Were Scott Derrickson and Christopher Nolan of the same nationality?",
        (
            ("Scott Derrickson", ("Scott Derrickson is an American director.",)),
            ("Christopher Nolan", ("Christopher Nolan is a British filmmaker.",)),
        ),
    )
    r_no = solver.predict(hp_no)
    assert r_no["answer"] == "no"

    # 3. 2-Hop Bridge with Role-Directed Span Extraction
    hp_bridge = PublicHotpotItem(
        "test_hp_bridge",
        "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
        (
            ("Kiss and Tell (1945 film)", ("Kiss and Tell is a 1945 comedy film starring Shirley Temple as Corliss Archer.",)),
            ("Shirley Temple", ("Shirley Temple was an American actress who later served as Chief of Protocol of the United States.",)),
            ("Distractor Film", ("Another comedy film released in 1950.",)),
        ),
    )
    r_br = solver.predict(hp_bridge)
    assert "Chief of Protocol" in r_br["answer"]
    assert set(r_br["cited_titles"]) == {"Kiss and Tell (1945 film)", "Shirley Temple"}


# ---------------------------------------------------------------------------
# 5. Offline-Smoke End-to-End Solver, Freeze Lock & Zero Post-Freeze Writes
# ---------------------------------------------------------------------------


def test_s15_squad_solver_offline_smoke_and_freeze_lock() -> None:
    def _mk_ex(tid: str, ctx: str, q: str, ans: str | None, unans: bool) -> OpenWorldTrainingExample:
        obs = OpenWorldObservation(
            task_id=tid,
            benchmark_id="smoke_qa",
            split="train",
            task_kind="extractive_qa",
            prompt_text=ctx,
            question_text=q,
            evidence_units=(EvidenceSentence(f"{tid}:s0", ctx, 0, len(ctx)),),
        )
        return OpenWorldTrainingExample(
            observation=obs,
            target_answer=ans,
            is_unanswerable=unans,
            supporting_evidence_ids=() if unans else (f"{tid}:s0",),
        )

    tr = [
        _mk_ex("t1", "Dr. Lina Patel founded the Solis Observatory in 2012.", "Who founded the Solis Observatory?", "Dr. Lina Patel", False),
        _mk_ex("t2", "Dr. Lina Patel founded the Solis Observatory in 2012.", "Who destroyed the Solis Observatory?", None, True),
        _mk_ex("t3", "The Meridian Archive stores 420 maps in Berlin.", "How many maps does the Meridian Archive store?", "420 maps", False),
        _mk_ex("t4", "The Meridian Archive stores 420 maps in Berlin.", "How many maps does the Meridian Archive not store in Paris?", None, True),
    ]
    solver = S15SquadV2Solver(offline_mode=True)
    solver.fit("smoke_qa", tr)
    solver.calibrate("smoke_qa", tr)
    solver.freeze()

    with pytest.raises(SolverFrozenError):
        solver.fit("smoke_qa", tr)
    with pytest.raises(SolverFrozenError):
        solver.calibrate("smoke_qa", tr)

    pred_ans = solver.predict(tr[0].observation)
    pred_un = solver.predict(tr[1].observation)
    assert pred_ans.memory_writes == 0
    assert pred_un.memory_writes == 0
    assert pred_un.abstained is True
    fp = solver.memory_footprint()
    assert fp.serialized_bytes > 0
    assert fp.compressed_mdl_bits > 0
