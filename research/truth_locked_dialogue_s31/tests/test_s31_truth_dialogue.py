"""Unit and integration tests for Stage S31 Truth-Locked Dialogue & Intent Compiler."""
from __future__ import annotations

import pytest

from research.truth_locked_dialogue_s31.contracts import (
    ClarifyingQuestion,
    EpistemicHypothesis,
    HTNNode,
    LinearResource,
    RegisterConstraints,
    VerifiedClaimNode,
    VerifiedProofSubgraph,
    audit_s31_isolation,
    verify_vault_sha256,
)
from research.truth_locked_dialogue_s31.epistemic_gate import EpistemicGate, compute_ece
from research.truth_locked_dialogue_s31.intent_compiler import (
    InducedCCGPragmaticParser,
    LinearHTNCompiler,
)
from research.truth_locked_dialogue_s31.rst_ccg_realizer import (
    RST_SCHEMAS,
    ReversibleCCGChartRealizer,
    TropicalRSTPlanner,
)


def test_compound_sdrs_and_ill_htn_compilation() -> None:
    parser = InducedCCGPragmaticParser()
    compiler = LinearHTNCompiler()

    prompt = (
        "Review my backend, fix the race condition, explain it simply in 3 bullets, "
        "and ask me if you need config details."
    )
    sdrs = parser.parse(prompt)
    preds = [a.predicate for a in sdrs.acts if a.act_type != "POLICY_OVERRIDE"]
    assert "audit_repo" in preds
    assert "repair_fault" in preds
    assert "explain" in preds
    assert sdrs.register.tone == "pedagogical_simple"
    assert sdrs.register.bullet_count == 3
    assert sdrs.policy_overrides.get("ask_cost_multiplier", 1.0) < 0.2
    assert any(v == "race condition" for v in sdrs.anaphora_bindings.values())

    dag = compiler.compile(sdrs)
    assert dag.ill_type_valid is True
    assert dag.ill_diagnostics == ()
    methods = [n.method_name for n in dag.nodes]
    assert "InspectRepo" in methods
    assert "EpistemicGate" in methods
    assert "SynthesizePatch" in methods
    assert "VerifySandbox" in methods
    assert "RealizeDiscourse" in methods


def test_ill_type_checker_rejects_unverified_linear_realization() -> None:
    bad_nodes = (
        HTNNode(
            node_id="n_real",
            method_name="RealizeDiscourse",
            organ="discourse",
            act_id="a0",
            inputs=(LinearResource("CandidatePatch", "CandidatePatch", is_exponential=False),),
            outputs=(LinearResource("TruthLockedProse", "TruthLockedProse", is_exponential=False),),
        ),
    )
    ok, diags = LinearHTNCompiler.verify_ill_typing(bad_nodes)
    assert ok is False
    assert any("unverified linear" in d for d in diags)


def test_epistemic_gate_act_ask_abstain_and_thin_slice_quotient() -> None:
    gate = EpistemicGate()

    # 1. AUD-08 Static Thin-Slice Quotient collapses execution-irrelevant ambiguity -> ACT
    irrelevant_hyps = (
        EpistemicHypothesis("h0", "a", 0.3, frozenset({"ui_color"}), {"patch": 0.1}),
        EpistemicHypothesis("h1", "b", 0.35, frozenset({"banner"}), {"patch": 0.1}),
    )
    dec_act = gate.evaluate(
        irrelevant_hyps,
        relevant_slice_vars=frozenset({"lock_type"}),
    )
    assert dec_act.decision == "ACT"
    assert dec_act.quotient_size == 1

    # 2. High-risk ambiguity with informative question -> ASK + ContinuationState kappa
    ambig_hyps = (
        EpistemicHypothesis("h_thr", "threads", 0.2, frozenset({"concurrency"}), {"rlock": 0.1, "mplock": 12.0}),
        EpistemicHypothesis("h_proc", "procs", 0.25, frozenset({"concurrency"}), {"rlock": 12.0, "mplock": 0.1}),
    )
    q = ClarifyingQuestion(
        "q_conc",
        "Multiple threads or separate processes?",
        "config",
        {"threads": {"h_thr": 0.95, "h_proc": 0.05}, "procs": {"h_thr": 0.05, "h_proc": 0.95}},
    )
    dec_ask = gate.evaluate(ambig_hyps, (q,), relevant_slice_vars=frozenset({"concurrency"}))
    assert dec_ask.decision == "ASK"
    assert dec_ask.delta_h > 0.5
    assert dec_ask.voi > 1.0
    assert dec_ask.continuation is not None
    assert len(dec_ask.continuation.state_sha256) == 64
    resumed = gate.resume_continuation(dec_ask.continuation, {"concurrency": "threads"})
    assert resumed["resumed"] is True

    # 3. Contested / vacuous state -> ABSTAIN with missing-evidence citation
    dec_abs = gate.evaluate((), (), contested_or_vacuous=True, missing_evidence=("ev_001",))
    assert dec_abs.decision == "ABSTAIN"
    assert "ev_001" in dec_abs.missing_evidence


def test_rst_planner_and_two_tier_reversible_ccg_realizer() -> None:
    assert len(RST_SCHEMAS) == 18
    claims = (
        VerifiedClaimNode("c1", "worker_pool", "update", "shared cache", polarity=True, role="nucleus", temporal_rank=0),
        VerifiedClaimNode("c2", "worker_pool", "create", "race condition", polarity=True, role="nucleus", temporal_rank=1),
        VerifiedClaimNode("c3", "reentrant lock", "prevent", "data corruption", polarity=True, role="satellite", temporal_rank=2),
        VerifiedClaimNode("c4", "sandbox_runner", "expose", "raw secret", polarity=False, role="nucleus", temporal_rank=3),
    )
    subgraph = VerifiedProofSubgraph(
        query_id="test_q1",
        claims=claims,
        relations=(("c1", "Cause-Result", "c2"), ("c2", "Elaboration", "c3")),
    )
    realizer = ReversibleCCGChartRealizer()
    res = realizer.realize(subgraph, RegisterConstraints(tone="pedagogical_simple", bullet_count=3))
    assert res.roundtrip_verified is True
    assert res.ungrounded_claims == ()
    assert res.missing_nucleus_ids == ()
    assert res.constraints_satisfied is True
    assert len([ln for ln in res.text.splitlines() if ln.startswith("- ")]) == 3
    assert "does not expose" in res.text


def test_ece_and_governance_audits() -> None:
    ece = compute_ece([0.9, 0.9, 0.8], [1.0, 1.0, 1.0], n_bins=10)
    assert ece < 0.2
    ast_res = audit_s31_isolation()
    assert ast_res["clean"] is True
    assert ast_res["violation_count"] == 0
    vault = verify_vault_sha256()
    assert vault["matches"] is True
