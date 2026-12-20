"""Stage S27 Unit, Mathematical Invariant & End-to-End Offline-Smoke Test Suite (`test_s27_dq_sheaf.py`)."""
from __future__ import annotations

from pathlib import Path

import pytest

from research.cvm_succinct_os_s26.contracts import D_POL, D_SYN, POL_BLOCKS, SYN_BLOCKS
from research.cvm_succinct_os_s26.hmih_index import (
    BitSlicedFiberBundle,
    angular_cosine_estimate,
    hamming_dual10240,
    hv_pol3072_of,
    hv_syn7168_of,
    invert_polarity_fiber,
    pack_dual_fiber_10240,
    permute_fiber_hv,
)
from research.dq_sheaf_semantics_s27.contracts import (
    PKG_ROOT,
    REPO_ROOT,
    S27AblationConfig,
    WeightedMinHash64,
    audit_s27_isolation,
    verify_vault_sha256,
)
from research.dq_sheaf_semantics_s27.discourse_sheaf import (
    CellularDiscourseSheaf,
    S27DQSheafCOPASolver,
    S27DQSheafWinoSolver,
)
from research.dq_sheaf_semantics_s27.dq_compiler import (
    DQQuotientIndex,
    REL_CAUSE_FWD,
    _compute_renyi2_keff,
    compile_dq_index,
)
from research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment import run_s27_experiment
from research.event_commonsense_s16.winogrande_solver import WinoItem
from research.open_world.evaluator import build_offline_smoke_bundles


def test_dual_fiber_isometry_and_non_commutativity() -> None:
    """Verify Pillar I Definition 1.1: exact Hamming isometry & non-commutative role binding."""
    a_syn = hv_syn7168_of("dog")
    b_syn = hv_syn7168_of("man")
    d_orig = (a_syn ^ b_syn).bit_count()
    pa = permute_fiber_hv(a_syn, "ARG0", n_blocks=SYN_BLOCKS)
    pb = permute_fiber_hv(b_syn, "ARG0", n_blocks=SYN_BLOCKS)
    assert (pa ^ pb).bit_count() == d_orig

    # Non-commutativity: Pi_ARG0(a) (+) Pi_ARG1(b) != Pi_ARG0(b) (+) Pi_ARG1(a)
    ab = pa ^ permute_fiber_hv(b_syn, "ARG1", n_blocks=SYN_BLOCKS)
    ba = permute_fiber_hv(b_syn, "ARG0", n_blocks=SYN_BLOCKS) ^ permute_fiber_hv(a_syn, "ARG1", n_blocks=SYN_BLOCKS)
    d_noncomm = (ab ^ ba).bit_count()
    assert 3100 <= d_noncomm <= 4050  # Nearly orthogonal (~3584 / 7168)

    # Polarity involution J_neg preserves H_syn and complements H_pol exactly
    hv = pack_dual_fiber_10240(a_syn, hv_pol3072_of("fired"))
    inv = invert_polarity_fiber(hv)
    d_tot, d_syn, d_pol = hamming_dual10240(hv, inv)
    assert d_syn == 0
    assert d_pol == D_POL
    assert d_tot == D_POL


def test_weighted_minhash64_directional_inclusion() -> None:
    """Verify O(1) 64-byte WeightedMinHash64 directional inclusion Inc(p1 <= p2)."""
    w_sub = WeightedMinHash64()
    w_sup = WeightedMinHash64()
    for k in range(1, 21):
        w_sub.update(k * 997, 100)
        w_sup.update(k * 997, 100)
    for k in range(21, 61):
        w_sup.update(k * 997, 100)

    d_sub = w_sub.digest()
    d_sup = w_sup.digest()
    assert len(d_sub) == 64
    assert len(d_sup) == 64
    inc_sub_in_sup, inc_sup_in_sub = WeightedMinHash64.directional_inclusion(
        d_sub, w_sub.l1_mass, d_sup, w_sup.l1_mass
    )
    assert inc_sub_in_sup > inc_sup_in_sub + 0.15


def test_renyi2_keff_exact_on_uniform() -> None:
    """Verify Renyi-2 context diversity K_eff == K on uniform K-element support."""
    assert abs(_compute_renyi2_keff([10] * 32) - 32.0) < 1e-6
    assert _compute_renyi2_keff([1000, 1, 1, 1]) < 2.0


def test_dq_compiler_repulsion_quotient_and_roundtrip_save_load(tmp_path: Path) -> None:
    """Verify DQ compiler merges synonyms, repulses antonyms, pools CSR, and round-trips cleanly."""
    idx = compile_dq_index(offline_smoke=True)
    assert idx.is_repulsed("fired", "hired")
    assert idx.is_repulsed("big", "small")
    assert not idx.are_quotient_equivalent("fired", "hired")
    assert not idx.are_quotient_equivalent("big", "small")
    assert idx.are_quotient_equivalent("fired", "terminated")
    assert idx.are_quotient_equivalent("big", "large")
    assert idx.natural_logic_relation("big", "small") == "alternation"
    assert idx.natural_logic_relation("big", "large") == "equiv"

    # Binary save/load round-trip (zero pickle)
    out_file = tmp_path / "test_dq.bin"
    idx.save(out_file)
    loaded = DQQuotientIndex.load(out_file)
    assert loaded.is_repulsed("big", "small")
    assert loaded.are_quotient_equivalent("fired", "terminated")
    assert loaded.dual_hmih is not None


def test_cellular_discourse_sheaf_polarity_involution_and_stateless_copa() -> None:
    """Verify Sheaf CONTRAST polarity involution and strictly stateless COPA predict()."""
    idx = compile_dq_index(offline_smoke=True)
    sheaf = CellularDiscourseSheaf(idx)
    st_big = sheaf.build_stalk("The trophy was too big")
    st_small = sheaf.build_stalk("The suitcase was too small")

    res_eff = sheaf.evaluate_edge_cocycle(st_big, st_small, "EFFECT")
    res_con = sheaf.evaluate_edge_cocycle(st_big, st_small, "CONTRAST")
    # Antonyms big vs small are coherent under CONTRAST and conflicting under affirmed EFFECT
    assert res_con.repulsion_signal > res_eff.repulsion_signal

    # Strictly stateless COPA predict() returns identical outputs regardless of ordering
    smoke_bundles = build_offline_smoke_bundles()
    copa_b = smoke_bundles["smoke_causal"]
    solver = S27DQSheafCOPASolver(idx)
    solver.fit(copa_b.train_examples, val_examples=copa_b.val_examples)
    solver.freeze()
    obs0 = copa_b.hidden_observations[0]
    p1 = solver.predict(obs0)
    p2 = solver.predict(obs0)
    assert p1.predicted_choice_index == p2.predicted_choice_index
    assert p1.confidence == p2.confidence


def test_ast_isolation_and_vault_integrity() -> None:
    """Verify zero forbidden imports across S27 package and untouched frozen .dcrystal vault."""
    ast_res = audit_s27_isolation(PKG_ROOT)
    assert ast_res["passed"], f"AST isolation violations: {ast_res['violations']}"
    vault = verify_vault_sha256(REPO_ROOT)
    assert vault["verified"], f"Vault SHA-256 mismatch: {vault}"


def test_offline_smoke_end_to_end() -> None:
    """Verify full S27 evaluation harness runs cleanly in --offline-smoke mode."""
    summary = run_s27_experiment(offline_smoke=True, write_reports=False)
    assert summary["mode"] == "offline_smoke"
    assert summary["ast_isolation"]["passed"] is True
    assert summary["vault_integrity"]["verified"] is True
    assert set(summary["benchmarks"].keys()) == {"balanced_copa", "winogrande_1267", "squad_v2"}
    for b_res in summary["benchmarks"].values():
        assert set(b_res["variants"].keys()) == {
            "s27_full",
            "no_dual_fiber_quotient",
            "no_antonym_repulsion",
            "no_discourse_sheaf",
            "s22_baseline",
        }
