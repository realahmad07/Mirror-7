"""Unit and end-to-end tests for Stage S30 Equivariant 2-WL DPO ARC-AGI v2 Solver."""
from __future__ import annotations

from pathlib import Path

from research.arc_agi_s20.contracts import ArcPair, ArcTask, to_grid
from research.dpo_arc_v2_s30.contracts import (
    S30DpoArcConfig,
    audit_s30_isolation,
    verify_dcrystal_untouched,
)
from research.dpo_arc_v2_s30.delta_alignment import (
    align_scene_hypergraphs,
    analyze_task_conservation,
    compute_residual_h_delta,
    hungarian_min_assignment,
)
from research.dpo_arc_v2_s30.dpo_rewrite import DpoRule, solve_task_dpo
from research.dpo_arc_v2_s30.evaluation.run_s30_experiment import main as run_s30_main
from research.dpo_arc_v2_s30.lifted_dpo_library import LiftedDpoLibrary
from research.dpo_arc_v2_s30.scene_hypergraph import (
    D4_ELEMENTS,
    apply_d4_grid,
    build_scene_hypergraph,
    canonical_d4_orbit,
    compute_betti_and_morphology,
)
from research.dpo_arc_v2_s30.solver_s30 import EquivariantDpoArcSolver

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_s30_isolation_and_dcrystal_untouched() -> None:
    audit = audit_s30_isolation()
    assert audit["passed"], f"AST isolation violations: {audit['violations']}"
    dc = verify_dcrystal_untouched(REPO_ROOT)
    assert dc["verified"], f".dcrystal mismatch: {dc}"


def test_scene_hypergraph_texture_quotient_and_invariants() -> None:
    # 20x20 checkerboard-like pixel dust (>100 1x1 singletons) -> must cap |V| <= 48
    dust = [[1 if (r % 2 == 0 and c % 2 == 0) else 0 for c in range(20)] for r in range(20)]
    hg = build_scene_hypergraph(to_grid(dust), max_vertices=48)
    assert hg.texture_quotiented is True
    assert len(hg.vertices) <= 48

    # D4 orbit invariance across all 8 dihedral elements
    l_shape = ((1, 0), (1, 0), (1, 1))
    canon0, _, stab0 = canonical_d4_orbit(l_shape)
    assert stab0 == 1
    for g in D4_ELEMENTS:
        tg = apply_d4_grid(l_shape, g)
        ck, _, st = canonical_d4_orbit(tg)
        assert ck == canon0
        assert st == 1

    # Betti numbers on 4x4 hollow frame: beta0=1, beta1=1, chi=0
    frame = (
        (1, 1, 1, 1),
        (1, 0, 0, 1),
        (1, 0, 0, 1),
        (1, 1, 1, 1),
    )
    b0, b1, chi, fdef, _ = compute_betti_and_morphology(frame)
    assert (b0, b1, chi, fdef) == (1, 1, 0, 4)


def test_complement_socket_and_hungarian_conservation() -> None:
    # Two complementary pieces in a grid (2x2 L-piece area=3 + 1x1 dot area=1 -> 2x2 bbox)
    g_in = to_grid(
        [
            [2, 2, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 3],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    hg = build_scene_hypergraph(g_in)
    assert any(e.rel == "complement_socket" for e in hg.edges)

    # Hungarian optimality on 3x3
    assign = hungarian_min_assignment([[10, 1, 10], [10, 10, 2], [3, 10, 10]])
    assert assign == [1, 2, 0]

    # Conservation laws on rigid translation
    g_out = to_grid(
        [
            [0, 0, 2, 2, 0, 0],
            [0, 0, 2, 0, 3, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    ledgers, laws = analyze_task_conservation([ArcPair(g_in, g_out)])
    assert laws.cardinality_conserved is True
    assert laws.shape_orbit_conserved is True
    assert laws.pixel_mass_conserved is True
    assert ledgers[0].h_delta_bits > 0


def test_dpo_multistep_monotonic_descent_and_wake_sleep() -> None:
    # 2-step DPO task: fill enclosed hole with most_fg, then global rot90
    def _mk_pair(c: int) -> ArcPair:
        g_in = to_grid(
            [
                [0, 0, 0, 0, 0],
                [0, c, c, c, 0],
                [0, c, 0, c, 0],
                [0, c, c, c, 0],
                [0, 0, 0, 0, 0],
            ]
        )
        g_out = to_grid(
            [
                [0, 0, 0, 0, 0],
                [0, c, c, c, 0],
                [0, c, c, c, 0],
                [0, c, c, c, 0],
                [0, 0, 0, 0, 0],
            ]
        )
        return ArcPair(g_in, g_out)

    task = ArcTask(
        task_id="smoke_hole_fill",
        split="train",
        train=(_mk_pair(2), _mk_pair(4)),
        test=(_mk_pair(7),),
    )
    cands, laws, h_init, h_final = solve_task_dpo(task, max_dpo_steps=4)
    assert cands, "Expected DPO solver to solve hole-fill task"
    assert h_final == 0 and h_final < h_init
    assert cands[0].test_outputs[0] == task.test[0].output

    # Wake-Sleep library compression & freeze guard
    lib = LiftedDpoLibrary()
    lib.record_training_solve("t1", cands[0].rules, laws, True)
    lib.record_training_solve("t2", cands[0].rules, laws, True)
    stats = lib.sleep_compress(min_support=2)
    assert stats["invented_lifted_dpo_rules"] >= 1
    assert stats["after_mdl_bits"] < stats["before_mdl_bits"]
    lib.freeze()
    assert lib.is_frozen is True
    try:
        lib.record_training_solve("t3", cands[0].rules, laws, True)
        raise AssertionError("Expected RuntimeError when mutating frozen LiftedDpoLibrary")
    except RuntimeError:
        pass


def test_s30_offline_smoke_end_to_end() -> None:
    rc = run_s30_main(["--offline-smoke"])
    assert rc == 0
