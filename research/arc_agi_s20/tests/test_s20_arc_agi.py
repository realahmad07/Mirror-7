"""Automated pytest suite for Stage S20 ARC-AGI-1 Quotient-E-Graph Resonant Learner.

Covers:
1. Strict AST isolation audit (zero LLM/GPU/neural/3rd-party imports, zero Py3.12+ APIs,
   zero hardcoded 8-hex ARC task IDs, zero raw external datasets outside `.external_eval_cache`).
2. Grid-to-Graph perception + 0-drift `LeeArcSSP` spatial translation invariance.
3. K-hop `1-WL` structural object correspondence across input/output demonstration grids.
4. `QuotientEGraph` observational equivalence merging & `d_H == 0` QE-HDC projection.
5. `BitSlicedStochasticResonator` 3-factor task composite factorization.
6. ITL anti-unification + strict RDC 0-pixel-error refutation.
7. Wake-Sleep Stitch-style hole abstraction MDL compression & `.freeze()` immutability.
8. Deterministic offline-smoke end-to-end pipeline, ablations, bootstrap CIs & RAM budget.
"""
from __future__ import annotations

from pathlib import Path
import pytest

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedStochasticResonator,
    QuotientEGraph,
    hamming_distance10240,
    hv10240_of,
)
from research.arc_agi_s20.contracts import (
    ArcPair,
    ArcTask,
    to_grid,
)
from research.arc_agi_s20.dsl import (
    induce_color_postprocess,
    induce_morphological_kernel_and_physics,
    op_rot90,
    verify_zero_error,
)
from research.arc_agi_s20.evaluation.run_s20_arc_eval import (
    PKG_ROOT,
    audit_s20_isolation,
    run_s20_evaluation,
)
from research.arc_agi_s20.perception import (
    RESONATOR_CODEBOOKS,
    SHARED_SSP_2D,
    align_scenes_wl,
    parse_scene_graph,
    profile_arc_task,
)
from research.arc_agi_s20.wake_sleep import WakeSleepLibrary


def test_s20_ast_isolation_zero_llm_gpu_api_no_hardcoded_ids() -> None:
    audit = audit_s20_isolation()
    assert audit["passed"] is True, audit["violations"]
    assert audit["scanned_files"] >= 6
    # Ensure zero raw external ARC JSON datasets were copied into the tracked package directory
    raw_jsons = [p for p in PKG_ROOT.rglob("*.json") if p.parent.name != "reports"]
    assert raw_jsons == [], f"Unexpected JSON files inside package: {raw_jsons}"


def test_lee_arc_ssp_zero_drift_perception() -> None:
    grid = to_grid([
        [0, 0, 0, 0, 0, 0, 0],
        [0, 2, 2, 2, 0, 0, 0],
        [0, 2, 0, 2, 0, 3, 0],
        [0, 2, 2, 2, 0, 3, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ])
    sg = parse_scene_graph(grid)
    assert sg.bg_color == 0
    assert len(sg.objects_4) == 2
    frame_obj = [o for o in sg.objects_4 if o.color == 2][0]
    line_obj = [o for o in sg.objects_4 if o.color == 3][0]
    assert frame_obj.holes == 1
    assert frame_obj.is_frame is True
    assert line_obj.is_line is True

    # Verify exact 0-drift LeeArcSSP translation between object centroids
    dr = line_obj.centroid[0] - frame_obj.centroid[0]
    dc = line_obj.centroid[1] - frame_obj.centroid[1]
    translated = SHARED_SSP_2D.translate(frame_obj.ssp_pos, (dr, dc))
    assert translated.hamming_distance(line_obj.ssp_pos) == 0


def test_1wl_structural_object_correspondence() -> None:
    g_in = to_grid([
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 2],
        [0, 1, 1, 1, 0, 2],
        [0, 0, 0, 0, 0, 0],
    ])
    # Translated + recolored output preserving structural topology (frame + vertical line)
    g_out = to_grid([
        [0, 0, 0, 0, 0, 0],
        [0, 0, 4, 4, 4, 0],
        [5, 0, 4, 0, 4, 0],
        [5, 0, 4, 4, 4, 0],
        [0, 0, 0, 0, 0, 0],
    ])
    sg_in = parse_scene_graph(g_in)
    sg_out = parse_scene_graph(g_out)
    corr = align_scenes_wl(sg_in, sg_out)
    assert len(corr.mapping) == 2
    assert corr.ssp_zero_drift_verified is True
    assert corr.preserved_shape_count == 2


def test_quotient_egraph_observational_equivalence_and_qehdc() -> None:
    eg = QuotientEGraph()
    e_long = eg.add_expr(("rot90", ("rot90", "x")))
    e_short = eg.add_expr(("rot180", "x"))
    assert not eg.equivalent(e_long, e_short)
    eg.union(e_long, e_short)
    eg.rebuild()
    assert eg.equivalent(e_long, e_short)
    cost, best = eg.extract_best(e_long)
    assert best == ("rot180", "x")
    assert cost == 2
    hv1 = eg.project_eclass_hv(e_long)
    hv2 = eg.project_eclass_hv(e_short)
    assert hamming_distance10240(hv1, hv2) == 0


def test_resonator_factorization_and_guidance() -> None:
    g1 = to_grid([[1, 0, 1, 5, 0, 1, 1], [0, 1, 0, 5, 1, 0, 0], [1, 1, 0, 5, 0, 1, 0]])
    y1 = to_grid([[1, 1, 0], [1, 1, 0], [1, 0, 0]])
    task = ArcTask("unit_resonator", "evaluation", (ArcPair(g1, y1),), (ArcPair(g1, y1),))
    profile, _ = profile_arc_task(task)
    resonator = BitSlicedStochasticResonator(RESONATOR_CODEBOOKS, seed=7)
    fact = resonator.factorize(profile.factor_composite_hv, max_iters=20, restarts=2, accept_q16=32_000)
    assert fact.converged is True
    assert fact.factors == (profile.size_relation, profile.color_relation, profile.spatial_hint)


def test_itl_anti_unification_and_rdc_strict_refutation() -> None:
    # Task: rot90 followed by color swap {1 -> 6, 2 -> 7}
    g1 = to_grid([[1, 2], [0, 1]])
    y1 = to_grid([[0, 6], [6, 7]])
    g2 = to_grid([[2, 0], [1, 2]])
    y2 = to_grid([[6, 7], [7, 0]])
    gt = to_grid([[1, 0], [2, 1]])
    yt = to_grid([[7, 6], [6, 0]])
    task = ArcTask("unit_itl", "evaluation", (ArcPair(g1, y1), ArcPair(g2, y2)), (ArcPair(gt, yt),))

    # Strict RDC refutation rejects a 1-pixel-wrong function
    def _almost_right(g: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
        r = op_rot90(g)
        mapped = [[{1: 6, 2: 7}.get(c, c) for c in row] for row in r]
        mapped[0][0] = 9  # 1-pixel error!
        return tuple(tuple(row) for row in mapped)

    assert verify_zero_error(_almost_right, task) is False

    # ITL color anti-unification induces exact 0-error program generalizing to gt -> yt
    cands = induce_color_postprocess(("rot90", "x"), op_rot90, (op_rot90(g1), op_rot90(g2)), task, 8)
    assert len(cands) >= 1
    assert verify_zero_error(cands[0].fn, task) is True
    assert cands[0].fn(gt) == yt

    # Morphological structuring-element kernel induction
    mg1 = to_grid([[0, 0, 0], [0, 2, 0], [0, 0, 0]])
    my1 = to_grid([[0, 4, 0], [4, 2, 4], [0, 4, 0]])
    mg2 = to_grid([[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    my2 = to_grid([[0, 0, 4, 0], [0, 4, 2, 4], [0, 0, 4, 0], [0, 0, 0, 0]])
    mtask = ArcTask("unit_morph", "evaluation", (ArcPair(mg1, my1), ArcPair(mg2, my2)), (ArcPair(mg1, my1),))
    mprof, _ = profile_arc_task(mtask)
    mprogs = induce_morphological_kernel_and_physics(mtask, mprof)
    assert len(mprogs) >= 1
    assert mprogs[0].fn(mg2) == my2


def test_wake_sleep_stitch_compression_and_freeze_immutability() -> None:
    lib = WakeSleepLibrary()
    # Corpus containing both repeated closed pipelines and shared 1-hole Stitch structure
    hv = hv10240_of("unit_ws_task")
    lib.record_training_solve("t1", ("itl_color_map", ("panels_xor", "x")), hv)
    lib.record_training_solve("t2", ("itl_color_map", ("panels_and", "x")), hv)
    lib.record_training_solve("t3", ("itl_color_map", ("panels_or", "x")), hv)
    lib.record_training_solve("t4", ("itl_color_map", ("split_h_xor", "x")), hv)
    lib.record_training_solve("t5", ("crop_fg", ("transpose", "x")), hv)
    lib.record_training_solve("t6", ("crop_fg", ("transpose", "x")), hv)
    lib.record_training_solve("t7", ("crop_fg", ("transpose", "x")), hv)

    stats = lib.sleep_compress(min_support=2)
    assert stats["invented_macros"] >= 2
    assert stats["closed_macros"] >= 1
    assert stats["stitch_hole_macros"] >= 1
    assert stats["after_mdl_bits"] < stats["before_mdl_bits"]
    assert stats["compression_ratio"] < 1.0

    lib.freeze()
    assert lib.is_frozen is True
    with pytest.raises(RuntimeError):
        lib.record_training_solve("t_leak", ("flip_h", "x"), hv)
    with pytest.raises(RuntimeError):
        lib.sleep_compress()


def test_s20_offline_smoke_end_to_end_and_ablations(tmp_path: Path) -> None:
    res = run_s20_evaluation(reports_dir=tmp_path, offline_smoke=True, verbose=False)
    assert res["all_gates_passed"] is True, res["gates"]
    assert res["peak_tracemalloc_mb"] < 256.0
    assert res["wake_sleep_library"]["frozen"] is True
    assert res["wake_sleep_library"]["invented_macros"] >= 1
    assert res["evaluation_variants"]["full"]["pass_at_2_rate"] == 1.0
    assert res["evaluation_variants"]["full"]["pass_at_2_rate"] > res["evaluation_variants"]["flat_dsl_baseline"]["pass_at_2_rate"]
    assert res["evaluation_variants"]["full"]["mean_eclasses_merged"] > 0.0
    assert res["evaluation_variants"]["no_oe_egraph"]["mean_eclasses_merged"] == 0.0
    assert (tmp_path / "s20_summary.json").is_file()
    assert (tmp_path / "s20_research_report.md").is_file()
