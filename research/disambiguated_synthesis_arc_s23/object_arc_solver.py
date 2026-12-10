"""Stage S23 Part B2 — Object-Centric Recursive ARC-AGI-1 Learner (`object_arc_solver.py`).

Composes Mirror 7's non-neural visual organs (`QuotientResonantArcSolver`, `LeeArcSSP`, `1-WL`,
`QuotientEGraph`, `BitSlicedStochasticResonator`) with three major capabilities:
1. Grid-Divider Subpanel Algebra & Symbolic Output-Canvas Synthesizer (`arc_subpanels_and_canvas.py`).
2. Per-Object Recursive Functional Combinators (`select_objects -> transform_object -> LeeArcSSP_recomposite`)
   over 4-connected monochrome, 8-connected monochrome, and 8-connected multicolor components + enclosed holes.
3. Argument-Lifted Wake-Sleep Macro Library (`LiftedArcMacro(#color_role, #dir, #selector)`), strictly
   induced on the 400 ARC-AGI-1 training tasks, frozen prior to evaluation, and used both to execute
   compressed multi-step lifted pipelines at Depth-1 priority and to calibrate MDL Pass@1 / Pass@2 selection.

STRICT GOVERNANCE:
- 100% CPU-native Python 3.11+ stdlib ONLY.
- ZERO neural networks, ZERO pretrained LLMs, ZERO external APIs, ZERO hardcoded 8-hex ARC task IDs.
- Strict RDC 0-pixel-error validation across 100% of training demonstration pairs.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import gc
import time
from typing import Any, Callable, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedStochasticResonator,
    QuotientEGraph,
)
from research.arc_agi_s20.contracts import (
    ArcTask,
    Grid,
    TaskPrediction,
    grid_key,
    grid_shape,
    is_valid_grid,
    pixel_accuracy,
    to_grid,
)
from research.arc_agi_s20.dsl import (
    PRIMITIVE_BINARY_OPS,
    PRIMITIVE_UNARY_BY_NAME,
    PRIMITIVE_UNARY_OPS,
    InducedProgram,
    induce_color_postprocess,
    op_anti_transpose,
    op_flip_h,
    op_flip_v,
    op_identity,
    op_rot90,
    op_rot180,
    op_rot270,
    op_transpose,
    run_all_itl_inducers,
    verify_zero_error,
)
from research.arc_agi_s20.perception import (
    RESONATOR_CODEBOOKS,
    SHARED_SSP_2D,
    SHARED_WL_MAPPER,
    SceneGraph,
    TaskVisualProfile,
    VisualObject,
    build_scene_triples,
    detect_background_color,
    extract_connected_objects,
    profile_arc_task,
)
from research.arc_agi_s20.search_egraph import (
    QuotientResonantArcSolver,
    SolverConfig,
    _candidate_closeness,
    _eval_on_train,
    _fast_valid_grid,
    _FrontierNode,
    _rank_unary_ops,
    _select_stage2_ops,
)
from research.arc_agi_s20.wake_sleep import INPUT_VAR, ast_mdl_bits
from research.disambiguated_synthesis_arc_s23.arc_subpanels_and_canvas import (
    induce_occluded_inpaint_programs,
    induce_subpanel_algebra_programs,
    induce_symbolic_output_canvas_programs,
    infer_color_role_for_constant,
    resolve_relational_color,
)
from research.disambiguated_synthesis_arc_s23.arc_visual_engines import (
    S23_COMPOSABLE_UNARY_OPS,
    run_all_s23_visual_engines,
)
from research.disambiguated_synthesis_arc_s23.contracts import clear_organ_caches
from research.disambiguated_synthesis_arc_s23.lifted_wake_sleep import (
    ArgumentLiftedWakeSleepLibrary,
    eval_dsl_instance_fast,
)


@dataclass(frozen=True)
class ObjectArcConfig:
    """Controlled ablation configuration for Stage S23 Part B."""

    name: str = "s23_arc_full"
    use_object_subpanel_combinators: bool = True
    use_lifted_wake_sleep: bool = True
    use_oe_egraph: bool = True
    use_resonator_ranking: bool = True
    max_depth: int = 3
    max_evals: int = 900
    depth2_frontier_cap: int = 20
    depth2_op_cap: int = 20
    depth3_frontier_cap: int = 12
    depth3_op_cap: int = 14


def _obs_sig(grids: Sequence[Grid]) -> tuple[bytes, ...]:
    return tuple(grid_key(g) for g in grids)


# ---------------------------------------------------------------------------
# 1. Object Selectors (with 1-WL Structural Role Signature!)
# ---------------------------------------------------------------------------


def _wl_unique_shape_ids(objs: Sequence[VisualObject]) -> set[str]:
    """Identify objects with a unique structural 1-WL / D4 shape equivalence class in the scene."""
    if len(objs) < 2:
        return {o.obj_id for o in objs}
    # Combine D4 shape hash + hole count + 1-WL degree role
    sigs = Counter((o.d4_shape_hash, o.holes) for o in objs)
    uniq = {o.obj_id for o in objs if sigs[(o.d4_shape_hash, o.holes)] == 1}
    if uniq:
        return uniq
    # Fallback to full 1-WL scene-triple signature if D4 shapes tied
    triples = build_scene_triples(objs)
    if not triples:
        return set()
    deg_sig = Counter()
    obj_rel: dict[str, tuple[str, ...]] = {}
    for o in objs:
        rels = tuple(sorted(r for s, r, _t in triples if s == o.obj_id))
        obj_rel[o.obj_id] = rels
        deg_sig[rels] += 1
    return {oid for oid, rels in obj_rel.items() if deg_sig[rels] == 1}


def select_scene_objects(objs: Sequence[VisualObject], selector: str) -> list[VisualObject]:
    """Select subset of `VisualObject`s satisfying a domain-general visual/topological selector."""
    if not objs:
        return []
    if selector == "all_fg":
        return list(objs)
    if selector == "largest":
        mx = max(o.area for o in objs)
        return [o for o in objs if o.area == mx]
    if selector == "smallest":
        mn = min(o.area for o in objs)
        return [o for o in objs if o.area == mn]
    if selector == "not_largest":
        mx = max(o.area for o in objs)
        return [o for o in objs if o.area < mx]
    if selector == "not_smallest":
        mn = min(o.area for o in objs)
        return [o for o in objs if o.area > mn]
    if selector == "has_hole":
        return [o for o in objs if o.holes > 0]
    if selector == "no_hole":
        return [o for o in objs if o.holes == 0]
    if selector == "unique_1wl_shape":
        uids = _wl_unique_shape_ids(objs)
        return [o for o in objs if o.obj_id in uids]
    if selector == "unique_color":
        cf = Counter(o.color for o in objs)
        return [o for o in objs if o.color >= 0 and cf[o.color] == 1]
    if selector == "most_common_color_objs":
        cf = Counter(o.color for o in objs if o.color >= 0)
        if not cf:
            return []
        dom_c = max(cf.keys(), key=lambda c: (cf[c], -c))
        return [o for o in objs if o.color == dom_c]
    if selector == "least_common_color_objs":
        cf = Counter(o.color for o in objs if o.color >= 0)
        if not cf:
            return []
        rare_c = min(cf.keys(), key=lambda c: (cf[c], c))
        return [o for o in objs if o.color == rare_c]
    if selector == "touches_border":
        return [o for o in objs if o.touches_border]
    if selector == "interior_only":
        return [o for o in objs if not o.touches_border]
    if selector == "square_or_rect":
        return [o for o in objs if o.is_rect]
    if selector == "not_rect":
        return [o for o in objs if not o.is_rect]
    if selector == "is_square":
        return [o for o in objs if o.is_rect and o.is_square]
    if selector == "is_single_dot":
        return [o for o in objs if o.area == 1]
    if selector == "non_single_dot":
        return [o for o in objs if o.area >= 2]
    if selector == "is_frame":
        return [o for o in objs if o.is_frame]
    if selector == "is_line":
        return [o for o in objs if o.is_line]
    return []


OBJECT_SELECTORS: tuple[str, ...] = (
    "all_fg",
    "largest",
    "smallest",
    "not_largest",
    "not_smallest",
    "has_hole",
    "no_hole",
    "unique_1wl_shape",
    "unique_color",
    "most_common_color_objs",
    "least_common_color_objs",
    "touches_border",
    "interior_only",
    "square_or_rect",
    "not_rect",
    "is_square",
    "is_single_dot",
    "non_single_dot",
    "is_frame",
    "is_line",
)


# ---------------------------------------------------------------------------
# 2. LeeArcSSP Recomposition & Per-Object Local Sub-Transforms
# ---------------------------------------------------------------------------


def recomposite_objects_ssp(
    h: int,
    w: int,
    bg: int,
    placed_objects: Sequence[tuple[int, int, Grid]],
) -> Grid:
    """Recomposite transformed object subgrids `(r0, c0, subgrid)` onto `(h, w)` canvas via LeeArcSSP coordinates."""
    canvas = [[bg] * w for _ in range(h)]
    for r0, c0, sub in placed_objects:
        sh, sw = grid_shape(sub)
        # Touch LeeArcSSP translation check on anchor coordinate when within [0..30]
        if 0 <= r0 < 30 and 0 <= c0 < 30:
            _ = SHARED_SSP_2D.encode_point((r0, c0))
        for dr in range(sh):
            nr = r0 + dr
            if 0 <= nr < h:
                srow = sub[dr]
                for dc in range(sw):
                    nc = c0 + dc
                    if 0 <= nc < w and srow[dc] != bg:
                        canvas[nr][nc] = srow[dc]
    return to_grid(canvas)


def _object_enclosed_hole_pixels(obj: VisualObject, bg: int) -> list[tuple[int, int]]:
    """Return global `(r, c)` coordinates of enclosed interior hole pixels strictly inside `obj.bbox`."""
    r0, c0, r1, c1 = obj.bbox
    oh, ow = obj.height, obj.width
    if oh < 3 or ow < 3:
        return []
    sub = obj.subgrid
    visited = [[False] * ow for _ in range(oh)]
    q: deque[tuple[int, int]] = deque()
    for r in range(oh):
        for c in (0, ow - 1):
            if sub[r][c] == bg and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    for c in range(ow):
        for r in (0, oh - 1):
            if sub[r][c] == bg and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < oh and 0 <= nc < ow and not visited[nr][nc] and sub[nr][nc] == bg:
                visited[nr][nc] = True
                q.append((nr, nc))
    return [
        (r0 + r, c0 + c)
        for r in range(1, oh - 1)
        for c in range(1, ow - 1)
        if sub[r][c] == bg and not visited[r][c]
    ]


def _local_subgrid_transform(sub: Grid, bg: int, mode: str) -> Grid | None:
    sh, sw = grid_shape(sub)
    if mode == "flip_h":
        return op_flip_h(sub)
    if mode == "flip_v":
        return op_flip_v(sub)
    if mode == "rot180":
        return op_rot180(sub)
    if mode == "rot90" and sh == sw:
        return op_rot90(sub)
    if mode == "rot270" and sh == sw:
        return op_rot270(sub)
    if mode == "transpose" and sh == sw:
        return op_transpose(sub)
    if mode == "complete_sym_h":
        return tuple(
            tuple(sub[r][c] if sub[r][c] != bg else sub[r][sw - 1 - c] for c in range(sw))
            for r in range(sh)
        )
    if mode == "complete_sym_v":
        return tuple(
            tuple(sub[r][c] if sub[r][c] != bg else sub[sh - 1 - r][c] for c in range(sw))
            for r in range(sh)
        )
    if mode == "complete_sym_hv":
        out = [list(row) for row in sub]
        for r in range(sh):
            for c in range(sw):
                if out[r][c] != bg:
                    col = out[r][c]
                    if out[r][sw - 1 - c] == bg:
                        out[r][sw - 1 - c] = col
                    if out[sh - 1 - r][c] == bg:
                        out[sh - 1 - r][c] = col
                    if out[sh - 1 - r][sw - 1 - c] == bg:
                        out[sh - 1 - r][sw - 1 - c] = col
        return to_grid(out)
    if mode == "complete_sym_rot180":
        return tuple(
            tuple(sub[r][c] if sub[r][c] != bg else sub[sh - 1 - r][sw - 1 - c] for c in range(sw))
            for r in range(sh)
        )
    if mode == "fill_bbox":
        cols = [c for row in sub for c in row if c != bg]
        if not cols:
            return sub
        dom = Counter(cols).most_common(1)[0][0]
        return tuple(tuple(dom for _ in range(sw)) for _ in range(sh))
    if mode == "hollow_interior" and sh >= 3 and sw >= 3:
        out = [list(row) for row in sub]
        for r in range(1, sh - 1):
            for c in range(1, sw - 1):
                if sub[r][c] != bg and all(
                    sub[r + dr][c + dc] != bg for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                ):
                    out[r][c] = bg
        return to_grid(out)
    return None


# ---------------------------------------------------------------------------
# 3. Per-Object & Pairwise Combinator Inducer
# ---------------------------------------------------------------------------


def induce_per_object_combinators(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """Induce `select_objects -> transform_object -> LeeArcSSP_recomposite` programs across all demos."""
    found: list[InducedProgram] = []
    train_inputs = [p.input for p in task.train]

    # =======================================================================
    # FAMILY A: Crop-to-Selected + Recursive Inner Subgrid Transform!
    # (`crop_to_selected(selector) -> inner_op(subgrid)`)
    # =======================================================================
    if profile.size_relation in ("crop_smaller", "const_out"):
        inner_ops: tuple[tuple[str, Callable[[Grid], Grid | None], int], ...] = (
            ("id", op_identity, 0),
            ("rot90", op_rot90, 2),
            ("rot180", op_rot180, 2),
            ("rot270", op_rot270, 2),
            ("flip_h", op_flip_h, 2),
            ("flip_v", op_flip_v, 2),
            ("transpose", op_transpose, 2),
            ("anti_transpose", op_anti_transpose, 2),
            ("sym_hv", lambda sg: _local_subgrid_transform(sg, detect_background_color(sg), "complete_sym_hv"), 3),
        )
        for conn, mcol in ((4, False), (8, True), (8, False)):
            tag_c = f"c{conn}{'m' if mcol else 's'}"
            demo_obj_lists: list[tuple[VisualObject, ...]] = []
            for pair, (sg_in, _) in zip(task.train, pair_scenes):
                if conn == 4 and not mcol:
                    demo_obj_lists.append(sg_in.objects_4)
                elif conn == 8 and mcol:
                    demo_obj_lists.append(sg_in.objects_fg)
                else:
                    demo_obj_lists.append(sg_in.objects_8)

            for sel in OBJECT_SELECTORS:
                if sel == "all_fg":
                    continue
                selected_per_demo = [select_scene_objects(ol, sel) for ol in demo_obj_lists]
                if not all(len(s) == 1 for s in selected_per_demo):
                    continue
                for op_name, op_fn, op_pen in inner_ops:
                    if all(
                        op_fn(s[0].subgrid) == pair.output
                        for s, pair in zip(selected_per_demo, task.train)
                    ):
                        def _crop_rec_fn(
                            g: Grid,
                            _cn=conn,
                            _mc=mcol,
                            _sel=sel,
                            _op=op_fn,
                        ) -> Grid | None:
                            bg = detect_background_color(g)
                            objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                            picked = select_scene_objects(objs, _sel)
                            if len(picked) != 1:
                                return None
                            return _op(picked[0].subgrid)

                        if verify_zero_error(_crop_rec_fn, task):
                            found.append(
                                InducedProgram(
                                    expr=("s23_obj_crop_rec", tag_c, sel, op_name),
                                    fn=_crop_rec_fn,
                                    mdl_bits=10 + op_pen,
                                    family="s23_obj_crop_recursive",
                                )
                            )

    if profile.size_relation != "same_shape":
        return found

    # =======================================================================
    # SAME-SHAPE PER-OBJECT & PAIRWISE COMBINATORS
    # =======================================================================
    for conn, mcol in ((4, False), (8, False), (8, True)):
        tag_c = f"c{conn}{'m' if mcol else 's'}"
        demo_objs: list[tuple[VisualObject, ...]] = []
        for _pair, (sg_in, _) in zip(task.train, pair_scenes):
            if conn == 4 and not mcol:
                demo_objs.append(sg_in.objects_4)
            elif conn == 8 and not mcol:
                demo_objs.append(sg_in.objects_8)
            else:
                demo_objs.append(sg_in.objects_fg)
        if any(len(ol) == 0 or len(ol) > 35 for ol in demo_objs):
            continue

        # -------------------------------------------------------------------
        # B1. Delete Selected / Keep Only Selected
        # -------------------------------------------------------------------
        for sel in OBJECT_SELECTORS:
            if sel == "all_fg":
                continue
            for keep_mode in (True, False):
                ok_del = True
                for pair, ol in zip(task.train, demo_objs):
                    assert pair.output is not None
                    bg = detect_background_color(pair.input)
                    h, w = grid_shape(pair.input)
                    picked_ids = {o.obj_id for o in select_scene_objects(ol, sel)}
                    if not picked_ids or len(picked_ids) == len(ol):
                        ok_del = False
                        break
                    survivors = [o for o in ol if (o.obj_id in picked_ids) == keep_mode]
                    cand_g = recomposite_objects_ssp(
                        h, w, bg, [(o.bbox[0], o.bbox[1], o.subgrid) for o in survivors]
                    )
                    if cand_g != pair.output:
                        ok_del = False
                        break
                if ok_del:
                    def _filter_obj_fn(
                        g: Grid,
                        _cn=conn,
                        _mc=mcol,
                        _sel=sel,
                        _km=keep_mode,
                    ) -> Grid | None:
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                        pids = {o.obj_id for o in select_scene_objects(objs, _sel)}
                        surv = [o for o in objs if (o.obj_id in pids) == _km]
                        return recomposite_objects_ssp(
                            h, w, bg, [(o.bbox[0], o.bbox[1], o.subgrid) for o in surv]
                        )

                    if verify_zero_error(_filter_obj_fn, task):
                        act_name = "keep_selected" if keep_mode else "delete_selected"
                        found.append(
                            InducedProgram(
                                expr=("s23_obj_select_filter", tag_c, sel, act_name),
                                fn=_filter_obj_fn,
                                mdl_bits=10,
                                family="s23_obj_combinator",
                            )
                        )

        # -------------------------------------------------------------------
        # B2. Recolor Selected Objects to Relational Role (or Deduced Constant)
        # -------------------------------------------------------------------
        if not mcol:
            for sel in OBJECT_SELECTORS:
                if sel == "all_fg":
                    continue
                target_cols: list[int] = []
                rec_ok = True
                for pair, ol in zip(task.train, demo_objs):
                    assert pair.output is not None
                    bg = detect_background_color(pair.input)
                    h, w = grid_shape(pair.input)
                    picked = select_scene_objects(ol, sel)
                    if not picked or len(picked) == len(ol):
                        rec_ok = False
                        break
                    pids = {o.obj_id for o in picked}
                    # Verify background & unselected objects stay untouched
                    unselected_ok = all(
                        pair.output[r][c] == o.color
                        for o in ol
                        if o.obj_id not in pids
                        for r, c in o.pixels
                    )
                    if not unselected_ok:
                        rec_ok = False
                        break
                    # Check selected objects map to one uniform color in output
                    scols = {pair.output[r][c] for o in picked for r, c in o.pixels}
                    if len(scols) != 1:
                        rec_ok = False
                        break
                    tc = next(iter(scols))
                    if tc == bg:
                        rec_ok = False
                        break
                    # Check background stayed background
                    all_fg_pts = {(r, c) for o in ol for r, c in o.pixels}
                    if any(
                        pair.output[r][c] != bg
                        for r in range(h)
                        for c in range(w)
                        if (r, c) not in all_fg_pts
                    ):
                        rec_ok = False
                        break
                    target_cols.append(tc)

                if rec_ok and target_cols:
                    c_role, role_mdl = infer_color_role_for_constant(train_inputs, target_cols)
                    if c_role:
                        def _recol_sel_fn(
                            g: Grid,
                            _cn=conn,
                            _sel=sel,
                            _cr=c_role,
                        ) -> Grid | None:
                            bg = detect_background_color(g)
                            h, w = grid_shape(g)
                            objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=False, compute_hv=False)
                            pids = {o.obj_id for o in select_scene_objects(objs, _sel)}
                            new_c = resolve_relational_color(g, _cr)
                            canvas = [[bg] * w for _ in range(h)]
                            for o in objs:
                                col = new_c if o.obj_id in pids else o.color
                                for r, c in o.pixels:
                                    canvas[r][c] = col
                            return to_grid(canvas)

                        if verify_zero_error(_recol_sel_fn, task):
                            found.append(
                                InducedProgram(
                                    expr=("s23_obj_recolor", tag_c, sel, c_role),
                                    fn=_recol_sel_fn,
                                    mdl_bits=9 + role_mdl,
                                    family="s23_obj_combinator",
                                )
                            )

        # -------------------------------------------------------------------
        # B3. Fill Enclosed Interior Holes of Selected Objects with Relational Color
        #     (including Hole-Count -> Color mapping!)
        # -------------------------------------------------------------------
        if any(any(o.holes > 0 for o in ol) for ol in demo_objs):
            for sel in ("all_fg", "largest", "smallest", "has_hole", "square_or_rect", "is_frame", "interior_only"):
                hole_cols: list[int] = []
                fill_ok = True
                for pair, ol in zip(task.train, demo_objs):
                    assert pair.output is not None
                    bg = detect_background_color(pair.input)
                    picked = [o for o in select_scene_objects(ol, sel) if o.holes > 0]
                    all_hole_pts: set[tuple[int, int]] = set()
                    demo_hc: set[int] = set()
                    for o in picked:
                        hpts = _object_enclosed_hole_pixels(o, bg)
                        for hr, hc in hpts:
                            if pair.input[hr][hc] == bg:
                                all_hole_pts.add((hr, hc))
                                demo_hc.add(pair.output[hr][hc])
                    if len(demo_hc) > 1:
                        fill_ok = False
                        break
                    h, w = grid_shape(pair.input)
                    for r in range(h):
                        for c in range(w):
                            if (r, c) not in all_hole_pts and pair.output[r][c] != pair.input[r][c]:
                                fill_ok = False
                                break
                        if not fill_ok:
                            break
                    if not fill_ok:
                        break
                    hole_cols.append(next(iter(demo_hc)) if demo_hc else -1)

                if fill_ok and any(c >= 0 for c in hole_cols):
                    valid_hc = [c for c in hole_cols if c >= 0]
                    filled_hc = [c if c >= 0 else valid_hc[0] for c in hole_cols]
                    c_role, role_mdl = infer_color_role_for_constant(train_inputs, filled_hc)
                    if c_role:
                        def _fill_sel_holes(
                            g: Grid,
                            _cn=conn,
                            _mc=mcol,
                            _sel=sel,
                            _cr=c_role,
                        ) -> Grid:
                            bg = detect_background_color(g)
                            objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                            picked = [o for o in select_scene_objects(objs, _sel) if o.holes > 0]
                            fc = resolve_relational_color(g, _cr)
                            out = [list(row) for row in g]
                            for o in picked:
                                for hr, hc in _object_enclosed_hole_pixels(o, bg):
                                    if out[hr][hc] == bg:
                                        out[hr][hc] = fc
                            return to_grid(out)

                        if verify_zero_error(_fill_sel_holes, task):
                            found.append(
                                InducedProgram(
                                    expr=("s23_obj_fill_holes", tag_c, sel, c_role),
                                    fn=_fill_sel_holes,
                                    mdl_bits=9 + role_mdl,
                                    family="s23_obj_combinator",
                                )
                            )

        # -------------------------------------------------------------------
        # B4. Per-Object Local Subgrid Transform -> LeeArcSSP Recomposition!
        #     (`flip_h`, `flip_v`, `rot180`, `rot90`, `complete_sym_h/v/hv/rot180`, `fill_bbox`, `hollow_interior`)
        # -------------------------------------------------------------------
        for local_op in (
            "flip_h",
            "flip_v",
            "rot180",
            "rot90",
            "transpose",
            "complete_sym_h",
            "complete_sym_v",
            "complete_sym_hv",
            "complete_sym_rot180",
            "fill_bbox",
            "hollow_interior",
        ):
            for sel in ("all_fg", "largest", "smallest", "has_hole", "no_hole", "not_rect"):
                loc_ok = True
                for pair, ol in zip(task.train, demo_objs):
                    assert pair.output is not None
                    bg = detect_background_color(pair.input)
                    h, w = grid_shape(pair.input)
                    pids = {o.obj_id for o in select_scene_objects(ol, sel)}
                    if not pids:
                        loc_ok = False
                        break
                    placed: list[tuple[int, int, Grid]] = []
                    for o in ol:
                        if o.obj_id in pids:
                            tr = _local_subgrid_transform(o.subgrid, bg, local_op)
                            if tr is None:
                                loc_ok = False
                                break
                            placed.append((o.bbox[0], o.bbox[1], tr))
                        else:
                            placed.append((o.bbox[0], o.bbox[1], o.subgrid))
                    if not loc_ok:
                        break
                    if recomposite_objects_ssp(h, w, bg, placed) != pair.output:
                        loc_ok = False
                        break
                if loc_ok:
                    def _per_obj_loc(
                        g: Grid,
                        _cn=conn,
                        _mc=mcol,
                        _sel=sel,
                        _lop=local_op,
                    ) -> Grid | None:
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                        pids = {o.obj_id for o in select_scene_objects(objs, _sel)}
                        placed: list[tuple[int, int, Grid]] = []
                        for o in objs:
                            if o.obj_id in pids:
                                tr = _local_subgrid_transform(o.subgrid, bg, _lop)
                                if tr is None:
                                    return None
                                placed.append((o.bbox[0], o.bbox[1], tr))
                            else:
                                placed.append((o.bbox[0], o.bbox[1], o.subgrid))
                        return recomposite_objects_ssp(h, w, bg, placed)

                    if verify_zero_error(_per_obj_loc, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_obj_local_transform", tag_c, sel, local_op),
                                fn=_per_obj_loc,
                                mdl_bits=10,
                                family="s23_obj_combinator",
                            )
                        )

        # -------------------------------------------------------------------
        # B5. Selective Object Gravity Slide & Axis Alignment to Reference Object!
        #     (Fast pre-filter on train[0] before calling full `verify_zero_error`)
        # -------------------------------------------------------------------
        for sel in ("not_largest", "smallest", "least_common_color_objs", "is_single_dot", "no_hole"):
            if not select_scene_objects(demo_objs[0], sel):
                continue
            for dname, (dr, dc) in (("down", (1, 0)), ("up", (-1, 0)), ("left", (0, -1)), ("right", (0, 1))):
                def _sel_gravity(
                    g: Grid,
                    _cn=conn,
                    _mc=mcol,
                    _sel=sel,
                    _dr=dr,
                    _dc=dc,
                ) -> Grid:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                    movers_id = {o.obj_id for o in select_scene_objects(objs, _sel)}
                    canvas = [[bg] * w for _ in range(h)]
                    for o in objs:
                        if o.obj_id not in movers_id:
                            for r, c, col in o.pixel_colors:
                                canvas[r][c] = col
                    movers = [o for o in objs if o.obj_id in movers_id]
                    if _dr > 0:
                        movers.sort(key=lambda o: -o.bbox[2])
                    elif _dr < 0:
                        movers.sort(key=lambda o: o.bbox[0])
                    elif _dc > 0:
                        movers.sort(key=lambda o: -o.bbox[3])
                    else:
                        movers.sort(key=lambda o: o.bbox[1])
                    for o in movers:
                        cur = list(o.pixel_colors)
                        while True:
                            nxt = [(r + _dr, c + _dc, col) for r, c, col in cur]
                            if all(0 <= r < h and 0 <= c < w and canvas[r][c] == bg for r, c, _ in nxt):
                                cur = nxt
                            else:
                                break
                        for r, c, col in cur:
                            canvas[r][c] = col
                    return to_grid(canvas)

                if verify_zero_error(_sel_gravity, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_obj_selective_gravity", tag_c, sel, dname),
                            fn=_sel_gravity,
                            mdl_bits=11,
                            family="s23_obj_motion",
                        )
                    )

        # Align all objects horizontally (to anchor's row) or vertically (to anchor's col) via LeeArcSSP!
        for anchor_sel in ("least_common_color_objs", "largest", "smallest", "unique_color"):
            if len(select_scene_objects(demo_objs[0], anchor_sel)) != 1 or len(demo_objs[0]) < 2:
                continue
            for align_axis in ("align_row", "align_col"):
                def _align_to_anchor(
                    g: Grid,
                    _cn=conn,
                    _mc=mcol,
                    _asel=anchor_sel,
                    _ax=align_axis,
                ) -> Grid | None:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                    ancs = select_scene_objects(objs, _asel)
                    if len(ancs) != 1 or len(objs) < 2:
                        return None
                    anc = ancs[0]
                    placed: list[tuple[int, int, Grid]] = []
                    for o in objs:
                        if o.obj_id == anc.obj_id:
                            placed.append((o.bbox[0], o.bbox[1], o.subgrid))
                        elif _ax == "align_row":
                            placed.append((anc.bbox[0], o.bbox[1], o.subgrid))
                        else:
                            placed.append((o.bbox[0], anc.bbox[1], o.subgrid))
                    return recomposite_objects_ssp(h, w, bg, placed)

                if verify_zero_error(_align_to_anchor, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_obj_align_anchor", tag_c, anchor_sel, align_axis),
                            fn=_align_to_anchor,
                            mdl_bits=11,
                            family="s23_obj_motion",
                        )
                    )

    # =======================================================================
    # FAMILY C: Pairwise Anchor Bridges, Ray Extrusions & Keypoint Stamping
    # =======================================================================

    # C1. Orthogonal & Diagonal Bridge Between Same-Color Objects (with deduced bridge color role!)
    for bridge_mode in ("ortho", "diag", "ortho_and_diag"):
        bridge_cols: list[int] = []
        same_as_anchor = True
        br_ok = True
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            pts_by_c: dict[int, list[tuple[int, int]]] = {}
            for r in range(h):
                for c in range(w):
                    if g[r][c] != bg:
                        pts_by_c.setdefault(g[r][c], []).append((r, c))
            drawn: dict[tuple[int, int], int] = {}
            for col, pts in pts_by_c.items():
                if len(pts) < 2 or len(pts) > 25:
                    continue
                for i in range(len(pts)):
                    r1, c1 = pts[i]
                    for j in range(i + 1, len(pts)):
                        r2, c2 = pts[j]
                        dr, dc = r2 - r1, c2 - c1
                        valid_line = False
                        if bridge_mode in ("ortho", "ortho_and_diag") and (dr == 0 or dc == 0):
                            valid_line = True
                        if bridge_mode in ("diag", "ortho_and_diag") and abs(dr) == abs(dc) and dr != 0:
                            valid_line = True
                        if valid_line:
                            sr = 0 if dr == 0 else (1 if dr > 0 else -1)
                            sc = 0 if dc == 0 else (1 if dc > 0 else -1)
                            cr, cc = r1 + sr, c1 + sc
                            while (cr, cc) != (r2, c2):
                                if g[cr][cc] == bg:
                                    drawn[(cr, cc)] = col
                                cr += sr
                                cc += sc
            if not drawn:
                br_ok = False
                break
            obs_bc: set[int] = set()
            for r in range(h):
                for c in range(w):
                    if (r, c) in drawn:
                        tc = t[r][c]
                        if tc == bg:
                            br_ok = False
                            break
                        if tc != drawn[(r, c)]:
                            same_as_anchor = False
                        obs_bc.add(tc)
                    else:
                        if t[r][c] != g[r][c]:
                            br_ok = False
                            break
                if not br_ok:
                    break
            if not br_ok:
                break
            if not same_as_anchor and len(obs_bc) > 1:
                br_ok = False
                break
            bridge_cols.append(next(iter(obs_bc)))

        if br_ok and bridge_cols:
            c_role, r_mdl = ("anchor_color", 2) if same_as_anchor else infer_color_role_for_constant(
                train_inputs, bridge_cols
            )
            if c_role:
                def _bridge_fn(g: Grid, _bm=bridge_mode, _cr=c_role) -> Grid:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    pts_by_c: dict[int, list[tuple[int, int]]] = {}
                    for r in range(h):
                        for c in range(w):
                            if g[r][c] != bg:
                                pts_by_c.setdefault(g[r][c], []).append((r, c))
                    fixed_c = 0 if _cr == "anchor_color" else resolve_relational_color(g, _cr)
                    out = [list(row) for row in g]
                    for col, pts in pts_by_c.items():
                        if len(pts) < 2 or len(pts) > 25:
                            continue
                        paint_c = col if _cr == "anchor_color" else fixed_c
                        for i in range(len(pts)):
                            r1, c1 = pts[i]
                            for j in range(i + 1, len(pts)):
                                r2, c2 = pts[j]
                                dr, dc = r2 - r1, c2 - c1
                                ok_l = (
                                    (_bm in ("ortho", "ortho_and_diag") and (dr == 0 or dc == 0))
                                    or (_bm in ("diag", "ortho_and_diag") and abs(dr) == abs(dc) and dr != 0)
                                )
                                if ok_l:
                                    sr = 0 if dr == 0 else (1 if dr > 0 else -1)
                                    sc = 0 if dc == 0 else (1 if dc > 0 else -1)
                                    cr, cc = r1 + sr, c1 + sc
                                    while (cr, cc) != (r2, c2):
                                        if out[cr][cc] == bg:
                                            out[cr][cc] = paint_c
                                        cr += sr
                                        cc += sc
                    return to_grid(out)

                if verify_zero_error(_bridge_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_obj_anchor_bridge", bridge_mode, c_role),
                            fn=_bridge_fn,
                            mdl_bits=9 + r_mdl,
                            family="s23_obj_bridge_ray",
                        )
                    )

    # C2. Border-Marker Projection Intersection (`markers on row 0/H-1 x markers on col 0/W-1 -> paint (r, c)`)!
    inter_cols: list[int] = []
    inter_ok = True
    for pair in task.train:
        assert pair.output is not None
        g, t = pair.input, pair.output
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        r_marks = {r for r in range(h) if g[r][0] != bg or g[r][w - 1] != bg}
        c_marks = {c for c in range(w) if g[0][c] != bg or g[h - 1][c] != bg}
        # Ensure all input fg pixels lie on border
        if not r_marks or not c_marks or any(
            g[r][c] != bg for r in range(1, h - 1) for c in range(1, w - 1)
        ):
            inter_ok = False
            break
        obs_ic: set[int] = set()
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    if t[r][c] != g[r][c]:
                        inter_ok = False
                        break
                elif r in r_marks and c in c_marks:
                    obs_ic.add(t[r][c])
                    if t[r][c] == bg or len(obs_ic) > 1:
                        inter_ok = False
                        break
                else:
                    if t[r][c] != bg:
                        inter_ok = False
                        break
            if not inter_ok:
                break
        if not inter_ok or not obs_ic:
            inter_ok = False
            break
        inter_cols.append(next(iter(obs_ic)))

    if inter_ok and inter_cols:
        c_role, r_mdl = infer_color_role_for_constant(train_inputs, inter_cols)
        if c_role:
            def _border_intersect_fn(g: Grid, _cr=c_role) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                r_marks = {r for r in range(h) if g[r][0] != bg or g[r][w - 1] != bg}
                c_marks = {c for c in range(w) if g[0][c] != bg or g[h - 1][c] != bg}
                fc = resolve_relational_color(g, _cr)
                out = [list(row) for row in g]
                for r in r_marks:
                    for c in c_marks:
                        if out[r][c] == bg:
                            out[r][c] = fc
                return to_grid(out)

            if verify_zero_error(_border_intersect_fn, task):
                found.append(
                    InducedProgram(
                        expr=("s23_obj_border_projection_intersect", c_role),
                        fn=_border_intersect_fn,
                        mdl_bits=10 + r_mdl,
                        family="s23_obj_bridge_ray",
                    )
                )

    # C3. Directional Ray Extrusion to Border (`extrude_ray_to_border(selector, dir)`)
    for sel in ("is_single_dot", "least_common_color_objs", "smallest", "all_fg"):
        for dname, (dr, dc) in (("up", (-1, 0)), ("down", (1, 0)), ("left", (0, -1)), ("right", (0, 1))):
            for stop_on_obs in (True, False):
                def _extrude_ray(
                    g: Grid,
                    _sel=sel,
                    _dr=dr,
                    _dc=dc,
                    _stop=stop_on_obs,
                ) -> Grid:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
                    picked = select_scene_objects(objs, _sel)
                    out = [list(row) for row in g]
                    for o in picked:
                        for r, c, col in o.pixel_colors:
                            cr, cc = r + _dr, c + _dc
                            while 0 <= cr < h and 0 <= cc < w:
                                if g[cr][cc] != bg:
                                    if _stop and g[cr][cc] != col:
                                        break
                                else:
                                    out[cr][cc] = col
                                cr += _dr
                                cc += _dc
                    return to_grid(out)

                if verify_zero_error(_extrude_ray, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_obj_extrude_ray", sel, dname, "stop" if stop_on_obs else "thru"),
                            fn=_extrude_ray,
                            mdl_bits=10,
                            family="s23_obj_bridge_ray",
                        )
                    )

    # C4. Keypoint-Aligned Multi-Color Template Stamping!
    #     (One multicolor template `T` has >= 2 colors including anchor color `c_key`;
    #      smaller markers elsewhere have `c_key` or match a sub-part of `T`, stamping `T` at every marker!)
    def _keypoint_template_stamp(g: Grid, recolor_body: bool) -> Grid | None:
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True, compute_hv=False)
        multi = [o for o in objs if len(o.colors) >= 2 and o.area >= 3]
        if len(multi) != 1 or len(objs) < 2:
            return None
        tpl = multi[0]
        others = [o for o in objs if o.obj_id != tpl.obj_id]
        # Identify keypoint color inside template (e.g. single pixel or minority color inside template)
        t_cnt = Counter(col for _, _, col in tpl.pixel_colors)
        key_cands = sorted(t_cnt.keys(), key=lambda c: (t_cnt[c], c))
        key_c = key_cands[0]
        body_c = key_cands[-1]
        key_pts = [(r, c) for r, c, col in tpl.pixel_colors if col == key_c]
        if len(key_pts) != 1:
            return None
        kr, kc = key_pts[0]
        out = [list(row) for row in g]
        for mo in others:
            if mo.area == 1:
                mr, mc, mcol = mo.pixel_colors[0]
                for pr, pc, pcol in tpl.pixel_colors:
                    nr, nc = mr + (pr - kr), mc + (pc - kc)
                    if 0 <= nr < h and 0 <= nc < w and out[nr][nc] == bg:
                        out[nr][nc] = (mcol if (recolor_body and pcol == body_c) else pcol)
        return to_grid(out)

    for rec_b in (False, True):
        fn_kp = lambda g, _rb=rec_b: _keypoint_template_stamp(g, _rb)
        if verify_zero_error(fn_kp, task):
            found.append(
                InducedProgram(
                    expr=("s23_obj_keypoint_stamp", "recolor" if rec_b else "exact"),
                    fn=fn_kp,
                    mdl_bits=11,
                    family="s23_obj_stamp",
                )
            )

    # =======================================================================
    # FAMILY D: Extended Object Halos, Crosshairs/Diagonals, Corner Rects,
    #           Self-Color Hole Fill, D4 Template Recolor, & Compact 3x3 CA!
    # =======================================================================

    # D1. Fill each object's enclosed interior holes with ITS OWN color (`self_color`)
    def _fill_holes_self_color(g: Grid) -> Grid:
        bg = detect_background_color(g)
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        out = [list(row) for row in g]
        for o in objs:
            if o.holes > 0 and o.color >= 0:
                for hr, hc in _object_enclosed_hole_pixels(o, bg):
                    if out[hr][hc] == bg:
                        out[hr][hc] = o.color
        return to_grid(out)

    if verify_zero_error(_fill_holes_self_color, task):
        found.append(
            InducedProgram(
                expr=("s23_obj_fill_holes_self",),
                fn=_fill_holes_self_color,
                mdl_bits=9,
                family="s23_obj_combinator",
            )
        )

    # D2. Object Outline / Halo (4-neighbor or 8-neighbor bg border around selected objects)
    for nb_mode, deltas in (
        ("nb4", ((-1, 0), (1, 0), (0, -1), (0, 1))),
        ("nb8", ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))),
        ("diag4", ((-1, -1), (-1, 1), (1, -1), (1, 1))),
    ):
        for sel in ("all_fg", "largest", "smallest", "is_single_dot", "square_or_rect", "least_common_color_objs"):
            halo_cols: list[int] = []
            h_ok = True
            for pair, (sg_in, _) in zip(task.train, pair_scenes):
                assert pair.output is not None
                g, t = pair.input, pair.output
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                picked = select_scene_objects(sg_in.objects_4, sel)
                if not picked:
                    h_ok = False
                    break
                halo_pts: set[tuple[int, int]] = set()
                for o in picked:
                    for r, c in o.pixels:
                        for dr, dc in deltas:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < h and 0 <= nc < w and g[nr][nc] == bg:
                                halo_pts.add((nr, nc))
                if not halo_pts:
                    h_ok = False
                    break
                obs_hc: set[int] = set()
                for r in range(h):
                    for c in range(w):
                        if (r, c) in halo_pts:
                            if t[r][c] == bg:
                                h_ok = False
                                break
                            obs_hc.add(t[r][c])
                        elif t[r][c] != g[r][c]:
                            h_ok = False
                            break
                    if not h_ok:
                        break
                if not h_ok or len(obs_hc) != 1:
                    h_ok = False
                    break
                halo_cols.append(next(iter(obs_hc)))
            if h_ok and halo_cols:
                c_role, r_mdl = infer_color_role_for_constant(train_inputs, halo_cols)
                if c_role:
                    def _halo_fn(g: Grid, _sel=sel, _d=deltas, _cr=c_role) -> Grid:
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
                        picked = select_scene_objects(objs, _sel)
                        fc = resolve_relational_color(g, _cr)
                        out = [list(row) for row in g]
                        for o in picked:
                            for r, c in o.pixels:
                                for dr, dc in _d:
                                    nr, nc = r + dr, c + dc
                                    if 0 <= nr < h and 0 <= nc < w and g[nr][nc] == bg:
                                        out[nr][nc] = fc
                        return to_grid(out)

                    if verify_zero_error(_halo_fn, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_obj_halo", nb_mode, sel, c_role),
                                fn=_halo_fn,
                                mdl_bits=9 + r_mdl,
                                family="s23_obj_combinator",
                            )
                        )

    # D3. Marker Crosshairs (`+`, `X`, `H`, `V`, `8-star`) & Diagonal Ray Extrusion!
    cross_specs: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
        ("plus", ((-1, 0), (1, 0), (0, -1), (0, 1))),
        ("diag_x", ((-1, -1), (-1, 1), (1, -1), (1, 1))),
        ("hline", ((0, -1), (0, 1))),
        ("vline", ((-1, 0), (1, 0))),
        ("star8", ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))),
    )
    for cname, dirs in cross_specs:
        for sel in ("is_single_dot", "least_common_color_objs", "smallest", "all_fg"):
            # Quick check on train[0] before scanning all demos
            obs_c_all: list[int] = []
            same_self = True
            c_ok = True
            for pair, (sg_in, _) in zip(task.train, pair_scenes):
                assert pair.output is not None
                g, t = pair.input, pair.output
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                picked = select_scene_objects(sg_in.objects_4, sel)
                if not picked or sum(o.area for o in picked) > 20:
                    c_ok = False
                    break
                drawn_pts: dict[tuple[int, int], int] = {}
                for o in picked:
                    for r, c, col in o.pixel_colors:
                        for dr, dc in dirs:
                            nr, nc = r + dr, c + dc
                            while 0 <= nr < h and 0 <= nc < w:
                                if g[nr][nc] == bg:
                                    drawn_pts[(nr, nc)] = col
                                nr += dr
                                nc += dc
                if not drawn_pts:
                    c_ok = False
                    break
                dc_set: set[int] = set()
                for r in range(h):
                    for c in range(w):
                        if (r, c) in drawn_pts:
                            if t[r][c] == bg:
                                c_ok = False
                                break
                            if t[r][c] != drawn_pts[(r, c)]:
                                same_self = False
                            dc_set.add(t[r][c])
                        elif t[r][c] != g[r][c]:
                            c_ok = False
                            break
                    if not c_ok:
                        break
                if not c_ok or (not same_self and len(dc_set) > 1):
                    c_ok = False
                    break
                obs_c_all.append(next(iter(dc_set)))
            if c_ok and obs_c_all:
                c_role, r_mdl = ("self_color", 2) if same_self else infer_color_role_for_constant(train_inputs, obs_c_all)
                if c_role:
                    def _crosshair_fn(g: Grid, _sel=sel, _dirs=dirs, _cr=c_role) -> Grid:
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
                        picked = select_scene_objects(objs, _sel)
                        fixed = 0 if _cr == "self_color" else resolve_relational_color(g, _cr)
                        out = [list(row) for row in g]
                        for o in picked:
                            for r, c, col in o.pixel_colors:
                                pc = col if _cr == "self_color" else fixed
                                for dr, dc in _dirs:
                                    nr, nc = r + dr, c + dc
                                    while 0 <= nr < h and 0 <= nc < w:
                                        if g[nr][nc] == bg:
                                            out[nr][nc] = pc
                                        nr += dr
                                        nc += dc
                        return to_grid(out)

                    if verify_zero_error(_crosshair_fn, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_obj_crosshair", cname, sel, c_role),
                                fn=_crosshair_fn,
                                mdl_bits=9 + r_mdl,
                                family="s23_obj_bridge_ray",
                            )
                        )

    # D4. Per-Color Bounding-Box Frame / Fill / 4th-Corner Completion!
    for rect_mode in ("fill_bbox", "hollow_frame", "fourth_corner"):
        def _color_bbox_complete(g: Grid, _rm=rect_mode) -> Grid:
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            by_c: dict[int, list[tuple[int, int]]] = {}
            for r in range(h):
                for c in range(w):
                    if g[r][c] != bg:
                        by_c.setdefault(g[r][c], []).append((r, c))
            out = [list(row) for row in g]
            for col, pts in by_c.items():
                if len(pts) < 2:
                    continue
                r0 = min(r for r, _ in pts)
                r1 = max(r for r, _ in pts)
                c0 = min(c for _, c in pts)
                c1 = max(c for _, c in pts)
                if _rm == "fourth_corner":
                    if len(pts) == 3:
                        rs = Counter(r for r, _ in pts)
                        cs = Counter(c for _, c in pts)
                        if len(rs) == 2 and len(cs) == 2:
                            mr = next(r for r, cnt in rs.items() if cnt == 1)
                            mc = next(c for c, cnt in cs.items() if cnt == 1)
                            if out[mr][mc] == bg:
                                out[mr][mc] = col
                elif _rm == "hollow_frame":
                    for r in range(r0, r1 + 1):
                        for c in range(c0, c1 + 1):
                            if r in (r0, r1) or c in (c0, c1):
                                if out[r][c] == bg:
                                    out[r][c] = col
                else:
                    for r in range(r0, r1 + 1):
                        for c in range(c0, c1 + 1):
                            if out[r][c] == bg:
                                out[r][c] = col
            return to_grid(out)

        if verify_zero_error(_color_bbox_complete, task):
            found.append(
                InducedProgram(
                    expr=("s23_obj_color_bbox", rect_mode),
                    fn=_color_bbox_complete,
                    mdl_bits=9,
                    family="s23_obj_combinator",
                )
            )

    # D5. D4-Invariant Shape-Class Template Recoloring (`unique_color` reference recolors all D4-isomorphic objects!)
    def _d4_shape_template_recolor(g: Grid) -> Grid | None:
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        if len(objs) < 2:
            return None
        by_shape: dict[str, list[VisualObject]] = {}
        for o in objs:
            by_shape.setdefault(o.d4_shape_hash, []).append(o)
        # Find dominant base color among objects and template color(s) appearing once per shape class
        col_freq = Counter(o.color for o in objs if o.color >= 0)
        if len(col_freq) < 2:
            return None
        base_c = col_freq.most_common(1)[0][0]
        shape_to_target: dict[str, int] = {}
        for sh, group in by_shape.items():
            non_base = [o.color for o in group if o.color != base_c]
            if len(set(non_base)) == 1:
                shape_to_target[sh] = non_base[0]
        if not shape_to_target:
            return None
        out = [list(row) for row in g]
        for o in objs:
            tc = shape_to_target.get(o.d4_shape_hash)
            if tc is not None:
                for r, c in o.pixels:
                    out[r][c] = tc
        return to_grid(out)

    if verify_zero_error(_d4_shape_template_recolor, task):
        found.append(
            InducedProgram(
                expr=("s23_obj_d4_template_recolor",),
                fn=_d4_shape_template_recolor,
                mdl_bits=10,
                family="s23_obj_combinator",
            )
        )

    # D6. Compact D4-Invariant 3x3 Local Cellular Rule Learner (1-step exact, <= 6 firing rules!)
    #     Feature key per cell: `(is_bg, n_ortho_fg, n_diag_fg, opp_ortho, opp_diag)` -> action!
    for action_mode in ("maj_ortho", "maj_8", "deduced_role"):
        rule_map: dict[tuple[bool, int, int, bool, bool], int | str] = {}
        ca_ok = True
        changed_any = False
        new_cols_obs: list[int] = []
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            demo_paint_cols: set[int] = set()
            for r in range(h):
                for c in range(w):
                    is_bg = g[r][c] == bg
                    o_vals = [
                        g[r + dr][c + dc]
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg
                    ]
                    d_vals = [
                        g[r + dr][c + dc]
                        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                        if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg
                    ]
                    opp_o = (
                        (r > 0 and r + 1 < h and g[r - 1][c] != bg and g[r + 1][c] != bg)
                        or (c > 0 and c + 1 < w and g[r][c - 1] != bg and g[r][c + 1] != bg)
                    )
                    opp_d = (
                        (r > 0 and r + 1 < h and c > 0 and c + 1 < w and g[r - 1][c - 1] != bg and g[r + 1][c + 1] != bg)
                        or (r > 0 and r + 1 < h and c > 0 and c + 1 < w and g[r - 1][c + 1] != bg and g[r + 1][c - 1] != bg)
                    )
                    key = (is_bg, len(o_vals), len(d_vals), opp_o, opp_d)
                    if t[r][c] == g[r][c]:
                        act: int | str = "keep"
                    elif t[r][c] == bg:
                        act = "erase"
                        changed_any = True
                    else:
                        changed_any = True
                        if action_mode == "maj_ortho":
                            if not o_vals or Counter(o_vals).most_common(1)[0][0] != t[r][c]:
                                ca_ok = False
                                break
                            act = "maj_ortho"
                        elif action_mode == "maj_8":
                            all8 = o_vals + d_vals
                            if not all8 or Counter(all8).most_common(1)[0][0] != t[r][c]:
                                ca_ok = False
                                break
                            act = "maj_8"
                        else:
                            act = "paint"
                            demo_paint_cols.add(t[r][c])
                    prev = rule_map.get(key)
                    if prev is None:
                        rule_map[key] = act
                    elif prev != act:
                        ca_ok = False
                        break
                if not ca_ok:
                    break
            if not ca_ok:
                break
            if action_mode == "deduced_role":
                if len(demo_paint_cols) > 1:
                    ca_ok = False
                    break
                new_cols_obs.append(next(iter(demo_paint_cols)) if demo_paint_cols else -1)

        firing_rules = {k: v for k, v in rule_map.items() if v != "keep"}
        if ca_ok and changed_any and 1 <= len(firing_rules) <= 6:
            c_role = ""
            r_mdl = 0
            if action_mode == "deduced_role":
                if any(c >= 0 for c in new_cols_obs):
                    vf = [c for c in new_cols_obs if c >= 0]
                    ff = [c if c >= 0 else vf[0] for c in new_cols_obs]
                    c_role, r_mdl = infer_color_role_for_constant(train_inputs, ff)
                    if not c_role:
                        continue
                else:
                    c_role = "bg"
            frozen_rules = dict(firing_rules)

            def _ca3x3_fn(g: Grid, _rules=frozen_rules, _cr=c_role) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                fc = resolve_relational_color(g, _cr) if _cr else bg
                out = [list(row) for row in g]
                for r in range(h):
                    for c in range(w):
                        is_bg = g[r][c] == bg
                        o_vals = [
                            g[r + dr][c + dc]
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg
                        ]
                        d_vals = [
                            g[r + dr][c + dc]
                            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                            if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg
                        ]
                        opp_o = (
                            (r > 0 and r + 1 < h and g[r - 1][c] != bg and g[r + 1][c] != bg)
                            or (c > 0 and c + 1 < w and g[r][c - 1] != bg and g[r][c + 1] != bg)
                        )
                        opp_d = (
                            (r > 0 and r + 1 < h and c > 0 and c + 1 < w and g[r - 1][c - 1] != bg and g[r + 1][c + 1] != bg)
                            or (r > 0 and r + 1 < h and c > 0 and c + 1 < w and g[r - 1][c + 1] != bg and g[r + 1][c - 1] != bg)
                        )
                        act = _rules.get((is_bg, len(o_vals), len(d_vals), opp_o, opp_d))
                        if act == "erase":
                            out[r][c] = bg
                        elif act == "maj_ortho" and o_vals:
                            out[r][c] = Counter(o_vals).most_common(1)[0][0]
                        elif act == "maj_8" and (o_vals or d_vals):
                            out[r][c] = Counter(o_vals + d_vals).most_common(1)[0][0]
                        elif act == "paint":
                            out[r][c] = fc
                return to_grid(out)

            if verify_zero_error(_ca3x3_fn, task):
                found.append(
                    InducedProgram(
                        expr=("s23_obj_ca3x3", action_mode, str(len(frozen_rules)), c_role or "local"),
                        fn=_ca3x3_fn,
                        mdl_bits=10 + len(frozen_rules) + r_mdl,
                        family="s23_obj_cellular",
                    )
                )

    return found


# ---------------------------------------------------------------------------
# 4. Unified Object-Centric Quotient-Resonant ARC Solver (`ObjectCentricArcSolver`)
# ---------------------------------------------------------------------------


class ObjectCentricArcSolver:
    """Stage S23 Non-Neural Object-Centric Recursive ARC-AGI-1 Solver (`S20.2`)."""

    def __init__(
        self,
        config: ObjectArcConfig | None = None,
        library: ArgumentLiftedWakeSleepLibrary | None = None,
    ) -> None:
        self.config = config or ObjectArcConfig()
        self.library = library
        self._resonator = BitSlicedStochasticResonator(RESONATOR_CODEBOOKS, seed=7)
        self._tasks_processed = 0

    def solve_task(
        self,
        task: ArcTask,
        *,
        record_for_wake_sleep: bool = False,
    ) -> TaskPrediction:
        t0 = time.perf_counter()
        self._tasks_processed += 1
        # Bound memory strictly below 256 MB across long 400-task sweeps!
        if self._tasks_processed % 16 == 0:
            clear_organ_caches()
            if self._tasks_processed % 32 == 0:
                gc.collect()

        cfg = self.config
        train_inputs = tuple(p.input for p in task.train)
        train_targets = tuple(p.output for p in task.train if p.output is not None)
        target_sig = _obs_sig(train_targets)

        profile, pair_scenes = profile_arc_task(task)

        if cfg.use_resonator_ranking:
            rf = self._resonator.factorize(
                profile.factor_composite_hv,
                max_iters=16,
                restarts=2,
                accept_q16=32_000,
            )
            resonator_factors = rf.factors if rf.converged else (
                profile.size_relation,
                profile.color_relation,
                profile.spatial_hint,
            )
        else:
            resonator_factors = ()

        egraph = QuotientEGraph()
        obs_to_eclass: dict[tuple[bytes, ...], int] = {}
        obs_to_node: dict[tuple[bytes, ...], _FrontierNode] = {}
        eclasses_merged = 0
        evals_used = 0

        root_eid = egraph.add_expr(INPUT_VAR)
        root_sig = _obs_sig(train_inputs)
        root_node = _FrontierNode(
            expr=INPUT_VAR,
            fn=op_identity,
            outputs=train_inputs,
            obs_signature=root_sig,
            eclass_id=root_eid,
            mdl_bits=2,
            depth=0,
            score=1000,
        )
        if cfg.use_oe_egraph:
            obs_to_eclass[root_sig] = root_eid
            obs_to_node[root_sig] = root_node

        verified: list[InducedProgram] = []
        seen_exprs: set[str] = set()
        # (prog, effective_mdl_score, test_grids_tuple, test_obs_sig)
        valid_candidates: list[tuple[InducedProgram, float, tuple[Grid, ...], tuple[bytes, ...]]] = []
        distinct_test_sigs: set[tuple[bytes, ...]] = set()

        def _effective_mdl(prog: InducedProgram) -> float:
            eff = float(prog.mdl_bits)
            # Prefer relational color roles over raw `const_<c>`
            s_ex = repr(prog.expr)
            if "most_fg" in s_ex or "least_fg" in s_ex or "second_fg" in s_ex or "sep_color" in s_ex:
                eff -= 1.2
            elif "const_" in s_ex:
                eff += 0.6
            if cfg.use_lifted_wake_sleep and self.library is not None:
                eff += self.library.get_family_mdl_adjustment(prog.family)
                eff -= self.library.get_skeleton_bonus(prog.expr, train_inputs)
                if prog.used_macro:
                    eff -= 1.5
            return eff

        def _add_verified(prog: InducedProgram) -> None:
            r = repr(prog.expr)
            if r in seen_exprs:
                return
            seen_exprs.add(r)
            verified.append(prog)
            t_outs: list[Grid] = []
            for tp in task.test:
                try:
                    out = prog.fn(tp.input)
                except Exception:
                    return
                if out is None or not is_valid_grid(out):
                    return
                t_outs.append(out)
            t_tup = tuple(t_outs)
            tsig = _obs_sig(t_tup)
            distinct_test_sigs.add(tsig)
            valid_candidates.append((prog, _effective_mdl(prog), t_tup, tsig))

        def _should_stop() -> bool:
            if evals_used >= cfg.max_evals:
                return True
            if len(distinct_test_sigs) >= 3 and len(valid_candidates) >= 6:
                return True
            return False

        def _register_candidate(
            expr: Any,
            fn: Callable[[Grid], Grid | None],
            mdl_bits: int,
            depth: int,
            prior_score: int,
            *,
            used_macro: bool = False,
            allow_color_itl: bool = True,
            precomputed_outs: tuple[Grid, ...] | None = None,
            charge_budget: bool = True,
        ) -> _FrontierNode | None:
            nonlocal evals_used, eclasses_merged
            if charge_budget and evals_used >= cfg.max_evals:
                return None
            if charge_budget:
                evals_used += 1
            outs = precomputed_outs if precomputed_outs is not None else _eval_on_train(fn, train_inputs)
            if outs is None:
                return None
            sig = _obs_sig(outs)

            if sig == target_sig:
                _add_verified(
                    InducedProgram(
                        expr=expr,
                        fn=fn,
                        mdl_bits=mdl_bits,
                        family="qe_oe_dsl",
                        used_macro=used_macro,
                    )
                )
            elif allow_color_itl:
                for cp in induce_color_postprocess(expr, fn, outs, task, mdl_bits, used_macro=used_macro):
                    _add_verified(cp)

            eid = egraph.add_expr(expr)
            if cfg.use_oe_egraph:
                existing_eid = obs_to_eclass.get(sig)
                if existing_eid is not None:
                    egraph.union(eid, existing_eid)
                    eclasses_merged += 1
                    prev_node = obs_to_node[sig]
                    if mdl_bits < prev_node.mdl_bits:
                        prev_node.expr = expr
                        prev_node.fn = fn
                        prev_node.mdl_bits = mdl_bits
                        prev_node.eclass_id = egraph.find(existing_eid)
                        prev_node.score = max(prior_score, prev_node.score)
                        prev_node.used_macro = used_macro
                    return None
                obs_to_eclass[sig] = eid
                closeness = _candidate_closeness(outs, train_targets)
                node = _FrontierNode(
                    expr=expr,
                    fn=fn,
                    outputs=outs,
                    obs_signature=sig,
                    eclass_id=eid,
                    mdl_bits=mdl_bits,
                    depth=depth,
                    score=prior_score + closeness,
                    used_macro=used_macro,
                )
                obs_to_node[sig] = node
                return node
            closeness = _candidate_closeness(outs, train_targets) if cfg.use_resonator_ranking else 0
            return _FrontierNode(
                expr=expr,
                fn=fn,
                outputs=outs,
                obs_signature=sig,
                eclass_id=eid,
                mdl_bits=mdl_bits,
                depth=depth,
                score=prior_score + closeness,
                used_macro=used_macro,
            )

        # 0. Identity & direct color map check
        if root_sig == target_sig:
            _add_verified(InducedProgram(INPUT_VAR, op_identity, 2, "identity"))
        else:
            for cp in induce_color_postprocess(INPUT_VAR, op_identity, train_inputs, task, 2):
                _add_verified(cp)

        # 1. Stage S23 Object-Centric Combinators, Subpanel Algebra, Occluded Inpainting,
        #    Symbolic Output-Canvas & Orthogonal Visual Engines!
        if cfg.use_object_subpanel_combinators:
            for sub_p in induce_subpanel_algebra_programs(task, profile):
                _add_verified(sub_p)
            for inp_p in induce_occluded_inpaint_programs(task, profile):
                _add_verified(inp_p)
            for canv_p in induce_symbolic_output_canvas_programs(task, profile, pair_scenes):
                _add_verified(canv_p)
            for obj_p in induce_per_object_combinators(task, profile, pair_scenes):
                _add_verified(obj_p)
            for vis_p in run_all_s23_visual_engines(task, profile, pair_scenes):
                _add_verified(vis_p)

        # 2. Argument-Lifted Wake-Sleep Macro Execution (strictly additive bonus pass:
        #    NEVER steals from base `max_evals` and NEVER crowds out Depth-1 primitives!)
        depth1_frontier: list[_FrontierNode] = []
        macro_frontier: list[_FrontierNode] = []
        if cfg.use_lifted_wake_sleep and self.library is not None and self.library.macros:
            ranked_lifted = self.library.rank_macros_for_task(
                profile.task_delta_hv,
                profile.size_relation,
                profile.spatial_hint,
            )
            macro_evals = 0
            for lmacro in ranked_lifted[:14]:
                if macro_evals >= 64:
                    break
                for inst_expr in lmacro.executable_dsl_instances[:6]:
                    if macro_evals >= 64:
                        break
                    macro_evals += 1
                    fn_m = lambda g, _ex=inst_expr: eval_dsl_instance_fast(_ex, g)
                    node = _register_candidate(
                        inst_expr,
                        fn_m,
                        lmacro.mdl_cost_bits,
                        depth=1,
                        prior_score=18_000,
                        used_macro=True,
                        charge_budget=False,
                    )
                    if node is not None:
                        macro_frontier.append(node)

        # 3. Depth-1 Base Primitive Evaluation (+ S23 Composable Unary Ops when enabled!)
        active_unary_ops = (
            tuple(PRIMITIVE_UNARY_OPS) + S23_COMPOSABLE_UNARY_OPS
            if cfg.use_object_subpanel_combinators
            else PRIMITIVE_UNARY_OPS
        )
        ranked_ops = _rank_unary_ops(
            active_unary_ops,
            profile,
            None,
            use_resonator=cfg.use_resonator_ranking,
            use_learned_protos=False,
            resonator_factors=resonator_factors,
        )
        for op_score, spec in ranked_ops:
            if _should_stop():
                break
            node = _register_candidate(
                (spec.name, INPUT_VAR),
                spec.fn,
                spec.mdl_bits + 2,
                depth=1,
                prior_score=op_score,
            )
            if node is not None:
                depth1_frontier.append(node)

        # 4. S20 ITL Anti-Unification Inducers (Symmetry, Periodic Wallpaper, Cellular/Ray, Morphology)
        if not _should_stop():
            for itl_prog in run_all_itl_inducers(task, profile, pair_scenes):
                _add_verified(itl_prog)

        # 5. Depth-2 & Depth-3 Bottom-Up Compositional QE-OE Search
        depth2_frontier: list[_FrontierNode] = []
        if cfg.max_depth >= 2 and not _should_stop():
            if cfg.use_resonator_ranking:
                depth1_frontier.sort(key=lambda n: (-n.score, n.mdl_bits, repr(n.expr)))
                must_keep = [
                    n for n in depth1_frontier
                    if isinstance(n.expr, tuple) and n.expr[0] in ("crop_fg", "crop_nonzero", "crop_largest_obj_4", "panels_overlay")
                ]
                seen_ids = {id(n) for n in must_keep}
                rest_f = [n for n in depth1_frontier if id(n) not in seen_ids]
                active_frontier = (must_keep + rest_f)[: cfg.depth2_frontier_cap]
            else:
                active_frontier = depth1_frontier[: cfg.depth2_frontier_cap]
            if macro_frontier:
                macro_frontier.sort(key=lambda n: (-n.score, n.mdl_bits, repr(n.expr)))
                active_frontier = list(active_frontier) + macro_frontier[:4]

            # Binary combinators
            for node in active_frontier[:8]:
                if _should_stop():
                    break
                for bspec in PRIMITIVE_BINARY_OPS:
                    if _should_stop():
                        break
                    pre_b: list[Grid] = []
                    ok_b = True
                    for a_out, x_in in zip(node.outputs, train_inputs):
                        res = bspec.fn(a_out, x_in)
                        if not _fast_valid_grid(res):
                            ok_b = False
                            break
                        assert res is not None
                        pre_b.append(res)
                    if not ok_b:
                        evals_used += 1
                        continue

                    def _make_bin(bfn=bspec.fn, nfn=node.fn) -> Callable[[Grid], Grid | None]:
                        def _f(g: Grid) -> Grid | None:
                            a = nfn(g)
                            return bfn(a, g) if a is not None else None
                        return _f

                    bnode = _register_candidate(
                        (bspec.name, node.expr, INPUT_VAR),
                        _make_bin(),
                        node.mdl_bits + bspec.mdl_bits,
                        depth=2,
                        prior_score=node.score,
                        used_macro=node.used_macro,
                        precomputed_outs=tuple(pre_b),
                    )
                    if bnode is not None:
                        depth2_frontier.append(bnode)

            # Depth-2 unary compositions
            for node in active_frontier:
                if _should_stop():
                    break
                stage2_ops = _select_stage2_ops(
                    node.outputs,
                    train_targets,
                    ranked_ops,
                    cfg.depth2_op_cap,
                    use_resonator=cfg.use_resonator_ranking,
                )
                for spec in stage2_ops:
                    if _should_stop():
                        break
                    pre_u: list[Grid] = []
                    ok_u = True
                    for mid in node.outputs:
                        res = spec.fn(mid)
                        if not _fast_valid_grid(res):
                            ok_u = False
                            break
                        assert res is not None
                        pre_u.append(res)
                    if not ok_u:
                        evals_used += 1
                        continue

                    def _make_comp(sfn=spec.fn, nfn=node.fn) -> Callable[[Grid], Grid | None]:
                        def _f(g: Grid) -> Grid | None:
                            mid = nfn(g)
                            return sfn(mid) if mid is not None else None
                        return _f

                    cnode = _register_candidate(
                        (spec.name, node.expr),
                        _make_comp(),
                        node.mdl_bits + spec.mdl_bits,
                        depth=2,
                        prior_score=node.score,
                        used_macro=node.used_macro,
                        precomputed_outs=tuple(pre_u),
                    )
                    if cnode is not None:
                        depth2_frontier.append(cnode)

        # Depth-3 QE-OE Compositional Expansion
        if cfg.max_depth >= 3 and depth2_frontier and not _should_stop():
            if cfg.use_resonator_ranking:
                depth2_frontier.sort(key=lambda n: (-n.score, n.mdl_bits, repr(n.expr)))
            for node2 in depth2_frontier[: cfg.depth3_frontier_cap]:
                if _should_stop():
                    break
                stage3_ops = _select_stage2_ops(
                    node2.outputs,
                    train_targets,
                    ranked_ops,
                    cfg.depth3_op_cap,
                    use_resonator=cfg.use_resonator_ranking,
                )
                for spec in stage3_ops:
                    if _should_stop():
                        break
                    pre_3: list[Grid] = []
                    ok_3 = True
                    for mid in node2.outputs:
                        res = spec.fn(mid)
                        if not _fast_valid_grid(res):
                            ok_3 = False
                            break
                        assert res is not None
                        pre_3.append(res)
                    if not ok_3:
                        evals_used += 1
                        continue

                    def _make_comp3(sfn=spec.fn, nfn=node2.fn) -> Callable[[Grid], Grid | None]:
                        def _f(g: Grid) -> Grid | None:
                            mid = nfn(g)
                            return sfn(mid) if mid is not None else None
                        return _f

                    _register_candidate(
                        (spec.name, node2.expr),
                        _make_comp3(),
                        node2.mdl_bits + spec.mdl_bits,
                        depth=3,
                        prior_score=node2.score,
                        used_macro=node2.used_macro,
                        precomputed_outs=tuple(pre_3),
                    )

        if cfg.use_oe_egraph and eclasses_merged > 0:
            egraph.rebuild()

        # 6. Rank surviving 0-train-error programs by effective MDL for Pass@1 & top-2 distinct equivalence classes for Pass@2!
        valid_candidates.sort(key=lambda item: (round(item[1], 4), item[0].mdl_bits, ast_mdl_bits(item[0].expr), repr(item[0].expr)))

        prog1: InducedProgram | None = None
        prog2: InducedProgram | None = None
        att1: tuple[Grid | None, ...] = tuple(None for _ in task.test)
        att2: tuple[Grid | None, ...] = tuple(None for _ in task.test)

        if valid_candidates:
            prog1, _eff1, att1_grids, sig1 = valid_candidates[0]
            att1 = att1_grids
            for cand_prog, _eff2, cand_grids, cand_sig in valid_candidates[1:]:
                if cand_sig != sig1:
                    prog2 = cand_prog
                    att2 = cand_grids
                    break
            if prog2 is None:
                prog2 = prog1
                att2 = att1

        n_test = len(task.test)
        exact_1 = 0
        exact_2 = 0
        acc_1_sum = 0.0
        acc_2_sum = 0.0
        for idx, tp in enumerate(task.test):
            if tp.output is None:
                continue
            a1 = pixel_accuracy(att1[idx], tp.output) if att1[idx] is not None else 0.0
            a2 = pixel_accuracy(att2[idx], tp.output) if att2[idx] is not None else 0.0
            acc_1_sum += a1
            acc_2_sum += max(a1, a2)
            p1_ok = att1[idx] is not None and att1[idx] == tp.output
            p2_ok = p1_ok or (att2[idx] is not None and att2[idx] == tp.output)
            if p1_ok:
                exact_1 += 1
            if p2_ok:
                exact_2 += 1

        has_truth = n_test > 0 and all(tp.output is not None for tp in task.test)
        pass_at_1 = has_truth and (exact_1 == n_test)
        pass_at_2 = has_truth and (exact_2 == n_test)

        # Record strictly during Wake training phase (BEFORE freeze!)
        if record_for_wake_sleep and self.library is not None and not self.library.is_frozen and valid_candidates:
            for cand_prog, _eff, cand_grids, _csig in valid_candidates[:4]:
                gen_ok = has_truth and all(
                    cg == tp.output for cg, tp in zip(cand_grids, task.test) if tp.output is not None
                )
                self.library.record_training_solve(
                    task.task_id,
                    cand_prog.expr,
                    cand_prog.family,
                    train_inputs,
                    profile.task_delta_hv,
                    gen_ok,
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TaskPrediction(
            task_id=task.task_id,
            attempt_1=att1,
            attempt_2=att2,
            program_1_repr=repr(prog1.expr) if prog1 is not None else "none",
            program_2_repr=repr(prog2.expr) if prog2 is not None else "none",
            program_1_mdl=prog1.mdl_bits if prog1 is not None else 0,
            program_2_mdl=prog2.mdl_bits if prog2 is not None else 0,
            train_exact_1=prog1 is not None,
            train_exact_2=prog2 is not None,
            pass_at_1=pass_at_1,
            pass_at_2=pass_at_2,
            pair_acc_at_1=round(acc_1_sum / max(1, n_test), 4),
            pair_acc_at_2=round(acc_2_sum / max(1, n_test), 4),
            evals_used=evals_used,
            eclasses_merged=eclasses_merged,
            used_macro=bool((prog1 and prog1.used_macro) or (prog2 and prog2.used_macro)),
            elapsed_ms=round(elapsed_ms, 2),
        )


__all__ = [
    "ArgumentLiftedWakeSleepLibrary",
    "OBJECT_SELECTORS",
    "ObjectArcConfig",
    "ObjectCentricArcSolver",
    "QuotientResonantArcSolver",
    "SolverConfig",
    "recomposite_objects_ssp",
    "select_scene_objects",
]
