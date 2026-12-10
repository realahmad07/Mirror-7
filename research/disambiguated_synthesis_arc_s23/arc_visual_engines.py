"""Stage S23 Part B4 — Orthogonal Object-Centric, Symmetry-Highlight, Voronoi,
Socket-Fitting, Row/Col Predicate, Subgrid Selection & (1x1) Classifier Visual Engines.

Designed to be 100% orthogonal to Stage S20's `dsl.py` primitives:
- Pure CPU-native Python 3.11+ stdlib ONLY.
- ZERO neural networks, ZERO pretrained LLMs, ZERO external APIs, ZERO hardcoded ARC task IDs.
- Every induced program is strictly RDC-verified (0 pixel errors across 100% of training demos).
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Any, Callable, Sequence

from research.arc_agi_s20.contracts import ArcTask, Grid, grid_shape, to_grid
from research.arc_agi_s20.dsl import (
    InducedProgram,
    UnaryOpSpec,
    induce_color_postprocess,
    op_anti_transpose,
    op_flip_h,
    op_flip_v,
    op_rot90,
    op_rot180,
    op_rot270,
    op_transpose,
    verify_zero_error,
)
from research.arc_agi_s20.perception import (
    SceneGraph,
    TaskVisualProfile,
    VisualObject,
    detect_background_color,
    detect_grid_separators,
    extract_connected_objects,
)
from research.disambiguated_synthesis_arc_s23.arc_subpanels_and_canvas import (
    extract_subpanel_grid,
    infer_color_role_for_constant,
    resolve_relational_color,
)


def _fg_bbox(g: Grid, bg: int) -> tuple[int, int, int, int] | None:
    h, w = grid_shape(g)
    r0, c0, r1, c1 = h, w, -1, -1
    for r in range(h):
        row = g[r]
        for c in range(w):
            if row[c] != bg:
                if r < r0:
                    r0 = r
                if r > r1:
                    r1 = r
                if c < c0:
                    c0 = c
                if c > c1:
                    c1 = c
    return (r0, c0, r1, c1) if r1 >= r0 else None


def _sym_coords(r: int, c: int, h: int, w: int, mode: str) -> list[tuple[int, int]]:
    if mode == "h":
        return [(r, w - 1 - c)]
    if mode == "v":
        return [(h - 1 - r, c)]
    if mode == "rot180":
        return [(h - 1 - r, w - 1 - c)]
    if mode == "hv":
        return [(r, w - 1 - c), (h - 1 - r, c), (h - 1 - r, w - 1 - c)]
    if mode == "tr" and h == w:
        return [(c, r)]
    if mode == "atr" and h == w:
        return [(w - 1 - c, h - 1 - r)]
    if mode == "rot90" and h == w:
        return [(c, h - 1 - r), (h - 1 - r, w - 1 - c), (w - 1 - c, r)]
    if mode == "d4" and h == w:
        return [
            (r, w - 1 - c),
            (h - 1 - r, c),
            (h - 1 - r, w - 1 - c),
            (c, r),
            (c, h - 1 - r),
            (w - 1 - c, r),
            (w - 1 - c, h - 1 - r),
        ]
    return []


def _apply_sym_complete_region(
    g: Grid,
    mode: str,
    *,
    bbox_only: bool,
    highlight_color: int | None,
) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    if bbox_only:
        bb = _fg_bbox(g, bg)
        if bb is None:
            return None
        r0, c0, r1, c1 = bb
    else:
        r0, c0, r1, c1 = 0, 0, h - 1, w - 1
    bh, bw = r1 - r0 + 1, c1 - c0 + 1
    if mode in ("tr", "atr", "rot90", "d4") and bh != bw:
        return None
    out = [list(row) for row in g]
    for lr in range(bh):
        for lc in range(bw):
            gr, gc = r0 + lr, c0 + lc
            if g[gr][gc] != bg:
                continue
            vals = []
            for nr, nc in _sym_coords(lr, lc, bh, bw, mode):
                if 0 <= nr < bh and 0 <= nc < bw:
                    v = g[r0 + nr][c0 + nc]
                    if v != bg:
                        vals.append(v)
            if vals:
                out[gr][gc] = highlight_color if highlight_color is not None else Counter(vals).most_common(1)[0][0]
    return to_grid(out)


# ---------------------------------------------------------------------------
# Engine 1: FG-BBox & Full-Grid Symmetry Completion with Source or Highlight Color!
# ---------------------------------------------------------------------------


def induce_fg_bbox_and_grid_sym_highlight(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    if profile.size_relation != "same_shape":
        return []
    found: list[InducedProgram] = []
    train_inputs = [p.input for p in task.train]

    for bbox_only in (True, False):
        for mode in ("hv", "h", "v", "rot180", "rot90", "d4", "tr", "atr"):
            # Case 1A: Preserve source color on newly mirrored pixels
            def _sym_src(g: Grid, _m=mode, _bo=bbox_only) -> Grid | None:
                return _apply_sym_complete_region(g, _m, bbox_only=_bo, highlight_color=None)

            if verify_zero_error(_sym_src, task):
                found.append(
                    InducedProgram(
                        expr=("s23_sym_complete", "bbox" if bbox_only else "grid", mode, "src"),
                        fn=_sym_src,
                        mdl_bits=9,
                        family="s23_sym_highlight",
                    )
                )
                continue

            # Case 1B: Newly mirrored pixels painted with a distinct highlight color (deduced role or const!)
            new_cols: list[int] = []
            ok_hl = True
            for pair in task.train:
                assert pair.output is not None
                g, t = pair.input, pair.output
                bg = detect_background_color(g)
                # Use sentinel -99 to detect exactly which bg pixels get mirrored
                cand = _apply_sym_complete_region(g, mode, bbox_only=bbox_only, highlight_color=-99)
                if cand is None:
                    ok_hl = False
                    break
                h, w = grid_shape(g)
                obs: set[int] = set()
                for r in range(h):
                    for c in range(w):
                        if cand[r][c] == -99:
                            if t[r][c] == bg:
                                ok_hl = False
                                break
                            obs.add(t[r][c])
                        elif t[r][c] != g[r][c]:
                            ok_hl = False
                            break
                    if not ok_hl:
                        break
                if not ok_hl or len(obs) != 1:
                    ok_hl = False
                    break
                new_cols.append(next(iter(obs)))

            if ok_hl and new_cols:
                c_role, r_mdl = infer_color_role_for_constant(train_inputs, new_cols)
                if c_role:
                    def _sym_hl(g: Grid, _m=mode, _bo=bbox_only, _cr=c_role) -> Grid | None:
                        hc = resolve_relational_color(g, _cr)
                        return _apply_sym_complete_region(g, _m, bbox_only=_bo, highlight_color=hc)

                    if verify_zero_error(_sym_hl, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_sym_complete", "bbox" if bbox_only else "grid", mode, c_role),
                                fn=_sym_hl,
                                mdl_bits=9 + r_mdl,
                                family="s23_sym_highlight",
                            )
                        )
    return found


# ---------------------------------------------------------------------------
# Engine 2: Per-Color Directional Projection Map, Ray Intersection & Border Projection
# ---------------------------------------------------------------------------


def induce_per_color_line_and_intersection_rules(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    if profile.size_relation != "same_shape":
        return []
    found: list[InducedProgram] = []
    train_inputs = [p.input for p in task.train]

    # 2A. Per-Color Directional Line Map: color -> {hline, vline, plus, keep}
    # Check if every color's action is uniquely determined across all training demos!
    all_in_colors: set[int] = set()
    for p in task.train:
        bg = detect_background_color(p.input)
        all_in_colors |= {c for row in p.input for c in row if c != bg}

    if 1 <= len(all_in_colors) <= 5:
        for h_over_v in (True, False):
            # Deduce per-color action from training outputs
            col_action: dict[int, str] = {}
            valid_map = True
            for col in sorted(all_in_colors):
                cand_acts = ("hline", "vline", "plus", "keep")
                picked_act = None
                for act in cand_acts:
                    act_ok = True
                    for pair in task.train:
                        assert pair.output is not None
                        g, t = pair.input, pair.output
                        h, w = grid_shape(g)
                        pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == col]
                        if not pts:
                            continue
                        if act == "hline":
                            # Every row with col must contain col across most/all non-overwritten cells
                            for r, _ in pts:
                                if sum(1 for c in range(w) if t[r][c] == col) < max(2, w - 3):
                                    act_ok = False
                                    break
                        elif act == "vline":
                            for _, c in pts:
                                if sum(1 for r in range(h) if t[r][c] == col) < max(2, h - 3):
                                    act_ok = False
                                    break
                        elif act == "plus":
                            for r, c in pts:
                                if sum(1 for cc in range(w) if t[r][cc] == col) < max(2, w - 3) or sum(
                                    1 for rr in range(h) if t[rr][c] == col
                                ) < max(2, h - 3):
                                    act_ok = False
                                    break
                        else:
                            for r, c in pts:
                                if t[r][c] != col:
                                    act_ok = False
                                    break
                        if not act_ok:
                            break
                    if act_ok:
                        picked_act = act
                        break
                if picked_act is None:
                    valid_map = False
                    break
                col_action[col] = picked_act

            if valid_map and any(a != "keep" for a in col_action.values()):
                frozen_act = dict(col_action)

                def _color_dir_fn(g: Grid, _ca=frozen_act, _hov=h_over_v) -> Grid:
                    h, w = grid_shape(g)
                    out = [list(row) for row in g]
                    order = ("vline", "hline", "plus") if _hov else ("hline", "vline", "plus")
                    for phase in order:
                        for r in range(h):
                            for c in range(w):
                                col = g[r][c]
                                act = _ca.get(col)
                                if act != phase:
                                    continue
                                if phase in ("hline", "plus"):
                                    for cc in range(w):
                                        out[r][cc] = col
                                if phase in ("vline", "plus"):
                                    for rr in range(h):
                                        out[rr][c] = col
                    return to_grid(out)

                if verify_zero_error(_color_dir_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_color_dir_lines", "h_top" if h_over_v else "v_top", str(len(frozen_act))),
                            fn=_color_dir_fn,
                            mdl_bits=10 + len(frozen_act),
                            family="s23_ray_projection",
                        )
                    )
                    break

    # 2B. Ray/Crosshair Superposition with Intersection Color!
    for mode in ("plus", "diag_x"):
        inter_cols: list[int] = []
        ok_sup = True
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            dots = [(r, c, g[r][c]) for r in range(h) for c in range(w) if g[r][c] != bg]
            if len(dots) < 2 or len(dots) > 12:
                ok_sup = False
                break
            hits: list[list[list[int]]] = [[[] for _ in range(w)] for _ in range(h)]
            for dr0, dc0, col in dots:
                if mode == "plus":
                    for cc in range(w):
                        hits[dr0][cc].append(col)
                    for rr in range(h):
                        if rr != dr0:
                            hits[rr][dc0].append(col)
                else:
                    hits[dr0][dc0].append(col)
                    for sdr, sdc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                        nr, nc = dr0 + sdr, dc0 + sdc
                        while 0 <= nr < h and 0 <= nc < w:
                            hits[nr][nc].append(col)
                            nr += sdr
                            nc += sdc
            obs_ic: set[int] = set()
            for r in range(h):
                for c in range(w):
                    hl = hits[r][c]
                    if not hl:
                        if t[r][c] != bg:
                            ok_sup = False
                            break
                    elif len(hl) == 1:
                        if t[r][c] != hl[0]:
                            ok_sup = False
                            break
                    else:
                        if g[r][c] != bg and t[r][c] == g[r][c]:
                            continue
                        obs_ic.add(t[r][c])
                        if len(obs_ic) > 1:
                            ok_sup = False
                            break
                if not ok_sup:
                    break
            if not ok_sup or not obs_ic:
                ok_sup = False
                break
            inter_cols.append(next(iter(obs_ic)))

        if ok_sup and inter_cols:
            c_role, r_mdl = infer_color_role_for_constant(train_inputs, inter_cols)
            if c_role:
                def _ray_inter_fn(g: Grid, _m=mode, _cr=c_role) -> Grid:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    ic = resolve_relational_color(g, _cr)
                    dots = [(r, c, g[r][c]) for r in range(h) for c in range(w) if g[r][c] != bg]
                    hits: list[list[list[int]]] = [[[] for _ in range(w)] for _ in range(h)]
                    for dr0, dc0, col in dots:
                        if _m == "plus":
                            for cc in range(w):
                                hits[dr0][cc].append(col)
                            for rr in range(h):
                                if rr != dr0:
                                    hits[rr][dc0].append(col)
                        else:
                            hits[dr0][dc0].append(col)
                            for sdr, sdc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                                nr, nc = dr0 + sdr, dc0 + sdc
                                while 0 <= nr < h and 0 <= nc < w:
                                    hits[nr][nc].append(col)
                                    nr += sdr
                                    nc += sdc
                    out = [[bg] * w for _ in range(h)]
                    for r in range(h):
                        for c in range(w):
                            hl = hits[r][c]
                            if g[r][c] != bg:
                                out[r][c] = g[r][c]
                            elif len(hl) == 1:
                                out[r][c] = hl[0]
                            elif len(hl) >= 2:
                                out[r][c] = ic
                    return to_grid(out)

                if verify_zero_error(_ray_inter_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_ray_superpose_intersect", mode, c_role),
                            fn=_ray_inter_fn,
                            mdl_bits=9 + r_mdl,
                            family="s23_ray_projection",
                        )
                    )

    # 2C. Exact Perpendicular-Border Projection Intersection (fixes corner-edge ambiguity!)
    for r_edge in ("left", "right"):
        for c_edge in ("top", "bottom"):
            inter_cols_b: list[int] = []
            ok_b = True
            for pair in task.train:
                assert pair.output is not None
                g, t = pair.input, pair.output
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                c_col_idx = 0 if r_edge == "left" else w - 1
                r_row_idx = 0 if c_edge == "top" else h - 1
                r_marks = {r for r in range(h) if r != r_row_idx and g[r][c_col_idx] != bg}
                c_marks = {c for c in range(w) if c != c_col_idx and g[r_row_idx][c] != bg}
                if not r_marks or not c_marks:
                    ok_b = False
                    break
                obs_b: set[int] = set()
                for r in range(h):
                    for c in range(w):
                        if g[r][c] != bg:
                            if t[r][c] != g[r][c]:
                                ok_b = False
                                break
                        elif r in r_marks and c in c_marks:
                            obs_b.add(t[r][c])
                            if t[r][c] == bg or len(obs_b) > 1:
                                ok_b = False
                                break
                        elif t[r][c] != bg:
                            ok_b = False
                            break
                    if not ok_b:
                        break
                if not ok_b or not obs_b:
                    ok_b = False
                    break
                inter_cols_b.append(next(iter(obs_b)))
            if ok_b and inter_cols_b:
                c_role, r_mdl = infer_color_role_for_constant(train_inputs, inter_cols_b)
                if c_role:
                    def _edge_proj(g: Grid, _re=r_edge, _ce=c_edge, _cr=c_role) -> Grid:
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        ci = 0 if _re == "left" else w - 1
                        ri = 0 if _ce == "top" else h - 1
                        rm = {r for r in range(h) if r != ri and g[r][ci] != bg}
                        cm = {c for c in range(w) if c != ci and g[ri][c] != bg}
                        fc = resolve_relational_color(g, _cr)
                        out = [list(row) for row in g]
                        for r in rm:
                            for c in cm:
                                if out[r][c] == bg:
                                    out[r][c] = fc
                        return to_grid(out)

                    if verify_zero_error(_edge_proj, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_edge_pair_intersect", r_edge, c_edge, c_role),
                                fn=_edge_proj,
                                mdl_bits=9 + r_mdl,
                                family="s23_ray_projection",
                            )
                        )

    return found


# ---------------------------------------------------------------------------
# Engine 3: Nearest-Anchor / Voronoi Recoloring & Color-Anchored Alignment / Magnet
# ---------------------------------------------------------------------------


def induce_voronoi_and_color_anchor_motion(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    if profile.size_relation != "same_shape":
        return []
    found: list[InducedProgram] = []

    # 3A. Nearest-Anchor Voronoi Recoloring of Target Color (or Singletons)!
    common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
    for p in task.train[1:]:
        bg_p = detect_background_color(p.input)
        common_fg &= {c for row in p.input for c in row if c != bg_p}

    target_roles: list[str] = ["least_fg"] + [f"const_{c}" for c in sorted(common_fg)]
    for t_role in dict.fromkeys(target_roles):
        for dist_mode in ("l1", "linf"):
            def _voronoi_recolor(g: Grid, _tr=t_role, _dm=dist_mode) -> Grid | None:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                tc = resolve_relational_color(g, _tr)
                anchors = [(r, c, g[r][c]) for r in range(h) for c in range(w) if g[r][c] != bg and g[r][c] != tc]
                targets = [(r, c) for r in range(h) for c in range(w) if g[r][c] == tc]
                if not anchors or not targets or len(anchors) > 120:
                    return None
                out = [list(row) for row in g]
                for tr, tc_x in targets:
                    best_d = 10**9
                    best_c = tc
                    for ar, ac, acol in anchors:
                        d = (abs(tr - ar) + abs(tc_x - ac)) if _dm == "l1" else max(abs(tr - ar), abs(tc_x - ac))
                        if d < best_d:
                            best_d = d
                            best_c = acol
                    out[tr][tc_x] = best_c
                return to_grid(out)

            if verify_zero_error(_voronoi_recolor, task):
                found.append(
                    InducedProgram(
                        expr=("s23_voronoi_recolor", t_role, dist_mode),
                        fn=_voronoi_recolor,
                        mdl_bits=10,
                        family="s23_voronoi_motion",
                    )
                )
                break

    # 3B. Color-Anchored Row/Col Alignment & Magnet Slide-to-Touch!
    for anc_col in sorted(common_fg):
        for axis in ("align_row", "align_col", "magnet_to_anchor"):
            def _color_anchor_move(g: Grid, _ac=anc_col, _ax=axis) -> Grid | None:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
                ancs = [o for o in objs if o.color == _ac]
                if len(ancs) != 1 or len(objs) < 2:
                    return None
                anc = ancs[0]
                ar0, ac0, ar1, ac1 = anc.bbox
                canvas = [[bg] * w for _ in range(h)]
                for r, c, col in anc.pixel_colors:
                    canvas[r][c] = col
                for o in objs:
                    if o.obj_id == anc.obj_id:
                        continue
                    or0, oc0, or1, oc1 = o.bbox
                    if _ax == "align_row":
                        dr, dc = ar0 - or0, 0
                    elif _ax == "align_col":
                        dr, dc = 0, ac0 - oc0
                    else:
                        # Slide along shared row/col axis toward anchor until adjacent
                        if oc1 < ac0:
                            dr, dc = 0, ac0 - 1 - oc1
                        elif oc0 > ac1:
                            dr, dc = 0, ac1 + 1 - oc0
                        elif or1 < ar0:
                            dr, dc = ar0 - 1 - or1, 0
                        elif or0 > ar1:
                            dr, dc = ar1 + 1 - or0, 0
                        else:
                            dr, dc = 0, 0
                    for r, c, col in o.pixel_colors:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            canvas[nr][nc] = col
                return to_grid(canvas)

            if verify_zero_error(_color_anchor_move, task):
                found.append(
                    InducedProgram(
                        expr=("s23_color_anchor_move", f"const_{anc_col}", axis),
                        fn=_color_anchor_move,
                        mdl_bits=10,
                        family="s23_voronoi_motion",
                    )
                )

    return found


# ---------------------------------------------------------------------------
# Engine 4: Row & Column Property Masking / Uniformity Painting / Filtering
# ---------------------------------------------------------------------------


def induce_row_col_property_transforms(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    found: list[InducedProgram] = []
    train_inputs = [p.input for p in task.train]

    # 4A. Same-shape Row/Col Predicate Masking (e.g. uniform row -> paint c_true, else c_false or keep!)
    if profile.size_relation == "same_shape":
        for axis in ("row", "col"):
            for pred_name in ("is_uniform", "is_uniform_fg", "has_fg", "is_pal"):
                for keep_false in (False, True):
                    obs_t: list[int] = []
                    obs_f: list[int] = []
                    ok_rc = True
                    for pair in task.train:
                        assert pair.output is not None
                        g, t = pair.input, pair.output
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        lines_in = [g[r] for r in range(h)] if axis == "row" else [
                            tuple(g[r][c] for r in range(h)) for c in range(w)
                        ]
                        lines_out = [t[r] for r in range(h)] if axis == "row" else [
                            tuple(t[r][c] for r in range(h)) for c in range(w)
                        ]
                        t_set: set[int] = set()
                        f_set: set[int] = set()
                        for li, lo in zip(lines_in, lines_out):
                            if pred_name == "is_uniform":
                                cond = len(set(li)) == 1
                            elif pred_name == "is_uniform_fg":
                                cond = len(set(li)) == 1 and li[0] != bg
                            elif pred_name == "has_fg":
                                cond = any(x != bg for x in li)
                            else:
                                cond = li == tuple(reversed(li))
                            if cond:
                                if len(set(lo)) != 1:
                                    ok_rc = False
                                    break
                                t_set.add(lo[0])
                            else:
                                if keep_false:
                                    if lo != li:
                                        ok_rc = False
                                        break
                                else:
                                    if len(set(lo)) != 1:
                                        ok_rc = False
                                        break
                                    f_set.add(lo[0])
                        if not ok_rc or len(t_set) > 1 or len(f_set) > 1:
                            ok_rc = False
                            break
                        obs_t.append(next(iter(t_set)) if t_set else -1)
                        obs_f.append(next(iter(f_set)) if f_set else bg)
                    if ok_rc and any(c >= 0 for c in obs_t):
                        vt = [c for c in obs_t if c >= 0]
                        ft = [c if c >= 0 else vt[0] for c in obs_t]
                        tr, r_mdl = infer_color_role_for_constant(train_inputs, ft)
                        fr = "keep" if keep_false else infer_color_role_for_constant(train_inputs, obs_f)[0]
                        if tr and fr:
                            def _rc_mask_fn(
                                g: Grid,
                                _ax=axis,
                                _pr=pred_name,
                                _tr=tr,
                                _fr=fr,
                            ) -> Grid:
                                bg = detect_background_color(g)
                                h, w = grid_shape(g)
                                ct = resolve_relational_color(g, _tr)
                                cf = bg if _fr == "keep" else resolve_relational_color(g, _fr)
                                lines = [g[r] for r in range(h)] if _ax == "row" else [
                                    tuple(g[r][c] for r in range(h)) for c in range(w)
                                ]
                                out_lines: list[tuple[int, ...]] = []
                                for li in lines:
                                    if _pr == "is_uniform":
                                        cond = len(set(li)) == 1
                                    elif _pr == "is_uniform_fg":
                                        cond = len(set(li)) == 1 and li[0] != bg
                                    elif _pr == "has_fg":
                                        cond = any(x != bg for x in li)
                                    else:
                                        cond = li == tuple(reversed(li))
                                    if cond:
                                        out_lines.append(tuple(ct for _ in li))
                                    elif _fr == "keep":
                                        out_lines.append(li)
                                    else:
                                        out_lines.append(tuple(cf for _ in li))
                                if _ax == "row":
                                    return tuple(out_lines)
                                return tuple(tuple(out_lines[c][r] for c in range(w)) for r in range(h))

                            if verify_zero_error(_rc_mask_fn, task):
                                found.append(
                                    InducedProgram(
                                        expr=("s23_rc_pred_mask", axis, pred_name, tr, fr),
                                        fn=_rc_mask_fn,
                                        mdl_bits=9 + r_mdl,
                                        family="s23_row_col_algebra",
                                    )
                                )

        # 4B. Fill any row/col containing a unique foreground color (excluding bg) with that color!
        for axis in ("row", "col", "both"):
            def _fill_mono_lines(g: Grid, _ax=axis) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                if _ax in ("row", "both"):
                    for r in range(h):
                        fgs = {g[r][c] for c in range(w) if g[r][c] != bg}
                        if len(fgs) == 1:
                            col = next(iter(fgs))
                            for c in range(w):
                                out[r][c] = col
                if _ax in ("col", "both"):
                    for c in range(w):
                        fgs = {g[r][c] for r in range(h) if g[r][c] != bg}
                        if len(fgs) == 1:
                            col = next(iter(fgs))
                            for r in range(h):
                                out[r][c] = col
                return to_grid(out)

            if verify_zero_error(_fill_mono_lines, task):
                found.append(
                    InducedProgram(
                        expr=("s23_fill_mono_lines", axis),
                        fn=_fill_mono_lines,
                        mdl_bits=9,
                        family="s23_row_col_algebra",
                    )
                )

    return found


# ---------------------------------------------------------------------------
# Engine 5: Shape-Exact Object-into-Hole Socket Fitting!
# ---------------------------------------------------------------------------


def _extract_hole_components(g: Grid, bg: int) -> list[tuple[tuple[int, int, int, int], frozenset[tuple[int, int]]]]:
    """Return all enclosed background hole components (not touching grid border) as `(bbox, rel_mask)`."""
    h, w = grid_shape(g)
    visited = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if g[r][c] == bg and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if g[r][c] == bg and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] == bg:
                visited[nr][nc] = True
                q.append((nr, nc))

    holes: list[tuple[tuple[int, int, int, int], frozenset[tuple[int, int]]]] = []
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if g[r][c] == bg and not visited[r][c]:
                pts: list[tuple[int, int]] = []
                visited[r][c] = True
                hq: deque[tuple[int, int]] = deque([(r, c)])
                while hq:
                    cr, cc = hq.popleft()
                    pts.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] == bg:
                            visited[nr][nc] = True
                            hq.append((nr, nc))
                r0 = min(pr for pr, _ in pts)
                r1 = max(pr for pr, _ in pts)
                c0 = min(pc for _, pc in pts)
                c1 = max(pc for _, pc in pts)
                rel = frozenset((pr - r0, pc - c0) for pr, pc in pts)
                holes.append(((r0, c0, r1, c1), rel))
    return holes


def induce_socket_fit_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    if profile.size_relation != "same_shape":
        return []
    if not _extract_hole_components(task.train[0].input, detect_background_color(task.train[0].input)):
        return []
    found: list[InducedProgram] = []

    for erase_src in (True, False):
        def _socket_fit(g: Grid, _es=erase_src) -> Grid | None:
            bg = detect_background_color(g)
            holes = _extract_hole_components(g, bg)
            if not holes:
                return None
            objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
            # Exclude frame objects that contain holes
            movers = [o for o in objs if o.holes == 0]
            if not movers:
                return None
            out = [list(row) for row in g]
            used_objs: set[str] = set()
            matched_any = False
            for (hr0, hc0, _hr1, _hc1), hmask in holes:
                for o in movers:
                    if o.obj_id in used_objs:
                        continue
                    or0, oc0, _, _ = o.bbox
                    omask = frozenset((r - or0, c - oc0) for r, c in o.pixels)
                    if omask == hmask:
                        matched_any = True
                        used_objs.add(o.obj_id)
                        if _es:
                            for r, c in o.pixels:
                                out[r][c] = bg
                        for dr, dc in hmask:
                            out[hr0 + dr][hc0 + dc] = o.color
                        break
            return to_grid(out) if matched_any else None

        if verify_zero_error(_socket_fit, task):
            found.append(
                InducedProgram(
                    expr=("s23_obj_socket_fit", "move" if erase_src else "copy"),
                    fn=_socket_fit,
                    mdl_bits=10,
                    family="s23_obj_socket",
                )
            )
    return found


# ---------------------------------------------------------------------------
# Engine 6: (1x1) & Small Symbolic Feature-to-Color Classifier + Color Summary Bars
# ---------------------------------------------------------------------------


def _color_connected_via(g: Grid, target_c: int, bridge_c: int) -> bool:
    """Return True iff all pixels of `target_c` lie in ONE 4-connected component of `{target_c, bridge_c}`."""
    h, w = grid_shape(g)
    t_pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == target_c]
    if len(t_pts) < 2:
        return False
    seen = {t_pts[0]}
    q: deque[tuple[int, int]] = deque([t_pts[0]])
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen and g[nr][nc] in (target_c, bridge_c):
                seen.add((nr, nc))
                q.append((nr, nc))
    return all(pt in seen for pt in t_pts)


def induce_1x1_and_color_summary_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    found: list[InducedProgram] = []
    out_shapes = [grid_shape(p.output) for p in task.train if p.output is not None]

    # 6A. (1, 1) Output Classifiers!
    if all(sh == (1, 1) for sh in out_shapes):
        # (i) Exact color-invariant binary mask lookup (e.g. 3x3 pattern -> digit!)
        if len({grid_shape(p.input) for p in task.train}) == 1 and len(task.train) >= 4:
            mask_tbl: dict[tuple[tuple[int, ...], ...], int] = {}
            ok_mt = True
            for pair in task.train:
                assert pair.output is not None
                bg = detect_background_color(pair.input)
                bm = tuple(tuple(1 if c != bg else 0 for c in row) for row in pair.input)
                val = pair.output[0][0]
                prev = mask_tbl.get(bm)
                if prev is None:
                    mask_tbl[bm] = val
                elif prev != val:
                    ok_mt = False
                    break
            if ok_mt and len(mask_tbl) >= 2:
                frozen_mt = dict(mask_tbl)

                def _mask_lut_1x1(g: Grid, _mt=frozen_mt) -> Grid | None:
                    bg = detect_background_color(g)
                    bm = tuple(tuple(1 if c != bg else 0 for c in row) for row in g)
                    v = _mt.get(bm)
                    return ((v,),) if v is not None else None

                if verify_zero_error(_mask_lut_1x1, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_1x1_binary_mask_lut", str(len(frozen_mt))),
                            fn=_mask_lut_1x1,
                            mdl_bits=11,
                            family="s23_1x1_classifier",
                        )
                    )

        # (ii) Graph Connectivity Query between two colors (`target_c` connected via `bridge_c` -> bridge_c else bg!)
        common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
        for p in task.train[1:]:
            bg_p = detect_background_color(p.input)
            common_fg &= {c for row in p.input for c in row if c != bg_p}
        for tc in sorted(common_fg):
            for bc in sorted(common_fg):
                if tc == bc:
                    continue
                def _conn_1x1(g: Grid, _tc=tc, _bc=bc) -> Grid:
                    bg = detect_background_color(g)
                    return ((_bc,),) if _color_connected_via(g, _tc, _bc) else ((bg,),)

                if verify_zero_error(_conn_1x1, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_1x1_color_connected", f"c{tc}", f"c{bc}"),
                            fn=_conn_1x1,
                            mdl_bits=10,
                            family="s23_1x1_classifier",
                        )
                    )

        # (iii) Extreme-Property Object Color Extractor (`most_objs_color`, `least_objs_color`, `largest_obj_color`,
        #       `smallest_obj_color`, `most_holes_obj_color`, `unique_shape_obj_color`, `center_pixel`)
        def _prop_1x1(g: Grid, mode: str) -> Grid | None:
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            if mode == "center_px":
                return ((g[h // 2][w // 2],),)
            objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
            if not objs:
                return None
            if mode == "largest_obj_col":
                o = max(objs, key=lambda x: x.area)
                return ((o.color,),)
            if mode == "smallest_obj_col":
                o = min(objs, key=lambda x: x.area)
                return ((o.color,),)
            if mode == "most_objs_col":
                cf = Counter(o.color for o in objs if o.color >= 0)
                return ((cf.most_common(1)[0][0],),) if cf else None
            if mode == "least_objs_col":
                cf = Counter(o.color for o in objs if o.color >= 0)
                return ((min(cf, key=lambda c: (cf[c], c)),),) if cf else None
            if mode == "most_holes_col":
                o = max(objs, key=lambda x: x.holes)
                return ((o.color,),) if o.holes > 0 else None
            if mode == "unique_shape_col":
                shf = Counter(o.d4_shape_hash for o in objs)
                uniq = [o for o in objs if shf[o.d4_shape_hash] == 1]
                return ((uniq[0].color,),) if len(uniq) == 1 else None
            return None

        for pmode in (
            "center_px",
            "largest_obj_col",
            "smallest_obj_col",
            "most_objs_col",
            "least_objs_col",
            "most_holes_col",
            "unique_shape_col",
        ):
            fn_p = lambda g, _pm=pmode: _prop_1x1(g, _pm)
            if verify_zero_error(fn_p, task):
                found.append(
                    InducedProgram(
                        expr=("s23_1x1_obj_prop", pmode),
                        fn=fn_p,
                        mdl_bits=9,
                        family="s23_1x1_classifier",
                    )
                )

    # 6B. Sorted Distinct Foreground Colors Bar (`(1, k)` or `(k, 1)` ordered by frequency!)
    if all((oh == 1 and ow >= 2) or (ow == 1 and oh >= 2) for oh, ow in out_shapes):
        for orient in ("h", "v"):
            for rev in (True, False):
                def _color_freq_bar(g: Grid, _or=orient, _rv=rev) -> Grid | None:
                    bg = detect_background_color(g)
                    cnt = Counter(c for row in g for c in row if c != bg)
                    if not cnt:
                        return None
                    cols = sorted(cnt.keys(), key=lambda c: (-cnt[c], c) if _rv else (cnt[c], c))
                    return (tuple(cols),) if _or == "h" else tuple((c,) for c in cols)

                if verify_zero_error(_color_freq_bar, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_color_freq_bar", orient, "desc" if rev else "asc"),
                            fn=_color_freq_bar,
                            mdl_bits=9,
                            family="s23_symbolic_canvas",
                        )
                    )

    return found


# ---------------------------------------------------------------------------
# Engine 7: Generalized Subgrid Window Selection & Delete-One-Color-Then-Crop!
# ---------------------------------------------------------------------------


def _crop_fg_simple(g: Grid, bg: int) -> Grid | None:
    bb = _fg_bbox(g, bg)
    if bb is None:
        return None
    r0, c0, r1, c1 = bb
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def induce_subgrid_and_color_delete_crop(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    if profile.size_relation not in ("crop_smaller", "const_out"):
        return []
    found: list[InducedProgram] = []

    # 7A. Delete one color role (most_fg, least_fg, second_fg, or shared const_c) then crop_fg!
    common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
    for p in task.train[1:]:
        bg_p = detect_background_color(p.input)
        common_fg &= {c for row in p.input for c in row if c != bg_p}
    del_roles = ["most_fg", "least_fg", "second_fg"] + [f"const_{c}" for c in sorted(common_fg)]
    for drole in dict.fromkeys(del_roles):
        def _del_and_crop(g: Grid, _dr=drole) -> Grid | None:
            bg = detect_background_color(g)
            dc = resolve_relational_color(g, _dr)
            cleaned = tuple(tuple(bg if c == dc else c for c in row) for row in g)
            return _crop_fg_simple(cleaned, bg)

        if verify_zero_error(_del_and_crop, task):
            found.append(
                InducedProgram(
                    expr=("s23_del_color_crop", drole),
                    fn=_del_and_crop,
                    mdl_bits=9,
                    family="s23_subgrid_select",
                )
            )

    # 7B. Exact Contiguous Subgrid Selection when EVERY training output occurs literally inside its input!
    out_shapes = [grid_shape(p.output) for p in task.train if p.output is not None]
    const_out_sh = out_shapes[0] if len(set(out_shapes)) == 1 else None
    if const_out_sh is not None and 4 <= const_out_sh[0] * const_out_sh[1] <= 81:
        oh, ow = const_out_sh
        # Check if output literally appears in input[0]
        g0, t0 = task.train[0].input, task.train[0].output
        assert t0 is not None
        h0, w0 = grid_shape(g0)
        appears = (h0 * w0 <= 450) and any(
            tuple(tuple(g0[r + dr][c : c + ow]) for dr in range(oh)) == t0
            for r in range(max(0, h0 - oh + 1))
            for c in range(max(0, w0 - ow + 1))
        )
        if appears:
            # Mode 1: Non-overlapping (oh x ow) tile partition -> unique tile or most-fg tile!
            for tile_mode in ("unique_tile", "most_fg_tile", "most_colors_tile"):
                def _tile_pick(g: Grid, _oh=oh, _ow=ow, _tm=tile_mode) -> Grid | None:
                    h, w = grid_shape(g)
                    if h % _oh != 0 or w % _ow != 0:
                        return None
                    bg = detect_background_color(g)
                    tiles = [
                        tuple(tuple(g[r + dr][c : c + _ow]) for dr in range(_oh))
                        for r in range(0, h, _oh)
                        for c in range(0, w, _ow)
                    ]
                    if len(tiles) < 2:
                        return None
                    if _tm == "unique_tile":
                        cnt = Counter(tiles)
                        u = [t for t in tiles if cnt[t] == 1]
                        return u[0] if len(u) == 1 else None
                    if _tm == "most_fg_tile":
                        return max(tiles, key=lambda t: sum(1 for row in t for c in row if c != bg))
                    return max(tiles, key=lambda t: len({c for row in t for c in row if c != bg}))

                if verify_zero_error(_tile_pick, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_subgrid_tile_pick", tile_mode, f"{oh}x{ow}"),
                            fn=_tile_pick,
                            mdl_bits=10,
                            family="s23_subgrid_select",
                        )
                    )

            # Mode 2: Sliding (oh x ow) window -> most frequent non-empty patch OR densest non-bg patch!
            for slide_mode in ("most_freq_patch", "max_colors_patch", "max_fg_patch"):
                def _slide_pick(g: Grid, _oh=oh, _ow=ow, _sm=slide_mode) -> Grid | None:
                    h, w = grid_shape(g)
                    if h < _oh or w < _ow:
                        return None
                    bg = detect_background_color(g)
                    patches = [
                        tuple(tuple(g[r + dr][c : c + _ow]) for dr in range(_oh))
                        for r in range(h - _oh + 1)
                        for c in range(w - _ow + 1)
                    ]
                    non_empty = [p for p in patches if any(c != bg for row in p for c in row)]
                    if not non_empty:
                        return None
                    if _sm == "most_freq_patch":
                        # Exclude uniform patches
                        rich = [p for p in non_empty if len({c for row in p for c in row}) >= 2]
                        if not rich:
                            return None
                        top = Counter(rich).most_common(2)
                        if len(top) >= 2 and top[0][1] == top[1][1]:
                            return None
                        return top[0][0]
                    if _sm == "max_colors_patch":
                        return max(non_empty, key=lambda p: (len({c for row in p for c in row if c != bg}), sum(1 for row in p for c in row if c != bg)))
                    return max(non_empty, key=lambda p: sum(1 for row in p for c in row if c != bg))

                if verify_zero_error(_slide_pick, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_subgrid_slide_pick", slide_mode, f"{oh}x{ow}"),
                            fn=_slide_pick,
                            mdl_bits=11,
                            family="s23_subgrid_select",
                        )
                    )

    return found


# ---------------------------------------------------------------------------
# Engine 8: Composable S23 Unary Primitives for Depth-2/3 QE-OE & Lifted Wake-Sleep!
# ---------------------------------------------------------------------------


def _op_sym_fg_hv(g: Grid) -> Grid | None:
    return _apply_sym_complete_region(g, "hv", bbox_only=True, highlight_color=None)


def _op_sym_fg_h(g: Grid) -> Grid | None:
    return _apply_sym_complete_region(g, "h", bbox_only=True, highlight_color=None)


def _op_sym_fg_v(g: Grid) -> Grid | None:
    return _apply_sym_complete_region(g, "v", bbox_only=True, highlight_color=None)


def _op_sym_fg_rot180(g: Grid) -> Grid | None:
    return _apply_sym_complete_region(g, "rot180", bbox_only=True, highlight_color=None)


def _op_crop_denoised_8(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True, compute_hv=False)
    keep = [o for o in objs if o.area >= 2]
    if not keep:
        return None
    r0 = min(o.bbox[0] for o in keep)
    c0 = min(o.bbox[1] for o in keep)
    r1 = max(o.bbox[2] for o in keep)
    c1 = max(o.bbox[3] for o in keep)
    canvas = [[bg] * (c1 - c0 + 1) for _ in range(r1 - r0 + 1)]
    for o in keep:
        for r, c, col in o.pixel_colors:
            canvas[r - r0][c - c0] = col
    return to_grid(canvas)


def _op_keep_has_hole(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
    keep = [o for o in objs if o.holes > 0]
    if not keep or len(keep) == len(objs):
        return None
    canvas = [[bg] * w for _ in range(h)]
    for o in keep:
        for r, c, col in o.pixel_colors:
            canvas[r][c] = col
    return to_grid(canvas)


def _op_keep_interior_only(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
    keep = [o for o in objs if not o.touches_border]
    if not keep or len(keep) == len(objs):
        return None
    canvas = [[bg] * w for _ in range(h)]
    for o in keep:
        for r, c, col in o.pixel_colors:
            canvas[r][c] = col
    return to_grid(canvas)


def _op_quad_center_mirror(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if 2 * h > 30 or 2 * w > 30:
        return None
    fh = tuple(tuple(reversed(row)) for row in g)
    fv = tuple(reversed(g))
    r180 = tuple(tuple(reversed(row)) for row in reversed(g))
    top = tuple(r180[r] + fv[r] for r in range(h))
    bot = tuple(fh[r] + g[r] for r in range(h))
    return top + bot


def _op_fill_all_mode_color(g: Grid) -> Grid:
    h, w = grid_shape(g)
    mode_c = Counter(c for row in g for c in row).most_common(1)[0][0]
    return tuple(tuple(mode_c for _ in range(w)) for _ in range(h))


def _op_fill_all_mode_fg(g: Grid) -> Grid:
    h, w = grid_shape(g)
    bg = detect_background_color(g)
    cnt = Counter(c for row in g for c in row if c != bg)
    mode_c = cnt.most_common(1)[0][0] if cnt else bg
    return tuple(tuple(mode_c for _ in range(w)) for _ in range(h))


def _op_pad_edge_extrude_1(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h + 2 > 30 or w + 2 > 30:
        return None
    bg = detect_background_color(g)
    out = [[bg] * (w + 2) for _ in range(h + 2)]
    for r in range(h):
        for c in range(w):
            out[r + 1][c + 1] = g[r][c]
    for c in range(w):
        out[0][c + 1] = g[0][c]
        out[h + 1][c + 1] = g[h - 1][c]
    for r in range(h):
        out[r + 1][0] = g[r][0]
        out[r + 1][w + 1] = g[r][w - 1]
    return to_grid(out)


def _op_keep_unique_color_pixel(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    cnt = Counter(c for row in g for c in row if c != bg)
    uniqs = [c for c, n in cnt.items() if n == 1]
    if len(uniqs) != 1:
        return None
    uc = uniqs[0]
    return tuple(tuple(c if c == uc else bg for c in row) for row in g)


def induce_extended_core_knowledge_engines(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """10 additional orthogonal Core Knowledge visual engines (fractional/corner slices,
    marker-tagged object extraction, multicolor template painting, dot-to-object bridges,
    shift-period square continuation, clear corridors, unique-pixel halo, and edge extrusion).
    """
    found: list[InducedProgram] = []
    train_inputs = [p.input for p in task.train]
    in_shapes = [grid_shape(p.input) for p in task.train]
    out_shapes = [grid_shape(p.output) for p in task.train if p.output is not None]

    # E1. Exact Corner / Center Subgrid Slices & Fractional 1/k Slices (`crop_smaller`, `const_out`)!
    if profile.size_relation in ("crop_smaller", "const_out"):
        if len(set(out_shapes)) == 1:
            oh, ow = out_shapes[0]
            for pos in ("TL", "TR", "BL", "BR", "CTR", "TC", "BC", "ML", "MR"):
                def _corner_slice(g: Grid, _oh=oh, _ow=ow, _pos=pos) -> Grid | None:
                    h, w = grid_shape(g)
                    if h < _oh or w < _ow:
                        return None
                    if _pos == "TL":
                        r0, c0 = 0, 0
                    elif _pos == "TR":
                        r0, c0 = 0, w - _ow
                    elif _pos == "BL":
                        r0, c0 = h - _oh, 0
                    elif _pos == "BR":
                        r0, c0 = h - _oh, w - _ow
                    elif _pos == "CTR":
                        r0, c0 = (h - _oh) // 2, (w - _ow) // 2
                    elif _pos == "TC":
                        r0, c0 = 0, (w - _ow) // 2
                    elif _pos == "BC":
                        r0, c0 = h - _oh, (w - _ow) // 2
                    elif _pos == "ML":
                        r0, c0 = (h - _oh) // 2, 0
                    else:
                        r0, c0 = (h - _oh) // 2, w - _ow
                    return tuple(tuple(g[r0 + dr][c0 : c0 + _ow]) for dr in range(_oh))

                if verify_zero_error(_corner_slice, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_corner_slice", pos, f"{oh}x{ow}"),
                            fn=_corner_slice,
                            mdl_bits=10,
                            family="s23_subgrid_select",
                        )
                    )

        # Fractional 1/k horizontal or vertical slice (`first`, `mid`, `last` 1/k-th!)
        for k in (2, 3, 4):
            if all(ih == oh and iw == ow * k for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
                for seg in range(k):
                    def _frac_w(g: Grid, _k=k, _s=seg) -> Grid | None:
                        h, w = grid_shape(g)
                        if w % _k != 0:
                            return None
                        sw = w // _k
                        c0 = _s * sw
                        return tuple(tuple(g[r][c0 : c0 + sw]) for r in range(h))

                    if verify_zero_error(_frac_w, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_frac_slice_w", str(k), str(seg)),
                                fn=_frac_w,
                                mdl_bits=9,
                                family="s23_subgrid_select",
                            )
                        )
            if all(iw == ow and ih == oh * k for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
                for seg in range(k):
                    def _frac_h(g: Grid, _k=k, _s=seg) -> Grid | None:
                        h, w = grid_shape(g)
                        if h % _k != 0:
                            return None
                        sh = h // _k
                        r0 = _s * sh
                        return tuple(g[r0 : r0 + sh])

                    if verify_zero_error(_frac_h, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_frac_slice_h", str(k), str(seg)),
                                fn=_frac_h,
                                mdl_bits=9,
                                family="s23_subgrid_select",
                            )
                        )

        # E2. Marker-Tagged Object Extraction (crop the object touching a special marker dot!)
        common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
        for p in task.train[1:]:
            bg_p = detect_background_color(p.input)
            common_fg &= {c for row in p.input for c in row if c != bg_p}
        marker_roles = ["least_fg"] + [f"const_{c}" for c in sorted(common_fg)]
        for mrole in dict.fromkeys(marker_roles):
            for strip_marker in (True, False):
                def _crop_marked_obj(g: Grid, _mr=mrole, _sm=strip_marker) -> Grid | None:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    mc = resolve_relational_color(g, _mr)
                    m_pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == mc]
                    if not m_pts or len(m_pts) > 4:
                        return None
                    objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True, compute_hv=False)
                    # Find object containing marker (or touching marker in 8-neighborhood)
                    hits: list[VisualObject] = []
                    m_set = set(m_pts)
                    for o in objs:
                        if any((r, c) in m_set for r, c in o.pixels):
                            hits.append(o)
                    if len(hits) != 1:
                        return None
                    obj = hits[0]
                    pts = [(r, c, col) for r, c, col in obj.pixel_colors if (not _sm or col != mc)]
                    if not pts:
                        return None
                    r0 = min(r for r, _, _ in pts)
                    r1 = max(r for r, _, _ in pts)
                    c0 = min(c for _, c, _ in pts)
                    c1 = max(c for _, c, _ in pts)
                    canvas = [[bg] * (c1 - c0 + 1) for _ in range(r1 - r0 + 1)]
                    for r, c, col in pts:
                        canvas[r - r0][c - c0] = col
                    return to_grid(canvas)

                if verify_zero_error(_crop_marked_obj, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_crop_marked_obj", mrole, "strip" if strip_marker else "keep"),
                            fn=_crop_marked_obj,
                            mdl_bits=10,
                            family="s23_subgrid_select",
                        )
                    )

    # E3. 1-Pixel Border Pad / Edge Extrusion (`(H, W) -> (H+2, W+2)`)!
    if all(oh == ih + 2 and ow == iw + 2 for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        if verify_zero_error(_op_pad_edge_extrude_1, task):
            found.append(
                InducedProgram(
                    expr=("s23_pad_edge_extrude_1",),
                    fn=_op_pad_edge_extrude_1,
                    mdl_bits=9,
                    family="s23_symbolic_canvas",
                )
            )
        # Uniform 1-pixel border frame of deduced color around input
        b_cols: list[int] = []
        b_ok = True
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            ih, iw = grid_shape(g)
            inner_ok = all(t[r + 1][c + 1] == g[r][c] for r in range(ih) for c in range(iw))
            if not inner_ok:
                b_ok = False
                break
            bset = (
                {t[0][c] for c in range(iw + 2)}
                | {t[ih + 1][c] for c in range(iw + 2)}
                | {t[r][0] for r in range(ih + 2)}
                | {t[r][iw + 1] for r in range(ih + 2)}
            )
            if len(bset) != 1:
                b_ok = False
                break
            b_cols.append(next(iter(bset)))
        if b_ok and b_cols:
            cr, r_mdl = infer_color_role_for_constant(train_inputs, b_cols)
            if cr:
                def _pad_frame(g: Grid, _cr=cr) -> Grid | None:
                    h, w = grid_shape(g)
                    if h + 2 > 30 or w + 2 > 30:
                        return None
                    bc = resolve_relational_color(g, _cr)
                    top = (bc,) * (w + 2)
                    mid = tuple((bc,) + row + (bc,) for row in g)
                    return (top,) + mid + (top,)

                if verify_zero_error(_pad_frame, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_pad_border_1", cr),
                            fn=_pad_frame,
                            mdl_bits=9 + r_mdl,
                            family="s23_symbolic_canvas",
                        )
                    )

    # E4. 2D Shift-Period Extrapolation to Square `(H, W) -> (W, W)` or `(H, H)`!
    if all(oh == ow and ((oh == iw and oh > ih) or (ow == ih and ow > iw)) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        def _shift_extrap_square(g: Grid) -> Grid | None:
            h, w = grid_shape(g)
            bg = detect_background_color(g)
            if h < w and w <= 30:
                # Find smallest (dr, dc) with 1 <= dr < h and -4 <= dc <= 4 matching all rows dr..h-1
                for dr in range(1, h):
                    for dc in (0, 1, -1, 2, -2, 3, -3):
                        ok = True
                        for r in range(dr, h):
                            for c in range(w):
                                sc = c - dc
                                exp_v = g[r - dr][sc] if 0 <= sc < w else bg
                                if g[r][c] != exp_v:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            out = [list(row) for row in g]
                            for r in range(h, w):
                                row_new = [
                                    out[r - dr][c - dc] if 0 <= c - dc < w else bg
                                    for c in range(w)
                                ]
                                out.append(row_new)
                            return to_grid(out)
            elif w < h and h <= 30:
                for dc in range(1, w):
                    for dr in (0, 1, -1, 2, -2, 3, -3):
                        ok = True
                        for r in range(h):
                            for c in range(dc, w):
                                sr = r - dr
                                exp_v = g[sr][c - dc] if 0 <= sr < h else bg
                                if g[r][c] != exp_v:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            out = [list(row) + [bg] * (h - w) for row in g]
                            for c in range(w, h):
                                for r in range(h):
                                    sr = r - dr
                                    out[r][c] = out[sr][c - dc] if 0 <= sr < h else bg
                            return to_grid(out)
            return None

        if verify_zero_error(_shift_extrap_square, task):
            found.append(
                InducedProgram(
                    expr=("s23_shift_period_to_square",),
                    fn=_shift_extrap_square,
                    mdl_bits=10,
                    family="s23_symbolic_canvas",
                )
            )

    if profile.size_relation != "same_shape":
        return found

    # E5. Multicolor Template Paint onto Monochrome Shape-Matching Copies (with optional source delete)!
    for del_src in (True, False):
        def _multicolor_stamp_copies(g: Grid, _ds=del_src) -> Grid | None:
            bg = detect_background_color(g)
            objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True, compute_hv=False)
            multis = [o for o in objs if len(o.colors) >= 2]
            if len(multis) != 1 or len(objs) < 2:
                return None
            tpl = multis[0]
            tr0, tc0, _, _ = tpl.bbox
            tmask = frozenset((r - tr0, c - tc0) for r, c in tpl.pixels)
            tcols = {(r - tr0, c - tc0): col for r, c, col in tpl.pixel_colors}
            out = [list(row) for row in g]
            if _ds:
                for r, c in tpl.pixels:
                    out[r][c] = bg
            matched_any = False
            for o in objs:
                if o.obj_id == tpl.obj_id or len(o.colors) != 1:
                    continue
                or0, oc0, _, _ = o.bbox
                omask = frozenset((r - or0, c - oc0) for r, c in o.pixels)
                if omask == tmask:
                    matched_any = True
                    for (dr, dc), col in tcols.items():
                        out[or0 + dr][oc0 + dc] = col
            return to_grid(out) if matched_any else None

        if verify_zero_error(_multicolor_stamp_copies, task):
            found.append(
                InducedProgram(
                    expr=("s23_multicolor_template_paint", "del_src" if del_src else "keep_src"),
                    fn=_multicolor_stamp_copies,
                    mdl_bits=10,
                    family="s23_obj_stamp",
                )
            )

    # E6. Single-Pixel Dots Shoot Orthogonal Bridge Straight to Largest Object (along shared row/col)!
    def _dots_bridge_to_largest(g: Grid) -> Grid | None:
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        if len(objs) < 2:
            return None
        big = max(objs, key=lambda o: o.area)
        if big.area < 4:
            return None
        br0, bc0, br1, bc1 = big.bbox
        dots = [o for o in objs if o.obj_id != big.obj_id and o.area == 1]
        if not dots:
            return None
        out = [list(row) for row in g]
        for d in dots:
            dr, dc, dcol = d.pixel_colors[0]
            if br0 <= dr <= br1:
                step = 1 if dc < bc0 else (-1 if dc > bc1 else 0)
                if step != 0:
                    cc = dc + step
                    while 0 <= cc < w and g[dr][cc] == bg:
                        out[dr][cc] = dcol
                        cc += step
            elif bc0 <= dc <= bc1:
                step = 1 if dr < br0 else (-1 if dr > br1 else 0)
                if step != 0:
                    rr = dr + step
                    while 0 <= rr < h and g[rr][dc] == bg:
                        out[rr][dc] = dcol
                        rr += step
        return to_grid(out)

    if verify_zero_error(_dots_bridge_to_largest, task):
        found.append(
            InducedProgram(
                expr=("s23_dots_bridge_to_largest",),
                fn=_dots_bridge_to_largest,
                mdl_bits=10,
                family="s23_obj_bridge_ray",
            )
        )

    # E7. Unique-Color Singleton Isolation + 8-Neighbor Halo with Deduced Color!
    halo_u_cols: list[int] = []
    u_ok = True
    for pair in task.train:
        assert pair.output is not None
        g, t = pair.input, pair.output
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        cnt = Counter(c for row in g for c in row if c != bg)
        uniqs = [c for c, n in cnt.items() if n == 1]
        if len(uniqs) != 1:
            u_ok = False
            break
        uc = uniqs[0]
        ur, uc_c = next((r, c) for r in range(h) for c in range(w) if g[r][c] == uc)
        obs_h: set[int] = set()
        for r in range(h):
            for c in range(w):
                if (r, c) == (ur, uc_c):
                    if t[r][c] != uc:
                        u_ok = False
                        break
                elif max(abs(r - ur), abs(c - uc_c)) == 1:
                    if t[r][c] == bg:
                        u_ok = False
                        break
                    obs_h.add(t[r][c])
                elif t[r][c] != bg:
                    u_ok = False
                    break
            if not u_ok:
                break
        if not u_ok or len(obs_h) != 1:
            u_ok = False
            break
        halo_u_cols.append(next(iter(obs_h)))
    if u_ok and halo_u_cols:
        cr, r_mdl = infer_color_role_for_constant(train_inputs, halo_u_cols)
        if cr:
            def _uniq_px_halo(g: Grid, _cr=cr) -> Grid | None:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                cnt = Counter(c for row in g for c in row if c != bg)
                uniqs = [c for c, n in cnt.items() if n == 1]
                if len(uniqs) != 1:
                    return None
                uc = uniqs[0]
                hc = resolve_relational_color(g, _cr)
                ur, uc_c = next((r, c) for r in range(h) for c in range(w) if g[r][c] == uc)
                out = [[bg] * w for _ in range(h)]
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = ur + dr, uc_c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            out[nr][nc] = uc if (dr == 0 and dc == 0) else hc
                return to_grid(out)

            if verify_zero_error(_uniq_px_halo, task):
                found.append(
                    InducedProgram(
                        expr=("s23_unique_px_halo8", cr),
                        fn=_uniq_px_halo,
                        mdl_bits=10 + r_mdl,
                        family="s23_obj_combinator",
                    )
                )

    # E8. Clear Interior Corridors Fill (fill full interior rows/cols that are 100% bg between border walls!)
    corr_cols: list[int] = []
    corr_ok = True
    for pair in task.train:
        assert pair.output is not None
        g, t = pair.input, pair.output
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        if h < 4 or w < 4:
            corr_ok = False
            break
        clear_rows = {r for r in range(1, h - 1) if all(g[r][c] == bg for c in range(1, w - 1))}
        clear_cols = {c for c in range(1, w - 1) if all(g[r][c] == bg for r in range(1, h - 1))}
        if not clear_rows and not clear_cols:
            corr_ok = False
            break
        obs_cc: set[int] = set()
        for r in range(h):
            for c in range(w):
                in_corr = (1 <= r < h - 1 and 1 <= c < w - 1) and (r in clear_rows or c in clear_cols)
                if in_corr:
                    if t[r][c] == bg:
                        corr_ok = False
                        break
                    obs_cc.add(t[r][c])
                elif t[r][c] != g[r][c]:
                    corr_ok = False
                    break
            if not corr_ok:
                break
        if not corr_ok or len(obs_cc) != 1:
            corr_ok = False
            break
        corr_cols.append(next(iter(obs_cc)))
    if corr_ok and corr_cols:
        cr, r_mdl = infer_color_role_for_constant(train_inputs, corr_cols)
        if cr:
            def _clear_corridors(g: Grid, _cr=cr) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                fc = resolve_relational_color(g, _cr)
                clear_rows = {r for r in range(1, h - 1) if all(g[r][c] == bg for c in range(1, w - 1))}
                clear_cols = {c for c in range(1, w - 1) if all(g[r][c] == bg for r in range(1, h - 1))}
                out = [list(row) for row in g]
                for r in range(1, h - 1):
                    for c in range(1, w - 1):
                        if r in clear_rows or c in clear_cols:
                            out[r][c] = fc
                return to_grid(out)

            if verify_zero_error(_clear_corridors, task):
                found.append(
                    InducedProgram(
                        expr=("s23_clear_corridors", cr),
                        fn=_clear_corridors,
                        mdl_bits=10 + r_mdl,
                        family="s23_row_col_algebra",
                    )
                )

    # F1. Divider-Subpanel Split-Map-Merge (`same_shape` with grid separators!):
    #     Apply unary transforms independently to every subpanel OR copy/mirror/overlay across panels!
    demo_seps_f = [detect_grid_separators(p.input, detect_background_color(p.input)) for p in task.train]
    if all(ds.uniform_panels and ds.panels and ds.panel_rows * ds.panel_cols >= 2 for ds in demo_seps_f):
        panel_ops: tuple[tuple[str, Callable[[Grid], Grid | None]], ...] = (
            ("flip_h", op_flip_h),
            ("flip_v", op_flip_v),
            ("rot180", op_rot180),
            ("rot90", lambda sg: op_rot90(sg) if len(sg) == len(sg[0]) else None),
            ("rot270", lambda sg: op_rot270(sg) if len(sg) == len(sg[0]) else None),
            ("transpose", lambda sg: op_transpose(sg) if len(sg) == len(sg[0]) else None),
            ("sym_hv", lambda sg: _apply_sym_complete_region(sg, "hv", bbox_only=False, highlight_color=None)),
            ("sym_h", lambda sg: _apply_sym_complete_region(sg, "h", bbox_only=False, highlight_color=None)),
            ("sym_v", lambda sg: _apply_sym_complete_region(sg, "v", bbox_only=False, highlight_color=None)),
            ("invert_fg", lambda sg: tuple(tuple(resolve_relational_color(sg, "most_fg") if c == detect_background_color(sg) else detect_background_color(sg) for c in row) for row in sg)),
            ("fill_mode_fg", _op_fill_all_mode_fg),
        )
        for pname, pfn in panel_ops:
            def _split_map_merge(g: Grid, _pf=pfn) -> Grid | None:
                bg = detect_background_color(g)
                seps = detect_grid_separators(g, bg)
                if not seps.uniform_panels or not seps.panels:
                    return None
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                r_bounds = [-1] + list(seps.sep_rows) + [h]
                c_bounds = [-1] + list(seps.sep_cols) + [w]
                for ri in range(seps.panel_rows):
                    ra = r_bounds[ri] + 1
                    for ci in range(seps.panel_cols):
                        ca = c_bounds[ci] + 1
                        tr = _pf(seps.panels[ri][ci])
                        if tr is None or grid_shape(tr) != grid_shape(seps.panels[ri][ci]):
                            return None
                        for dr in range(len(tr)):
                            for dc in range(len(tr[0])):
                                out[ra + dr][ca + dc] = tr[dr][dc]
                return to_grid(out)

            if verify_zero_error(_split_map_merge, task):
                found.append(
                    InducedProgram(
                        expr=("s23_panel_split_map", pname),
                        fn=_split_map_merge,
                        mdl_bits=10,
                        family="s23_subpanel_algebra",
                    )
                )

        # Broadcast union of all panels into every panel (or copy panel 0 <-> 1 on 2-panel grids!)
        for bc_mode in ("or_all_into_each", "copy_0_to_1", "copy_1_to_0"):
            def _panel_bcast(g: Grid, _bm=bc_mode) -> Grid | None:
                bg = detect_background_color(g)
                seps = detect_grid_separators(g, bg)
                if not seps.uniform_panels or not seps.panels:
                    return None
                flat = [p for prow in seps.panels for p in prow]
                if _bm in ("copy_0_to_1", "copy_1_to_0") and len(flat) != 2:
                    return None
                ph, pw = grid_shape(flat[0])
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                r_bounds = [-1] + list(seps.sep_rows) + [h]
                c_bounds = [-1] + list(seps.sep_cols) + [w]
                if _bm == "or_all_into_each":
                    merged = [[bg] * pw for _ in range(ph)]
                    for p in flat:
                        for dr in range(ph):
                            for dc in range(pw):
                                if p[dr][dc] != bg:
                                    merged[dr][dc] = p[dr][dc]
                    for ri in range(seps.panel_rows):
                        ra = r_bounds[ri] + 1
                        for ci in range(seps.panel_cols):
                            ca = c_bounds[ci] + 1
                            for dr in range(ph):
                                for dc in range(pw):
                                    out[ra + dr][ca + dc] = merged[dr][dc]
                else:
                    src = flat[0] if _bm == "copy_0_to_1" else flat[1]
                    for ri in range(seps.panel_rows):
                        ra = r_bounds[ri] + 1
                        for ci in range(seps.panel_cols):
                            ca = c_bounds[ci] + 1
                            for dr in range(ph):
                                for dc in range(pw):
                                    out[ra + dr][ca + dc] = src[dr][dc]
                return to_grid(out)

            if verify_zero_error(_panel_bcast, task):
                found.append(
                    InducedProgram(
                        expr=("s23_panel_broadcast", bc_mode),
                        fn=_panel_bcast,
                        mdl_bits=10,
                        family="s23_subpanel_algebra",
                    )
                )

    return found


def induce_multi_object_superpose_and_2step_crop(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    """F2 & F3: Separator-free multi-object superposition (`OR`/`layer`) onto compact bbox
    AND 2-step `crop_obj / del_color_crop -> D4 / color_map` composition!
    """
    if profile.size_relation not in ("crop_smaller", "const_out"):
        return []
    found: list[InducedProgram] = []

    # F2. Multi-Object Top-Left Superposition onto `(max_oh, max_ow)` canvas!
    for conn, mcol in ((4, False), (8, True)):
        for rev_layer in (False, True):
            def _obj_superpose(g: Grid, _cn=conn, _mc=mcol, _rv=rev_layer) -> Grid | None:
                bg = detect_background_color(g)
                objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=_mc, compute_hv=False)
                if len(objs) < 2 or len(objs) > 16:
                    return None
                mh = max(o.height for o in objs)
                mw = max(o.width for o in objs)
                if mh > 15 or mw > 15:
                    return None
                ordered = list(reversed(objs)) if _rv else list(objs)
                canvas = [[bg] * mw for _ in range(mh)]
                for o in ordered:
                    r0, c0, _, _ = o.bbox
                    for r, c, col in o.pixel_colors:
                        if canvas[r - r0][c - c0] == bg:
                            canvas[r - r0][c - c0] = col
                return to_grid(canvas)

            if verify_zero_error(_obj_superpose, task):
                found.append(
                    InducedProgram(
                        expr=("s23_multi_obj_superpose", f"c{conn}", "rev" if rev_layer else "fwd"),
                        fn=_obj_superpose,
                        mdl_bits=10,
                        family="s23_obj_combinator",
                    )
                )

    # F3. 2-Step `Delete-Color-Crop -> D4` (covers rotated/flipped denoised crops!)
    d4_list: tuple[tuple[str, Callable[[Grid], Grid]], ...] = (
        ("rot90", op_rot90),
        ("rot180", op_rot180),
        ("rot270", op_rot270),
        ("flip_h", op_flip_h),
        ("flip_v", op_flip_v),
        ("transpose", op_transpose),
        ("anti_transpose", op_anti_transpose),
    )
    for drole in ("most_fg", "least_fg"):
        def _base_del(g: Grid, _dr=drole) -> Grid | None:
            bg = detect_background_color(g)
            dc = resolve_relational_color(g, _dr)
            cleaned = tuple(tuple(bg if c == dc else c for c in row) for row in g)
            return _crop_fg_simple(cleaned, bg)

        mid0 = _base_del(task.train[0].input)
        if mid0 is None or task.train[0].output is None:
            continue
        mh, mw = grid_shape(mid0)
        oh, ow = grid_shape(task.train[0].output)
        if (mh, mw) not in ((oh, ow), (ow, oh)):
            continue
        for dname, dfn in d4_list:
            def _del_d4(g: Grid, _bd=_base_del, _df=dfn) -> Grid | None:
                m = _bd(g)
                return _df(m) if m is not None else None

            if verify_zero_error(_del_d4, task):
                found.append(
                    InducedProgram(
                        expr=("s23_del_crop_d4", drole, dname),
                        fn=_del_d4,
                        mdl_bits=11,
                        family="s23_subgrid_select",
                    )
                )

    return found


def induce_physics_orientation_and_drop_engines(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """G1-G4: Orientation/Topology object recoloring, diagonal ray extension & wall bounce,
    and singleton drop-to-border projection (100% domain-general Core Knowledge).
    """
    found: list[InducedProgram] = []
    if profile.size_relation != "same_shape":
        return found

    train_inputs = [p.input for p in task.train]

    # G1. Object Orientation-Based Recoloring (`horiz (w > h)` vs `vert (h > w)` vs `square (h == w)`)!
    ori_map: dict[str, int] = {}
    ori_ok = True
    changed_ori = False
    for pair, (sg_in, _) in zip(task.train, pair_scenes):
        assert pair.output is not None
        g, t = pair.input, pair.output
        bg = detect_background_color(g)
        objs = sg_in.objects_4
        if len(objs) < 2:
            ori_ok = False
            break
        all_fg = {(r, c) for o in objs for r, c in o.pixels}
        h, w = grid_shape(g)
        if any(t[r][c] != bg for r in range(h) for c in range(w) if (r, c) not in all_fg):
            ori_ok = False
            break
        for o in objs:
            tag = "h" if o.width > o.height else ("v" if o.height > o.width else "sq")
            out_cols = {t[r][c] for r, c in o.pixels}
            if len(out_cols) != 1:
                ori_ok = False
                break
            oc = next(iter(out_cols))
            if oc != o.color:
                changed_ori = True
            prev = ori_map.get(tag)
            if prev is None:
                ori_map[tag] = oc
            elif prev != oc:
                ori_ok = False
                break
        if not ori_ok:
            break

    if ori_ok and changed_ori and len(set(ori_map.values())) >= 2:
        frozen_ori = dict(ori_map)

        def _ori_recolor(g: Grid, _om=frozen_ori) -> Grid | None:
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
            out = [[bg] * w for _ in range(h)]
            for o in objs:
                tag = "h" if o.width > o.height else ("v" if o.height > o.width else "sq")
                col = _om.get(tag, o.color)
                for r, c in o.pixels:
                    out[r][c] = col
            return to_grid(out)

        if verify_zero_error(_ori_recolor, task):
            found.append(
                InducedProgram(
                    expr=("s23_obj_recolor_orientation", str(len(frozen_ori))),
                    fn=_ori_recolor,
                    mdl_bits=10,
                    family="s23_obj_combinator",
                )
            )

    # G2. Diagonal Ray Extension & 90-Degree Wall Bounce from 2..4-pixel Diagonal Segments!
    for allow_bounce in (True, False):
        ray_cols: list[int] = []
        same_as_seed = True
        rb_ok = True
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            objs = extract_connected_objects(g, bg, connectivity=8, multicolor=False, compute_hv=False)
            diag_seeds: list[tuple[int, int, int, int, int]] = []
            for o in objs:
                if 2 <= o.area <= 5 and o.height == o.area and o.width == o.area:
                    # Pure 45-degree diagonal segment!
                    pts = sorted(o.pixels)
                    # Determine direction pointing into open bg
                    p0, p1 = pts[0], pts[-1]
                    sdr = 1 if p1[0] > p0[0] else -1
                    sdc = 1 if p1[1] > p0[1] else -1
                    # Try both ends (p1 going (+sdr,+sdc) and p0 going (-sdr,-sdc))
                    for (sr, sc), (dr, dc) in ((p1, (sdr, sdc)), (p0, (-sdr, -sdc))):
                        nr, nc = sr + dr, sc + dc
                        if 0 <= nr < h and 0 <= nc < w and g[nr][nc] == bg:
                            diag_seeds.append((sr, sc, dr, dc, o.color))
            if not diag_seeds or len(diag_seeds) > 4:
                rb_ok = False
                break
            drawn: dict[tuple[int, int], int] = {}
            for sr, sc, dr, dc, col in diag_seeds:
                cr, cc, cdr, cdc = sr, sc, dr, dc
                for _ in range(h + w + 10):
                    nr, nc = cr + cdr, cc + cdc
                    if not (0 <= nr < h and 0 <= nc < w):
                        break
                    if g[nr][nc] != bg:
                        if not allow_bounce:
                            break
                        # Check wall reflection (horizontal vs vertical wall)
                        hit_v = 0 <= cr + cdr < h and g[cr + cdr][cc] != bg
                        hit_h = 0 <= cc + cdc < w and g[cr][cc + cdc] != bg
                        if hit_v and not hit_h:
                            cdr = -cdr
                        elif hit_h and not hit_v:
                            cdc = -cdc
                        else:
                            # Reflect along the axis that keeps us in bg
                            if 0 <= cr - cdr < h and 0 <= cc + cdc < w and g[cr - cdr][cc + cdc] == bg:
                                cdr = -cdr
                            elif 0 <= cr + cdr < h and 0 <= cc - cdc < w and g[cr + cdr][cc - cdc] == bg:
                                cdc = -cdc
                            else:
                                break
                        nr, nc = cr + cdr, cc + cdc
                        if not (0 <= nr < h and 0 <= nc < w) or g[nr][nc] != bg:
                            break
                    cr, cc = nr, nc
                    drawn[(cr, cc)] = col
            if not drawn:
                rb_ok = False
                break
            obs_rc: set[int] = set()
            for r in range(h):
                for c in range(w):
                    if (r, c) in drawn:
                        if t[r][c] == bg:
                            rb_ok = False
                            break
                        if t[r][c] != drawn[(r, c)]:
                            same_as_seed = False
                        obs_rc.add(t[r][c])
                    elif t[r][c] != g[r][c]:
                        rb_ok = False
                        break
                if not rb_ok:
                    break
            if not rb_ok or (not same_as_seed and len(obs_rc) > 1):
                rb_ok = False
                break
            ray_cols.append(next(iter(obs_rc)))

        if rb_ok and ray_cols:
            cr, r_mdl = ("seed_color", 2) if same_as_seed else infer_color_role_for_constant(train_inputs, ray_cols)
            if cr:
                def _diag_bounce(g: Grid, _ab=allow_bounce, _cr=cr) -> Grid:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    objs = extract_connected_objects(g, bg, connectivity=8, multicolor=False, compute_hv=False)
                    fixed = 0 if _cr == "seed_color" else resolve_relational_color(g, _cr)
                    out = [list(row) for row in g]
                    for o in objs:
                        if 2 <= o.area <= 5 and o.height == o.area and o.width == o.area:
                            pts = sorted(o.pixels)
                            p0, p1 = pts[0], pts[-1]
                            sdr = 1 if p1[0] > p0[0] else -1
                            sdc = 1 if p1[1] > p0[1] else -1
                            pc = o.color if _cr == "seed_color" else fixed
                            for (sr, sc), (dr, dc) in ((p1, (sdr, sdc)), (p0, (-sdr, -sdc))):
                                nr, nc = sr + dr, sc + dc
                                if not (0 <= nr < h and 0 <= nc < w and g[nr][nc] == bg):
                                    continue
                                cr_p, cc_p, cdr, cdc = sr, sc, dr, dc
                                for _ in range(h + w + 10):
                                    nr, nc = cr_p + cdr, cc_p + cdc
                                    if not (0 <= nr < h and 0 <= nc < w):
                                        break
                                    if g[nr][nc] != bg:
                                        if not _ab:
                                            break
                                        hit_v = 0 <= cr_p + cdr < h and g[cr_p + cdr][cc_p] != bg
                                        hit_h = 0 <= cc_p + cdc < w and g[cr_p][cc_p + cdc] != bg
                                        if hit_v and not hit_h:
                                            cdr = -cdr
                                        elif hit_h and not hit_v:
                                            cdc = -cdc
                                        elif 0 <= cr_p - cdr < h and 0 <= cc_p + cdc < w and g[cr_p - cdr][cc_p + cdc] == bg:
                                            cdr = -cdr
                                        elif 0 <= cr_p + cdr < h and 0 <= cc_p - cdc < w and g[cr_p + cdr][cc_p - cdc] == bg:
                                            cdc = -cdc
                                        else:
                                            break
                                        nr, nc = cr_p + cdr, cc_p + cdc
                                        if not (0 <= nr < h and 0 <= nc < w) or g[nr][nc] != bg:
                                            break
                                    cr_p, cc_p = nr, nc
                                    out[cr_p][cc_p] = pc
                    return to_grid(out)

                if verify_zero_error(_diag_bounce, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_diag_ray_physics", "bounce" if allow_bounce else "straight", cr),
                            fn=_diag_bounce,
                            mdl_bits=10 + r_mdl,
                            family="s23_ray_projection",
                        )
                    )

    # G3. Drop Singletons Straight onto Opposite Border Floor Line (replacing floor cell)!
    for border_dir in ("bottom", "top", "left", "right"):
        def _drop_singletons_border(g: Grid, _bd=border_dir) -> Grid | None:
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
            dots = [o for o in objs if o.area == 1]
            if not dots or len(dots) == len(objs):
                return None
            out = [list(row) for row in g]
            for d in dots:
                r, c, col = d.pixel_colors[0]
                out[r][c] = bg
                if _bd == "bottom":
                    out[h - 1][c] = col
                elif _bd == "top":
                    out[0][c] = col
                elif _bd == "left":
                    out[r][0] = col
                else:
                    out[r][w - 1] = col
            return to_grid(out)

        if verify_zero_error(_drop_singletons_border, task):
            found.append(
                InducedProgram(
                    expr=("s23_drop_singletons_border", border_dir),
                    fn=_drop_singletons_border,
                    mdl_bits=10,
                    family="s23_voronoi_motion",
                )
            )

    return found


S23_COMPOSABLE_UNARY_OPS: tuple[UnaryOpSpec, ...] = (
    UnaryOpSpec("s23_sym_fg_hv", _op_sym_fg_hv, "same_shape", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("s23_sym_fg_h", _op_sym_fg_h, "same_shape", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("s23_sym_fg_v", _op_sym_fg_v, "same_shape", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("s23_sym_fg_rot180", _op_sym_fg_rot180, "same_shape", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("s23_crop_denoised_8", _op_crop_denoised_8, "crop_smaller", "color_preserved", "object_filter_crop", 9),
    UnaryOpSpec("s23_keep_has_hole", _op_keep_has_hole, "same_shape", "color_preserved", "object_recolor_topo", 9),
    UnaryOpSpec("s23_keep_interior_only", _op_keep_interior_only, "same_shape", "color_preserved", "object_recolor_topo", 9),
    UnaryOpSpec("s23_quad_center_mirror", _op_quad_center_mirror, "scale_up", "color_preserved", "periodic_tile", 9),
    UnaryOpSpec("s23_fill_all_mode_color", _op_fill_all_mode_color, "same_shape", "color_reduced", "object_recolor_topo", 8),
    UnaryOpSpec("s23_fill_all_mode_fg", _op_fill_all_mode_fg, "same_shape", "color_reduced", "object_recolor_topo", 8),
    UnaryOpSpec("s23_pad_edge_extrude_1", _op_pad_edge_extrude_1, "expand_larger", "color_preserved", "periodic_tile", 9),
    UnaryOpSpec("s23_keep_unique_color_pixel", _op_keep_unique_color_pixel, "same_shape", "color_reduced", "object_filter_crop", 9),
)


def run_all_s23_visual_engines(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """Run all Stage S23 orthogonal visual engines and return RDC-verified programs."""
    out: list[InducedProgram] = []
    out.extend(induce_fg_bbox_and_grid_sym_highlight(task, profile))
    out.extend(induce_per_color_line_and_intersection_rules(task, profile))
    out.extend(induce_voronoi_and_color_anchor_motion(task, profile, pair_scenes))
    out.extend(induce_row_col_property_transforms(task, profile))
    out.extend(induce_socket_fit_programs(task, profile))
    out.extend(induce_1x1_and_color_summary_programs(task, profile))
    out.extend(induce_subgrid_and_color_delete_crop(task, profile))
    out.extend(induce_extended_core_knowledge_engines(task, profile, pair_scenes))
    out.extend(induce_multi_object_superpose_and_2step_crop(task, profile))
    out.extend(induce_physics_orientation_and_drop_engines(task, profile, pair_scenes))
    return out
