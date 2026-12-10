"""Stage S23 Part B1 — Grid-Divider Subpanel Algebra & Symbolic Output-Canvas Synthesizer.

Pure CPU-native Python 3.11+ stdlib only. Zero hardcoded ARC task IDs or neural/LLM calls.
Composes cleanly with `research.arc_agi_s20` and Mirror 7's `LeeArcSSP` / `QuotientEGraph`.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence

from research.arc_agi_s20.contracts import ArcTask, Grid, grid_shape, is_valid_grid, to_grid
from research.arc_agi_s20.dsl import InducedProgram, verify_zero_error
from research.arc_agi_s20.perception import (
    SceneGraph,
    TaskVisualProfile,
    VisualObject,
    detect_background_color,
    detect_grid_separators,
    extract_connected_objects,
)


def resolve_relational_color(grid: Grid, role: str, *, sep_color: int | None = None) -> int:
    """Map an abstract relational color role (`bg`, `most_fg`, `least_fg`, `second_fg`, `sep_color`) to concrete color 0..9."""
    bg = detect_background_color(grid)
    if role == "bg":
        return bg
    if role == "sep_color" and sep_color is not None:
        return sep_color
    cnt = Counter(c for row in grid for c in row if c != bg and (sep_color is None or c != sep_color))
    if not cnt:
        cnt = Counter(c for row in grid for c in row if c != bg)
    if not cnt:
        return 1 if bg == 0 else 0
    ordered = sorted(cnt.keys(), key=lambda c: (-cnt[c], c))
    if role == "most_fg":
        return ordered[0]
    if role == "least_fg":
        return min(cnt.keys(), key=lambda c: (cnt[c], c))
    if role == "second_fg":
        return ordered[1] if len(ordered) >= 2 else ordered[0]
    if role == "max_fg_id":
        return max(cnt.keys())
    if role == "min_fg_id":
        return min(cnt.keys())
    if role.startswith("const_"):
        return int(role.split("_", 1)[1])
    return ordered[0]


def infer_color_role_for_constant(
    grids: Sequence[Grid],
    target_colors: Sequence[int],
    *,
    sep_colors: Sequence[int | None] | None = None,
) -> tuple[str, int]:
    """Lift concrete output colors observed across training demos to the lowest-MDL relational role
    (preferring relational roles over `const_c` whenever relational role matches across all demos!).
    """
    seps = sep_colors if sep_colors is not None else [None] * len(grids)
    for role, mdl_pen in (
        ("most_fg", 3),
        ("least_fg", 3),
        ("second_fg", 4),
        ("sep_color", 4),
        ("bg", 2),
    ):
        if role == "sep_color" and any(s is None for s in seps):
            continue
        if all(
            resolve_relational_color(g, role, sep_color=sc) == tc
            for g, tc, sc in zip(grids, target_colors, seps)
        ):
            return (role, mdl_pen)
    if len(set(target_colors)) == 1:
        return (f"const_{target_colors[0]}", 5)
    return ("", 99)


def extract_subpanel_grid(grid: Grid) -> tuple[tuple[tuple[Grid, ...], ...], int, int | None, str] | None:
    """Extract an `R x C` grid of equal-sized subpanels (`1x2`, `2x1`, `2x2`, `2x3`, `3x1`, `3x3`, etc.).

    Returns `(panels_2d, bg_color, sep_color, layout_tag)` or `None`.
    Supports:
    1. Explicit uniform row/col divider lines (`detect_grid_separators`).
    2. Dotted/partial grid-divider lines (>= 60% single non-bg color along periodic row/col strides).
    3. Exact Divider-Free Half/Third Splits (`1x2`, `2x1`, `2x2`, `1x3`, `3x1`) when dimensions divide evenly.
    """
    bg = detect_background_color(grid)
    seps = detect_grid_separators(grid, bg)
    if seps.uniform_panels and seps.panels and (seps.panel_rows * seps.panel_cols >= 2):
        return (seps.panels, bg, seps.sep_color, f"sep_{seps.panel_rows}x{seps.panel_cols}")

    h, w = grid_shape(grid)
    # Check partial / occluded periodic divider lattice (e.g. grid lines crossed by foreground)
    cnt = Counter(c for row in grid for c in row if c != bg)
    for cand_sc, _n in cnt.most_common(3):
        r_lines = [r for r in range(1, h - 1) if sum(1 for c in range(w) if grid[r][c] == cand_sc) * 5 >= w * 4]
        c_lines = [c for c in range(1, w - 1) if sum(1 for r in range(h) if grid[r][c] == cand_sc) * 5 >= h * 4]
        if not r_lines and not c_lines:
            continue
        r_bounds = [-1] + r_lines + [h]
        c_bounds = [-1] + c_lines + [w]
        r_spans = [(r_bounds[i] + 1, r_bounds[i + 1]) for i in range(len(r_bounds) - 1) if r_bounds[i + 1] > r_bounds[i] + 1]
        c_spans = [(c_bounds[i] + 1, c_bounds[i + 1]) for i in range(len(c_bounds) - 1) if c_bounds[i + 1] > c_bounds[i] + 1]
        if len(r_spans) * len(c_spans) >= 2:
            hs = {b - a for a, b in r_spans}
            ws = {b - a for a, b in c_spans}
            if len(hs) == 1 and len(ws) == 1:
                panels = tuple(
                    tuple(tuple(tuple(grid[r][ca:cb]) for r in range(ra, rb)) for ca, cb in c_spans)
                    for ra, rb in r_spans
                )
                return (panels, bg, cand_sc, f"psep_{len(r_spans)}x{len(c_spans)}")

    return None


def extract_even_split_panels(grid: Grid, pr: int, pc: int) -> tuple[tuple[Grid, ...], ...] | None:
    """Split `grid` directly into `pr x pc` equal subpanels without separator lines."""
    h, w = grid_shape(grid)
    if h % pr != 0 or w % pc != 0:
        return None
    ph, pw = h // pr, w // pc
    if ph < 1 or pw < 1:
        return None
    return tuple(
        tuple(
            tuple(tuple(grid[ri * ph + r][ci * pw + c] for c in range(pw)) for r in range(ph))
            for ci in range(pc)
        )
        for ri in range(pr)
    )


def _eval_panel_bool_mask(panels_flat: Sequence[Grid], bg: int, op_mode: str) -> list[list[bool]]:
    ph, pw = grid_shape(panels_flat[0])
    n = len(panels_flat)
    mask = [[False] * pw for _ in range(ph)]
    for r in range(ph):
        for c in range(pw):
            vals = [p[r][c] != bg for p in panels_flat]
            cnt = sum(1 for v in vals if v)
            if op_mode == "OR":
                act = cnt > 0
            elif op_mode == "AND":
                act = cnt == n
            elif op_mode == "XOR":
                act = (cnt % 2) == 1
            elif op_mode == "NOR":
                act = cnt == 0
            elif op_mode == "EXACT_ONE":
                act = cnt == 1
            elif op_mode == "MAJORITY":
                act = cnt * 2 > n
            elif op_mode == "MINORITY":
                act = 0 < cnt and (cnt * 2 < n)
            elif op_mode == "DIFF_01" and n >= 2:
                act = vals[0] and not vals[1]
            elif op_mode == "DIFF_10" and n >= 2:
                act = vals[1] and not vals[0]
            elif op_mode == "NAND":
                act = cnt < n
            else:
                act = False
            mask[r][c] = act
    return mask


def _panel_select(panels_flat: Sequence[Grid], bg: int, sel_mode: str) -> Grid | None:
    if len(panels_flat) < 2:
        return None
    if sel_mode == "unique_exact":
        freq = Counter(panels_flat)
        uniq = [p for p in panels_flat if freq[p] == 1]
        return uniq[0] if len(uniq) == 1 else None
    if sel_mode == "unique_binary_mask":
        masks = [tuple(tuple(1 if c != bg else 0 for c in row) for row in p) for p in panels_flat]
        freq_m = Counter(masks)
        hits = [p for p, m in zip(panels_flat, masks) if freq_m[m] == 1]
        return hits[0] if len(hits) == 1 else None
    if sel_mode == "unique_color_set":
        csets = [frozenset(c for row in p for c in row if c != bg) for p in panels_flat]
        freq_c = Counter(csets)
        hits = [p for p, cs in zip(panels_flat, csets) if freq_c[cs] == 1]
        return hits[0] if len(hits) == 1 else None
    if sel_mode == "most_pixels":
        scored = sorted(
            ((sum(1 for row in p for c in row if c != bg), -idx, p) for idx, p in enumerate(panels_flat)),
            reverse=True,
        )
        if len(scored) >= 2 and scored[0][0] == scored[1][0]:
            return None
        return scored[0][2]
    if sel_mode == "least_pixels":
        non_empty = [
            (sum(1 for row in p for c in row if c != bg), idx, p)
            for idx, p in enumerate(panels_flat)
            if any(c != bg for row in p for c in row)
        ]
        if not non_empty:
            return None
        non_empty.sort()
        if len(non_empty) >= 2 and non_empty[0][0] == non_empty[1][0]:
            return None
        return non_empty[0][2]
    if sel_mode == "most_colors":
        scored = sorted(
            ((len({c for row in p for c in row if c != bg}), sum(1 for row in p for c in row if c != bg), -idx, p) for idx, p in enumerate(panels_flat)),
            reverse=True,
        )
        return scored[0][3]
    if sel_mode == "sym_panel":
        hits = [
            p for p in panels_flat
            if any(c != bg for row in p for c in row)
            and all(row == tuple(reversed(row)) for row in p)
        ]
        return hits[0] if len(hits) == 1 else None
    return None


def induce_subpanel_algebra_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    """Synthesize Grid-Divider Subpanel Algebra programs (selection, boolean/color overlay, fractal & lattice)."""
    found: list[InducedProgram] = []

    # Collect divider-based subpanels across all training demos
    demo_panels = [extract_subpanel_grid(p.input) for p in task.train]
    if all(dp is not None for dp in demo_panels):
        p_shapes = [grid_shape(dp[0][0][0]) for dp in demo_panels if dp is not None]
        t_shapes = [grid_shape(p.output) for p in task.train if p.output is not None]

        # A. Output shape == single subpanel shape: search Panel Selection & Bitwise/Color Overlay Algebra!
        if p_shapes == t_shapes:
            for sel_mode in (
                "unique_exact",
                "unique_binary_mask",
                "unique_color_set",
                "most_pixels",
                "least_pixels",
                "most_colors",
                "sym_panel",
            ):
                def _sel_fn(g: Grid, _m=sel_mode) -> Grid | None:
                    info = extract_subpanel_grid(g)
                    if info is None:
                        return None
                    p2d, bg, _sc, _tag = info
                    flat = [p for prow in p2d for p in prow]
                    return _panel_select(flat, bg, _m)

                if verify_zero_error(_sel_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_panel_select", sel_mode),
                            fn=_sel_fn,
                            mdl_bits=10,
                            family="s23_subpanel_select",
                        )
                    )

            # Layer priority overlay (first non-bg panel pixel vs last non-bg panel pixel)
            for rev_order in (False, True):
                def _layer_fn(g: Grid, _rev=rev_order) -> Grid | None:
                    info = extract_subpanel_grid(g)
                    if info is None:
                        return None
                    p2d, bg, _sc, _tag = info
                    flat = [p for prow in p2d for p in prow]
                    if _rev:
                        flat = list(reversed(flat))
                    ph, pw = grid_shape(flat[0])
                    out = [[bg] * pw for _ in range(ph)]
                    for r in range(ph):
                        for c in range(pw):
                            for p in flat:
                                if p[r][c] != bg:
                                    out[r][c] = p[r][c]
                                    break
                    return to_grid(out)

                if verify_zero_error(_layer_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_panel_layer_overlay", "last" if rev_order else "first"),
                            fn=_layer_fn,
                            mdl_bits=10,
                            family="s23_subpanel_algebra",
                        )
                    )

            # Bitwise Panel Algebra mapped directly to deduced relational or constant output color!
            for op_mode in ("OR", "AND", "XOR", "NOR", "DIFF_01", "DIFF_10", "EXACT_ONE", "MAJORITY", "MINORITY", "NAND"):
                obs_fg_colors: list[int] = []
                obs_bg_colors: list[int] = []
                seps_list: list[int | None] = []
                consistent_mask = True
                for pair, dp in zip(task.train, demo_panels):
                    assert pair.output is not None and dp is not None
                    p2d, bg, sc, _ = dp
                    seps_list.append(sc)
                    flat = [p for prow in p2d for p in prow]
                    mask = _eval_panel_bool_mask(flat, bg, op_mode)
                    ph, pw = grid_shape(flat[0])
                    t_true: set[int] = set()
                    t_false: set[int] = set()
                    for r in range(ph):
                        for c in range(pw):
                            if mask[r][c]:
                                t_true.add(pair.output[r][c])
                            else:
                                t_false.add(pair.output[r][c])
                    if len(t_true) > 1 or len(t_false) > 1:
                        consistent_mask = False
                        break
                    if t_true and t_false and next(iter(t_true)) == next(iter(t_false)):
                        consistent_mask = False
                        break
                    obs_fg_colors.append(next(iter(t_true)) if t_true else -1)
                    obs_bg_colors.append(next(iter(t_false)) if t_false else bg)

                if consistent_mask and any(c >= 0 for c in obs_fg_colors):
                    # Fill any demo that had 0 True pixels with the modal observed color
                    valid_fgs = [c for c in obs_fg_colors if c >= 0]
                    filled_fgs = [c if c >= 0 else valid_fgs[0] for c in obs_fg_colors]
                    fg_role, role_mdl = infer_color_role_for_constant(
                        [p.input for p in task.train],
                        filled_fgs,
                        sep_colors=seps_list,
                    )
                    bg_role, _ = infer_color_role_for_constant(
                        [p.input for p in task.train],
                        obs_bg_colors,
                        sep_colors=seps_list,
                    )
                    if fg_role and bg_role:
                        def _bool_alg_fn(
                            g: Grid,
                            _op=op_mode,
                            _fgr=fg_role,
                            _bgr=bg_role,
                        ) -> Grid | None:
                            info = extract_subpanel_grid(g)
                            if info is None:
                                return None
                            p2d, bg, sc, _ = info
                            flat = [p for prow in p2d for p in prow]
                            mask = _eval_panel_bool_mask(flat, bg, _op)
                            fg_c = resolve_relational_color(g, _fgr, sep_color=sc)
                            bg_c = resolve_relational_color(g, _bgr, sep_color=sc)
                            ph, pw = grid_shape(flat[0])
                            return tuple(
                                tuple(fg_c if mask[r][c] else bg_c for c in range(pw))
                                for r in range(ph)
                            )

                        if verify_zero_error(_bool_alg_fn, task):
                            found.append(
                                InducedProgram(
                                    expr=("s23_panel_bool", op_mode, fg_role, bg_role),
                                    fn=_bool_alg_fn,
                                    mdl_bits=9 + role_mdl,
                                    family="s23_subpanel_algebra",
                                )
                            )

        # B. Same-shape Panel Lattice Operations (Panel-Fractal Expansion, Template Stamp, Crossword Connect)
        if profile.size_relation == "same_shape":
            # B1. Panel-Fractal Expansion: select winning `R x C` subpanel `P` (where `P` itself has shape `R x C`)
            # and fill entire panel `(r, c)` with `P[r][c]` keeping separator lines intact!
            for sel_mode in ("least_pixels", "most_pixels", "unique_exact", "unique_color_set", "most_colors"):
                def _panel_fractal(g: Grid, _sm=sel_mode) -> Grid | None:
                    info = extract_subpanel_grid(g)
                    if info is None:
                        return None
                    p2d, bg, sc, _ = info
                    pr, pc = len(p2d), len(p2d[0])
                    flat = [p for prow in p2d for p in prow]
                    chosen = _panel_select(flat, bg, _sm)
                    if chosen is None or grid_shape(chosen) != (pr, pc):
                        return None
                    seps = detect_grid_separators(g, bg)
                    if not seps.uniform_panels:
                        return None
                    h, w = grid_shape(g)
                    out = [list(row) for row in g]
                    r_bounds = [-1] + list(seps.sep_rows) + [h]
                    c_bounds = [-1] + list(seps.sep_cols) + [w]
                    for ri in range(pr):
                        ra, rb = r_bounds[ri] + 1, r_bounds[ri + 1]
                        for ci in range(pc):
                            ca, cb = c_bounds[ci] + 1, c_bounds[ci + 1]
                            fill_c = chosen[ri][ci]
                            for r in range(ra, rb):
                                for c in range(ca, cb):
                                    out[r][c] = fill_c
                    return to_grid(out)

                if verify_zero_error(_panel_fractal, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_panel_fractal_expand", sel_mode),
                            fn=_panel_fractal,
                            mdl_bits=11,
                            family="s23_subpanel_fractal",
                        )
                    )

            # B2. Subpanel Template Completion across Lattice: take `most_pixels` panel `T` and complete
            # missing pixels of `T` in every other panel using `sep_color` (or `T`'s pixel color)!
            for fill_with_sep in (True, False):
                def _panel_complete_tpl(g: Grid, _fws=fill_with_sep) -> Grid | None:
                    bg = detect_background_color(g)
                    seps = detect_grid_separators(g, bg)
                    if not seps.uniform_panels or not seps.panels or seps.sep_color is None:
                        return None
                    flat = [p for prow in seps.panels for p in prow]
                    tpl = _panel_select(flat, bg, "most_pixels")
                    if tpl is None:
                        return None
                    h, w = grid_shape(g)
                    out = [list(row) for row in g]
                    r_bounds = [-1] + list(seps.sep_rows) + [h]
                    c_bounds = [-1] + list(seps.sep_cols) + [w]
                    ph, pw = grid_shape(tpl)
                    for ri in range(seps.panel_rows):
                        ra = r_bounds[ri] + 1
                        for ci in range(seps.panel_cols):
                            ca = c_bounds[ci] + 1
                            p = seps.panels[ri][ci]
                            if not any(c != bg for row in p for c in row):
                                continue
                            for dr in range(ph):
                                for dc in range(pw):
                                    if tpl[dr][dc] != bg and out[ra + dr][ca + dc] == bg:
                                        out[ra + dr][ca + dc] = seps.sep_color if _fws else tpl[dr][dc]
                    return to_grid(out)

                if verify_zero_error(_panel_complete_tpl, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_panel_template_complete", "sep" if fill_with_sep else "orig"),
                            fn=_panel_complete_tpl,
                            mdl_bits=11,
                            family="s23_subpanel_algebra",
                        )
                    )

            # B3. Lattice Crossword Same-Color Row/Col Panel Bridge (connect identical solid-colored cells in lattice!)
            def _panel_crossword_bridge(g: Grid) -> Grid | None:
                bg = detect_background_color(g)
                seps = detect_grid_separators(g, bg)
                if not seps.uniform_panels or not seps.panels or seps.sep_color is None:
                    return None
                pr, pc = seps.panel_rows, seps.panel_cols
                if pr < 2 and pc < 2:
                    return None
                cell_col = [[bg] * pc for _ in range(pr)]
                for ri in range(pr):
                    for ci in range(pc):
                        cnt = Counter(
                            c for row in seps.panels[ri][ci] for c in row if c != bg and c != seps.sep_color
                        )
                        if cnt:
                            cell_col[ri][ci] = cnt.most_common(1)[0][0]
                fill_col = [row[:] for row in cell_col]
                for ri in range(pr):
                    by_c: dict[int, list[int]] = {}
                    for ci in range(pc):
                        if cell_col[ri][ci] != bg:
                            by_c.setdefault(cell_col[ri][ci], []).append(ci)
                    for col, cis in by_c.items():
                        if len(cis) >= 2:
                            for ci in range(cis[0], cis[-1] + 1):
                                if fill_col[ri][ci] == bg:
                                    fill_col[ri][ci] = col
                for ci in range(pc):
                    by_c = {}
                    for ri in range(pr):
                        if cell_col[ri][ci] != bg:
                            by_c.setdefault(cell_col[ri][ci], []).append(ri)
                    for col, ris in by_c.items():
                        if len(ris) >= 2:
                            for ri in range(ris[0], ris[-1] + 1):
                                if fill_col[ri][ci] == bg:
                                    fill_col[ri][ci] = col
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                r_bounds = [-1] + list(seps.sep_rows) + [h]
                c_bounds = [-1] + list(seps.sep_cols) + [w]
                for ri in range(pr):
                    ra, rb = r_bounds[ri] + 1, r_bounds[ri + 1]
                    for ci in range(pc):
                        if fill_col[ri][ci] != bg and cell_col[ri][ci] == bg:
                            ca, cb = c_bounds[ci] + 1, c_bounds[ci + 1]
                            for r in range(ra, rb):
                                for c in range(ca, cb):
                                    out[r][c] = fill_col[ri][ci]
                return to_grid(out)

            if verify_zero_error(_panel_crossword_bridge, task):
                found.append(
                    InducedProgram(
                        expr=("s23_panel_crossword_bridge",),
                        fn=_panel_crossword_bridge,
                        mdl_bits=11,
                        family="s23_subpanel_algebra",
                    )
                )

    # C. Divider-Free Even-Split Subpanel Algebra (`1x2`, `2x1`, `2x2`, `1x3`, `3x1`)
    for pr, pc in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 1)):
        splits = [extract_even_split_panels(p.input, pr, pc) for p in task.train]
        if any(sp is None for sp in splits):
            continue
        sp_shapes = [grid_shape(sp[0][0]) for sp in splits if sp is not None]
        t_shapes = [grid_shape(p.output) for p in task.train if p.output is not None]
        if sp_shapes != t_shapes:
            continue
        for op_mode in ("OR", "AND", "XOR", "NOR", "DIFF_01", "DIFF_10", "MAJORITY"):
            obs_fgs: list[int] = []
            obs_bgs: list[int] = []
            ok = True
            for pair, sp in zip(task.train, splits):
                assert pair.output is not None and sp is not None
                bg = detect_background_color(pair.input)
                flat = [p for prow in sp for p in prow]
                mask = _eval_panel_bool_mask(flat, bg, op_mode)
                ph, pw = grid_shape(flat[0])
                tt = {pair.output[r][c] for r in range(ph) for c in range(pw) if mask[r][c]}
                tf = {pair.output[r][c] for r in range(ph) for c in range(pw) if not mask[r][c]}
                if len(tt) > 1 or len(tf) > 1 or (tt and tf and next(iter(tt)) == next(iter(tf))):
                    ok = False
                    break
                obs_fgs.append(next(iter(tt)) if tt else -1)
                obs_bgs.append(next(iter(tf)) if tf else bg)
            if ok and any(c >= 0 for c in obs_fgs):
                vf = [c for c in obs_fgs if c >= 0]
                ff = [c if c >= 0 else vf[0] for c in obs_fgs]
                fg_role, role_mdl = infer_color_role_for_constant([p.input for p in task.train], ff)
                bg_role, _ = infer_color_role_for_constant([p.input for p in task.train], obs_bgs)
                if fg_role and bg_role:
                    def _even_bool(
                        g: Grid,
                        _pr=pr,
                        _pc=pc,
                        _op=op_mode,
                        _fgr=fg_role,
                        _bgr=bg_role,
                    ) -> Grid | None:
                        sp = extract_even_split_panels(g, _pr, _pc)
                        if sp is None:
                            return None
                        bg = detect_background_color(g)
                        flat = [p for prow in sp for p in prow]
                        mask = _eval_panel_bool_mask(flat, bg, _op)
                        fg_c = resolve_relational_color(g, _fgr)
                        bg_c = resolve_relational_color(g, _bgr)
                        ph, pw = grid_shape(flat[0])
                        return tuple(
                            tuple(fg_c if mask[r][c] else bg_c for c in range(pw))
                            for r in range(ph)
                        )

                    if verify_zero_error(_even_bool, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_even_split_bool", f"{pr}x{pc}", op_mode, fg_role),
                                fn=_even_bool,
                                mdl_bits=10 + role_mdl,
                                family="s23_subpanel_algebra",
                            )
                        )

    return found


def _count_feature_on_grid(g: Grid, count_kind: str) -> tuple[int, int]:
    """Return `(count_value, primary_color)` for a symbolic object/pixel counting rule."""
    bg = detect_background_color(g)
    if count_kind == "n_objs_4":
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        dom = resolve_relational_color(g, "most_fg")
        return (len(objs), dom)
    if count_kind == "n_objs_8_fg":
        objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True, compute_hv=False)
        dom = resolve_relational_color(g, "most_fg")
        return (len(objs), dom)
    if count_kind == "n_squares_2x2":
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        sq = [o for o in objs if o.is_rect and o.height == 2 and o.width == 2]
        col = sq[0].color if sq else resolve_relational_color(g, "most_fg")
        return (len(sq), col)
    if count_kind == "n_rects_ge2":
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        rc = [o for o in objs if o.is_rect and o.area >= 2]
        col = rc[0].color if rc else resolve_relational_color(g, "most_fg")
        return (len(rc), col)
    if count_kind == "n_holes_total":
        objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False, compute_hv=False)
        return (sum(o.holes for o in objs), resolve_relational_color(g, "most_fg"))
    if count_kind == "n_distinct_fg_colors":
        cols = {c for row in g for c in row if c != bg}
        return (len(cols), resolve_relational_color(g, "most_fg"))
    if count_kind == "n_least_fg_pixels":
        lc = resolve_relational_color(g, "least_fg")
        return (sum(1 for row in g for c in row if c == lc), lc)
    if count_kind == "n_most_fg_pixels":
        mc = resolve_relational_color(g, "most_fg")
        return (sum(1 for row in g for c in row if c == mc), mc)
    return (0, 1)


def induce_symbolic_output_canvas_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """Synthesize non-same-shape Symbolic Output-Canvas programs:
    1. Anchor-aligned multi-object re-assembly onto cropped anchor canvas.
    2. Cropped non-singleton main cluster / selected color role bbox.
    3. Periodic 1D/2D continuation (`H -> H_out` or `W -> W_out`, e.g. `6x3 -> 9x3`) with optional color role map.
    4. Object-count / pixel-count progress bars & `(1, n)` / `(n, 1)` / `(1, W)` symbolic bars.
    5. Sorted color-frequency histogram bars & 2x2 D4-mirror quadrant expansions.
    """
    found: list[InducedProgram] = []
    if profile.size_relation == "same_shape":
        return found

    # -----------------------------------------------------------------------
    # 1. Anchor-Marker Multi-Object Re-Assembly onto Target Canvas!
    #    (Scattered multicolor components each share a common anchor color `c_anc`;
    #     aligning every component's `c_anc` pixel(s) onto the stationary frame/anchor object
    #     or centered `(3x3)`/`(kxk)` canvas reconstructs the exact composite!)
    # -----------------------------------------------------------------------
    if profile.size_relation in ("crop_smaller", "const_out"):
        common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
        for pair in task.train[1:]:
            bg_p = detect_background_color(pair.input)
            common_fg &= {c for row in pair.input for c in row if c != bg_p}

        for anc_col in sorted(common_fg):
            for out_radius in (1, 2):
                side = 2 * out_radius + 1
                if all(grid_shape(p.output) == (side, side) for p in task.train if p.output is not None):
                    def _anchor_assemble_centered(g: Grid, _ac=anc_col, _rad=out_radius) -> Grid | None:
                        bg = detect_background_color(g)
                        s = 2 * _rad + 1
                        objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True, compute_hv=False)
                        canvas = [[bg] * s for _ in range(s)]
                        canvas[_rad][_rad] = _ac
                        matched_any = False
                        for o in objs:
                            anc_pts = [(r, c) for r, c, col in o.pixel_colors if col == _ac]
                            if len(anc_pts) != 1:
                                continue
                            ar, ac = anc_pts[0]
                            matched_any = True
                            for r, c, col in o.pixel_colors:
                                if col == _ac:
                                    continue
                                nr = _rad + (r - ar)
                                nc = _rad + (c - ac)
                                if 0 <= nr < s and 0 <= nc < s:
                                    canvas[nr][nc] = col
                        return to_grid(canvas) if matched_any else None

                    if verify_zero_error(_anchor_assemble_centered, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_canvas_anchor_reassemble", f"r{out_radius}", f"c{anc_col}"),
                                fn=_anchor_assemble_centered,
                                mdl_bits=12,
                                family="s23_symbolic_canvas",
                            )
                        )

        # Denoised Main-Object Crop: remove isolated 1-pixel noise dots (4-conn or 8-conn), then crop tight fg bbox!
        for conn in (4, 8):
            def _crop_denoised_fg(g: Grid, _cn=conn) -> Grid | None:
                bg = detect_background_color(g)
                objs = extract_connected_objects(g, bg, connectivity=_cn, multicolor=True, compute_hv=False)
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

            if verify_zero_error(_crop_denoised_fg, task):
                found.append(
                    InducedProgram(
                        expr=("s23_canvas_crop_denoised", f"conn{conn}"),
                        fn=_crop_denoised_fg,
                        mdl_bits=10,
                        family="s23_symbolic_canvas",
                    )
                )

    # -----------------------------------------------------------------------
    # 2. Symbolic Object-Count / Pixel-Count Bars & Progress Bars!
    #    Covers `(1, n)`, `(n, 1)`, and fixed-length `(1, W_const)` / `(H_const, 1)` bars!
    # -----------------------------------------------------------------------
    out_shapes = [grid_shape(p.output) for p in task.train if p.output is not None]
    if all(oh == 1 or ow == 1 for oh, ow in out_shapes):
        is_horiz = all(oh == 1 for oh, _ in out_shapes)
        is_vert = all(ow == 1 for _, ow in out_shapes)
        const_len = out_shapes[0][1] if (is_horiz and len(set(out_shapes)) == 1) else (
            out_shapes[0][0] if (is_vert and len(set(out_shapes)) == 1) else None
        )

        for count_kind in (
            "n_squares_2x2",
            "n_objs_4",
            "n_objs_8_fg",
            "n_rects_ge2",
            "n_holes_total",
            "n_distinct_fg_colors",
            "n_least_fg_pixels",
            "n_most_fg_pixels",
        ):
            # Case 2A: Variable-length bar `(1, cnt)` or `(cnt, 1)`
            counts_and_cols = [_count_feature_on_grid(p.input, count_kind) for p in task.train]
            if is_horiz and all(cnt >= 1 and (1, cnt) == sh for (cnt, _), sh in zip(counts_and_cols, out_shapes)):
                # Deduce bar color role
                t_cols = [p.output[0][0] for p in task.train if p.output is not None]
                c_role, r_mdl = infer_color_role_for_constant([p.input for p in task.train], t_cols)
                if c_role:
                    def _var_hbar(g: Grid, _ck=count_kind, _cr=c_role) -> Grid | None:
                        cnt, _ = _count_feature_on_grid(g, _ck)
                        if cnt < 1 or cnt > 30:
                            return None
                        fc = resolve_relational_color(g, _cr)
                        return (tuple(fc for _ in range(cnt)),)

                    if verify_zero_error(_var_hbar, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_canvas_count_hbar", count_kind, c_role),
                                fn=_var_hbar,
                                mdl_bits=10 + r_mdl,
                                family="s23_symbolic_canvas",
                            )
                        )

            if is_vert and all(cnt >= 1 and (cnt, 1) == sh for (cnt, _), sh in zip(counts_and_cols, out_shapes)):
                t_cols = [p.output[0][0] for p in task.train if p.output is not None]
                c_role, r_mdl = infer_color_role_for_constant([p.input for p in task.train], t_cols)
                if c_role:
                    def _var_vbar(g: Grid, _ck=count_kind, _cr=c_role) -> Grid | None:
                        cnt, _ = _count_feature_on_grid(g, _ck)
                        if cnt < 1 or cnt > 30:
                            return None
                        fc = resolve_relational_color(g, _cr)
                        return tuple((fc,) for _ in range(cnt))

                    if verify_zero_error(_var_vbar, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_canvas_count_vbar", count_kind, c_role),
                                fn=_var_vbar,
                                mdl_bits=10 + r_mdl,
                                family="s23_symbolic_canvas",
                            )
                        )

            # Case 2B: Fixed-length progress bar `(1, W_const)` (`[fill_c] * cnt + [bg] * (W - cnt)`)
            if const_len is not None and is_horiz and 2 <= const_len <= 30:
                t_fgs: list[int] = []
                bar_ok = True
                for pair, (cnt, feat_c) in zip(task.train, counts_and_cols):
                    assert pair.output is not None
                    bg = detect_background_color(pair.input)
                    if not (0 <= cnt <= const_len):
                        bar_ok = False
                        break
                    row_out = pair.output[0]
                    fg_cells = [row_out[i] for i in range(cnt)]
                    bg_cells = [row_out[i] for i in range(cnt, const_len)]
                    if (fg_cells and len(set(fg_cells)) > 1) or any(x != bg for x in bg_cells):
                        bar_ok = False
                        break
                    if fg_cells and fg_cells[0] == bg:
                        bar_ok = False
                        break
                    t_fgs.append(fg_cells[0] if fg_cells else feat_c)
                if bar_ok and t_fgs:
                    # Check either feature_color or inferred color role
                    use_feat_col = all(fc == tc for (_, fc), tc in zip(counts_and_cols, t_fgs))
                    c_role, r_mdl = ("feat_col", 2) if use_feat_col else infer_color_role_for_constant(
                        [p.input for p in task.train], t_fgs
                    )
                    if c_role:
                        def _prog_hbar(
                            g: Grid,
                            _ck=count_kind,
                            _cr=c_role,
                            _w=const_len,
                        ) -> Grid | None:
                            bg = detect_background_color(g)
                            cnt, feat_c = _count_feature_on_grid(g, _ck)
                            if cnt < 0 or cnt > _w:
                                return None
                            fc = feat_c if _cr == "feat_col" else resolve_relational_color(g, _cr)
                            return (tuple([fc] * cnt + [bg] * (_w - cnt)),)

                        if verify_zero_error(_prog_hbar, task):
                            found.append(
                                InducedProgram(
                                    expr=("s23_canvas_progress_hbar", count_kind, c_role, str(const_len)),
                                    fn=_prog_hbar,
                                    mdl_bits=11 + r_mdl,
                                    family="s23_symbolic_canvas",
                                )
                            )

    # -----------------------------------------------------------------------
    # 3. Periodic Continuation Canvas Synthesizer (e.g. `(6, 3) -> (9, 3)`!)
    #    Detects minimal row/col period `p` in input and extrapolates to `(H_out, W_out)`
    #    (where `H_out` is either constant or `round_ratio * H_in`), with optional color map!
    # -----------------------------------------------------------------------
    in_shapes = [grid_shape(p.input) for p in task.train]
    if all(iw == ow and oh > ih for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        # Check constant height or exact fractional ratio `(oh * 2 == ih * 3)` etc.
        h_rule: Callable[[int], int] | None = None
        h_tag = ""
        if len({oh for oh, _ in out_shapes}) == 1:
            target_h = out_shapes[0][0]
            h_rule = lambda _ih, _th=target_h: _th
            h_tag = f"constH_{target_h}"
        elif len({(oh * 2) // ih for (ih, _), (oh, _) in zip(in_shapes, out_shapes)}) == 1 and all(
            (ih * 3) == (oh * 2) for (ih, _), (oh, _) in zip(in_shapes, out_shapes)
        ):
            h_rule = lambda ih: (ih * 3) // 2
            h_tag = "ratio_3_2"

        if h_rule is not None:
            # Test minimal row period continuation + consistent color map
            cmap: dict[int, int] = {}
            per_ok = True
            for pair in task.train:
                assert pair.output is not None
                g = pair.input
                ih, iw = grid_shape(g)
                pr = ih
                for cand_p in range(1, ih):
                    if all(g[r] == g[r % cand_p] for r in range(ih)):
                        pr = cand_p
                        break
                oh = h_rule(ih)
                if oh > 30:
                    per_ok = False
                    break
                for r in range(oh):
                    src_row = g[r % pr]
                    tgt_row = pair.output[r]
                    for sc_v, tc_v in zip(src_row, tgt_row):
                        prev = cmap.get(sc_v)
                        if prev is None:
                            cmap[sc_v] = tc_v
                        elif prev != tc_v:
                            per_ok = False
                            break
                    if not per_ok:
                        break
                if not per_ok:
                    break
            if per_ok and cmap:
                frozen_cm = dict(cmap)

                def _periodic_v_ext(g: Grid, _hr=h_rule, _cm=frozen_cm) -> Grid | None:
                    ih, iw = grid_shape(g)
                    oh = _hr(ih)
                    if oh < 1 or oh > 30:
                        return None
                    pr = ih
                    for cand_p in range(1, ih):
                        if all(g[r] == g[r % cand_p] for r in range(ih)):
                            pr = cand_p
                            break
                    return tuple(
                        tuple(_cm.get(g[r % pr][c], g[r % pr][c]) for c in range(iw))
                        for r in range(oh)
                    )

                if verify_zero_error(_periodic_v_ext, task):
                    n_ch = sum(1 for k, v in frozen_cm.items() if k != v)
                    found.append(
                        InducedProgram(
                            expr=("s23_canvas_periodic_ext_v", h_tag),
                            fn=_periodic_v_ext,
                            mdl_bits=11 + 2 * n_ch,
                            family="s23_symbolic_canvas",
                        )
                    )

    # -----------------------------------------------------------------------
    # 4. 2x2 Tile + Diagonal-Neighbor Highlight Expansion (`(H, W) -> (2H, 2W)`)
    #    & Rotationally/Mirror-Symmetric 2x2 Quadrant Canvas Builders!
    # -----------------------------------------------------------------------
    if profile.scale_factors == (2, 2):
        # 4A: `[rot180(g), flip_v(g); flip_h(g), g]` (center-outward 2x2 mirror!)
        def _quad_center_mirror(g: Grid) -> Grid | None:
            h, w = grid_shape(g)
            if 2 * h > 30 or 2 * w > 30:
                return None
            fh = tuple(tuple(reversed(row)) for row in g)
            fv = tuple(reversed(g))
            r180 = tuple(tuple(reversed(row)) for row in reversed(g))
            top = tuple(r180[r] + fv[r] for r in range(h))
            bot = tuple(fh[r] + g[r] for r in range(h))
            return top + bot

        if verify_zero_error(_quad_center_mirror, task):
            found.append(
                InducedProgram(
                    expr=("s23_canvas_quad_center_mirror",),
                    fn=_quad_center_mirror,
                    mdl_bits=9,
                    family="s23_symbolic_canvas",
                )
            )

        # 4B: `tile_2x2(g)` + diagonal 4-corner halo around foreground pixels with deduced color!
        halo_cols: set[int] = set()
        halo_ok = True
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            th, tw = 2 * h, 2 * w
            tiled = [[g[r % h][c % w] for c in range(tw)] for r in range(th)]
            for r in range(th):
                for c in range(tw):
                    if tiled[r][c] != bg:
                        if t[r][c] != tiled[r][c]:
                            halo_ok = False
                            break
                    else:
                        has_diag = any(
                            0 <= r + dr < th and 0 <= c + dc < tw and tiled[r + dr][c + dc] != bg
                            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                        )
                        if has_diag:
                            halo_cols.add(t[r][c])
                            if len(halo_cols) > 1 or t[r][c] == bg:
                                halo_ok = False
                                break
                        elif t[r][c] != bg:
                            halo_ok = False
                            break
                if not halo_ok:
                    break
            if not halo_ok:
                break
        if halo_ok and len(halo_cols) == 1:
            hc = next(iter(halo_cols))

            def _tile2x2_diag_halo(g: Grid, _hc=hc) -> Grid | None:
                h, w = grid_shape(g)
                if 2 * h > 30 or 2 * w > 30:
                    return None
                bg = detect_background_color(g)
                th, tw = 2 * h, 2 * w
                tiled = [[g[r % h][c % w] for c in range(tw)] for r in range(th)]
                out = [row[:] for row in tiled]
                for r in range(th):
                    for c in range(tw):
                        if tiled[r][c] == bg and any(
                            0 <= r + dr < th and 0 <= c + dc < tw and tiled[r + dr][c + dc] != bg
                            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                        ):
                            out[r][c] = _hc
                return to_grid(out)

            if verify_zero_error(_tile2x2_diag_halo, task):
                found.append(
                    InducedProgram(
                        expr=("s23_canvas_tile2x2_diag_halo", f"const_{hc}"),
                        fn=_tile2x2_diag_halo,
                        mdl_bits=12,
                        family="s23_symbolic_canvas",
                    )
                )

    # -----------------------------------------------------------------------
    # 5. Dynamic Exact-Ratio Block Upscale (`kH x kW`), Self-Kronecker Fractal Tiling,
    #    & General 2x2 / 1x2 / 2x1 D4-Transform Quadrant Composition!
    # -----------------------------------------------------------------------
    if all(
        oh >= ih and ow >= iw and oh % ih == 0 and ow % iw == 0 and (oh > ih or ow > iw)
        for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)
    ):
        ratios = {(oh // ih, ow // iw) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)}
        # 5A. Constant integer factor `(kh, kw)` block pixel-repeat upscale
        if len(ratios) == 1:
            kh, kw = next(iter(ratios))
            def _dyn_upscale(g: Grid, _kh=kh, _kw=kw) -> Grid | None:
                h, w = grid_shape(g)
                if h * _kh > 30 or w * _kw > 30:
                    return None
                return tuple(
                    tuple(g[r // _kh][c // _kw] for c in range(w * _kw))
                    for r in range(h * _kh)
                )

            if verify_zero_error(_dyn_upscale, task):
                found.append(
                    InducedProgram(
                        expr=("s23_canvas_dyn_upscale", f"{kh}x{kw}"),
                        fn=_dyn_upscale,
                        mdl_bits=9,
                        family="s23_symbolic_canvas",
                    )
                )

            # 5B. General D4 Quadrant / Half Composition (`2x2`, `1x2`, `2x1`)
            if (kh, kw) in ((2, 2), (1, 2), (2, 1)):
                d4_ops: tuple[tuple[str, Callable[[Grid], Grid]], ...] = (
                    ("id", lambda g: g),
                    ("fh", lambda g: tuple(tuple(reversed(row)) for row in g)),
                    ("fv", lambda g: tuple(reversed(g))),
                    ("r180", lambda g: tuple(tuple(reversed(row)) for row in reversed(g))),
                )
                d4_sq: tuple[tuple[str, Callable[[Grid], Grid]], ...] = d4_ops + (
                    ("tr", lambda g: tuple(tuple(g[r][c] for r in range(len(g))) for c in range(len(g[0])))),
                    ("r90", lambda g: tuple(tuple(g[len(g) - 1 - r][c] for r in range(len(g))) for c in range(len(g[0])))),
                    ("r270", lambda g: tuple(tuple(g[r][len(g[0]) - 1 - c] for r in range(len(g))) for c in range(len(g[0])))),
                )
                all_sq = all(ih == iw for ih, iw in in_shapes)
                ops_pool = d4_sq if all_sq else d4_ops
                # Match each block (bi, bj) independently across ALL train pairs!
                block_ops: list[list[tuple[str, Callable[[Grid], Grid]] | None]] = [
                    [None] * kw for _ in range(kh)
                ]
                quad_ok = True
                for bi in range(kh):
                    for bj in range(kw):
                        picked_op = None
                        for oname, ofn in ops_pool:
                            if all(
                                ofn(p.input)
                                == tuple(
                                    tuple(
                                        p.output[bi * len(p.input) + r][bj * len(p.input[0]) + c]
                                        for c in range(len(p.input[0]))
                                    )
                                    for r in range(len(p.input))
                                )
                                for p in task.train
                                if p.output is not None
                            ):
                                picked_op = (oname, ofn)
                                break
                        if picked_op is None:
                            quad_ok = False
                            break
                        block_ops[bi][bj] = picked_op
                    if not quad_ok:
                        break
                if quad_ok:
                    names = tuple(block_ops[bi][bj][0] for bi in range(kh) for bj in range(kw))
                    fns_grid = tuple(tuple(block_ops[bi][bj][1] for bj in range(kw)) for bi in range(kh))

                    def _d4_compose(g: Grid, _kh=kh, _kw=kw, _fg=fns_grid) -> Grid | None:
                        h, w = grid_shape(g)
                        if h * _kh > 30 or w * _kw > 30:
                            return None
                        if _kh > 1 and h != w and any(n in ("tr", "r90", "r270") for n in names):
                            return None
                        rows_out: list[tuple[int, ...]] = []
                        for bi in range(_kh):
                            blocks = [_fg[bi][bj](g) for bj in range(_kw)]
                            for r in range(h):
                                row_acc: list[int] = []
                                for b in blocks:
                                    row_acc.extend(b[r])
                                rows_out.append(tuple(row_acc))
                        return tuple(rows_out)

                    if verify_zero_error(_d4_compose, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_canvas_d4_quad", f"{kh}x{kw}", "_".join(names)),
                                fn=_d4_compose,
                                mdl_bits=9 + len(set(names)),
                                family="s23_symbolic_canvas",
                            )
                        )

        # 5C. Self-Kronecker Fractal Tiling (`oh == ih*ih, ow == iw*iw`)
        if all(oh == ih * ih and ow == iw * iw for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
            for inv_mask in (False, True):
                for tint_by_mask in (False, True):
                    def _kron_self(g: Grid, _inv=inv_mask, _tint=tint_by_mask) -> Grid | None:
                        h, w = grid_shape(g)
                        if h * h > 30 or w * w > 30:
                            return None
                        bg = detect_background_color(g)
                        out = [[bg] * (w * w) for _ in range(h * h)]
                        for br in range(h):
                            for bc in range(w):
                                mv = g[br][bc]
                                active = (mv == bg) if _inv else (mv != bg)
                                if active:
                                    for r in range(h):
                                        for c in range(w):
                                            pv = g[r][c]
                                            if pv != bg:
                                                out[br * h + r][bc * w + c] = mv if (_tint and not _inv) else pv
                        return to_grid(out)

                    if verify_zero_error(_kron_self, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_canvas_kronecker_self", "inv" if inv_mask else "fg", "tint" if tint_by_mask else "orig"),
                                fn=_kron_self,
                                mdl_bits=10,
                                family="s23_symbolic_canvas",
                            )
                        )

    # -----------------------------------------------------------------------
    # 6. Dynamic Exact-Ratio Block Downsampling (`ih % oh == 0, iw % ow == 0`)
    #    & Divider-Lattice `pr x pc` Cell-Summary Grid Compression!
    # -----------------------------------------------------------------------
    if all(
        ih >= oh and iw >= ow and ih % oh == 0 and iw % ow == 0 and (ih > oh or iw > ow)
        for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)
    ):
        ratios_d = {(ih // oh, iw // ow) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)}
        if len(ratios_d) == 1:
            kh, kw = next(iter(ratios_d))
            for pool_mode in ("dominant_fg", "dominant_all", "center", "min_nonzero"):
                def _dyn_down(g: Grid, _kh=kh, _kw=kw, _pm=pool_mode) -> Grid | None:
                    h, w = grid_shape(g)
                    if h % _kh != 0 or w % _kw != 0:
                        return None
                    oh, ow = h // _kh, w // _kw
                    if oh < 1 or ow < 1:
                        return None
                    bg = detect_background_color(g)
                    out = [[bg] * ow for _ in range(oh)]
                    for br in range(oh):
                        for bc in range(ow):
                            if _pm == "center":
                                out[br][bc] = g[br * _kh + _kh // 2][bc * _kw + _kw // 2]
                            else:
                                vals = [
                                    g[br * _kh + dr][bc * _kw + dc]
                                    for dr in range(_kh)
                                    for dc in range(_kw)
                                ]
                                if _pm == "dominant_all":
                                    out[br][bc] = Counter(vals).most_common(1)[0][0]
                                elif _pm == "dominant_fg":
                                    fgs = [v for v in vals if v != bg]
                                    out[br][bc] = Counter(fgs).most_common(1)[0][0] if fgs else bg
                                elif _pm == "min_nonzero":
                                    fgs = [v for v in vals if v != bg]
                                    out[br][bc] = min(fgs) if fgs else bg
                    return to_grid(out)

                if verify_zero_error(_dyn_down, task):
                    found.append(
                        InducedProgram(
                            expr=("s23_canvas_dyn_downsample", f"{kh}x{kw}", pool_mode),
                            fn=_dyn_down,
                            mdl_bits=9,
                            family="s23_symbolic_canvas",
                        )
                    )

    # Divider-Lattice `pr x pc` Cell-Summary Grid!
    demo_seps = [extract_subpanel_grid(p.input) for p in task.train]
    if all(ds is not None for ds in demo_seps):
        lat_shapes = [(len(ds[0]), len(ds[0][0])) for ds in demo_seps if ds is not None]
        if lat_shapes == out_shapes:
            for lat_mode in ("dominant_fg", "unique_fg", "any_fg_const"):
                if lat_mode != "any_fg_const":
                    def _lat_sum(g: Grid, _lm=lat_mode) -> Grid | None:
                        info = extract_subpanel_grid(g)
                        if info is None:
                            return None
                        p2d, bg, sc, _ = info
                        pr, pc = len(p2d), len(p2d[0])
                        out = [[bg] * pc for _ in range(pr)]
                        for ri in range(pr):
                            for ci in range(pc):
                                fgs = [c for row in p2d[ri][ci] for c in row if c != bg and c != sc]
                                if fgs:
                                    out[ri][ci] = Counter(fgs).most_common(1)[0][0] if _lm == "dominant_fg" else (fgs[0] if len(set(fgs)) == 1 else bg)
                        return to_grid(out)

                    if verify_zero_error(_lat_sum, task):
                        found.append(
                            InducedProgram(
                                expr=("s23_canvas_lattice_summary", lat_mode),
                                fn=_lat_sum,
                                mdl_bits=9,
                                family="s23_subpanel_algebra",
                            )
                        )
                else:
                    # Binary occupancy of lattice panels mapped to deduced color role
                    obs_fg: list[int] = []
                    obs_bg: list[int] = []
                    lok = True
                    for pair, ds in zip(task.train, demo_seps):
                        assert pair.output is not None and ds is not None
                        p2d, bg, sc, _ = ds
                        tt: set[int] = set()
                        tf: set[int] = set()
                        for ri in range(len(p2d)):
                            for ci in range(len(p2d[0])):
                                has_fg = any(c != bg and c != sc for row in p2d[ri][ci] for c in row)
                                (tt if has_fg else tf).add(pair.output[ri][ci])
                        if len(tt) > 1 or len(tf) > 1:
                            lok = False
                            break
                        obs_fg.append(next(iter(tt)) if tt else -1)
                        obs_bg.append(next(iter(tf)) if tf else bg)
                    if lok and any(c >= 0 for c in obs_fg):
                        vf = [c for c in obs_fg if c >= 0]
                        ff = [c if c >= 0 else vf[0] for c in obs_fg]
                        fgr, r_mdl = infer_color_role_for_constant([p.input for p in task.train], ff)
                        bgr, _ = infer_color_role_for_constant([p.input for p in task.train], obs_bg)
                        if fgr and bgr:
                            def _lat_bin(g: Grid, _fgr=fgr, _bgr=bgr) -> Grid | None:
                                info = extract_subpanel_grid(g)
                                if info is None:
                                    return None
                                p2d, bg, sc, _ = info
                                fc = resolve_relational_color(g, _fgr, sep_color=sc)
                                bc = resolve_relational_color(g, _bgr, sep_color=sc)
                                return tuple(
                                    tuple(
                                        fc if any(c != bg and c != sc for row in p2d[ri][ci] for c in row) else bc
                                        for ci in range(len(p2d[0]))
                                    )
                                    for ri in range(len(p2d))
                                )

                            if verify_zero_error(_lat_bin, task):
                                found.append(
                                    InducedProgram(
                                        expr=("s23_canvas_lattice_occ", fgr, bgr),
                                        fn=_lat_bin,
                                        mdl_bits=10 + r_mdl,
                                        family="s23_subpanel_algebra",
                                    )
                                )

    # -----------------------------------------------------------------------
    # 7. Hollow-Frame Interior / 4-Corner-Marker Subgrid Extractor (`crop_smaller`)!
    # -----------------------------------------------------------------------
    if profile.size_relation in ("crop_smaller", "const_out"):
        for inclusive in (False, True):
            def _crop_4corners(g: Grid, _inc=inclusive) -> Grid | None:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                by_c: dict[int, list[tuple[int, int]]] = {}
                for r in range(h):
                    for c in range(w):
                        if g[r][c] != bg:
                            by_c.setdefault(g[r][c], []).append((r, c))
                # Look for a color with exactly 4 pixels forming a rectangle's 4 corners
                for col, pts in sorted(by_c.items()):
                    if len(pts) == 4:
                        rs = sorted({r for r, _ in pts})
                        cs = sorted({c for _, c in pts})
                        if len(rs) == 2 and len(cs) == 2:
                            r0, r1 = rs
                            c0, c1 = cs
                            if not _inc:
                                r0, r1, c0, c1 = r0 + 1, r1 - 1, c0 + 1, c1 - 1
                            if r0 <= r1 and c0 <= c1:
                                return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))
                return None

            if verify_zero_error(_crop_4corners, task):
                found.append(
                    InducedProgram(
                        expr=("s23_canvas_crop_4corners", "inc" if inclusive else "inner"),
                        fn=_crop_4corners,
                        mdl_bits=10,
                        family="s23_symbolic_canvas",
                    )
                )

    return found


# ---------------------------------------------------------------------------
# 8. Occluded-Mask Symmetry & 2D-Periodic Inpainter (`same_shape` & `crop_smaller`!)
# ---------------------------------------------------------------------------


def _find_occlusion_mask_bbox(g: Grid, mask_color: int) -> tuple[int, int, int, int] | None:
    h, w = grid_shape(g)
    r0, c0, r1, c1 = h, w, -1, -1
    cnt = 0
    for r in range(h):
        for c in range(w):
            if g[r][c] == mask_color:
                cnt += 1
                if r < r0:
                    r0 = r
                if r > r1:
                    r1 = r
                if c < c0:
                    c0 = c
                if c > c1:
                    c1 = c
    if cnt == 0 or cnt >= h * w:
        return None
    return (r0, c0, r1, c1)


def _inpaint_grid_by_mode(g: Grid, mask_color: int, mode: str) -> Grid | None:
    """Reconstruct pixels of `mask_color` using an exact D4 symmetry or minimal 2D periodic lattice.

    Requires strict symmetry consistency across ALL unmasked pixels (>= 95%) and mask size >= 2
    so single-pixel dots on asymmetric scenes never trigger false-positive symmetry inpainting!
    """
    h, w = grid_shape(g)
    if mode.startswith("sym_"):
        if mode in ("sym_tr", "sym_atr", "sym_d4") and h != w:
            return None

        def _peers(r: int, c: int) -> list[tuple[int, int]]:
            if mode == "sym_h":
                return [(r, w - 1 - c)]
            if mode == "sym_v":
                return [(h - 1 - r, c)]
            if mode == "sym_hv":
                return [(r, w - 1 - c), (h - 1 - r, c), (h - 1 - r, w - 1 - c)]
            if mode == "sym_rot180":
                return [(h - 1 - r, w - 1 - c)]
            if mode == "sym_tr":
                return [(c, r)]
            if mode == "sym_atr":
                return [(w - 1 - c, h - 1 - r)]
            return [
                (r, w - 1 - c),
                (h - 1 - r, c),
                (h - 1 - r, w - 1 - c),
                (c, r),
                (c, h - 1 - r),
                (w - 1 - c, r),
                (w - 1 - c, h - 1 - r),
            ]

        mask_cnt = 0
        checked_pairs = 0
        matched_pairs = 0
        for r in range(h):
            for c in range(w):
                if g[r][c] == mask_color:
                    mask_cnt += 1
                    continue
                for nr, nc in _peers(r, c):
                    if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != mask_color:
                        checked_pairs += 1
                        if g[nr][nc] == g[r][c]:
                            matched_pairs += 1
        # Require at least 2 masked pixels AND strict unmasked symmetry invariant (>= 95%)
        if mask_cnt < 2 or checked_pairs == 0 or (matched_pairs * 20 < checked_pairs * 19):
            return None

        out = [list(row) for row in g]
        for r in range(h):
            for c in range(w):
                if g[r][c] != mask_color:
                    continue
                vals = [g[nr][nc] for nr, nc in _peers(r, c) if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != mask_color]
                if not vals:
                    return None
                out[r][c] = Counter(vals).most_common(1)[0][0]
        return to_grid(out)

    if mode == "periodic_2d":
        if h * w > 450:
            return None
        # Find smallest valid (pr, pc) consistent with 100% of unmasked pixels
        best_p: tuple[int, int, dict[tuple[int, int], int]] | None = None
        max_pr = min(h, 12)
        max_pc = min(w, 12)
        for pr in range(1, max_pr + 1):
            for pc in range(1, max_pc + 1):
                if pr == h and pc == w:
                    continue
                if pr * pc > 48:
                    continue
                table: dict[tuple[int, int], int] = {}
                ok = True
                for r in range(h):
                    rr = r % pr
                    row = g[r]
                    for c in range(w):
                        v = row[c]
                        if v == mask_color:
                            continue
                        key = (rr, c % pc)
                        prev = table.get(key)
                        if prev is None:
                            table[key] = v
                        elif prev != v:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    # Verify every masked pixel is covered by table
                    if all((r % pr, c % pc) in table for r in range(h) for c in range(w) if g[r][c] == mask_color):
                        best_p = (pr, pc, table)
                        break
            if best_p is not None:
                break
        if best_p is None:
            return None
        pr, pc, table = best_p
        return tuple(
            tuple(table[(r % pr, c % pc)] if g[r][c] == mask_color else g[r][c] for c in range(w))
            for r in range(h)
        )
    return None


def induce_occluded_inpaint_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    """Induce Occluded-Mask Symmetry & 2D-Period Inpainting (`same_shape` repair OR `crop_smaller` patch extract!)."""
    if profile.size_relation not in ("same_shape", "crop_smaller", "const_out"):
        return []
    found: list[InducedProgram] = []
    crop_mode = profile.size_relation != "same_shape"

    # Candidate mask color roles: bg, least_fg, or a shared monochromatic rectangular block color
    mask_roles: list[str] = ["bg", "least_fg"]
    # Also check any single color that forms a pure solid rectangle across all train inputs
    common_colors = set(c for row in task.train[0].input for c in row)
    for pair in task.train[1:]:
        common_colors &= {c for row in pair.input for c in row}
    for col in sorted(common_colors):
        if all(
            (bb := _find_occlusion_mask_bbox(p.input, col)) is not None
            and all(p.input[r][c] == col for r in range(bb[0], bb[2] + 1) for c in range(bb[1], bb[3] + 1))
            for p in task.train
        ):
            mask_roles.append(f"const_{col}")
            break

    inpaint_modes = ("sym_hv", "sym_d4", "sym_h", "sym_v", "sym_rot180", "sym_tr", "sym_atr", "periodic_2d")
    for m_role in dict.fromkeys(mask_roles):
        # Quick pre-filter on crop_mode: mask bbox shape MUST equal output shape on train[0]!
        if crop_mode:
            mc0 = resolve_relational_color(task.train[0].input, m_role)
            bb0 = _find_occlusion_mask_bbox(task.train[0].input, mc0)
            if bb0 is None or task.train[0].output is None:
                continue
            if (bb0[2] - bb0[0] + 1, bb0[3] - bb0[1] + 1) != grid_shape(task.train[0].output):
                continue

        for imode in inpaint_modes:
            def _inpaint_fn(g: Grid, _mr=m_role, _im=imode, _crop=crop_mode) -> Grid | None:
                mc = resolve_relational_color(g, _mr)
                bb = _find_occlusion_mask_bbox(g, mc)
                if bb is None:
                    return None
                rep = _inpaint_grid_by_mode(g, mc, _im)
                if rep is None:
                    return None
                if _crop:
                    r0, c0, r1, c1 = bb
                    return tuple(tuple(rep[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))
                return rep

            if verify_zero_error(_inpaint_fn, task):
                found.append(
                    InducedProgram(
                        expr=("s23_inpaint_crop" if crop_mode else "s23_inpaint_full", m_role, imode),
                        fn=_inpaint_fn,
                        mdl_bits=10,
                        family="s23_occluded_inpaint",
                    )
                )
                break  # Lowest-MDL consistent symmetry mode per mask role

    return found
