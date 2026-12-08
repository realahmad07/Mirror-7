"""Compositional Visual DSL Primitives & ITL Anti-Unification Rule Inducers for Stage S20.

All primitives are domain-general geometric, topological, symmetry, periodic, panel-partition,
physical (gravity/sliding/rays), and object-centric Core Knowledge operators.
ZERO hardcoded ARC task IDs or task-specific solutions. Pure Python 3.11+ stdlib.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from research.arc_agi_s20.contracts import ArcTask, Grid, grid_shape, is_valid_grid, to_grid
from research.arc_agi_s20.perception import (
    SceneGraph,
    TaskVisualProfile,
    VisualObject,
    detect_background_color,
    detect_grid_separators,
    extract_connected_objects,
    parse_scene_graph,
)

MAX_GRID_DIM = 30


@dataclass(frozen=True)
class UnaryOpSpec:
    name: str
    fn: Callable[[Grid], Grid | None]
    size_factor: str
    color_factor: str
    spatial_factor: str
    mdl_bits: int = 8


@dataclass(frozen=True)
class BinaryOpSpec:
    name: str
    fn: Callable[[Grid, Grid], Grid | None]
    size_factor: str
    color_factor: str
    spatial_factor: str
    mdl_bits: int = 10


@dataclass(frozen=True)
class InducedProgram:
    """An RDC-verified symbolic program (either AST composition or ITL-induced rule)."""

    expr: Any  # S-expression tuple for QuotientEGraph & Wake-Sleep mining
    fn: Callable[[Grid], Grid | None]
    mdl_bits: int
    family: str
    used_macro: bool = False


# ---------------------------------------------------------------------------
# 1. Core Geometric, Symmetry, Scaling & Cropping Primitives
# ---------------------------------------------------------------------------


def op_identity(g: Grid) -> Grid:
    return g


def op_rot90(g: Grid) -> Grid:
    h, w = grid_shape(g)
    return tuple(tuple(g[h - 1 - r][c] for r in range(h)) for c in range(w))


def op_rot180(g: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in reversed(g))


def op_rot270(g: Grid) -> Grid:
    h, w = grid_shape(g)
    return tuple(tuple(g[r][w - 1 - c] for r in range(h)) for c in range(w))


def op_flip_h(g: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in g)


def op_flip_v(g: Grid) -> Grid:
    return tuple(reversed(g))


def op_transpose(g: Grid) -> Grid:
    h, w = grid_shape(g)
    return tuple(tuple(g[r][c] for r in range(h)) for c in range(w))


def op_anti_transpose(g: Grid) -> Grid:
    h, w = grid_shape(g)
    return tuple(tuple(g[h - 1 - r][w - 1 - c] for r in range(h)) for c in range(w))


def _crop_bbox(g: Grid, r0: int, c0: int, r1: int, c1: int) -> Grid | None:
    h, w = grid_shape(g)
    if r0 < 0 or c0 < 0 or r1 >= h or c1 >= w or r0 > r1 or c0 > c1:
        return None
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def op_crop_nonzero(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    r0, c0, r1, c1 = h, w, -1, -1
    for r in range(h):
        row = g[r]
        for c in range(w):
            if row[c] != 0:
                if r < r0:
                    r0 = r
                if r > r1:
                    r1 = r
                if c < c0:
                    c0 = c
                if c > c1:
                    c1 = c
    if r1 < r0:
        return None
    return _crop_bbox(g, r0, c0, r1, c1)


def op_crop_fg(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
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
    if r1 < r0:
        return None
    return _crop_bbox(g, r0, c0, r1, c1)


def op_trim_border_1(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h <= 2 or w <= 2:
        return None
    return _crop_bbox(g, 1, 1, h - 2, w - 2)


def op_trim_uniform_borders(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    r0, r1, c0, c1 = 0, h - 1, 0, w - 1
    bg = g[0][0]
    while r0 < r1 and all(g[r0][c] == bg for c in range(c0, c1 + 1)):
        r0 += 1
    while r1 > r0 and all(g[r1][c] == bg for c in range(c0, c1 + 1)):
        r1 -= 1
    while c0 < c1 and all(g[r][c0] == bg for r in range(r0, r1 + 1)):
        c0 += 1
    while c1 > c0 and all(g[r][c1] == bg for r in range(r0, r1 + 1)):
        c1 -= 1
    return _crop_bbox(g, r0, c0, r1, c1)


def op_drop_empty_rows_cols(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    rows = [r for r in range(h) if any(g[r][c] != bg for c in range(w))]
    cols = [c for c in range(w) if any(g[r][c] != bg for r in range(h))]
    if not rows or not cols:
        return None
    return tuple(tuple(g[r][c] for c in cols) for r in rows)


def op_compress_rows(g: Grid) -> Grid | None:
    out: list[tuple[int, ...]] = []
    for row in g:
        if not out or row != out[-1]:
            out.append(row)
    return tuple(out) if out else None


def op_compress_cols(g: Grid) -> Grid | None:
    t = op_transpose(g)
    ct = op_compress_rows(t)
    return op_transpose(ct) if ct is not None else None


def op_compress_runs(g: Grid) -> Grid | None:
    cr = op_compress_rows(g)
    if cr is None:
        return None
    return op_compress_cols(cr)


def op_half_top(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h < 2:
        return None
    return g[: h // 2]


def op_half_bottom(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h < 2:
        return None
    return g[(h + 1) // 2 :]


def op_half_left(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if w < 2:
        return None
    mid = w // 2
    return tuple(row[:mid] for row in g)


def op_half_right(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if w < 2:
        return None
    start = (w + 1) // 2
    return tuple(row[start:] for row in g)


def _upscale(g: Grid, sy: int, sx: int) -> Grid | None:
    h, w = grid_shape(g)
    if h * sy > MAX_GRID_DIM or w * sx > MAX_GRID_DIM or sy < 1 or sx < 1:
        return None
    out: list[tuple[int, ...]] = []
    for row in g:
        expanded = tuple(c for c in row for _ in range(sx))
        for _ in range(sy):
            out.append(expanded)
    return tuple(out)


def op_upscale_2(g: Grid) -> Grid | None:
    return _upscale(g, 2, 2)


def op_upscale_3(g: Grid) -> Grid | None:
    return _upscale(g, 3, 3)


def _downscale(g: Grid, dy: int, dx: int) -> Grid | None:
    h, w = grid_shape(g)
    if dy < 1 or dx < 1 or h % dy != 0 or w % dx != 0 or h // dy < 1 or w // dx < 1:
        return None
    bg = detect_background_color(g)
    nh, nw = h // dy, w // dx
    out: list[tuple[int, ...]] = []
    for br in range(nh):
        orow: list[int] = []
        for bc in range(nw):
            counts: Counter[int] = Counter()
            for r in range(br * dy, (br + 1) * dy):
                for c in range(bc * dx, (bc + 1) * dx):
                    counts[g[r][c]] += 1
            # Prefer dominant non-bg if any, else bg
            non_bg = [(cnt, col) for col, cnt in counts.items() if col != bg]
            if non_bg:
                non_bg.sort(key=lambda x: (-x[0], x[1]))
                orow.append(non_bg[0][1])
            else:
                orow.append(bg)
        out.append(tuple(orow))
    return tuple(out)


def op_downscale_2(g: Grid) -> Grid | None:
    return _downscale(g, 2, 2)


def op_downscale_3(g: Grid) -> Grid | None:
    return _downscale(g, 3, 3)


def _tile(g: Grid, ty: int, tx: int) -> Grid | None:
    h, w = grid_shape(g)
    if h * ty > MAX_GRID_DIM or w * tx > MAX_GRID_DIM:
        return None
    out: list[tuple[int, ...]] = []
    for _ in range(ty):
        for row in g:
            out.append(row * tx)
    return tuple(out)


def op_tile_1x2(g: Grid) -> Grid | None:
    return _tile(g, 1, 2)


def op_tile_2x1(g: Grid) -> Grid | None:
    return _tile(g, 2, 1)


def op_tile_2x2(g: Grid) -> Grid | None:
    return _tile(g, 2, 2)


def op_tile_3x3(g: Grid) -> Grid | None:
    return _tile(g, 3, 3)


def op_concat_mirror_h(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if w * 2 > MAX_GRID_DIM:
        return None
    return tuple(row + tuple(reversed(row)) for row in g)


def op_concat_mirror_h_left(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if w * 2 > MAX_GRID_DIM:
        return None
    return tuple(tuple(reversed(row)) + row for row in g)


def op_concat_mirror_v(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h * 2 > MAX_GRID_DIM:
        return None
    return g + tuple(reversed(g))


def op_concat_mirror_v_top(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h * 2 > MAX_GRID_DIM:
        return None
    return tuple(reversed(g)) + g


def op_concat_mirror_hv_2x2(g: Grid) -> Grid | None:
    mh = op_concat_mirror_h(g)
    if mh is None:
        return None
    return op_concat_mirror_v(mh)


def op_concat_rot90_2x2(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h != w or h * 2 > MAX_GRID_DIM:
        return None
    r90 = op_rot90(g)
    r180 = op_rot180(g)
    r270 = op_rot270(g)
    top = tuple(g[r] + r90[r] for r in range(h))
    bot = tuple(r270[r] + r180[r] for r in range(h))
    return top + bot


def op_self_kron_nonzero(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h * h > MAX_GRID_DIM or w * w > MAX_GRID_DIM:
        return None
    bg = detect_background_color(g)
    out = [[bg] * (w * w) for _ in range(h * h)]
    for br in range(h):
        for bc in range(w):
            if g[br][bc] != bg:
                for r in range(h):
                    for c in range(w):
                        out[br * h + r][bc * w + c] = g[r][c]
    return to_grid(out)


def op_self_kron_color_mask(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h * h > MAX_GRID_DIM or w * w > MAX_GRID_DIM:
        return None
    bg = detect_background_color(g)
    out = [[bg] * (w * w) for _ in range(h * h)]
    for br in range(h):
        for bc in range(w):
            col = g[br][bc]
            if col != bg:
                for r in range(h):
                    for c in range(w):
                        if g[r][c] != bg:
                            out[br * h + r][bc * w + c] = col
    return to_grid(out)


def op_self_kron_inv(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h * h > MAX_GRID_DIM or w * w > MAX_GRID_DIM:
        return None
    bg = detect_background_color(g)
    out = [[bg] * (w * w) for _ in range(h * h)]
    for br in range(h):
        for bc in range(w):
            if g[br][bc] == bg:
                for r in range(h):
                    for c in range(w):
                        out[br * h + r][bc * w + c] = g[r][c]
    return to_grid(out)


# ---------------------------------------------------------------------------
# 2. Symmetry Overlay & Completion Primitives
# ---------------------------------------------------------------------------


def _overlay_grids(a: Grid, b: Grid, bg: int | None = None) -> Grid | None:
    if grid_shape(a) != grid_shape(b):
        return None
    h, w = grid_shape(a)
    bg_a = detect_background_color(a) if bg is None else bg
    return tuple(
        tuple(a[r][c] if a[r][c] != bg_a else b[r][c] for c in range(w))
        for r in range(h)
    )


def op_mirror_overlay_h(g: Grid) -> Grid | None:
    return _overlay_grids(g, op_flip_h(g))


def op_mirror_overlay_v(g: Grid) -> Grid | None:
    return _overlay_grids(g, op_flip_v(g))


def op_mirror_overlay_hv(g: Grid) -> Grid | None:
    m1 = _overlay_grids(g, op_flip_h(g))
    if m1 is None:
        return None
    return _overlay_grids(m1, op_flip_v(m1))


def op_mirror_overlay_rot180(g: Grid) -> Grid | None:
    return _overlay_grids(g, op_rot180(g))


def op_mirror_overlay_diag(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h != w:
        return None
    return _overlay_grids(g, op_transpose(g))


def op_mirror_overlay_antidiag(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h != w:
        return None
    return _overlay_grids(g, op_anti_transpose(g))


def op_mirror_overlay_rot90(g: Grid) -> Grid | None:
    h, w = grid_shape(g)
    if h != w:
        return None
    m1 = _overlay_grids(g, op_rot90(g))
    if m1 is None:
        return None
    return _overlay_grids(m1, op_rot180(m1))


# ---------------------------------------------------------------------------
# 3. Gravity, Sliding, Smearing & Line/Ray Connection Primitives
# ---------------------------------------------------------------------------


def op_gravity_down(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    cols: list[list[int]] = []
    for c in range(w):
        fg = [g[r][c] for r in range(h) if g[r][c] != bg]
        cols.append([bg] * (h - len(fg)) + fg)
    return tuple(tuple(cols[c][r] for c in range(w)) for r in range(h))


def op_gravity_up(g: Grid) -> Grid:
    return op_flip_v(op_gravity_down(op_flip_v(g)))


def op_gravity_left(g: Grid) -> Grid:
    bg = detect_background_color(g)
    w = len(g[0])
    out: list[tuple[int, ...]] = []
    for row in g:
        fg = [c for c in row if c != bg]
        out.append(tuple(fg + [bg] * (w - len(fg))))
    return tuple(out)


def op_gravity_right(g: Grid) -> Grid:
    return op_flip_h(op_gravity_left(op_flip_h(g)))


def _fast_components(
    g: Grid,
    bg: int,
    *,
    connectivity: int = 4,
    multicolor: bool = False,
) -> list[tuple[list[tuple[int, int, int]], tuple[int, int, int, int], int]]:
    """Lightweight BFS connected components (no HV/SSP overhead) for inner-loop DSL ops.

    Returns list of (pixel_colors, (r0, c0, r1, c1), sole_color_or_neg1).
    """
    h, w = grid_shape(g)
    visited = [[False] * w for _ in range(h)]
    deltas = (
        ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        if connectivity == 8
        else ((-1, 0), (1, 0), (0, -1), (0, 1))
    )
    comps: list[tuple[list[tuple[int, int, int]], tuple[int, int, int, int], int]] = []
    for r in range(h):
        row = g[r]
        for c in range(w):
            col = row[c]
            if col == bg or visited[r][c]:
                continue
            visited[r][c] = True
            q: deque[tuple[int, int]] = deque([(r, c)])
            pix: list[tuple[int, int, int]] = []
            r0 = r1 = r
            c0 = c1 = c
            cols_seen: set[int] = {col}
            while q:
                cr, cc = q.popleft()
                ccol = g[cr][cc]
                pix.append((cr, cc, ccol))
                cols_seen.add(ccol)
                if cr < r0:
                    r0 = cr
                elif cr > r1:
                    r1 = cr
                if cc < c0:
                    c0 = cc
                elif cc > c1:
                    c1 = cc
                for dr, dc in deltas:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc]:
                        ncol = g[nr][nc]
                        if (multicolor and ncol != bg) or (not multicolor and ncol == col):
                            visited[nr][nc] = True
                            q.append((nr, nc))
            sole = next(iter(cols_seen)) if len(cols_seen) == 1 else -1
            comps.append((pix, (r0, c0, r1, c1), sole))
    return comps


def _comp_subgrid(pix: Sequence[tuple[int, int, int]], bbox: tuple[int, int, int, int], bg: int) -> Grid:
    r0, c0, r1, c1 = bbox
    oh, ow = r1 - r0 + 1, c1 - c0 + 1
    out = [[bg] * ow for _ in range(oh)]
    for r, c, col in pix:
        out[r - r0][c - c0] = col
    return tuple(tuple(row) for row in out)


def _gravity_rigid_dir(g: Grid, dr: int, dc: int) -> Grid:
    """Rigid-body sliding of 4-connected foreground components in direction (dr, dc)."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    objs = _fast_components(g, bg, connectivity=4, multicolor=False)
    if not objs:
        return g
    canvas = [[bg] * w for _ in range(h)]
    if dr > 0:
        objs.sort(key=lambda o: -o[1][2])
    elif dr < 0:
        objs.sort(key=lambda o: o[1][0])
    elif dc > 0:
        objs.sort(key=lambda o: -o[1][3])
    else:
        objs.sort(key=lambda o: o[1][1])

    for pix, _bbox, _col in objs:
        cur = pix
        while True:
            nxt = [(r + dr, c + dc, col) for r, c, col in cur]
            if all(0 <= r < h and 0 <= c < w and canvas[r][c] == bg for r, c, _ in nxt):
                cur = nxt
            else:
                break
        for r, c, col in cur:
            canvas[r][c] = col
    return tuple(tuple(row) for row in canvas)


def op_gravity_obj_down(g: Grid) -> Grid:
    return _gravity_rigid_dir(g, 1, 0)


def op_gravity_obj_up(g: Grid) -> Grid:
    return _gravity_rigid_dir(g, -1, 0)


def op_gravity_obj_left(g: Grid) -> Grid:
    return _gravity_rigid_dir(g, 0, -1)


def op_gravity_obj_right(g: Grid) -> Grid:
    return _gravity_rigid_dir(g, 0, 1)


def op_smear_down(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for c in range(w):
        cur = bg
        for r in range(h):
            if out[r][c] != bg:
                cur = out[r][c]
            elif cur != bg:
                out[r][c] = cur
    return to_grid(out)


def op_smear_up(g: Grid) -> Grid:
    return op_flip_v(op_smear_down(op_flip_v(g)))


def op_smear_right(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        cur = bg
        for c in range(w):
            if out[r][c] != bg:
                cur = out[r][c]
            elif cur != bg:
                out[r][c] = cur
    return to_grid(out)


def op_smear_left(g: Grid) -> Grid:
    return op_flip_h(op_smear_right(op_flip_h(g)))


def op_connect_same_color_hv(g: Grid) -> Grid:
    """Connect pairs of same-color pixels on the same row or column through background."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        by_col: dict[int, list[int]] = {}
        for c in range(w):
            v = g[r][c]
            if v != bg:
                by_col.setdefault(v, []).append(c)
        for v, cs in by_col.items():
            if len(cs) >= 2:
                for c in range(cs[0], cs[-1] + 1):
                    if out[r][c] == bg:
                        out[r][c] = v
    for c in range(w):
        by_col = {}
        for r in range(h):
            v = g[r][c]
            if v != bg:
                by_col.setdefault(v, []).append(r)
        for v, rs in by_col.items():
            if len(rs) >= 2:
                for r in range(rs[0], rs[-1] + 1):
                    if out[r][c] == bg:
                        out[r][c] = v
    return to_grid(out)


def op_connect_same_color_diag(g: Grid) -> Grid:
    """Connect same-color pixels aligned on 45-degree diagonals through background."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    by_color: dict[int, list[tuple[int, int]]] = {}
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v != bg:
                by_color.setdefault(v, []).append((r, c))
    for v, pts in by_color.items():
        if len(pts) < 2 or len(pts) > 40:
            continue
        for i in range(len(pts)):
            r1, c1 = pts[i]
            for j in range(i + 1, len(pts)):
                r2, c2 = pts[j]
                dr, dc = r2 - r1, c2 - c1
                if abs(dr) == abs(dc) and dr != 0:
                    sr = 1 if dr > 0 else -1
                    sc = 1 if dc > 0 else -1
                    cr, cc = r1 + sr, c1 + sc
                    while (cr, cc) != (r2, c2):
                        if out[cr][cc] == bg:
                            out[cr][cc] = v
                        cr += sr
                        cc += sc
    return to_grid(out)


def op_connect_same_color_all(g: Grid) -> Grid:
    return op_connect_same_color_diag(op_connect_same_color_hv(g))


def op_draw_crosses_dots(g: Grid) -> Grid:
    """Extend full horizontal and vertical lines from every isolated 1-pixel dot."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        for c in range(w):
            col = g[r][c]
            if col == bg:
                continue
            # Check 4-isolated single pixel directly in O(1)
            isolated = True
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and g[nr][nc] == col:
                    isolated = False
                    break
            if isolated:
                for cc in range(w):
                    if out[r][cc] == bg:
                        out[r][cc] = col
                for rr in range(h):
                    if out[rr][c] == bg:
                        out[rr][c] = col
    return tuple(tuple(row) for row in out)


# ---------------------------------------------------------------------------
# 4. Topological, Morphological & Object-Centric Primitives
# ---------------------------------------------------------------------------


def _enclosed_bg_pixels(g: Grid, bg: int) -> set[tuple[int, int]]:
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
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] == bg:
                visited[nr][nc] = True
                q.append((nr, nc))
    return {(r, c) for r in range(h) for c in range(w) if g[r][c] == bg and not visited[r][c]}


def op_fill_enclosed_holes(g: Grid) -> Grid:
    """Fill every enclosed background pocket with the modal color of its enclosing boundary."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    holes = _enclosed_bg_pixels(g, bg)
    if not holes:
        return g
    out = [list(row) for row in g]
    seen: set[tuple[int, int]] = set()
    for pt in sorted(holes):
        if pt in seen:
            continue
        comp: list[tuple[int, int]] = []
        border_cols: Counter[int] = Counter()
        q: deque[tuple[int, int]] = deque([pt])
        seen.add(pt)
        while q:
            r, c = q.popleft()
            comp.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if (nr, nc) in holes and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        q.append((nr, nc))
                    elif g[nr][nc] != bg:
                        border_cols[g[nr][nc]] += 1
        fill_col = border_cols.most_common(1)[0][0] if border_cols else 1
        for r, c in comp:
            out[r][c] = fill_col
    return to_grid(out)


def op_extract_enclosed_holes(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    holes = _enclosed_bg_pixels(g, bg)
    out = [[0] * w for _ in range(h)]
    for r, c in holes:
        out[r][c] = 1
    return to_grid(out)


def op_hollow_objects(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            col = g[r][c]
            if col != bg and all(g[r + dr][c + dc] == col for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                out[r][c] = bg
    return to_grid(out)


def op_fill_bboxes(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for _pix, (r0, c0, r1, c1), col in _fast_components(g, bg, connectivity=4, multicolor=False):
        if col < 0:
            continue
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if out[r][c] == bg:
                    out[r][c] = col
    return tuple(tuple(row) for row in out)


def op_outline_objects_4(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] == bg:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                        out[r][c] = g[nr][nc]
                        break
    return to_grid(out)


def _render_objects(h: int, w: int, bg: int, objs: Sequence[VisualObject]) -> Grid:
    canvas = [[bg] * w for _ in range(h)]
    for o in objs:
        for r, c, col in o.pixel_colors:
            canvas[r][c] = col
    return to_grid(canvas)


def op_crop_largest_obj_4(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if not comps:
        return None
    pix, bbox, _ = max(comps, key=lambda o: (len(o[0]), -o[1][0], -o[1][1]))
    return _comp_subgrid(pix, bbox, bg)


def op_crop_largest_obj_fg(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=8, multicolor=True)
    if not comps:
        return None
    pix, bbox, _ = max(comps, key=lambda o: (len(o[0]), -o[1][0], -o[1][1]))
    return _comp_subgrid(pix, bbox, bg)


def op_crop_smallest_obj_4(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if not comps:
        return None
    pix, bbox, _ = min(comps, key=lambda o: (len(o[0]), o[1][0], o[1][1]))
    return _comp_subgrid(pix, bbox, bg)


def op_crop_unique_shape_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=8, multicolor=True)
    if len(comps) < 2:
        comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if len(comps) < 2:
        return None
    sigs = []
    for pix, (r0, c0, r1, c1), _ in comps:
        rel = frozenset((r - r0, c - c0) for r, c, _ in pix)
        sigs.append((r1 - r0 + 1, c1 - c0 + 1, rel))
    freq = Counter(sigs)
    uniques = [(pix, bbox) for (pix, bbox, _), sg in zip(comps, sigs) if freq[sg] == 1]
    if len(uniques) == 1:
        return _comp_subgrid(uniques[0][0], uniques[0][1], bg)
    return None


def op_crop_unique_color_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if len(comps) < 2:
        return None
    freq = Counter(c for _, _, c in comps)
    uniques = [(pix, bbox) for pix, bbox, c in comps if freq[c] == 1]
    if len(uniques) == 1:
        return _comp_subgrid(uniques[0][0], uniques[0][1], bg)
    return None


def op_crop_most_colorful_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=8, multicolor=True)
    if not comps:
        return None
    pix, bbox, _ = max(comps, key=lambda o: (len({col for _, _, col in o[0]}), len(o[0])))
    return _comp_subgrid(pix, bbox, bg)


def op_crop_most_holes_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if not comps or len(comps) > 30:
        return None
    objs = extract_connected_objects(g, bg, connectivity=4, multicolor=False)
    if not objs:
        return None
    best = max(objs, key=lambda o: (o.holes, o.area))
    if best.holes == 0:
        return None
    return best.subgrid


def op_crop_frame_interior(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    cands: list[tuple[int, tuple[int, int, int, int]]] = []
    for _pix, (r0, c0, r1, c1), col in comps:
        if col < 0:
            continue
        oh, ow = r1 - r0 + 1, c1 - c0 + 1
        if oh >= 3 and ow >= 3:
            border_ok = all(g[r0][c] == col and g[r1][c] == col for c in range(c0, c1 + 1)) and all(
                g[r][c0] == col and g[r][c1] == col for r in range(r0, r1 + 1)
            )
            if border_ok:
                cands.append((oh * ow, (r0 + 1, c0 + 1, r1 - 1, c1 - 1)))
    if not cands:
        return None
    cands.sort(reverse=True)
    ir0, ic0, ir1, ic1 = cands[0][1]
    return _crop_bbox(g, ir0, ic0, ir1, ic1)


def op_crop_rarest_color_bbox(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return None
    rarest = min(counts.keys(), key=lambda c: (counts[c], c))
    h, w = grid_shape(g)
    pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == rarest]
    r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
    c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
    return _crop_bbox(g, r0, c0, r1, c1)


def _render_fast_comps(h: int, w: int, bg: int, comps: Sequence[tuple[list[tuple[int, int, int]], tuple[int, int, int, int], int]]) -> Grid:
    canvas = [[bg] * w for _ in range(h)]
    for pix, _, _ in comps:
        for r, c, col in pix:
            canvas[r][c] = col
    return tuple(tuple(row) for row in canvas)


def op_keep_largest_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if not comps:
        return None
    best = max(comps, key=lambda o: (len(o[0]), -o[1][0], -o[1][1]))
    return _render_fast_comps(h, w, bg, [best])


def op_keep_smallest_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if not comps:
        return None
    best = min(comps, key=lambda o: (len(o[0]), o[1][0], o[1][1]))
    return _render_fast_comps(h, w, bg, [best])


def op_remove_largest_obj(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    if len(comps) < 2:
        return None
    best_i = max(range(len(comps)), key=lambda i: (len(comps[i][0]), -comps[i][1][0], -comps[i][1][1]))
    return _render_fast_comps(h, w, bg, [c for i, c in enumerate(comps) if i != best_i])


def op_keep_non_singletons(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    return _render_fast_comps(h, w, bg, [c for c in comps if len(c[0]) > 1])


def op_keep_only_singletons(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    return _render_fast_comps(h, w, bg, [c for c in comps if len(c[0]) == 1])


def op_keep_most_common_fg(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return None
    dom = counts.most_common(1)[0][0]
    return tuple(tuple(c if c == dom else bg for c in row) for row in g)


def op_keep_rarest_fg(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return None
    rarest = min(counts.keys(), key=lambda c: (counts[c], c))
    return tuple(tuple(c if c == rarest else bg for c in row) for row in g)


def op_invert_fg_bg(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return None
    dom = counts.most_common(1)[0][0]
    return tuple(tuple(dom if c == bg else (bg if c == dom else c) for c in row) for row in g)


def op_binarize_fg(g: Grid) -> Grid:
    bg = detect_background_color(g)
    return tuple(tuple(1 if c != bg else 0 for c in row) for row in g)


def op_most_common_fg_1x1(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return None
    return ((counts.most_common(1)[0][0],),)


def op_rarest_fg_1x1(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return None
    rarest = min(counts.keys(), key=lambda c: (counts[c], c))
    return ((rarest,),)


def op_outline_objects_8(g: Grid) -> Grid:
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] == bg:
                for dr in (-1, 0, 1):
                    found_c = -1
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                            found_c = g[nr][nc]
                            break
                    if found_c != -1:
                        out[r][c] = found_c
                        break
    return tuple(tuple(row) for row in out)


def op_panel_fill_fg_color(g: Grid) -> Grid | None:
    """In a grid divided by non-bg separator lines, fill every panel with its dominant non-bg color."""
    bg = detect_background_color(g)
    seps = detect_grid_separators(g, bg)
    if seps.sep_color is None or seps.sep_color == bg or not (seps.sep_rows or seps.sep_cols):
        return None
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    r_bounds = [-1] + list(seps.sep_rows) + [h]
    c_bounds = [-1] + list(seps.sep_cols) + [w]
    for ri in range(len(r_bounds) - 1):
        ra, rb = r_bounds[ri] + 1, r_bounds[ri + 1]
        for ci in range(len(c_bounds) - 1):
            ca, cb = c_bounds[ci] + 1, c_bounds[ci + 1]
            cnt = Counter(g[r][c] for r in range(ra, rb) for c in range(ca, cb) if g[r][c] != bg)
            if cnt:
                dom = cnt.most_common(1)[0][0]
                for r in range(ra, rb):
                    for c in range(ca, cb):
                        out[r][c] = dom
    return tuple(tuple(row) for row in out)


def op_reflect_across_divider(g: Grid) -> Grid | None:
    """Reflect non-divider foreground pixels across a single straight uniform divider line."""
    bg = detect_background_color(g)
    seps = detect_grid_separators(g, bg)
    if seps.sep_color is None or seps.sep_color == bg:
        return None
    h, w = grid_shape(g)
    sc = seps.sep_color
    out = [list(row) for row in g]
    if len(seps.sep_cols) == 1 and not seps.sep_rows:
        ax = seps.sep_cols[0]
        for r in range(h):
            for c in range(w):
                if c != ax and g[r][c] != bg and g[r][c] != sc:
                    mc = 2 * ax - c
                    if 0 <= mc < w and out[r][mc] == bg:
                        out[r][mc] = g[r][c]
        return tuple(tuple(row) for row in out)
    if len(seps.sep_rows) == 1 and not seps.sep_cols:
        ax = seps.sep_rows[0]
        for r in range(h):
            for c in range(w):
                if r != ax and g[r][c] != bg and g[r][c] != sc:
                    mr = 2 * ax - r
                    if 0 <= mr < h and out[mr][c] == bg:
                        out[mr][c] = g[r][c]
        return tuple(tuple(row) for row in out)
    return None


def op_extend_segments_hv(g: Grid) -> Grid:
    """Extend every contiguous >=2-pixel horizontal or vertical same-color line segment to borders."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        c = 0
        while c < w:
            col = g[r][c]
            if col == bg:
                c += 1
                continue
            c2 = c + 1
            while c2 < w and g[r][c2] == col:
                c2 += 1
            if c2 - c >= 2:
                # Only extend if this is a thin 1-row segment (not a thick block)
                if all(
                    (r == 0 or g[r - 1][cc] != col) and (r == h - 1 or g[r + 1][cc] != col)
                    for cc in range(c, c2)
                ):
                    for cc in range(w):
                        if out[r][cc] == bg:
                            out[r][cc] = col
            c = c2
    for c in range(w):
        r = 0
        while r < h:
            col = g[r][c]
            if col == bg:
                r += 1
                continue
            r2 = r + 1
            while r2 < h and g[r2][c] == col:
                r2 += 1
            if r2 - r >= 2:
                if all(
                    (c == 0 or g[rr][c - 1] != col) and (c == w - 1 or g[rr][c + 1] != col)
                    for rr in range(r, r2)
                ):
                    for rr in range(h):
                        if out[rr][c] == bg:
                            out[rr][c] = col
            r = r2
    return tuple(tuple(row) for row in out)


def op_draw_rect_from_corners(g: Grid) -> Grid:
    """For any color consisting solely of 2 or 4 corner pixels, draw its filled bounding rectangle."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    by_col: dict[int, list[tuple[int, int]]] = {}
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v != bg:
                by_col.setdefault(v, []).append((r, c))
    out = [list(row) for row in g]
    for col, pts in by_col.items():
        if len(pts) in (2, 4):
            r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
            c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
            if r1 > r0 and c1 > c0:
                corners = {(r0, c0), (r0, c1), (r1, c0), (r1, c1)}
                if set(pts).issubset(corners):
                    for r in range(r0, r1 + 1):
                        for c in range(c0, c1 + 1):
                            if out[r][c] == bg:
                                out[r][c] = col
    return tuple(tuple(row) for row in out)


def op_draw_hollow_rect_from_corners(g: Grid) -> Grid:
    """For any color consisting solely of 2 or 4 corner pixels, draw its hollow rectangular border."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    by_col: dict[int, list[tuple[int, int]]] = {}
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v != bg:
                by_col.setdefault(v, []).append((r, c))
    out = [list(row) for row in g]
    for col, pts in by_col.items():
        if len(pts) in (2, 4):
            r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
            c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
            if r1 > r0 and c1 > c0:
                corners = {(r0, c0), (r0, c1), (r1, c0), (r1, c1)}
                if set(pts).issubset(corners):
                    for c in range(c0, c1 + 1):
                        if out[r0][c] == bg:
                            out[r0][c] = col
                        if out[r1][c] == bg:
                            out[r1][c] = col
                    for r in range(r0, r1 + 1):
                        if out[r][c0] == bg:
                            out[r][c0] = col
                        if out[r][c1] == bg:
                            out[r][c1] = col
    return tuple(tuple(row) for row in out)


def op_fill_frame_from_inner_dot(g: Grid) -> Grid:
    """Fill the interior of every hollow rectangular frame with the color of any dot inside it."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    for _pix, (r0, c0, r1, c1), col in comps:
        if col < 0:
            continue
        oh, ow = r1 - r0 + 1, c1 - c0 + 1
        if oh >= 3 and ow >= 3:
            border_ok = all(g[r0][c] == col and g[r1][c] == col for c in range(c0, c1 + 1)) and all(
                g[r][c0] == col and g[r][c1] == col for r in range(r0, r1 + 1)
            )
            if border_ok:
                inner_cols = {
                    g[r][c]
                    for r in range(r0 + 1, r1)
                    for c in range(c0 + 1, c1)
                    if g[r][c] != bg and g[r][c] != col
                }
                if len(inner_cols) == 1:
                    ic = next(iter(inner_cols))
                    for r in range(r0 + 1, r1):
                        for c in range(c0 + 1, c1):
                            out[r][c] = ic
    return tuple(tuple(row) for row in out)


def op_complete_obj_sym_hv(g: Grid) -> Grid:
    """Complete horizontal & vertical mirror symmetry inside each foreground component's bounding box."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for pix, (r0, c0, r1, c1), _ in _fast_components(g, bg, connectivity=8, multicolor=True):
        if len(pix) < 2:
            continue
        for r, c, col in pix:
            mr = r0 + r1 - r
            mc = c0 + c1 - c
            if out[r][mc] == bg:
                out[r][mc] = col
            if out[mr][c] == bg:
                out[mr][c] = col
            if out[mr][mc] == bg:
                out[mr][mc] = col
    return tuple(tuple(row) for row in out)


def op_panels_most_colors(g: Grid) -> Grid | None:
    res = _get_uniform_panels_flat(g)
    if res is None:
        return None
    panels, _pr, _pc, bg = res
    return max(panels, key=lambda p: (len({c for row in p for c in row if c != bg}), sum(1 for row in p for c in row if c != bg)))


def op_panels_summary_binary(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    seps = detect_grid_separators(g, bg)
    if not seps.panels or (seps.panel_rows == 1 and seps.panel_cols == 1):
        return None
    return tuple(
        tuple(1 if any(c != bg for row in p for c in row) else 0 for p in prow)
        for prow in seps.panels
    )


def op_scale_by_n_colors(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    n_fg = len({c for row in g for c in row if c != bg})
    if n_fg < 2 or n_fg > 5:
        return None
    return _upscale(g, n_fg, n_fg)


def op_auto_downscale_blocks(g: Grid) -> Grid | None:
    """Downscale a grid composed of uniform bh x bw color blocks (even when adjacent blocks share color)."""
    h, w = grid_shape(g)
    best_bh = 1
    for bh in range(h // 2, 1, -1):
        if h % bh != 0:
            continue
        if all(g[br * bh + dr] == g[br * bh] for br in range(h // bh) for dr in range(1, bh)):
            best_bh = bh
            break
    best_bw = 1
    for bw in range(w // 2, 1, -1):
        if w % bw != 0:
            continue
        if all(g[r][bc * bw + dc] == g[r][bc * bw] for r in range(h) for bc in range(w // bw) for dc in range(1, bw)):
            best_bw = bw
            break
    if best_bh == 1 and best_bw == 1:
        return None
    return tuple(
        tuple(g[br * best_bh][bc * best_bw] for bc in range(w // best_bw))
        for br in range(h // best_bh)
    )


def op_flood_pockets_from_seeds(g: Grid) -> Grid:
    """Fill every enclosed topological pocket with the color of an isolated marker pixel inside it."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    # Identify dominant wall color (most frequent non-bg color forming boundaries)
    counts = Counter(c for row in g for c in row if c != bg)
    if len(counts) < 2:
        return g
    wall = counts.most_common(1)[0][0]
    # BFS from grid borders through non-wall cells to mark exterior
    visited = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if g[r][c] != wall and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if g[r][c] != wall and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] != wall:
                visited[nr][nc] = True
                q.append((nr, nc))
    out = [list(row) for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] != wall and not visited[r][c]:
                # Extract enclosed pocket
                comp: list[tuple[int, int]] = []
                seeds: set[int] = set()
                visited[r][c] = True
                pq: deque[tuple[int, int]] = deque([(r, c)])
                while pq:
                    cr, cc = pq.popleft()
                    comp.append((cr, cc))
                    if g[cr][cc] != bg:
                        seeds.add(g[cr][cc])
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] != wall:
                            visited[nr][nc] = True
                            pq.append((nr, nc))
                if len(seeds) == 1:
                    sc = next(iter(seeds))
                    for pr, pc in comp:
                        out[pr][pc] = sc
    return tuple(tuple(row) for row in out)


def op_absorb_touching_dot_color(g: Grid) -> Grid:
    """Recolor each multi-pixel object to the color of an adjacent 1-pixel marker dot (8-conn)."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    dots = {(pix[0][0], pix[0][1]): col for pix, _, col in comps if len(pix) == 1 and col >= 0}
    if not dots:
        return g
    out = [list(row) for row in g]
    for pix, _, col in comps:
        if len(pix) <= 1 or col < 0:
            continue
        touched: set[int] = set()
        for r, c, _ in pix:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    dc_col = dots.get((r + dr, c + dc))
                    if dc_col is not None and dc_col != col:
                        touched.add(dc_col)
        if len(touched) == 1:
            tc = next(iter(touched))
            for r, c, _ in pix:
                out[r][c] = tc
    return tuple(tuple(row) for row in out)


def op_absorb_touching_dot_erase(g: Grid) -> Grid:
    """Recolor each multi-pixel object to its touching 1-pixel marker dot color and erase the dot."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
    dots = {(pix[0][0], pix[0][1]): col for pix, _, col in comps if len(pix) == 1 and col >= 0}
    if not dots:
        return g
    out = [list(row) for row in g]
    used_dots: set[tuple[int, int]] = set()
    for pix, _, col in comps:
        if len(pix) <= 1 or col < 0:
            continue
        touched: list[tuple[tuple[int, int], int]] = []
        for r, c, _ in pix:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    pos = (r + dr, c + dc)
                    dc_col = dots.get(pos)
                    if dc_col is not None and dc_col != col:
                        touched.append((pos, dc_col))
        tcols = {tc for _, tc in touched}
        if len(tcols) == 1:
            tc = next(iter(tcols))
            for r, c, _ in pix:
                out[r][c] = tc
            for pos, _ in touched:
                used_dots.add(pos)
    for dr, dc in used_dots:
        out[dr][dc] = bg
    return tuple(tuple(row) for row in out)


def op_tile_bbox_across_grid(g: Grid) -> Grid | None:
    """Extract tight non-bg pattern bbox and tile it periodically across the original grid size."""
    bg = detect_background_color(g)
    h, w = grid_shape(g)
    cropped = op_crop_fg(g)
    if cropped is None:
        return None
    ch, cw = grid_shape(cropped)
    if (ch == h and cw == w) or ch == 0 or cw == 0:
        return None
    return tuple(
        tuple(cropped[r % ch][c % cw] for c in range(w))
        for r in range(h)
    )


def op_denoise_4nbr(g: Grid) -> Grid:
    """Replace isolated pixels surrounded on all 4 cardinal sides by an identical color."""
    h, w = grid_shape(g)
    out = [list(row) for row in g]
    for r in range(h):
        for c in range(w):
            nbrs = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    nbrs.append(g[nr][nc])
            if len(nbrs) >= 3 and len(set(nbrs)) == 1 and nbrs[0] != g[r][c]:
                out[r][c] = nbrs[0]
    return to_grid(out)


def op_sort_rows_fg_asc(g: Grid) -> Grid:
    bg = detect_background_color(g)
    return tuple(sorted(g, key=lambda row: sum(1 for c in row if c != bg)))


def op_sort_rows_fg_desc(g: Grid) -> Grid:
    bg = detect_background_color(g)
    return tuple(sorted(g, key=lambda row: -sum(1 for c in row if c != bg)))


# ---------------------------------------------------------------------------
# 5. Separator Panel & Half-Split Boolean / Voting Primitives
# ---------------------------------------------------------------------------


def _get_uniform_panels_flat(g: Grid) -> tuple[list[Grid], int, int, int] | None:
    bg = detect_background_color(g)
    seps = detect_grid_separators(g, bg)
    if not seps.uniform_panels or not seps.panels:
        return None
    flat = [p for row in seps.panels for p in row]
    if len(flat) < 2:
        return None
    return flat, seps.panel_rows, seps.panel_cols, bg


def _panel_boolean_op(g: Grid, mode: str) -> Grid | None:
    res = _get_uniform_panels_flat(g)
    if res is None:
        return None
    panels, _pr, _pc, bg = res
    ph, pw = grid_shape(panels[0])
    out = [[0] * pw for _ in range(ph)]
    n = len(panels)
    for r in range(ph):
        for c in range(pw):
            vals = [p[r][c] for p in panels]
            active = [v for v in vals if v != bg]
            cnt = len(active)
            if mode == "and":
                out[r][c] = 1 if cnt == n else 0
            elif mode == "or":
                out[r][c] = 1 if cnt > 0 else 0
            elif mode == "xor":
                out[r][c] = 1 if (cnt % 2 == 1) else 0
            elif mode == "nor":
                out[r][c] = 1 if cnt == 0 else 0
            elif mode == "exact_one":
                out[r][c] = 1 if cnt == 1 else 0
            elif mode == "overlay":
                out[r][c] = active[0] if active else bg
            elif mode == "majority":
                out[r][c] = Counter(vals).most_common(1)[0][0]
    return to_grid(out)


def op_panels_overlay(g: Grid) -> Grid | None:
    return _panel_boolean_op(g, "overlay")


def op_panels_and(g: Grid) -> Grid | None:
    return _panel_boolean_op(g, "and")


def op_panels_or(g: Grid) -> Grid | None:
    return _panel_boolean_op(g, "or")


def op_panels_xor(g: Grid) -> Grid | None:
    return _panel_boolean_op(g, "xor")


def op_panels_nor(g: Grid) -> Grid | None:
    return _panel_boolean_op(g, "nor")


def op_panels_majority(g: Grid) -> Grid | None:
    return _panel_boolean_op(g, "majority")


def op_panels_unique(g: Grid) -> Grid | None:
    res = _get_uniform_panels_flat(g)
    if res is None:
        return None
    panels, _pr, _pc, _bg = res
    freq = Counter(panels)
    uniques = [p for p in panels if freq[p] == 1]
    return uniques[0] if len(uniques) == 1 else None


def op_panels_most_fg(g: Grid) -> Grid | None:
    res = _get_uniform_panels_flat(g)
    if res is None:
        return None
    panels, _pr, _pc, bg = res
    return max(panels, key=lambda p: sum(1 for row in p for c in row if c != bg))


def op_panels_least_fg(g: Grid) -> Grid | None:
    res = _get_uniform_panels_flat(g)
    if res is None:
        return None
    panels, _pr, _pc, bg = res
    non_empty = [p for p in panels if any(c != bg for row in p for c in row)]
    pool = non_empty if non_empty else panels
    return min(pool, key=lambda p: sum(1 for row in p for c in row if c != bg))


def op_panels_summary_color(g: Grid) -> Grid | None:
    bg = detect_background_color(g)
    seps = detect_grid_separators(g, bg)
    if not seps.panels or (seps.panel_rows == 1 and seps.panel_cols == 1):
        return None
    out: list[tuple[int, ...]] = []
    for prow in seps.panels:
        orow: list[int] = []
        for p in prow:
            cnt = Counter(c for row in p for c in row if c != bg)
            orow.append(cnt.most_common(1)[0][0] if cnt else bg)
        out.append(tuple(orow))
    return tuple(out)


def _split_halves(g: Grid, axis: str) -> tuple[Grid, Grid] | None:
    h, w = grid_shape(g)
    if axis == "h":
        if w < 2:
            return None
        if w % 2 == 0:
            mid = w // 2
            return tuple(row[:mid] for row in g), tuple(row[mid:] for row in g)
        # Odd width: check if center column is a uniform divider
        mid = w // 2
        if len({g[r][mid] for r in range(h)}) == 1:
            return tuple(row[:mid] for row in g), tuple(row[mid + 1 :] for row in g)
        return None
    else:
        if h < 2:
            return None
        if h % 2 == 0:
            mid = h // 2
            return g[:mid], g[mid:]
        mid = h // 2
        if len(set(g[mid])) == 1:
            return g[:mid], g[mid + 1 :]
        return None


def _split_boolean_op(g: Grid, axis: str, mode: str) -> Grid | None:
    halves = _split_halves(g, axis)
    if halves is None:
        return None
    a, b = halves
    if grid_shape(a) != grid_shape(b):
        return None
    bg = detect_background_color(g)
    h, w = grid_shape(a)
    out = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            va = a[r][c] != bg
            vb = b[r][c] != bg
            if mode == "and":
                out[r][c] = 1 if (va and vb) else 0
            elif mode == "or":
                out[r][c] = 1 if (va or vb) else 0
            elif mode == "xor":
                out[r][c] = 1 if (va ^ vb) else 0
            elif mode == "nor":
                out[r][c] = 1 if (not va and not vb) else 0
            elif mode == "overlay":
                out[r][c] = a[r][c] if va else b[r][c]
    return to_grid(out)


def op_split_h_and(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "h", "and")


def op_split_h_or(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "h", "or")


def op_split_h_xor(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "h", "xor")


def op_split_h_nor(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "h", "nor")


def op_split_h_overlay(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "h", "overlay")


def op_split_v_and(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "v", "and")


def op_split_v_or(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "v", "or")


def op_split_v_xor(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "v", "xor")


def op_split_v_nor(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "v", "nor")


def op_split_v_overlay(g: Grid) -> Grid | None:
    return _split_boolean_op(g, "v", "overlay")


def op_extract_minimal_period_tile(g: Grid) -> Grid | None:
    """Extract minimal 2D repeating period tile (pr x pc) explaining the grid."""
    h, w = grid_shape(g)
    best: tuple[int, int, int] | None = None
    for pr in range(1, h + 1):
        if pr == h:
            row_ok = True
        else:
            row_ok = all(g[r] == g[r % pr] for r in range(h))
        if not row_ok:
            continue
        for pc in range(1, w + 1):
            if pr == h and pc == w:
                continue
            if pc == w or all(g[r][c] == g[r][c % pc] for r in range(pr) for c in range(w)):
                area = pr * pc
                if best is None or area < best[0]:
                    best = (area, pr, pc)
                break
    if best is None:
        return None
    _, pr, pc = best
    return _crop_bbox(g, 0, 0, pr - 1, pc - 1)


# ---------------------------------------------------------------------------
# 6. Binary Grid Combinators
# ---------------------------------------------------------------------------


def bin_overlay(a: Grid, b: Grid) -> Grid | None:
    return _overlay_grids(a, b)


def bin_mask_and(a: Grid, b: Grid) -> Grid | None:
    if grid_shape(a) != grid_shape(b):
        return None
    bg_a = detect_background_color(a)
    bg_b = detect_background_color(b)
    h, w = grid_shape(a)
    return tuple(
        tuple(a[r][c] if b[r][c] != bg_b else bg_a for c in range(w))
        for r in range(h)
    )


def bin_mask_diff(a: Grid, b: Grid) -> Grid | None:
    if grid_shape(a) != grid_shape(b):
        return None
    bg_a = detect_background_color(a)
    bg_b = detect_background_color(b)
    h, w = grid_shape(a)
    return tuple(
        tuple(a[r][c] if b[r][c] == bg_b else bg_a for c in range(w))
        for r in range(h)
    )


def bin_mask_xor(a: Grid, b: Grid) -> Grid | None:
    if grid_shape(a) != grid_shape(b):
        return None
    bg_a = detect_background_color(a)
    bg_b = detect_background_color(b)
    h, w = grid_shape(a)
    return tuple(
        tuple(1 if ((a[r][c] != bg_a) ^ (b[r][c] != bg_b)) else 0 for c in range(w))
        for r in range(h)
    )


def bin_hconcat(a: Grid, b: Grid) -> Grid | None:
    ha, wa = grid_shape(a)
    hb, wb = grid_shape(b)
    if ha != hb or wa + wb > MAX_GRID_DIM:
        return None
    return tuple(a[r] + b[r] for r in range(ha))


def bin_vconcat(a: Grid, b: Grid) -> Grid | None:
    ha, wa = grid_shape(a)
    hb, wb = grid_shape(b)
    if wa != wb or ha + hb > MAX_GRID_DIM:
        return None
    return a + b


# ---------------------------------------------------------------------------
# Primitive Registries
# ---------------------------------------------------------------------------

PRIMITIVE_UNARY_OPS: tuple[UnaryOpSpec, ...] = (
    # D4 Dihedral
    UnaryOpSpec("rot90", op_rot90, "same_shape", "color_preserved", "geometric_d4", 6),
    UnaryOpSpec("rot180", op_rot180, "same_shape", "color_preserved", "geometric_d4", 6),
    UnaryOpSpec("rot270", op_rot270, "same_shape", "color_preserved", "geometric_d4", 6),
    UnaryOpSpec("flip_h", op_flip_h, "same_shape", "color_preserved", "geometric_d4", 6),
    UnaryOpSpec("flip_v", op_flip_v, "same_shape", "color_preserved", "geometric_d4", 6),
    UnaryOpSpec("transpose", op_transpose, "same_shape", "color_preserved", "geometric_d4", 6),
    UnaryOpSpec("anti_transpose", op_anti_transpose, "same_shape", "color_preserved", "geometric_d4", 7),
    # Cropping & compression
    UnaryOpSpec("crop_nonzero", op_crop_nonzero, "crop_smaller", "color_preserved", "object_filter_crop", 7),
    UnaryOpSpec("crop_fg", op_crop_fg, "crop_smaller", "color_preserved", "object_filter_crop", 7),
    UnaryOpSpec("crop_largest_obj_4", op_crop_largest_obj_4, "crop_smaller", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("crop_largest_obj_fg", op_crop_largest_obj_fg, "crop_smaller", "color_preserved", "object_filter_crop", 8),
    UnaryOpSpec("crop_smallest_obj_4", op_crop_smallest_obj_4, "crop_smaller", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("crop_unique_shape_obj", op_crop_unique_shape_obj, "crop_smaller", "color_preserved", "object_filter_crop", 9),
    UnaryOpSpec("crop_unique_color_obj", op_crop_unique_color_obj, "crop_smaller", "color_reduced", "object_filter_crop", 9),
    UnaryOpSpec("crop_most_colorful_obj", op_crop_most_colorful_obj, "crop_smaller", "color_preserved", "object_filter_crop", 9),
    UnaryOpSpec("crop_most_holes_obj", op_crop_most_holes_obj, "crop_smaller", "color_reduced", "object_filter_crop", 9),
    UnaryOpSpec("crop_frame_interior", op_crop_frame_interior, "crop_smaller", "color_preserved", "object_filter_crop", 9),
    UnaryOpSpec("crop_rarest_color_bbox", op_crop_rarest_color_bbox, "crop_smaller", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("trim_border_1", op_trim_border_1, "crop_smaller", "color_preserved", "object_filter_crop", 7),
    UnaryOpSpec("trim_uniform_borders", op_trim_uniform_borders, "crop_smaller", "color_preserved", "object_filter_crop", 8),
    UnaryOpSpec("drop_empty_rows_cols", op_drop_empty_rows_cols, "crop_smaller", "color_preserved", "object_filter_crop", 8),
    UnaryOpSpec("compress_runs", op_compress_runs, "scale_down", "color_preserved", "object_filter_crop", 8),
    UnaryOpSpec("compress_rows", op_compress_rows, "crop_smaller", "color_preserved", "object_filter_crop", 8),
    UnaryOpSpec("compress_cols", op_compress_cols, "crop_smaller", "color_preserved", "object_filter_crop", 8),
    UnaryOpSpec("half_top", op_half_top, "crop_smaller", "color_preserved", "panel_partition", 7),
    UnaryOpSpec("half_bottom", op_half_bottom, "crop_smaller", "color_preserved", "panel_partition", 7),
    UnaryOpSpec("half_left", op_half_left, "crop_smaller", "color_preserved", "panel_partition", 7),
    UnaryOpSpec("half_right", op_half_right, "crop_smaller", "color_preserved", "panel_partition", 7),
    UnaryOpSpec("extract_minimal_period_tile", op_extract_minimal_period_tile, "scale_down", "color_preserved", "periodic_tile", 9),
    # Scaling, tiling & fractals
    UnaryOpSpec("upscale_2", op_upscale_2, "scale_up", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("upscale_3", op_upscale_3, "scale_up", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("downscale_2", op_downscale_2, "scale_down", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("downscale_3", op_downscale_3, "scale_down", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("tile_1x2", op_tile_1x2, "scale_up", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("tile_2x1", op_tile_2x1, "scale_up", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("tile_2x2", op_tile_2x2, "scale_up", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("tile_3x3", op_tile_3x3, "scale_up", "color_preserved", "periodic_tile", 7),
    UnaryOpSpec("concat_mirror_h", op_concat_mirror_h, "scale_up", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("concat_mirror_h_left", op_concat_mirror_h_left, "scale_up", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("concat_mirror_v", op_concat_mirror_v, "scale_up", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("concat_mirror_v_top", op_concat_mirror_v_top, "scale_up", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("concat_mirror_hv_2x2", op_concat_mirror_hv_2x2, "scale_up", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("concat_rot90_2x2", op_concat_rot90_2x2, "scale_up", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("self_kron_nonzero", op_self_kron_nonzero, "scale_up", "color_preserved", "periodic_tile", 9),
    UnaryOpSpec("self_kron_color_mask", op_self_kron_color_mask, "scale_up", "color_preserved", "periodic_tile", 9),
    UnaryOpSpec("self_kron_inv", op_self_kron_inv, "scale_up", "color_preserved", "periodic_tile", 9),
    # Symmetry overlays
    UnaryOpSpec("mirror_overlay_h", op_mirror_overlay_h, "same_shape", "color_preserved", "symmetry_complete", 7),
    UnaryOpSpec("mirror_overlay_v", op_mirror_overlay_v, "same_shape", "color_preserved", "symmetry_complete", 7),
    UnaryOpSpec("mirror_overlay_hv", op_mirror_overlay_hv, "same_shape", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("mirror_overlay_rot180", op_mirror_overlay_rot180, "same_shape", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("mirror_overlay_diag", op_mirror_overlay_diag, "same_shape", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("mirror_overlay_antidiag", op_mirror_overlay_antidiag, "same_shape", "color_preserved", "symmetry_complete", 8),
    UnaryOpSpec("mirror_overlay_rot90", op_mirror_overlay_rot90, "same_shape", "color_preserved", "symmetry_complete", 8),
    # Panels & split halves
    UnaryOpSpec("panels_overlay", op_panels_overlay, "crop_smaller", "color_preserved", "panel_partition", 8),
    UnaryOpSpec("panels_and", op_panels_and, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("panels_or", op_panels_or, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("panels_xor", op_panels_xor, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("panels_nor", op_panels_nor, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("panels_majority", op_panels_majority, "crop_smaller", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("panels_unique", op_panels_unique, "crop_smaller", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("panels_most_fg", op_panels_most_fg, "crop_smaller", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("panels_least_fg", op_panels_least_fg, "crop_smaller", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("panels_summary_color", op_panels_summary_color, "scale_down", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("split_h_and", op_split_h_and, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_h_or", op_split_h_or, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_h_xor", op_split_h_xor, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_h_nor", op_split_h_nor, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_h_overlay", op_split_h_overlay, "crop_smaller", "color_preserved", "panel_partition", 8),
    UnaryOpSpec("split_v_and", op_split_v_and, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_v_or", op_split_v_or, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_v_xor", op_split_v_xor, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_v_nor", op_split_v_nor, "crop_smaller", "color_binary", "panel_partition", 8),
    UnaryOpSpec("split_v_overlay", op_split_v_overlay, "crop_smaller", "color_preserved", "panel_partition", 8),
    # Gravity, smearing & line connection
    UnaryOpSpec("gravity_down", op_gravity_down, "same_shape", "color_preserved", "object_motion_gravity", 7),
    UnaryOpSpec("gravity_up", op_gravity_up, "same_shape", "color_preserved", "object_motion_gravity", 7),
    UnaryOpSpec("gravity_left", op_gravity_left, "same_shape", "color_preserved", "object_motion_gravity", 7),
    UnaryOpSpec("gravity_right", op_gravity_right, "same_shape", "color_preserved", "object_motion_gravity", 7),
    UnaryOpSpec("gravity_obj_down", op_gravity_obj_down, "same_shape", "color_preserved", "object_motion_gravity", 8),
    UnaryOpSpec("gravity_obj_up", op_gravity_obj_up, "same_shape", "color_preserved", "object_motion_gravity", 8),
    UnaryOpSpec("gravity_obj_left", op_gravity_obj_left, "same_shape", "color_preserved", "object_motion_gravity", 8),
    UnaryOpSpec("gravity_obj_right", op_gravity_obj_right, "same_shape", "color_preserved", "object_motion_gravity", 8),
    UnaryOpSpec("smear_down", op_smear_down, "same_shape", "color_preserved", "cellular_line_fill", 8),
    UnaryOpSpec("smear_up", op_smear_up, "same_shape", "color_preserved", "cellular_line_fill", 8),
    UnaryOpSpec("smear_left", op_smear_left, "same_shape", "color_preserved", "cellular_line_fill", 8),
    UnaryOpSpec("smear_right", op_smear_right, "same_shape", "color_preserved", "cellular_line_fill", 8),
    UnaryOpSpec("connect_same_color_hv", op_connect_same_color_hv, "same_shape", "color_preserved", "cellular_line_fill", 8),
    UnaryOpSpec("connect_same_color_diag", op_connect_same_color_diag, "same_shape", "color_preserved", "cellular_line_fill", 9),
    UnaryOpSpec("connect_same_color_all", op_connect_same_color_all, "same_shape", "color_preserved", "cellular_line_fill", 9),
    UnaryOpSpec("draw_crosses_dots", op_draw_crosses_dots, "same_shape", "color_preserved", "cellular_line_fill", 9),
    # Topology & object filtering
    UnaryOpSpec("fill_enclosed_holes", op_fill_enclosed_holes, "same_shape", "color_preserved", "object_recolor_topo", 8),
    UnaryOpSpec("extract_enclosed_holes", op_extract_enclosed_holes, "same_shape", "color_binary", "object_recolor_topo", 8),
    UnaryOpSpec("hollow_objects", op_hollow_objects, "same_shape", "color_preserved", "object_recolor_topo", 8),
    UnaryOpSpec("fill_bboxes", op_fill_bboxes, "same_shape", "color_preserved", "object_recolor_topo", 8),
    UnaryOpSpec("outline_objects_4", op_outline_objects_4, "same_shape", "color_preserved", "object_recolor_topo", 8),
    UnaryOpSpec("keep_largest_obj", op_keep_largest_obj, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("keep_smallest_obj", op_keep_smallest_obj, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("remove_largest_obj", op_remove_largest_obj, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("keep_non_singletons", op_keep_non_singletons, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("keep_only_singletons", op_keep_only_singletons, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("keep_most_common_fg", op_keep_most_common_fg, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("keep_rarest_fg", op_keep_rarest_fg, "same_shape", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("invert_fg_bg", op_invert_fg_bg, "same_shape", "color_recolored", "object_recolor_topo", 7),
    UnaryOpSpec("binarize_fg", op_binarize_fg, "same_shape", "color_binary", "object_recolor_topo", 7),
    UnaryOpSpec("denoise_4nbr", op_denoise_4nbr, "same_shape", "color_preserved", "cellular_line_fill", 8),
    UnaryOpSpec("sort_rows_fg_asc", op_sort_rows_fg_asc, "same_shape", "color_preserved", "object_motion_gravity", 9),
    UnaryOpSpec("sort_rows_fg_desc", op_sort_rows_fg_desc, "same_shape", "color_preserved", "object_motion_gravity", 9),
    UnaryOpSpec("most_common_fg_1x1", op_most_common_fg_1x1, "const_out", "color_reduced", "object_filter_crop", 8),
    UnaryOpSpec("rarest_fg_1x1", op_rarest_fg_1x1, "const_out", "color_reduced", "object_filter_crop", 8),
    # Additional universal Core Knowledge operators (panels, symmetry axes, line segments, framing, scaling)
    UnaryOpSpec("outline_objects_8", op_outline_objects_8, "same_shape", "color_preserved", "object_recolor_topo", 8),
    UnaryOpSpec("panel_fill_fg_color", op_panel_fill_fg_color, "same_shape", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("reflect_across_divider", op_reflect_across_divider, "same_shape", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("extend_segments_hv", op_extend_segments_hv, "same_shape", "color_preserved", "cellular_line_fill", 9),
    UnaryOpSpec("draw_rect_from_corners", op_draw_rect_from_corners, "same_shape", "color_preserved", "cellular_line_fill", 9),
    UnaryOpSpec("draw_hollow_rect_from_corners", op_draw_hollow_rect_from_corners, "same_shape", "color_preserved", "cellular_line_fill", 9),
    UnaryOpSpec("fill_frame_from_inner_dot", op_fill_frame_from_inner_dot, "same_shape", "color_preserved", "object_recolor_topo", 9),
    UnaryOpSpec("complete_obj_sym_hv", op_complete_obj_sym_hv, "same_shape", "color_preserved", "symmetry_complete", 9),
    UnaryOpSpec("panels_most_colors", op_panels_most_colors, "crop_smaller", "color_preserved", "panel_partition", 9),
    UnaryOpSpec("panels_summary_binary", op_panels_summary_binary, "scale_down", "color_binary", "panel_partition", 9),
    UnaryOpSpec("scale_by_n_colors", op_scale_by_n_colors, "scale_up", "color_preserved", "periodic_tile", 9),
    UnaryOpSpec("auto_downscale_blocks", op_auto_downscale_blocks, "scale_down", "color_preserved", "periodic_tile", 8),
    UnaryOpSpec("flood_pockets_from_seeds", op_flood_pockets_from_seeds, "same_shape", "color_preserved", "object_recolor_topo", 9),
    UnaryOpSpec("absorb_touching_dot_color", op_absorb_touching_dot_color, "same_shape", "color_recolored", "object_recolor_topo", 9),
    UnaryOpSpec("absorb_touching_dot_erase", op_absorb_touching_dot_erase, "same_shape", "color_recolored", "object_recolor_topo", 9),
    UnaryOpSpec("tile_bbox_across_grid", op_tile_bbox_across_grid, "same_shape", "color_preserved", "periodic_tile", 9),
)

PRIMITIVE_UNARY_BY_NAME: dict[str, UnaryOpSpec] = {op.name: op for op in PRIMITIVE_UNARY_OPS}

PRIMITIVE_BINARY_OPS: tuple[BinaryOpSpec, ...] = (
    BinaryOpSpec("overlay", bin_overlay, "same_shape", "color_preserved", "symmetry_complete", 10),
    BinaryOpSpec("mask_and", bin_mask_and, "same_shape", "color_reduced", "object_filter_crop", 10),
    BinaryOpSpec("mask_diff", bin_mask_diff, "same_shape", "color_reduced", "object_filter_crop", 10),
    BinaryOpSpec("mask_xor", bin_mask_xor, "same_shape", "color_binary", "panel_partition", 10),
    BinaryOpSpec("hconcat", bin_hconcat, "expand_larger", "color_preserved", "periodic_tile", 10),
    BinaryOpSpec("vconcat", bin_vconcat, "expand_larger", "color_preserved", "periodic_tile", 10),
)

PRIMITIVE_BINARY_BY_NAME: dict[str, BinaryOpSpec] = {op.name: op for op in PRIMITIVE_BINARY_OPS}


# ---------------------------------------------------------------------------
# 7. ITL Anti-Unification Post-Processors & Parameterized Rule Inducers
# ---------------------------------------------------------------------------


def verify_zero_error(fn: Callable[[Grid], Grid | None], task: ArcTask) -> bool:
    """RDC strict 0-pixel-error refutation across 100% of training demonstration pairs."""
    for pair in task.train:
        try:
            pred = fn(pair.input)
        except Exception:
            return False
        if pred != pair.output:
            return False
    return True


def induce_color_postprocess(
    base_expr: Any,
    base_fn: Callable[[Grid], Grid | None],
    base_outs: Sequence[Grid],
    task: ArcTask,
    base_mdl: int,
    *,
    used_macro: bool = False,
) -> list[InducedProgram]:
    """ITL Anti-Unification over color maps & delta-recoloring atop any shape-matched candidate."""
    targets = [p.output for p in task.train]
    if any(t is None or grid_shape(b) != grid_shape(t) for b, t in zip(base_outs, targets)):
        return []

    found: list[InducedProgram] = []

    # 1. Exact consistent constant color map c_base -> c_target across ALL demos
    cmap: dict[int, int] = {}
    consistent = True
    for b_grid, t_grid in zip(base_outs, targets):
        assert t_grid is not None
        for brow, trow in zip(b_grid, t_grid):
            for bc, tc in zip(brow, trow):
                prev = cmap.get(bc)
                if prev is None:
                    cmap[bc] = tc
                elif prev != tc:
                    consistent = False
                    break
            if not consistent:
                break
        if not consistent:
            break

    if consistent and any(k != v for k, v in cmap.items()):
        # Ensure mapping is compact and doesn't collapse everything trivially unless verified
        frozen_map = dict(cmap)

        def _apply_cmap(g: Grid, _bf=base_fn, _mp=frozen_map) -> Grid | None:
            mid = _bf(g)
            if mid is None:
                return None
            return tuple(tuple(_mp.get(c, c) for c in row) for row in mid)

        if verify_zero_error(_apply_cmap, task):
            # MDL cost: base + 4 bits per changed color entry
            n_changed = sum(1 for k, v in frozen_map.items() if k != v)
            found.append(
                InducedProgram(
                    expr=("itl_color_map", base_expr),
                    fn=_apply_cmap,
                    mdl_bits=base_mdl + 5 + 4 * n_changed,
                    family="itl_color_map",
                    used_macro=used_macro,
                )
            )

    # 2. Dynamic color-role mapping (handles unseen test colors like binary-mask -> dominant_fg(x)!)
    # Check if base_outs are binary {0, 1} and target uses a consistent dynamic color role of input x!
    if all({c for row in b for c in row}.issubset({0, 1}) for b in base_outs):
        role_extractors: list[tuple[str, Callable[[Grid], int]]] = [
            ("dom_fg", lambda g: _color_by_rank(g, 0)),
            ("rarest_fg", lambda g: _color_by_rank(g, -1)),
            ("second_fg", lambda g: _color_by_rank(g, 1)),
            ("max_color", lambda g: max((c for row in g for c in row if c != 0), default=1)),
            ("min_color", lambda g: min((c for row in g for c in row if c != 0), default=1)),
        ]
        for rname, rfn in role_extractors:
            ok_bg = True
            ok_fg = True
            bg_const: int | None = None
            for pair, b_grid, t_grid in zip(task.train, base_outs, targets):
                assert t_grid is not None
                role_col = rfn(pair.input)
                for brow, trow in zip(b_grid, t_grid):
                    for bc, tc in zip(brow, trow):
                        if bc == 0:
                            if bg_const is None:
                                bg_const = tc
                            elif bg_const != tc:
                                ok_bg = False
                                break
                        else:
                            if tc != role_col:
                                ok_fg = False
                                break
                    if not (ok_bg and ok_fg):
                        break
                if not (ok_bg and ok_fg):
                    break
            if ok_bg and ok_fg and bg_const is not None:
                b_c = bg_const

                def _apply_role(g: Grid, _bf=base_fn, _rf=rfn, _bgc=b_c) -> Grid | None:
                    mid = _bf(g)
                    if mid is None:
                        return None
                    rc = _rf(g)
                    return tuple(tuple(rc if c != 0 else _bgc for c in row) for row in mid)

                if verify_zero_error(_apply_role, task):
                    found.append(
                        InducedProgram(
                            expr=("itl_binary_role_color", rname, base_expr),
                            fn=_apply_role,
                            mdl_bits=base_mdl + 6,
                            family="itl_color_role",
                            used_macro=used_macro,
                        )
                    )
                    break

    # 3. Same-shape delta-paint: if x[r][c]==bg and base(x)[r][c]!=bg -> c_new, else x[r][c]
    if all(grid_shape(p.input) == grid_shape(b) for p, b in zip(task.train, base_outs)):
        new_cols: set[int] = set()
        delta_ok = True
        for pair, b_grid, t_grid in zip(task.train, base_outs, targets):
            assert t_grid is not None
            bg = detect_background_color(pair.input)
            h, w = grid_shape(pair.input)
            for r in range(h):
                for c in range(w):
                    ic, bc, tc = pair.input[r][c], b_grid[r][c], t_grid[r][c]
                    if ic == bg and bc != bg:
                        new_cols.add(tc)
                        if len(new_cols) > 1:
                            delta_ok = False
                            break
                    else:
                        if tc != ic:
                            delta_ok = False
                            break
                if not delta_ok:
                    break
            if not delta_ok:
                break
        if delta_ok and len(new_cols) == 1:
            c_new = next(iter(new_cols))

            def _apply_delta(g: Grid, _bf=base_fn, _cn=c_new) -> Grid | None:
                mid = _bf(g)
                if mid is None or grid_shape(mid) != grid_shape(g):
                    return None
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                return tuple(
                    tuple(_cn if (g[r][c] == bg and mid[r][c] != bg) else g[r][c] for c in range(w))
                    for r in range(h)
                )

            if verify_zero_error(_apply_delta, task):
                found.append(
                    InducedProgram(
                        expr=("itl_delta_paint", base_expr),
                        fn=_apply_delta,
                        mdl_bits=base_mdl + 7,
                        family="itl_delta_paint",
                        used_macro=used_macro,
                    )
                )

        # Also check general 2-color swap (swap the two non-bg colors dynamically per grid!)
        if base_expr == "x" and all(
            len({c for row in p.input for c in row if c != detect_background_color(p.input)}) == 2
            for p in task.train
        ):
            def _swap_two_fg(g: Grid) -> Grid | None:
                bg = detect_background_color(g)
                fgs = sorted({c for row in g for c in row if c != bg})
                if len(fgs) != 2:
                    return None
                a, b = fgs
                return tuple(tuple(b if c == a else (a if c == b else c) for c in row) for row in g)

            if verify_zero_error(_swap_two_fg, task):
                found.append(
                    InducedProgram(
                        expr=("itl_swap_two_fg", "x"),
                        fn=_swap_two_fg,
                        mdl_bits=8,
                        family="itl_color_role",
                    )
                )

    return found


def _color_by_rank(g: Grid, rank: int) -> int:
    bg = detect_background_color(g)
    cnt = Counter(c for row in g for c in row if c != bg)
    if not cnt:
        return 1
    ordered = [col for col, _ in cnt.most_common()]
    if rank < 0:
        return ordered[max(-len(ordered), rank)]
    return ordered[min(len(ordered) - 1, rank)]


# ---------------------------------------------------------------------------
# 8. ITL Periodic Wallpaper & Symmetry Occluder Repair Inducer
# ---------------------------------------------------------------------------


def _find_best_symmetry_repair(g: Grid, sym_kind: str, mask_color: int, *, axis_shift: tuple[int, int] = (0, 0)) -> Grid | None:
    """Repair cells equal to mask_color using exact symmetry mirror partners outside mask."""
    h, w = grid_shape(g)
    sr, sc = axis_shift
    ar = h - 1 + sr
    ac = w - 1 + sc
    # Verify non-masked cells are consistent with this shifted symmetry before trusting repair!
    if sr != 0 or sc != 0:
        for r in range(h):
            for c in range(w):
                v = g[r][c]
                if v == mask_color:
                    continue
                if sym_kind in ("h", "hv"):
                    mc = ac - c
                    if 0 <= mc < w and g[r][mc] != mask_color and g[r][mc] != v:
                        return None
                if sym_kind in ("v", "hv"):
                    mr = ar - r
                    if 0 <= mr < h and g[mr][c] != mask_color and g[mr][c] != v:
                        return None
    out = [list(row) for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] != mask_color:
                continue
            cands: list[tuple[int, int]] = []
            if sym_kind == "h":
                cands = [(r, ac - c)]
            elif sym_kind == "v":
                cands = [(ar - r, c)]
            elif sym_kind == "hv":
                cands = [(r, ac - c), (ar - r, c), (ar - r, ac - c)]
            elif sym_kind == "rot180":
                cands = [(ar - r, ac - c)]
            elif sym_kind == "diag" and h == w:
                cands = [(c, r)]
            elif sym_kind == "antidiag" and h == w:
                cands = [(ac - c, ar - r)]
            elif sym_kind == "d4" and h == w:
                cands = [
                    (r, ac - c), (ar - r, c), (ar - r, ac - c),
                    (c, r), (ac - c, ar - r), (ac - c, r), (c, ar - r),
                ]
            vals = [g[mr][mc] for mr, mc in cands if 0 <= mr < h and 0 <= mc < w and g[mr][mc] != mask_color]
            if not vals:
                return None
            out[r][c] = Counter(vals).most_common(1)[0][0]
    return tuple(tuple(row) for row in out)


def _crop_color_mask(g: Grid, mask_color: int, repaired: Grid) -> Grid | None:
    h, w = grid_shape(g)
    pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == mask_color]
    if not pts:
        return None
    r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
    c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
    return _crop_bbox(repaired, r0, c0, r1, c1)


def _repair_periodic_2d(g: Grid, mask_color: int, *, allow_bg_mask: bool = False) -> Grid | None:
    """Fast O(HW) independent row-period & col-period wallpaper reconstruction ignoring mask_color."""
    h, w = grid_shape(g)
    # 1. Find all valid row periods pr where g[r][c] == g[r+pr][c] on unmasked cells
    valid_pr: list[int] = []
    for pr in range(1, h):
        ok = True
        for r in range(h - pr):
            row1 = g[r]
            row2 = g[r + pr]
            for c in range(w):
                a, b = row1[c], row2[c]
                if a != mask_color and b != mask_color and a != b:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid_pr.append(pr)
            if len(valid_pr) >= 6:
                break
    valid_pr.append(h)

    # 2. Find all valid col periods pc where g[r][c] == g[r][c+pc] on unmasked cells
    valid_pc: list[int] = []
    for pc in range(1, w):
        ok = True
        for r in range(h):
            row = g[r]
            for c in range(w - pc):
                a, b = row[c], row[c + pc]
                if a != mask_color and b != mask_color and a != b:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid_pc.append(pc)
            if len(valid_pc) >= 6:
                break
    valid_pc.append(w)

    # 3. Try smallest (pr, pc) pairs (excluding trivial (h, w))
    pairs = sorted((pr * pc, pr, pc) for pr in valid_pr for pc in valid_pc if not (pr == h and pc == w))
    for _area, pr, pc in pairs[:12]:
        buckets: dict[tuple[int, int], int] = {}
        ok = True
        for r in range(h):
            mr = r % pr
            row = g[r]
            for c in range(w):
                val = row[c]
                if val == mask_color:
                    continue
                key = (mr, c % pc)
                prev = buckets.get(key)
                if prev is None:
                    buckets[key] = val
                elif prev != val:
                    ok = False
                    break
            if not ok:
                break
        if ok and all((r % pr, c % pc) in buckets for r in range(h) for c in range(w) if g[r][c] == mask_color):
            return tuple(
                tuple(buckets[(r % pr, c % pc)] if g[r][c] == mask_color else g[r][c] for c in range(w))
                for r in range(h)
            )
    return None


def _repair_diagonal_stripe(g: Grid, mask_color: int) -> Grid | None:
    """Detect diagonal periodic stripes g[r][c] == f((r + s*c) % p) ignoring mask_color."""
    h, w = grid_shape(g)
    for sign in (1, -1):
        for p in range(2, min(max(h, w), 12) + 1):
            buckets: dict[int, int] = {}
            ok = True
            for r in range(h):
                for c in range(w):
                    v = g[r][c]
                    if v == mask_color:
                        continue
                    k = (r + sign * c) % p
                    prev = buckets.get(k)
                    if prev is None:
                        buckets[k] = v
                    elif prev != v:
                        ok = False
                        break
                if not ok:
                    break
            if ok and len(buckets) == p:
                return tuple(
                    tuple(buckets[(r + sign * c) % p] for c in range(w))
                    for r in range(h)
                )
    return None


def induce_symmetry_and_periodic_programs(task: ArcTask, profile: TaskVisualProfile) -> list[InducedProgram]:
    """Induce symmetry inpainting & 2D wallpaper completion/extraction programs (RDC verified)."""
    found: list[InducedProgram] = []
    if profile.size_relation not in ("same_shape", "crop_smaller", "const_out"):
        return found

    # Candidate mask colors: common colors appearing in all training inputs, plus dynamic bg / rarest color
    common_colors = set(c for row in task.train[0].input for c in row)
    for pair in task.train[1:]:
        common_colors &= {c for row in pair.input for c in row}

    mask_selectors: list[tuple[str, Callable[[Grid], int]]] = [
        ("bg", detect_background_color),
        ("rarest_fg", lambda g: _color_by_rank(g, -1)),
    ]
    for col in sorted(common_colors):
        mask_selectors.append((f"c{col}", lambda _g, _c=col: _c))

    # 1. Symmetry repair (full or cropped patch, including +-1 shifted symmetry axes!)
    for mname, mfn in mask_selectors:
        for sym in ("hv", "h", "v", "d4", "rot180", "diag", "antidiag"):
            shifts = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if sym in ("h", "v", "hv") else ((0, 0),)
            for sh in shifts:
                if profile.size_relation == "same_shape":
                    def _sym_full(g: Grid, _s=sym, _mf=mfn, _sh=sh) -> Grid | None:
                        return _find_best_symmetry_repair(g, _s, _mf(g), axis_shift=_sh)

                    if verify_zero_error(_sym_full, task):
                        found.append(
                            InducedProgram(
                                expr=("itl_sym_repair_full", sym, mname, f"{sh[0]}_{sh[1]}"),
                                fn=_sym_full,
                                mdl_bits=12 + (1 if sh != (0, 0) else 0),
                                family="itl_symmetry_repair",
                            )
                        )
                        return found
                else:
                    def _sym_crop(g: Grid, _s=sym, _mf=mfn, _sh=sh) -> Grid | None:
                        mc = _mf(g)
                        rep = _find_best_symmetry_repair(g, _s, mc, axis_shift=_sh)
                        if rep is None:
                            return None
                        return _crop_color_mask(g, mc, rep)

                    if verify_zero_error(_sym_crop, task):
                        found.append(
                            InducedProgram(
                                expr=("itl_sym_repair_crop", sym, mname, f"{sh[0]}_{sh[1]}"),
                                fn=_sym_crop,
                                mdl_bits=13 + (1 if sh != (0, 0) else 0),
                                family="itl_symmetry_repair",
                            )
                        )
                        return found

    # 2. Periodic 2D wallpaper repair (full or cropped patch) & diagonal stripes
    for mname, mfn in mask_selectors[:6]:
        if profile.size_relation == "same_shape":
            def _per_full(g: Grid, _mf=mfn) -> Grid | None:
                return _repair_periodic_2d(g, _mf(g))

            if verify_zero_error(_per_full, task):
                found.append(
                    InducedProgram(
                        expr=("itl_periodic_repair_full", mname),
                        fn=_per_full,
                        mdl_bits=13,
                        family="itl_periodic_repair",
                    )
                )
                return found

            def _diag_full(g: Grid, _mf=mfn) -> Grid | None:
                return _repair_diagonal_stripe(g, _mf(g))

            if verify_zero_error(_diag_full, task):
                found.append(
                    InducedProgram(
                        expr=("itl_diag_stripe_repair_full", mname),
                        fn=_diag_full,
                        mdl_bits=13,
                        family="itl_periodic_repair",
                    )
                )
                return found
        else:
            def _per_crop(g: Grid, _mf=mfn) -> Grid | None:
                mc = _mf(g)
                rep = _repair_periodic_2d(g, mc)
                if rep is None:
                    return None
                return _crop_color_mask(g, mc, rep)

            if verify_zero_error(_per_crop, task):
                found.append(
                    InducedProgram(
                        expr=("itl_periodic_repair_crop", mname),
                        fn=_per_crop,
                        mdl_bits=14,
                        family="itl_periodic_repair",
                    )
                )
                return found

    return found


# ---------------------------------------------------------------------------
# 9. ITL Dynamic Scaling, Tiling, Panel & Crop Inducers
# ---------------------------------------------------------------------------


def induce_dynamic_geometry_programs(task: ArcTask, profile: TaskVisualProfile) -> list[InducedProgram]:
    """Induce adaptive scaling, tiling (incl. alternating flips), downsampling, and color-bbox crop."""
    found: list[InducedProgram] = []

    # A. Exact integer scale_up (sy, sx) -> upscale or tile or alternating-mirror tile
    if profile.scale_factors is not None:
        sy, sx = profile.scale_factors
        if sy >= 1 and sx >= 1 and (sy > 1 or sx > 1):
            def _scale_fn(g: Grid, _sy=sy, _sx=sx) -> Grid | None:
                return _upscale(g, _sy, _sx)

            if verify_zero_error(_scale_fn, task):
                found.append(InducedProgram(("itl_upscale", str(sy), str(sx)), _scale_fn, 10, "itl_geometry"))

            def _tile_fn(g: Grid, _sy=sy, _sx=sx) -> Grid | None:
                return _tile(g, _sy, _sx)

            if verify_zero_error(_tile_fn, task):
                found.append(InducedProgram(("itl_tile", str(sy), str(sx)), _tile_fn, 10, "itl_geometry"))

            # Alternating flipped tiling (checkerboard mirrors)
            for flip_mode in ("alt_h", "alt_v", "alt_hv"):
                def _alt_tile(g: Grid, _sy=sy, _sx=sx, _fm=flip_mode) -> Grid | None:
                    h, w = grid_shape(g)
                    if h * _sy > MAX_GRID_DIM or w * _sx > MAX_GRID_DIM:
                        return None
                    out: list[tuple[int, ...]] = []
                    for ty in range(_sy):
                        row_blocks: list[Grid] = []
                        for tx in range(_sx):
                            blk = g
                            if _fm in ("alt_h", "alt_hv") and (tx % 2 == 1):
                                blk = op_flip_h(blk)
                            if _fm in ("alt_v", "alt_hv") and (ty % 2 == 1):
                                blk = op_flip_v(blk)
                            row_blocks.append(blk)
                        for r in range(h):
                            merged: list[int] = []
                            for blk in row_blocks:
                                merged.extend(blk[r])
                            out.append(tuple(merged))
                    return tuple(out)

                if verify_zero_error(_alt_tile, task):
                    found.append(
                        InducedProgram(("itl_alt_tile", flip_mode, str(sy), str(sx)), _alt_tile, 12, "itl_geometry")
                    )

    # B. Exact integer scale_down (dy, dx) -> downscale or sub-sampling
    if profile.div_factors is not None:
        dy, dx = profile.div_factors
        if dy >= 1 and dx >= 1 and (dy > 1 or dx > 1):
            def _down_fn(g: Grid, _dy=dy, _dx=dx) -> Grid | None:
                return _downscale(g, _dy, _dx)

            if verify_zero_error(_down_fn, task):
                found.append(InducedProgram(("itl_downscale", str(dy), str(dx)), _down_fn, 10, "itl_geometry"))

            # Sub-sample corner (0, 0) of each dy x dx block
            def _sample_fn(g: Grid, _dy=dy, _dx=dx) -> Grid | None:
                h, w = grid_shape(g)
                if h % _dy != 0 or w % _dx != 0:
                    return None
                return tuple(tuple(g[r * _dy][c * _dx] for c in range(w // _dx)) for r in range(h // _dy))

            if verify_zero_error(_sample_fn, task):
                found.append(InducedProgram(("itl_subsample", str(dy), str(dx)), _sample_fn, 10, "itl_geometry"))

    # C. Constant-color bbox crop or constant-color frame interior crop
    if profile.size_relation in ("crop_smaller", "const_out"):
        common_cols = set(c for row in task.train[0].input for c in row)
        for p in task.train[1:]:
            common_cols &= {c for row in p.input for c in row}
        for col in sorted(common_cols):
            def _crop_col(g: Grid, _c=col) -> Grid | None:
                h, w = grid_shape(g)
                pts = [(r, cc) for r in range(h) for cc in range(w) if g[r][cc] == _c]
                if not pts:
                    return None
                return _crop_bbox(g, min(r for r, _ in pts), min(cc for _, cc in pts), max(r for r, _ in pts), max(cc for _, cc in pts))

            if verify_zero_error(_crop_col, task):
                found.append(InducedProgram(("itl_crop_color_bbox", str(col)), _crop_col, 10, "itl_crop"))

            def _crop_col_inner(g: Grid, _c=col) -> Grid | None:
                h, w = grid_shape(g)
                pts = [(r, cc) for r in range(h) for cc in range(w) if g[r][cc] == _c]
                if not pts:
                    return None
                r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
                c0, c1 = min(cc for _, cc in pts), max(cc for _, cc in pts)
                if r1 - r0 < 2 or c1 - c0 < 2:
                    return None
                return _crop_bbox(g, r0 + 1, c0 + 1, r1 - 1, c1 - 1)

            if verify_zero_error(_crop_col_inner, task):
                found.append(InducedProgram(("itl_crop_color_inner", str(col)), _crop_col_inner, 11, "itl_crop"))

        # Constant-offset crop (only if same offset & output shape across >= 2 demos)
        if profile.const_out_shape is not None and len(task.train) >= 2:
            oh, ow = profile.const_out_shape
            # Check fixed (r0, c0) matching first demo's exact subgrid occurrences
            g0, t0 = task.train[0].input, task.train[0].output
            assert t0 is not None
            h0, w0 = grid_shape(g0)
            for r0 in range(0, h0 - oh + 1):
                for c0 in range(0, w0 - ow + 1):
                    if _crop_bbox(g0, r0, c0, r0 + oh - 1, c0 + ow - 1) == t0:
                        def _fixed_crop(g: Grid, _r=r0, _c=c0, _oh=oh, _ow=ow) -> Grid | None:
                            return _crop_bbox(g, _r, _c, _r + _oh - 1, _c + _ow - 1)

                        if verify_zero_error(_fixed_crop, task):
                            found.append(
                                InducedProgram(
                                    ("itl_fixed_crop", str(r0), str(c0), str(oh), str(ow)),
                                    _fixed_crop,
                                    16,
                                    "itl_crop",
                                )
                            )
                            break

    # D. Uniform padding by 1 pixel of induced constant color
    if profile.size_relation == "expand_larger":
        if all(
            grid_shape(p.output)[0] == grid_shape(p.input)[0] + 2
            and grid_shape(p.output)[1] == grid_shape(p.input)[1] + 2
            for p in task.train
            if p.output is not None
        ):
            pad_c = task.train[0].output[0][0]  # type: ignore[index]

            def _pad1(g: Grid, _pc=pad_c) -> Grid | None:
                h, w = grid_shape(g)
                if h + 2 > MAX_GRID_DIM or w + 2 > MAX_GRID_DIM:
                    return None
                top = (_pc,) * (w + 2)
                return (top,) + tuple((_pc,) + row + (_pc,) for row in g) + (top,)

            if verify_zero_error(_pad1, task):
                found.append(InducedProgram(("itl_pad_1", str(pad_c)), _pad1, 10, "itl_geometry"))

    return found


# ---------------------------------------------------------------------------
# 10. ITL 1-WL Object-Centric Rule Inducers (Recolor, Filter, Move, Stamp)
# ---------------------------------------------------------------------------


def _object_feature_extractors() -> list[tuple[str, Callable[[VisualObject, Sequence[VisualObject], Grid], Any]]]:
    def _max_area(objs: Sequence[VisualObject]) -> int:
        return max((o.area for o in objs), default=0)

    def _min_area(objs: Sequence[VisualObject]) -> int:
        return min((o.area for o in objs), default=0)

    def _touching_other_color(o: VisualObject, _objs: Sequence[VisualObject], g: Grid) -> int:
        h, w = grid_shape(g)
        bg = detect_background_color(g)
        nbr_cols: Counter[int] = Counter()
        for r, c in o.pixels:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    v = g[nr][nc]
                    if v != bg and v != o.color:
                        nbr_cols[v] += 1
        return nbr_cols.most_common(1)[0][0] if nbr_cols else -1

    def _area_rank_desc(o: VisualObject, objs: Sequence[VisualObject], _g: Grid) -> int:
        areas = sorted({x.area for x in objs}, reverse=True)
        return areas.index(o.area)

    return [
        ("area", lambda o, _os, _g: o.area),
        ("is_largest", lambda o, os, _g: o.area == _max_area(os)),
        ("is_smallest", lambda o, os, _g: o.area == _min_area(os)),
        ("area_rank", _area_rank_desc),
        ("holes", lambda o, _os, _g: o.holes),
        ("has_hole", lambda o, _os, _g: o.holes > 0),
        ("is_rect", lambda o, _os, _g: o.is_rect),
        ("is_square", lambda o, _os, _g: o.is_square),
        ("is_line", lambda o, _os, _g: o.is_line),
        ("is_single", lambda o, _os, _g: o.is_single_pixel),
        ("is_frame", lambda o, _os, _g: o.is_frame),
        ("orientation", lambda o, _os, _g: 1 if o.height > o.width else (2 if o.width > o.height else 0)),
        ("sym_hv", lambda o, _os, _g: (o.sym_h, o.sym_v)),
        ("touches_border", lambda o, _os, _g: o.touches_border),
        ("color", lambda o, _os, _g: o.color),
        ("touching_color", _touching_other_color),
        ("unique_shape", lambda o, os, _g: sum(1 for x in os if x.d4_shape_hash == o.d4_shape_hash) == 1),
        ("unique_color", lambda o, os, _g: sum(1 for x in os if x.color == o.color) == 1),
        ("width", lambda o, _os, _g: o.width),
        ("height", lambda o, _os, _g: o.height),
        ("d4_shape", lambda o, _os, _g: o.d4_shape_hash),
    ]


_OBJ_FEATURES = _object_feature_extractors()


def induce_object_itl_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """Induce general object-level recoloring, filtering, rigid LeeArcSSP translation & stamping."""
    found: list[InducedProgram] = []

    # A. Same-shape per-object recoloring or filtering via invariant object features
    if profile.size_relation == "same_shape":
        for conn in (4, 8):
            # Check if every input object's pixels map to a single uniform output color (or bg if deleted)
            per_demo_objs: list[tuple[int, tuple[VisualObject, ...], Grid]] = []
            uniform_ok = True
            for pair, (sg_in, _sg_out) in zip(task.train, pair_scenes):
                assert pair.output is not None
                objs = sg_in.objects_4 if conn == 4 else sg_in.objects_8
                if not objs:
                    uniform_ok = False
                    break
                bg = sg_in.bg_color
                # Verify background stays background everywhere
                h, w = sg_in.height, sg_in.width
                for r in range(h):
                    for c in range(w):
                        if pair.input[r][c] == bg and pair.output[r][c] != bg:
                            uniform_ok = False
                            break
                    if not uniform_ok:
                        break
                if not uniform_ok:
                    break
                # Verify each object has a uniform target color in output
                for o in objs:
                    tcols = {pair.output[r][c] for r, c in o.pixels}
                    if len(tcols) != 1:
                        uniform_ok = False
                        break
                if not uniform_ok:
                    break
                per_demo_objs.append((bg, objs, pair.output))

            if uniform_ok and per_demo_objs:
                for fname, ffn in _OBJ_FEATURES:
                    fmap: dict[Any, int] = {}
                    ok = True
                    for pair, (bg, objs, out_g) in zip(task.train, per_demo_objs):
                        for o in objs:
                            fval = ffn(o, objs, pair.input)
                            tcol = out_g[o.pixels[0][0]][o.pixels[0][1]]
                            prev = fmap.get(fval)
                            if prev is None:
                                fmap[fval] = tcol
                            elif prev != tcol:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok and 1 <= len(fmap) <= 6:
                        frozen_fmap = dict(fmap)

                        def _apply_obj_recolor(
                            g: Grid,
                            _conn=conn,
                            _ffn=ffn,
                            _fm=frozen_fmap,
                        ) -> Grid | None:
                            bg = detect_background_color(g)
                            h, w = grid_shape(g)
                            objs = extract_connected_objects(g, bg, connectivity=_conn, multicolor=False)
                            canvas = [[bg] * w for _ in range(h)]
                            for o in objs:
                                fv = _ffn(o, objs, g)
                                new_c = _fm.get(fv, o.color)
                                for r, c in o.pixels:
                                    canvas[r][c] = new_c
                            return to_grid(canvas)

                        if verify_zero_error(_apply_obj_recolor, task):
                            found.append(
                                InducedProgram(
                                    expr=("itl_obj_recolor", f"conn{conn}", fname),
                                    fn=_apply_obj_recolor,
                                    mdl_bits=11 + 3 * len(frozen_fmap),
                                    family="itl_object_recolor",
                                )
                            )
                            return found

                # Also check dynamic recolor: if predicate holds -> keep original color, else bg (or vice versa)
                for fname, ffn in _OBJ_FEATURES:
                    keep_map: dict[Any, bool] = {}
                    ok = True
                    for pair, (bg, objs, out_g) in zip(task.train, per_demo_objs):
                        for o in objs:
                            tcol = out_g[o.pixels[0][0]][o.pixels[0][1]]
                            if tcol == o.color:
                                kept = True
                            elif tcol == bg:
                                kept = False
                            else:
                                ok = False
                                break
                            fv = ffn(o, objs, pair.input)
                            prev = keep_map.get(fv)
                            if prev is None:
                                keep_map[fv] = kept
                            elif prev != kept:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok and 2 <= len(keep_map) <= 5 and any(keep_map.values()) and not all(keep_map.values()):
                        frozen_km = dict(keep_map)

                        def _apply_obj_filter(
                            g: Grid,
                            _conn=conn,
                            _ffn=ffn,
                            _km=frozen_km,
                        ) -> Grid | None:
                            bg = detect_background_color(g)
                            h, w = grid_shape(g)
                            objs = extract_connected_objects(g, bg, connectivity=_conn, multicolor=False)
                            kept_objs = [o for o in objs if _km.get(_ffn(o, objs, g), True)]
                            return _render_objects(h, w, bg, kept_objs)

                        if verify_zero_error(_apply_obj_filter, task):
                            found.append(
                                InducedProgram(
                                    expr=("itl_obj_filter", f"conn{conn}", fname),
                                    fn=_apply_obj_filter,
                                    mdl_bits=11 + 2 * len(frozen_km),
                                    family="itl_object_filter",
                                )
                            )
                            return found

                # Binary highlight rule: IF pred(obj)==target_val -> c_highlight, ELSE keep original color!
                for fname, ffn in _OBJ_FEATURES:
                    hi_map: dict[Any, int] = {}  # fval -> -1 (keep original) or concrete highlight color
                    ok = True
                    for pair, (bg, objs, out_g) in zip(task.train, per_demo_objs):
                        for o in objs:
                            tcol = out_g[o.pixels[0][0]][o.pixels[0][1]]
                            act = -1 if tcol == o.color else tcol
                            fv = ffn(o, objs, pair.input)
                            prev = hi_map.get(fv)
                            if prev is None:
                                hi_map[fv] = act
                            elif prev != act:
                                ok = False
                                break
                        if not ok:
                            break
                    changed_vals = {v for v in hi_map.values() if v != -1}
                    if ok and len(changed_vals) in (1, 2) and -1 in hi_map.values() and len(hi_map) <= 5:
                        frozen_hm = dict(hi_map)

                        def _apply_obj_highlight(
                            g: Grid,
                            _conn=conn,
                            _ffn=ffn,
                            _hm=frozen_hm,
                        ) -> Grid | None:
                            bg = detect_background_color(g)
                            h, w = grid_shape(g)
                            objs = extract_connected_objects(g, bg, connectivity=_conn, multicolor=False)
                            canvas = [[bg] * w for _ in range(h)]
                            for o in objs:
                                act = _hm.get(_ffn(o, objs, g), -1)
                                nc = o.color if act == -1 else act
                                for r, c in o.pixels:
                                    canvas[r][c] = nc
                            return tuple(tuple(row) for row in canvas)

                        if verify_zero_error(_apply_obj_highlight, task):
                            found.append(
                                InducedProgram(
                                    expr=("itl_obj_highlight", f"conn{conn}", fname),
                                    fn=_apply_obj_highlight,
                                    mdl_bits=11 + 2 * len(changed_vals),
                                    family="itl_object_recolor",
                                )
                            )
                            return found

    # B. Object rigid translation via 1-WL + LeeArcSSP verified displacement!
    if profile.size_relation == "same_shape" and all(c.displacements for c in profile.correspondences):
        # Check constant global displacement (dr, dc) across all matched objects
        all_deltas = {(dr, dc) for c in profile.correspondences for _, _, dr, dc in c.displacements}
        if len(all_deltas) == 1:
            dr, dc = next(iter(all_deltas))
            if (dr, dc) != (0, 0):
                for keep_orig in (False, True):
                    def _shift_fn(g: Grid, _dr=dr, _dc=dc, _ko=keep_orig) -> Grid:
                        bg = detect_background_color(g)
                        h, w = grid_shape(g)
                        canvas = [list(row) for row in g] if _ko else [[bg] * w for _ in range(h)]
                        for r in range(h):
                            for c in range(w):
                                if g[r][c] != bg:
                                    nr, nc = r + _dr, c + _dc
                                    if 0 <= nr < h and 0 <= nc < w:
                                        canvas[nr][nc] = g[r][c]
                        return to_grid(canvas)

                    if verify_zero_error(_shift_fn, task):
                        found.append(
                            InducedProgram(
                                expr=("itl_ssp_translate", str(dr), str(dc), "copy" if keep_orig else "move"),
                                fn=_shift_fn,
                                mdl_bits=11,
                                family="itl_ssp_motion",
                            )
                        )
                        return found

                # Wrap-around cyclic translation (toroidal shift!)
                def _roll_fn(g: Grid, _dr=dr, _dc=dc) -> Grid:
                    h, w = grid_shape(g)
                    return tuple(
                        tuple(g[(r - _dr) % h][(c - _dc) % w] for c in range(w))
                        for r in range(h)
                    )

                if verify_zero_error(_roll_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("itl_ssp_roll", str(dr), str(dc)),
                            fn=_roll_fn,
                            mdl_bits=11,
                            family="itl_ssp_motion",
                        )
                    )
                    return found

    # C. Object-based cropping: select single object matching feature -> output its subgrid!
    if profile.size_relation in ("crop_smaller", "const_out"):
        for conn in (4, 8):
            for fname, ffn in _OBJ_FEATURES:
                target_val: Any = None
                ok = True
                for pair, (sg_in, _sg_out) in zip(task.train, pair_scenes):
                    assert pair.output is not None
                    objs = sg_in.objects_4 if conn == 4 else sg_in.objects_fg
                    matches = [o for o in objs if o.subgrid == pair.output]
                    if len(matches) != 1:
                        ok = False
                        break
                    fv = ffn(matches[0], objs, pair.input)
                    if target_val is None:
                        target_val = fv
                    elif target_val != fv:
                        ok = False
                        break
                    # Ensure uniqueness on this demo
                    if sum(1 for o in objs if ffn(o, objs, pair.input) == target_val) != 1:
                        ok = False
                        break
                if ok and target_val is not None:
                    tv = target_val

                    def _crop_obj_pred(g: Grid, _conn=conn, _ffn=ffn, _tv=tv) -> Grid | None:
                        bg = detect_background_color(g)
                        objs = (
                            extract_connected_objects(g, bg, connectivity=4, multicolor=False)
                            if _conn == 4
                            else extract_connected_objects(g, bg, connectivity=8, multicolor=True)
                        )
                        hits = [o for o in objs if _ffn(o, objs, g) == _tv]
                        return hits[0].subgrid if len(hits) == 1 else None

                    if verify_zero_error(_crop_obj_pred, task):
                        found.append(
                            InducedProgram(
                                expr=("itl_crop_obj_by", f"conn{conn}", fname),
                                fn=_crop_obj_pred,
                                mdl_bits=12,
                                family="itl_object_crop",
                            )
                        )
                        return found

    # D. Template Sprite Stamping at Isolated Marker Pixels!
    if profile.size_relation == "same_shape":
        for recolor_to_marker in (False, True):
            for erase_template in (False, True):
                def _stamp_fn(g: Grid, _rtm=recolor_to_marker, _et=erase_template) -> Grid | None:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    objs = extract_connected_objects(g, bg, connectivity=8, multicolor=True)
                    big = [o for o in objs if o.area >= 2]
                    dots = [o for o in objs if o.area == 1]
                    if len(big) != 1 or not dots:
                        return None
                    tpl = big[0]
                    tr0, tc0, tr1, tc1 = tpl.bbox
                    cy = (tr0 + tr1) // 2
                    cx = (tc0 + tc1) // 2
                    canvas = [[bg] * w for _ in range(h)] if _et else [list(row) for row in g]
                    for d in dots:
                        dr0, dc0 = d.pixels[0]
                        mcol = d.color
                        for pr, pc, pcol in tpl.pixel_colors:
                            nr = dr0 + (pr - cy)
                            nc = dc0 + (pc - cx)
                            if 0 <= nr < h and 0 <= nc < w:
                                canvas[nr][nc] = mcol if _rtm else pcol
                    return to_grid(canvas)

                if verify_zero_error(_stamp_fn, task):
                    found.append(
                        InducedProgram(
                            expr=("itl_stamp_sprite_at_dots", str(recolor_to_marker), str(erase_template)),
                            fn=_stamp_fn,
                            mdl_bits=13,
                            family="itl_object_stamp",
                        )
                    )
                    return found

    return found


# ---------------------------------------------------------------------------
# 11. ITL Local Cellular, Cardinal Ray-Visibility & Rectangle Inducers
# ---------------------------------------------------------------------------


def induce_cellular_and_ray_programs(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    """Induce compact low-MDL local neighborhood, ray-visibility, and outline/fill rules."""
    found: list[InducedProgram] = []
    if profile.size_relation != "same_shape":
        return found

    # A. Cardinal Ray-Visibility Fill: fill bg cell based on (has_up, has_down, has_left, has_right)
    # Specifically test: between_h, between_v, between_hv_or, enclosed_4rays, ray_cross_intersect
    for mode in ("between_h", "between_v", "between_hv", "enclosed_4rays", "ray_hv_from_all"):
        fill_cols: set[int] = set()
        ok = True
        for pair in task.train:
            assert pair.output is not None
            g = pair.input
            t = pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            row_nonbg = [[c for c in range(w) if g[r][c] != bg] for r in range(h)]
            col_nonbg = [[r for r in range(h) if g[r][c] != bg] for c in range(w)]
            for r in range(h):
                rnb = row_nonbg[r]
                for c in range(w):
                    ic, tc = g[r][c], t[r][c]
                    if ic != bg:
                        if tc != ic:
                            ok = False
                            break
                        continue
                    cnb = col_nonbg[c]
                    has_l = bool(rnb) and rnb[0] < c
                    has_r = bool(rnb) and rnb[-1] > c
                    has_u = bool(cnb) and cnb[0] < r
                    has_d = bool(cnb) and cnb[-1] > r
                    if mode == "between_h":
                        active = has_l and has_r
                    elif mode == "between_v":
                        active = has_u and has_d
                    elif mode == "between_hv":
                        active = (has_l and has_r) or (has_u and has_d)
                    elif mode == "enclosed_4rays":
                        active = has_l and has_r and has_u and has_d
                    else:  # ray_hv_from_all
                        active = bool(rnb) or bool(cnb)
                    if active:
                        fill_cols.add(tc)
                        if len(fill_cols) > 1:
                            ok = False
                            break
                    else:
                        if tc != bg:
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                break
        if ok and len(fill_cols) == 1:
            fc = next(iter(fill_cols))

            def _ray_fn(g: Grid, _mode=mode, _fc=fc) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                row_nonbg = [[c for c in range(w) if g[r][c] != bg] for r in range(h)]
                col_nonbg = [[r for r in range(h) if g[r][c] != bg] for c in range(w)]
                out = [list(row) for row in g]
                for r in range(h):
                    rnb = row_nonbg[r]
                    for c in range(w):
                        if g[r][c] != bg:
                            continue
                        cnb = col_nonbg[c]
                        has_l = bool(rnb) and rnb[0] < c
                        has_r = bool(rnb) and rnb[-1] > c
                        has_u = bool(cnb) and cnb[0] < r
                        has_d = bool(cnb) and cnb[-1] > r
                        if _mode == "between_h":
                            act = has_l and has_r
                        elif _mode == "between_v":
                            act = has_u and has_d
                        elif _mode == "between_hv":
                            act = (has_l and has_r) or (has_u and has_d)
                        elif _mode == "enclosed_4rays":
                            act = has_l and has_r and has_u and has_d
                        else:
                            act = bool(rnb) or bool(cnb)
                        if act:
                            out[r][c] = _fc
                return to_grid(out)

            if verify_zero_error(_ray_fn, task):
                found.append(InducedProgram(("itl_ray_fill", mode, str(fc)), _ray_fn, 12, "itl_cellular_ray"))
                return found

    # B. Compact 4-Neighbor / 8-Neighbor Threshold Cellular Rule (bg -> c_new when >= k fg neighbors!)
    for nbr_mode in (4, 8):
        deltas = (
            ((-1, 0), (1, 0), (0, -1), (0, 1))
            if nbr_mode == 4
            else ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        )
        # Map (center_is_fg, count_fg_nbrs) -> out_is_changed_to_color
        rule: dict[tuple[bool, int], int] = {}
        ok = True
        for pair in task.train:
            assert pair.output is not None
            g, t = pair.input, pair.output
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            for r in range(h):
                for c in range(w):
                    is_fg = g[r][c] != bg
                    cnt = 0
                    for dr, dc in deltas:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                            cnt += 1
                    # Encode target as -1 ("keep original") if unchanged, else concrete color
                    target_act = -1 if t[r][c] == g[r][c] else t[r][c]
                    key = (is_fg, cnt)
                    prev = rule.get(key)
                    if prev is None:
                        rule[key] = target_act
                    elif prev != target_act:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok and any(v != -1 for v in rule.values()):
            frozen_rule = dict(rule)

            def _ca_fn(g: Grid, _deltas=deltas, _rule=frozen_rule) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                for r in range(h):
                    for c in range(w):
                        is_fg = g[r][c] != bg
                        cnt = 0
                        for dr, dc in _deltas:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                                cnt += 1
                        act = _rule.get((is_fg, cnt), -1)
                        if act != -1:
                            out[r][c] = act
                return to_grid(out)

            if verify_zero_error(_ca_fn, task):
                n_active = sum(1 for v in frozen_rule.values() if v != -1)
                found.append(
                    InducedProgram(
                        expr=("itl_cellular_nbr_count", f"n{nbr_mode}"),
                        fn=_ca_fn,
                        mdl_bits=11 + 2 * n_active,
                        family="itl_cellular_ca",
                    )
                )
                return found

    # C. Diagonal 45-degree Ray Projection from Isolated Markers (in induced subset of 4 diagonal dirs)
    for dirs_tag, dirs in (
        ("all4", ((-1, -1), (-1, 1), (1, -1), (1, 1))),
        ("down2", ((1, -1), (1, 1))),
        ("up2", ((-1, -1), (-1, 1))),
        ("main", ((-1, -1), (1, 1))),
        ("anti", ((-1, 1), (1, -1))),
    ):
        def _diag_ray_fn(g: Grid, _dirs=dirs) -> Grid:
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            out = [list(row) for row in g]
            for r0 in range(h):
                for c0 in range(w):
                    col = g[r0][c0]
                    if col == bg:
                        continue
                    # O(1) 4-isolated single-pixel check
                    isolated = True
                    for adr, adc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r0 + adr, c0 + adc
                        if 0 <= nr < h and 0 <= nc < w and g[nr][nc] == col:
                            isolated = False
                            break
                    if isolated:
                        for dr, dc in _dirs:
                            cr, cc = r0 + dr, c0 + dc
                            while 0 <= cr < h and 0 <= cc < w:
                                if out[cr][cc] == bg:
                                    out[cr][cc] = col
                                cr += dr
                                cc += dc
            return tuple(tuple(row) for row in out)

        if verify_zero_error(_diag_ray_fn, task):
            found.append(
                InducedProgram(
                    expr=("itl_diag_rays", dirs_tag),
                    fn=_diag_ray_fn,
                    mdl_bits=11,
                    family="itl_cellular_ray",
                )
            )
            return found

    # D. Trigger-Color Full Row / Full Col / Cross Line Extension
    common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
    for pair in task.train[1:]:
        bg_p = detect_background_color(pair.input)
        common_fg &= {c for row in pair.input for c in row if c != bg_p}
    for trig in sorted(common_fg):
        for axis_mode in ("row", "col", "cross"):
            def _trig_line(g: Grid, _tr=trig, _am=axis_mode) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == _tr]
                for r, c in pts:
                    if _am in ("row", "cross"):
                        for cc in range(w):
                            if out[r][cc] == bg:
                                out[r][cc] = _tr
                    if _am in ("col", "cross"):
                        for rr in range(h):
                            if out[rr][c] == bg:
                                out[rr][c] = _tr
                return to_grid(out)

            if verify_zero_error(_trig_line, task):
                found.append(
                    InducedProgram(
                        expr=("itl_trigger_line", axis_mode, str(trig)),
                        fn=_trig_line,
                        mdl_bits=11,
                        family="itl_cellular_ray",
                    )
                )
                return found

    return found


def induce_morphological_kernel_and_physics(
    task: ArcTask,
    profile: TaskVisualProfile,
) -> list[InducedProgram]:
    """Induce universal mathematical morphology structuring-element stamps & object-to-anchor sliding."""
    found: list[InducedProgram] = []
    if profile.size_relation != "same_shape":
        return found

    # 1. Mathematical Morphology: Per-Color Local Structuring-Element Kernel Stamp (radius <= 2)
    # For each foreground color present in input, learn consistent relative offset paints (dr, dc) -> out_c
    # observed at ALL occurrences of that color across ALL training demos!
    for radius in (1, 2):
        # Collect all foreground colors across training inputs
        all_fg: set[int] = set()
        for pair in task.train:
            bg = detect_background_color(pair.input)
            all_fg |= {c for row in pair.input for c in row if c != bg}
        if not all_fg or len(all_fg) > 8:
            continue

        kernels: dict[int, dict[tuple[int, int], int]] = {}
        for mcol in sorted(all_fg):
            occ_count = 0
            offset_vals: dict[tuple[int, int], set[int]] = {}
            for pair in task.train:
                assert pair.output is not None
                g, t = pair.input, pair.output
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                for r in range(h):
                    for c in range(w):
                        if g[r][c] != mcol:
                            continue
                        occ_count += 1
                        for dr in range(-radius, radius + 1):
                            nr = r + dr
                            if not (0 <= nr < h):
                                continue
                            for dc in range(-radius, radius + 1):
                                nc = c + dc
                                if not (0 <= nc < w):
                                    continue
                                # Only record offsets that paint onto bg or change center
                                if (dr == 0 and dc == 0) or g[nr][nc] == bg:
                                    offset_vals.setdefault((dr, dc), set()).add(t[nr][nc])
            if occ_count == 0:
                continue
            # Keep only strictly deterministic non-trivial relative writes consistent across ALL occurrences!
            kdict: dict[tuple[int, int], int] = {}
            for (dr, dc), vals in offset_vals.items():
                if len(vals) == 1:
                    v = next(iter(vals))
                    if (dr == 0 and dc == 0 and v != mcol) or ((dr != 0 or dc != 0) and v != 0):
                        kdict[(dr, dc)] = v
            if kdict:
                kernels[mcol] = kdict

        if kernels:
            frozen_k = {mc: dict(kd) for mc, kd in kernels.items()}

            def _apply_morph(g: Grid, _fk=frozen_k) -> Grid:
                bg = detect_background_color(g)
                h, w = grid_shape(g)
                out = [list(row) for row in g]
                for r in range(h):
                    for c in range(w):
                        col = g[r][c]
                        kd = _fk.get(col)
                        if kd is None:
                            continue
                        for (dr, dc), paint_c in kd.items():
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < h and 0 <= nc < w:
                                if (dr == 0 and dc == 0) or g[nr][nc] == bg:
                                    out[nr][nc] = paint_c
                return tuple(tuple(row) for row in out)

            if verify_zero_error(_apply_morph, task):
                n_entries = sum(len(kd) for kd in frozen_k.values())
                found.append(
                    InducedProgram(
                        expr=("itl_morph_kernel", f"r{radius}"),
                        fn=_apply_morph,
                        mdl_bits=12 + min(12, n_entries),
                        family="itl_morphology",
                    )
                )
                return found

    # 2. Split Cardinal-vs-Diagonal 3x3 Cellular Rule: (center_is_fg, cnt_4nbr, cnt_diag) -> action
    cd_rule: dict[tuple[bool, int, int], int] = {}
    cd_ok = True
    for pair in task.train:
        assert pair.output is not None
        g, t = pair.input, pair.output
        bg = detect_background_color(g)
        h, w = grid_shape(g)
        for r in range(h):
            for c in range(w):
                is_fg = g[r][c] != bg
                c4 = 0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                        c4 += 1
                cd = 0
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                        cd += 1
                act = -1 if t[r][c] == g[r][c] else t[r][c]
                key = (is_fg, c4, cd)
                prev = cd_rule.get(key)
                if prev is None:
                    cd_rule[key] = act
                elif prev != act:
                    cd_ok = False
                    break
            if not cd_ok:
                break
        if not cd_ok:
            break
    n_cd_active = sum(1 for v in cd_rule.values() if v != -1)
    if cd_ok and 1 <= n_cd_active <= 8:
        frozen_cd = dict(cd_rule)

        def _apply_cd_ca(g: Grid, _r=frozen_cd) -> Grid:
            bg = detect_background_color(g)
            h, w = grid_shape(g)
            out = [list(row) for row in g]
            for r in range(h):
                for c in range(w):
                    is_fg = g[r][c] != bg
                    c4 = sum(
                        1
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg
                    )
                    cd = sum(
                        1
                        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                        if 0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg
                    )
                    act = _r.get((is_fg, c4, cd), -1)
                    if act != -1:
                        out[r][c] = act
            return tuple(tuple(row) for row in out)

        if verify_zero_error(_apply_cd_ca, task):
            found.append(
                InducedProgram(
                    expr=("itl_ca_cardinal_diag",),
                    fn=_apply_cd_ca,
                    mdl_bits=12 + 2 * n_cd_active,
                    family="itl_cellular_ca",
                )
            )
            return found

    # 3. Intuitive Physics: Rigid Object Sliding Toward Stationary Anchor Color Until Contact!
    common_fg = set(c for row in task.train[0].input for c in row if c != detect_background_color(task.train[0].input))
    for pair in task.train[1:]:
        bg_p = detect_background_color(pair.input)
        common_fg &= {c for row in pair.input for c in row if c != bg_p}
    if 2 <= len(common_fg) <= 5:
        fg_list = sorted(common_fg)
        for c_anchor in fg_list:
            for c_mover in fg_list:
                if c_mover == c_anchor:
                    continue

                def _slide_to_anchor(g: Grid, _cm=c_mover, _ca=c_anchor) -> Grid | None:
                    bg = detect_background_color(g)
                    h, w = grid_shape(g)
                    anc_pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == _ca]
                    if not anc_pts:
                        return None
                    ar0, ar1 = min(r for r, _ in anc_pts), max(r for r, _ in anc_pts)
                    ac0, ac1 = min(c for _, c in anc_pts), max(c for _, c in anc_pts)
                    anc_set = set(anc_pts)
                    comps = _fast_components(g, bg, connectivity=4, multicolor=False)
                    movers = [(pix, bbox) for pix, bbox, col in comps if col == _cm]
                    if not movers:
                        return None
                    out = [list(row) for row in g]
                    for pix, _ in movers:
                        for r, c, _ in pix:
                            out[r][c] = bg
                    for pix, (mr0, mc0, mr1, mc1) in movers:
                        # Determine cardinal alignment axis toward anchor
                        dr, dc = 0, 0
                        if not (mc1 < ac0 or ac1 < mc0):
                            dr = 1 if mr1 < ar0 else (-1 if mr0 > ar1 else 0)
                        elif not (mr1 < ar0 or ar1 < mr0):
                            dc = 1 if mc1 < ac0 else (-1 if mc0 > ac1 else 0)
                        cur = pix
                        if dr != 0 or dc != 0:
                            while True:
                                nxt = [(r + dr, c + dc, col) for r, c, col in cur]
                                if all(
                                    0 <= r < h and 0 <= c < w and (r, c) not in anc_set and out[r][c] == bg
                                    for r, c, _ in nxt
                                ):
                                    cur = nxt
                                else:
                                    break
                        for r, c, col in cur:
                            out[r][c] = col
                    return tuple(tuple(row) for row in out)

                if verify_zero_error(_slide_to_anchor, task):
                    found.append(
                        InducedProgram(
                            expr=("itl_ssp_slide_to_anchor", str(c_mover), str(c_anchor)),
                            fn=_slide_to_anchor,
                            mdl_bits=13,
                            family="itl_ssp_motion",
                        )
                    )
                    return found

    return found


def run_all_itl_inducers(
    task: ArcTask,
    profile: TaskVisualProfile,
    pair_scenes: Sequence[tuple[SceneGraph, SceneGraph]],
) -> list[InducedProgram]:
    """Run all general ITL anti-unification rule inducers and return RDC-verified 0-error programs."""
    results: list[InducedProgram] = []
    results.extend(induce_dynamic_geometry_programs(task, profile))
    results.extend(induce_symmetry_and_periodic_programs(task, profile))
    results.extend(induce_object_itl_programs(task, profile, pair_scenes))
    results.extend(induce_cellular_and_ray_programs(task, profile))
    results.extend(induce_morphological_kernel_and_physics(task, profile))
    return results
