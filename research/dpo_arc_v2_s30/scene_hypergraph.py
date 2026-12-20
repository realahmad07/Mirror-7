"""Stage S30 — 3-Level Attributed Relational Scene Hypergraph & D4 x S10 Invariants.

Implements Law 3 (§3.1 of Pillar II):
- 3-Level Vertices: `V_panel` (separator subpanels), `V_obj` (connected objects with
  `TextureField` pixel-dust quotienting capping |V| <= 48 per AUD-07), `V_part`
  (enclosed holes & attached 1-px marker ports).
- Exact Algebraic & Topological Vertex Certificate:
  1. Dihedral Orbit-Stabilizer Factorization (D4, order 8): canonical mask M_hat,
     orientation coset g_u, stabilizer order |Stab_D4(u)|.
  2. Simplicial Homology & Morphology: Betti numbers (beta0, beta1), Euler
     characteristic chi = beta0 - beta1, bbox fill deficiency, skeleton tips.
  3. S10 Color-Role Coset: frequency-ranked foreground color role.
- Algebraic & Projective Hyperedges: `inside`, `touches_4`, `touches_8`,
  `ray_los_{row,col,diag}`, `d4_congruent`, `homothetic_scale`, `complement_socket`.
- 2-Weisfeiler-Leman (2-WL) relational refinement for conjunctive pattern matching.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence

from research.arc_agi_s20.contracts import Grid, grid_shape, to_grid
from research.arc_agi_s20.perception import (
    VisualObject,
    detect_background_color,
    detect_grid_separators,
    extract_connected_objects,
)

# ---------------------------------------------------------------------------
# D4 Dihedral Group (Order 8) Algebra
# ---------------------------------------------------------------------------

D4_ELEMENTS: tuple[str, ...] = (
    "id",
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "anti_transpose",
)

# Group multiplication table: D4_MUL[a][b] = a o b (apply b first, then a)
_D4_MATS: dict[str, tuple[int, int, int, int]] = {
    "id": (1, 0, 0, 1),
    "rot90": (0, -1, 1, 0),
    "rot180": (-1, 0, 0, -1),
    "rot270": (0, 1, -1, 0),
    "flip_h": (1, 0, 0, -1),
    "flip_v": (-1, 0, 0, 1),
    "transpose": (0, 1, 1, 0),
    "anti_transpose": (0, -1, -1, 0),
}
_MAT_TO_D4: dict[tuple[int, int, int, int], str] = {v: k for k, v in _D4_MATS.items()}

D4_INV: dict[str, str] = {}
D4_MUL: dict[str, dict[str, str]] = {}
for _a, (_a00, _a01, _a10, _a11) in _D4_MATS.items():
    D4_MUL[_a] = {}
    for _b, (_b00, _b01, _b10, _b11) in _D4_MATS.items():
        _prod = (
            _a00 * _b00 + _a01 * _b10,
            _a00 * _b01 + _a01 * _b11,
            _a10 * _b00 + _a11 * _b10,
            _a10 * _b01 + _a11 * _b11,
        )
        _cname = _MAT_TO_D4[_prod]
        D4_MUL[_a][_b] = _cname
        if _cname == "id":
            D4_INV[_a] = _b


def apply_d4_grid(grid: Grid, g: str) -> Grid:
    """Apply dihedral transform `g in D4_ELEMENTS` to a 2D grid."""
    if g == "id":
        return grid
    h, w = grid_shape(grid)
    if h == 0 or w == 0:
        return grid
    if g == "rot90":
        return tuple(tuple(grid[h - 1 - r][c] for r in range(h)) for c in range(w))
    if g == "rot180":
        return tuple(tuple(grid[h - 1 - r][w - 1 - c] for c in range(w)) for r in range(h))
    if g == "rot270":
        return tuple(tuple(grid[r][w - 1 - c] for r in range(h)) for c in range(w))
    if g == "flip_h":
        return tuple(tuple(row[::-1]) for row in grid)
    if g == "flip_v":
        return grid[::-1]
    if g == "transpose":
        return tuple(tuple(grid[r][c] for r in range(h)) for c in range(w))
    if g == "anti_transpose":
        return tuple(tuple(grid[h - 1 - r][w - 1 - c] for r in range(h)) for c in range(w))
    return grid


def d4_distance(g1: str, g2: str) -> float:
    """Normalized dihedral distance in [0.0, 1.0]."""
    if g1 == g2:
        return 0.0
    delta = D4_MUL[g2][D4_INV[g1]]
    if delta in ("rot90", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose"):
        return 0.65
    return 1.0


def canonical_d4_orbit(mask: tuple[tuple[int, ...], ...]) -> tuple[bytes, str, int]:
    """Return `(canonical_mask_key, g_pose, stab_size)` under D4 action.

    `g_pose` satisfies `apply_d4_grid(canon_mask, g_pose) == mask`.
    """
    best_key: bytes | None = None
    best_g = "id"
    seen_keys: list[bytes] = []
    for g in D4_ELEMENTS:
        t = apply_d4_grid(mask, g)
        th, tw = len(t), len(t[0]) if t else 0
        key = bytes((th, tw)) + bytes(v for row in t for v in row)
        seen_keys.append(key)
        if best_key is None or key < best_key:
            best_key = key
            best_g = D4_INV[g]
    assert best_key is not None
    stab_size = sum(1 for k in seen_keys if k == best_key)
    return (best_key, best_g, stab_size)


def compute_betti_and_morphology(
    mask: tuple[tuple[int, ...], ...],
) -> tuple[int, int, int, int, int]:
    """Compute `(beta0, beta1, chi, fill_deficiency, skel_tips)` for binary mask."""
    h = len(mask)
    w = len(mask[0]) if h else 0
    if h == 0 or w == 0:
        return (0, 0, 0, 0, 0)

    # beta0: 4-connected foreground components
    vis_fg = [[False] * w for _ in range(h)]
    beta0 = 0
    area = 0
    skel_tips = 0
    for r in range(h):
        for c in range(w):
            if mask[r][c]:
                area += 1
                deg = 0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr][nc]:
                        deg += 1
                if deg == 1:
                    skel_tips += 1
                if not vis_fg[r][c]:
                    beta0 += 1
                    vis_fg[r][c] = True
                    q: deque[tuple[int, int]] = deque([(r, c)])
                    while q:
                        cr, cc = q.popleft()
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and mask[nr][nc] and not vis_fg[nr][nc]:
                                vis_fg[nr][nc] = True
                                q.append((nr, nc))

    # beta1: enclosed 4-connected background holes not touching bbox border
    vis_bg = [[False] * w for _ in range(h)]
    q_bg: deque[tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if not mask[r][c] and not vis_bg[r][c]:
                vis_bg[r][c] = True
                q_bg.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if not mask[r][c] and not vis_bg[r][c]:
                vis_bg[r][c] = True
                q_bg.append((r, c))
    while q_bg:
        cr, cc = q_bg.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not mask[nr][nc] and not vis_bg[nr][nc]:
                vis_bg[nr][nc] = True
                q_bg.append((nr, nc))

    beta1 = 0
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if not mask[r][c] and not vis_bg[r][c]:
                beta1 += 1
                vis_bg[r][c] = True
                q_h: deque[tuple[int, int]] = deque([(r, c)])
                while q_h:
                    cr, cc = q_h.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not mask[nr][nc] and not vis_bg[nr][nc]:
                            vis_bg[nr][nc] = True
                            q_h.append((nr, nc))

    return (beta0, beta1, beta0 - beta1, h * w - area, skel_tips)


# ---------------------------------------------------------------------------
# 3-Level Attributed Scene Hypergraph Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HyperVertex:
    vid: int
    level: str  # "panel" | "obj" | "part" | "tex"
    color: int  # -1 if multicolor
    color_role: str
    bbox: tuple[int, int, int, int]  # (r0, c0, r1, c1)
    area: int
    centroid: tuple[int, int]
    canon_shape_key: bytes
    d4_pose: str
    stab_size: int
    beta0: int
    beta1: int
    chi: int
    fill_deficiency: int
    skel_tips: int
    touches_border: bool
    is_rect: bool
    is_square: bool
    is_line: bool
    is_frame: bool
    pixels: tuple[tuple[int, int], ...]
    pixel_colors: tuple[tuple[int, int, int], ...]
    subgrid: Grid
    wl2_role: int = 0
    texture_count: int = 1


@dataclass(frozen=True)
class HyperEdge:
    src: int
    dst: int
    rel: str
    param: str = ""
    dist: int = 0
    clear: bool = True


@dataclass(frozen=True)
class SceneHypergraph:
    grid: Grid
    height: int
    width: int
    bg_color: int
    color_roles: dict[int, str]
    role_to_color: dict[str, int]
    vertices: tuple[HyperVertex, ...]
    edges: tuple[HyperEdge, ...]
    texture_quotiented: bool
    raw_object_count: int

    def objects_by_level(self, level: str) -> list[HyperVertex]:
        return [v for v in self.vertices if v.level == level]


def _compute_color_roles(grid: Grid, bg: int) -> tuple[dict[int, str], dict[str, int]]:
    counts: Counter[int] = Counter()
    for row in grid:
        for val in row:
            if val != bg:
                counts[val] += 1
    ranked = [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    color_roles: dict[int, str] = {bg: "bg"}
    role_to_color: dict[str, int] = {"bg": bg}
    role_names = ("most_fg", "second_fg", "third_fg", "fourth_fg")
    for idx, col in enumerate(ranked):
        role = role_names[idx] if idx < len(role_names) else f"fg_{idx}"
        color_roles[col] = role
        role_to_color[role] = col
    if ranked:
        color_roles.setdefault(ranked[-1], "least_fg")
        role_to_color["least_fg"] = ranked[-1]
    return (color_roles, role_to_color)


def _los_relation(
    u: HyperVertex,
    v: HyperVertex,
    grid: Grid,
    bg: int,
) -> tuple[str, int, bool] | None:
    """Check if `u` and `v` have row/col/diagonal line-of-sight alignment."""
    ur0, uc0, ur1, uc1 = u.bbox
    vr0, vc0, vr1, vc1 = v.bbox
    # Row overlap
    if max(ur0, vr0) <= min(ur1, vr1):
        r_mid = (max(ur0, vr0) + min(ur1, vr1)) // 2
        if uc1 < vc0:
            clear = all(grid[r_mid][c] == bg for c in range(uc1 + 1, vc0))
            return ("ray_los_row", vc0 - uc1 - 1, clear)
        if vc1 < uc0:
            clear = all(grid[r_mid][c] == bg for c in range(vc1 + 1, uc0))
            return ("ray_los_row", uc0 - vc1 - 1, clear)
    # Col overlap
    if max(uc0, vc0) <= min(uc1, vc1):
        c_mid = (max(uc0, vc0) + min(uc1, vc1)) // 2
        if ur1 < vr0:
            clear = all(grid[r][c_mid] == bg for r in range(ur1 + 1, vr0))
            return ("ray_los_col", vr0 - ur1 - 1, clear)
        if vr1 < ur0:
            clear = all(grid[r][c_mid] == bg for r in range(vr1 + 1, ur0))
            return ("ray_los_col", ur0 - vr1 - 1, clear)
    # Diagonal alignment via centroids
    dr = v.centroid[0] - u.centroid[0]
    dc = v.centroid[1] - u.centroid[1]
    if dr != 0 and abs(dr) == abs(dc):
        sr = 1 if dr > 0 else -1
        sc = 1 if dc > 0 else -1
        steps = abs(dr)
        clear = all(
            grid[u.centroid[0] + k * sr][u.centroid[1] + k * sc] == bg
            for k in range(1, steps)
            if (u.centroid[0] + k * sr, u.centroid[1] + k * sc) not in u.pixels
            and (u.centroid[0] + k * sr, u.centroid[1] + k * sc) not in v.pixels
        )
        return ("ray_los_diag", steps, clear)
    return None


def _check_complement_socket(u: HyperVertex, v: HyperVertex, bg: int) -> str | None:
    """Detect exact geometric docking: M_u (+) (g * M_v shifted) == 1_bbox."""
    uh, uw = u.bbox[2] - u.bbox[0] + 1, u.bbox[3] - u.bbox[1] + 1
    vh, vw = v.bbox[2] - v.bbox[0] + 1, v.bbox[3] - v.bbox[1] + 1
    if max(uh, uw) > 10 or max(vh, vw) > 10 or u.area + v.area != uh * uw:
        return None
    mu = tuple(tuple(1 if val != bg else 0 for val in row) for row in u.subgrid)
    mv = tuple(tuple(1 if val != bg else 0 for val in row) for row in v.subgrid)
    for g in D4_ELEMENTS:
        tmv = apply_d4_grid(mv, g)
        th, tw = len(tmv), len(tmv[0]) if tmv else 0
        if th > uh or tw > uw:
            continue
        for off_r in range(uh - th + 1):
            for off_c in range(uw - tw + 1):
                ok = True
                for r in range(uh):
                    for c in range(uw):
                        vr = r - off_r
                        vc = c - off_c
                        v_val = tmv[vr][vc] if (0 <= vr < th and 0 <= vc < tw) else 0
                        if mu[r][c] + v_val != 1:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    return g
    return None


def _compute_2wl_roles(vertices: list[HyperVertex], edges: list[HyperEdge]) -> list[int]:
    """2-round 2-WL relational color refinement over vertex invariants and hyperedges."""
    n = len(vertices)
    if n == 0:
        return []
    # Initial 1-WL vertex color from algebraic + topological invariants
    v_color: list[int] = []
    for v in vertices:
        sig = (
            v.level,
            v.color_role,
            v.canon_shape_key,
            v.beta0,
            v.beta1,
            v.is_rect,
            v.is_frame,
            v.touches_border,
        )
        h = int.from_bytes(hashlib.blake2b(repr(sig).encode("utf-8"), digest_size=8).digest(), "little")
        v_color.append(h)

    if n == 1:
        return [0]

    edge_map: dict[tuple[int, int], tuple[str, ...]] = {}
    by_pair: dict[tuple[int, int], list[str]] = {}
    for e in edges:
        by_pair.setdefault((e.src, e.dst), []).append(f"{e.rel}:{e.param}:{int(e.clear)}")
    for k, vals in by_pair.items():
        edge_map[k] = tuple(sorted(vals))

    # Pair color C(u, v) for 2-WL
    pair_color: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rel_ij = edge_map.get((i, j), ())
            sig_ij = (v_color[i], v_color[j], rel_ij)
            pair_color[(i, j)] = hash(sig_ij)

    # 1 round of triangle 2-WL aggregation when n <= 32 (O(n^3) <= 32768 ops, < 2ms)
    if n <= 32:
        new_pair: dict[tuple[int, int], int] = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                tri_bag = sorted(
                    (pair_color[(i, w)], pair_color[(w, j)])
                    for w in range(n)
                    if w != i and w != j and ((i, w) in edge_map or (w, j) in edge_map)
                )[:12]
                new_pair[(i, j)] = hash((pair_color[(i, j)], tuple(tri_bag)))
        pair_color = new_pair

    # Project 2-WL pair colors back to vertex roles
    raw_roles: list[int] = []
    for i in range(n):
        row_bag = tuple(sorted(pair_color[(i, j)] for j in range(n) if j != i)[:16])
        raw_roles.append(hash((v_color[i], row_bag)))

    # Canonicalize to 0..k-1
    uniq = sorted(set(raw_roles))
    mapping = {val: idx for idx, val in enumerate(uniq)}
    return [mapping[val] for val in raw_roles]


def build_scene_hypergraph(
    grid: Grid,
    *,
    max_vertices: int = 48,
    connectivity: int = 4,
    multicolor: bool = False,
) -> SceneHypergraph:
    """Lift an ARC grid into a 3-level attributed SceneHypergraph with |V| <= max_vertices."""
    h, w = grid_shape(grid)
    bg = detect_background_color(grid)
    color_roles, role_to_color = _compute_color_roles(grid, bg)

    raw_objs: list[VisualObject] = extract_connected_objects(
        grid, bg, connectivity=connectivity, multicolor=multicolor
    )
    raw_count = len(raw_objs)

    # AUD-07: Pre-graph TextureField pixel-dust quotienting
    singletons_by_color: dict[int, list[VisualObject]] = {}
    non_singletons: list[VisualObject] = []
    for o in raw_objs:
        if o.area == 1:
            singletons_by_color.setdefault(o.color, []).append(o)
        else:
            non_singletons.append(o)

    total_singletons = sum(len(v) for v in singletons_by_color.values())
    texture_quotiented = total_singletons > 32 or (len(raw_objs) > max_vertices - 6)

    verts: list[HyperVertex] = []

    def _make_vertex(
        vid: int,
        level: str,
        color: int,
        bbox: tuple[int, int, int, int],
        pixels: tuple[tuple[int, int], ...],
        pixel_colors: tuple[tuple[int, int, int], ...],
        subgrid: Grid,
        touches_border: bool,
        is_rect: bool,
        is_square: bool,
        is_line: bool,
        is_frame: bool,
        tex_count: int = 1,
    ) -> HyperVertex:
        mask = tuple(tuple(1 if val != bg else 0 for val in row) for row in subgrid)
        canon_key, pose, stab = canonical_d4_orbit(mask)
        b0, b1, chi, fdef, tips = compute_betti_and_morphology(mask)
        cr = color_roles.get(color, "multi" if color < 0 else "fg")
        r0, c0, r1, c1 = bbox
        cent = (sum(p[0] for p in pixels) // max(1, len(pixels)), sum(p[1] for p in pixels) // max(1, len(pixels)))
        return HyperVertex(
            vid=vid,
            level=level,
            color=color,
            color_role=cr,
            bbox=bbox,
            area=len(pixels),
            centroid=cent,
            canon_shape_key=canon_key,
            d4_pose=pose,
            stab_size=stab,
            beta0=b0,
            beta1=b1,
            chi=chi,
            fill_deficiency=fdef,
            skel_tips=tips,
            touches_border=touches_border,
            is_rect=is_rect,
            is_square=is_square,
            is_line=is_line,
            is_frame=is_frame,
            pixels=pixels,
            pixel_colors=pixel_colors,
            subgrid=subgrid,
            texture_count=tex_count,
        )

    # Level 1: Optional panels from grid separators
    seps = detect_grid_separators(grid, bg)
    if seps.sep_rows or seps.sep_cols:
        r_seps, c_seps = seps.sep_rows, seps.sep_cols
        r_bounds = [-1] + list(r_seps) + [h]
        c_bounds = [-1] + list(c_seps) + [w]
        for ri in range(len(r_bounds) - 1):
            for ci in range(len(c_bounds) - 1):
                if len(verts) >= 9:
                    break
                pr0, pr1 = r_bounds[ri] + 1, r_bounds[ri + 1] - 1
                pc0, pc1 = c_bounds[ci] + 1, c_bounds[ci + 1] - 1
                if pr0 <= pr1 and pc0 <= pc1:
                    psub = to_grid([grid[r][pc0 : pc1 + 1] for r in range(pr0, pr1 + 1)])
                    ppx = tuple((r, c) for r in range(pr0, pr1 + 1) for c in range(pc0, pc1 + 1) if grid[r][c] != bg)
                    ppcol = tuple((r, c, grid[r][c]) for r, c in ppx)
                    if ppx:
                        verts.append(
                            _make_vertex(
                                len(verts),
                                "panel",
                                -1,
                                (pr0, pc0, pr1, pc1),
                                ppx,
                                ppcol,
                                psub,
                                pr0 == 0 or pc0 == 0 or pr1 == h - 1 or pc1 == w - 1,
                                True,
                                (pr1 - pr0) == (pc1 - pc0),
                                False,
                                False,
                            )
                        )

    # Level 2: Objects (with TextureField quotienting when pixel dust exceeds threshold)
    selected_objs = list(non_singletons)
    if not texture_quotiented:
        for grp in singletons_by_color.values():
            selected_objs.extend(grp)
    else:
        for col, grp in sorted(singletons_by_color.items()):
            if len(grp) <= 2 and len(verts) + len(selected_objs) + len(grp) < max_vertices - 4:
                selected_objs.extend(grp)
            else:
                all_px = tuple(p for o in grp for p in o.pixels)
                all_pcol = tuple(pc for o in grp for pc in o.pixel_colors)
                r0 = min(p[0] for p in all_px)
                c0 = min(p[1] for p in all_px)
                r1 = max(p[0] for p in all_px)
                c1 = max(p[1] for p in all_px)
                px_set = set(all_px)
                tsub = to_grid(
                    [[col if (r, c) in px_set else bg for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
                )
                if len(verts) < max_vertices:
                    verts.append(
                        _make_vertex(
                            len(verts),
                            "tex",
                            col,
                            (r0, c0, r1, c1),
                            all_px,
                            all_pcol,
                            tsub,
                            r0 == 0 or c0 == 0 or r1 == h - 1 or c1 == w - 1,
                            False,
                            False,
                            False,
                            False,
                            tex_count=len(grp),
                        )
                    )

    # Keep largest objects first if still above max_vertices
    selected_objs.sort(key=lambda o: (-o.area, o.bbox))
    for o in selected_objs:
        if len(verts) >= max_vertices:
            break
        verts.append(
            _make_vertex(
                len(verts),
                "obj",
                o.color,
                o.bbox,
                o.pixels,
                o.pixel_colors,
                o.subgrid,
                o.touches_border,
                o.is_rect,
                o.is_square,
                o.is_line,
                o.is_frame,
            )
        )

    # Level 3: Sub-object parts (holes inside obj vertices) if room remains
    obj_verts = [v for v in verts if v.level == "obj"]
    for ov in obj_verts:
        if len(verts) >= max_vertices:
            break
        if ov.beta1 > 0:
            r0, c0, r1, c1 = ov.bbox
            oh, ow = r1 - r0 + 1, c1 - c0 + 1
            sub = ov.subgrid
            vis = [[False] * ow for _ in range(oh)]
            q: deque[tuple[int, int]] = deque()
            for r in range(oh):
                for c in (0, ow - 1):
                    if sub[r][c] == bg and not vis[r][c]:
                        vis[r][c] = True
                        q.append((r, c))
            for c in range(ow):
                for r in (0, oh - 1):
                    if sub[r][c] == bg and not vis[r][c]:
                        vis[r][c] = True
                        q.append((r, c))
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < oh and 0 <= nc < ow and not vis[nr][nc] and sub[nr][nc] == bg:
                        vis[nr][nc] = True
                        q.append((nr, nc))
            hole_px = tuple(
                (r0 + r, c0 + c)
                for r in range(1, oh - 1)
                for c in range(1, ow - 1)
                if sub[r][c] == bg and not vis[r][c]
            )
            if hole_px and len(verts) < max_vertices:
                hr0 = min(p[0] for p in hole_px)
                hc0 = min(p[1] for p in hole_px)
                hr1 = max(p[0] for p in hole_px)
                hc1 = max(p[1] for p in hole_px)
                hset = set(hole_px)
                hsub = to_grid(
                    [[1 if (r, c) in hset else 0 for c in range(hc0, hc1 + 1)] for r in range(hr0, hr1 + 1)]
                )
                hpcol = tuple((r, c, bg) for r, c in hole_px)
                verts.append(
                    _make_vertex(
                        len(verts),
                        "part",
                        bg,
                        (hr0, hc0, hr1, hc1),
                        hole_px,
                        hpcol,
                        hsub,
                        False,
                        (hr1 - hr0 + 1) * (hc1 - hc0 + 1) == len(hole_px),
                        (hr1 - hr0) == (hc1 - hc0) and (hr1 - hr0 + 1) * (hc1 - hc0 + 1) == len(hole_px),
                        False,
                        False,
                    )
                )

    # Build Algebraic & Projective Hyperedges
    edges: list[HyperEdge] = []
    n = len(verts)
    px_sets = [set(v.pixels) for v in verts]
    for i in range(n):
        u = verts[i]
        ur0, uc0, ur1, uc1 = u.bbox
        uh, uw = ur1 - ur0 + 1, uc1 - uc0 + 1
        for j in range(i + 1, n):
            v = verts[j]
            vr0, vc0, vr1, vc1 = v.bbox
            vh, vw = vr1 - vr0 + 1, vc1 - vc0 + 1

            # Containment
            if ur0 >= vr0 and uc0 >= vc0 and ur1 <= vr1 and uc1 <= vc1 and u.area < v.area:
                edges.append(HyperEdge(i, j, "inside"))
            elif vr0 >= ur0 and vc0 >= uc0 and vr1 <= ur1 and vc1 <= uc1 and v.area < u.area:
                edges.append(HyperEdge(j, i, "inside"))

            # Touching (4- or 8-connected)
            if not (ur1 + 1 < vr0 or vr1 + 1 < ur0 or uc1 + 1 < vc0 or vc1 + 1 < uc0):
                t4 = False
                t8 = False
                for r, c in u.pixels:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        if (r + dr, c + dc) in px_sets[j]:
                            t4 = True
                            t8 = True
                            break
                    if t4:
                        break
                    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                        if (r + dr, c + dc) in px_sets[j]:
                            t8 = True
                if t4:
                    edges.append(HyperEdge(i, j, "touches_4"))
                    edges.append(HyperEdge(j, i, "touches_4"))
                elif t8:
                    edges.append(HyperEdge(i, j, "touches_8"))
                    edges.append(HyperEdge(j, i, "touches_8"))

            # Line-of-sight rays
            los = _los_relation(u, v, grid, bg)
            if los is not None:
                rel_name, dist, clear = los
                edges.append(HyperEdge(i, j, rel_name, dist=dist, clear=clear))
                edges.append(HyperEdge(j, i, rel_name, dist=dist, clear=clear))

            # D4 Congruence
            if u.level == v.level and u.canon_shape_key == v.canon_shape_key:
                dg = D4_MUL[v.d4_pose][D4_INV[u.d4_pose]]
                edges.append(HyperEdge(i, j, "d4_congruent", param=dg))
                edges.append(HyperEdge(j, i, "d4_congruent", param=D4_INV[dg]))

            # Homothetic scale
            if u.level == "obj" and v.level == "obj" and uh > 0 and uw > 0 and vh > 0 and vw > 0:
                if vh % uh == 0 and vw % uw == 0 and vh // uh == vw // uw and 2 <= vh // uh <= 4:
                    edges.append(HyperEdge(i, j, "homothetic_scale", param=str(vh // uh)))
                elif uh % vh == 0 and uw % vw == 0 and uh // vh == uw // vw and 2 <= uh // vh <= 4:
                    edges.append(HyperEdge(j, i, "homothetic_scale", param=str(uh // vh)))

            # Complement socket
            if u.level == "obj" and v.level == "obj":
                sock_g = _check_complement_socket(u, v, bg)
                if sock_g is not None:
                    edges.append(HyperEdge(i, j, "complement_socket", param=sock_g))
                    edges.append(HyperEdge(j, i, "complement_socket", param=D4_INV[sock_g]))

    # 2-WL Role Refinement
    roles = _compute_2wl_roles(verts, edges)
    updated_verts = tuple(
        HyperVertex(
            vid=v.vid,
            level=v.level,
            color=v.color,
            color_role=v.color_role,
            bbox=v.bbox,
            area=v.area,
            centroid=v.centroid,
            canon_shape_key=v.canon_shape_key,
            d4_pose=v.d4_pose,
            stab_size=v.stab_size,
            beta0=v.beta0,
            beta1=v.beta1,
            chi=v.chi,
            fill_deficiency=v.fill_deficiency,
            skel_tips=v.skel_tips,
            touches_border=v.touches_border,
            is_rect=v.is_rect,
            is_square=v.is_square,
            is_line=v.is_line,
            is_frame=v.is_frame,
            pixels=v.pixels,
            pixel_colors=v.pixel_colors,
            subgrid=v.subgrid,
            wl2_role=roles[idx],
            texture_count=v.texture_count,
        )
        for idx, v in enumerate(verts)
    )

    return SceneHypergraph(
        grid=grid,
        height=h,
        width=w,
        bg_color=bg,
        color_roles=color_roles,
        role_to_color=role_to_color,
        vertices=updated_verts,
        edges=tuple(edges),
        texture_quotiented=texture_quotiented,
        raw_object_count=raw_count,
    )


__all__ = [
    "D4_ELEMENTS",
    "D4_INV",
    "D4_MUL",
    "HyperEdge",
    "HyperVertex",
    "SceneHypergraph",
    "apply_d4_grid",
    "build_scene_hypergraph",
    "canonical_d4_orbit",
    "compute_betti_and_morphology",
    "d4_distance",
]
