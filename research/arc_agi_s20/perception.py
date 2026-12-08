"""Grid-to-Graph Visual Perception, LeeArcSSP Spatial Encoding & 1-WL Object Correspondence.

Directly integrates Mirror 7's CPU-native organs (`mirror_crystal.quotient_egraph_resonator`):
- `LeeArcSSP`: 0-drift fixed-point spatial pointers for object centroids and displacement checks.
- `hv10240_of`, `bind10240`, `bundle10240`, `BitSlicedBundle10240`, `permute10240`: 10,240-bit BSC
  scene & transformation-delta hypervectors.
- `WeisfeilerLemanAnalogicalMapper`: K-hop 1-WL structural object alignment between input and
  output demonstration grids.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from typing import Sequence

from mirror_crystal.quotient_egraph_resonator import (
    BitSlicedBundle10240,
    LeeArcSSP,
    SparseBlockVector,
    WeisfeilerLemanAnalogicalMapper,
    bind10240,
    bundle10240,
    hv10240_of,
    permute10240,
)
from research.arc_agi_s20.contracts import ArcTask, Grid, grid_shape

# Shared deterministic 0-drift 2D spatial pointer organ (axes: row, col)
SHARED_SSP_2D = LeeArcSSP(axes=2, seed="mirror7_s20_arc_ssp_v1")
SHARED_WL_MAPPER = WeisfeilerLemanAnalogicalMapper(hops=2)

# Fast exact memoization for discrete grid coordinates (0..30 x 0..30 = <=961 entries)
_SSP_POINT_CACHE: dict[tuple[int, int], tuple[SparseBlockVector, int]] = {}


def cached_ssp_point(r: int, c: int, ssp: LeeArcSSP = SHARED_SSP_2D) -> tuple[SparseBlockVector, int]:
    """Return cached (SparseBlockVector, int_hv) for grid coordinate (r, c) using LeeArcSSP."""
    if ssp is SHARED_SSP_2D:
        key = (r, c)
        hit = _SSP_POINT_CACHE.get(key)
        if hit is not None:
            return hit
        vec = ssp.encode_point(key)
        val = vec.to_int()
        _SSP_POINT_CACHE[key] = (vec, val)
        return (vec, val)
    vec = ssp.encode_point((r, c))
    return (vec, vec.to_int())

# Resonator factor codebooks (used jointly by perception & BitSlicedStochasticResonator)
SIZE_FACTORS: tuple[str, ...] = (
    "same_shape",
    "crop_smaller",
    "scale_up",
    "scale_down",
    "expand_larger",
    "const_out",
)
COLOR_FACTORS: tuple[str, ...] = (
    "color_preserved",
    "color_recolored",
    "color_added",
    "color_reduced",
    "color_binary",
)
SPATIAL_FACTORS: tuple[str, ...] = (
    "geometric_d4",
    "symmetry_complete",
    "periodic_tile",
    "panel_partition",
    "object_filter_crop",
    "object_motion_gravity",
    "object_recolor_topo",
    "cellular_line_fill",
)


def build_resonator_codebooks() -> dict[str, dict[str, int]]:
    """Deterministic 10,240-bit BSC factor codebooks for BitSlicedStochasticResonator."""
    return {
        "size": {k: hv10240_of(f"s20_factor_size:{k}") for k in SIZE_FACTORS},
        "color": {k: hv10240_of(f"s20_factor_color:{k}") for k in COLOR_FACTORS},
        "spatial": {k: hv10240_of(f"s20_factor_spatial:{k}") for k in SPATIAL_FACTORS},
    }


RESONATOR_CODEBOOKS: dict[str, dict[str, int]] = build_resonator_codebooks()


@dataclass(frozen=True)
class VisualObject:
    obj_id: str
    color: int  # -1 if multicolor foreground object
    colors: tuple[int, ...]
    pixels: tuple[tuple[int, int], ...]
    pixel_colors: tuple[tuple[int, int, int], ...]
    bbox: tuple[int, int, int, int]  # (r0, c0, r1, c1) inclusive
    height: int
    width: int
    area: int
    bbox_area: int
    centroid: tuple[int, int]
    is_rect: bool
    is_square: bool
    is_single_pixel: bool
    is_line: bool
    is_frame: bool
    holes: int
    sym_h: bool
    sym_v: bool
    sym_rot90: bool
    sym_rot180: bool
    touches_border: bool
    shape_hash: str
    d4_shape_hash: str
    subgrid: Grid
    ssp_pos: SparseBlockVector
    hv_10240: int


@dataclass(frozen=True)
class GridSeparatorInfo:
    sep_rows: tuple[int, ...]
    sep_cols: tuple[int, ...]
    sep_color: int | None
    panel_rows: int
    panel_cols: int
    panels: tuple[tuple[Grid, ...], ...]  # empty if not uniform grid of panels
    uniform_panels: bool


@dataclass(frozen=True)
class SceneGraph:
    grid: Grid
    height: int
    width: int
    bg_color: int
    color_counts: tuple[tuple[int, int], ...]
    objects_4: tuple[VisualObject, ...]
    objects_8: tuple[VisualObject, ...]
    objects_fg: tuple[VisualObject, ...]
    separators: GridSeparatorInfo
    triples: tuple[tuple[str, str, str], ...]
    scene_hv: int
    global_flags: frozenset[str]


@dataclass(frozen=True)
class ObjectCorrespondenceResult:
    mapping: dict[str, str]
    structural_match_q16: int
    displacements: tuple[tuple[str, str, int, int], ...]  # (src_id, tgt_id, dr, dc)
    color_changes: tuple[tuple[int, int], ...]
    preserved_shape_count: int
    ssp_zero_drift_verified: bool


@dataclass(frozen=True)
class TaskVisualProfile:
    size_relation: str
    color_relation: str
    spatial_hint: str
    scale_factors: tuple[int, int] | None
    div_factors: tuple[int, int] | None
    const_out_shape: tuple[int, int] | None
    bg_colors: tuple[int, ...]
    correspondences: tuple[ObjectCorrespondenceResult, ...]
    delta_flags: frozenset[str]
    task_delta_hv: int
    factor_composite_hv: int


@lru_cache(maxsize=4096)
def detect_background_color(grid: Grid) -> int:
    """Detect dominant background color (prefers 0 if present & frequent, else border-modal)."""
    h, w = grid_shape(grid)
    if h == 0 or w == 0:
        return 0
    counts: Counter[int] = Counter()
    border_counts: Counter[int] = Counter()
    for r in range(h):
        row = grid[r]
        for c in range(w):
            v = row[c]
            counts[v] += 1
            if r == 0 or r == h - 1 or c == 0 or c == w - 1:
                border_counts[v] += 1
    if 0 in counts:
        # In ARC, 0 (black) is almost always background unless another color overwhelmingly coats borders
        top_border_color, top_border_n = border_counts.most_common(1)[0]
        if top_border_color == 0 or counts[0] >= (h * w) // 5:
            return 0
        if top_border_n >= (2 * h + 2 * w - 4) * 3 // 4:
            return top_border_color
        return 0
    # No black pixels at all: use modal border color, breaking ties by global count
    return max(border_counts.keys(), key=lambda c: (border_counts[c], counts[c], -c))


def _mask_variants_d4(mask_rows: tuple[tuple[int, ...], ...]) -> list[tuple[tuple[int, ...], ...]]:
    variants: list[tuple[tuple[int, ...], ...]] = []
    cur = mask_rows
    for _ in range(4):
        variants.append(cur)
        variants.append(tuple(tuple(reversed(r)) for r in cur))
        h = len(cur)
        w = len(cur[0])
        cur = tuple(tuple(cur[h - 1 - r][c] for r in range(h)) for c in range(w))
    return variants


def _count_enclosed_holes(mask: list[list[int]], h: int, w: int) -> int:
    """Count 4-connected zero components inside bbox that do not touch the bbox boundary."""
    visited = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if mask[r][c] == 0 and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if mask[r][c] == 0 and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and mask[nr][nc] == 0:
                visited[nr][nc] = True
                q.append((nr, nc))
    holes = 0
    for r in range(h):
        for c in range(w):
            if mask[r][c] == 0 and not visited[r][c]:
                holes += 1
                visited[r][c] = True
                q.append((r, c))
                while q:
                    cr, cc = q.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and mask[nr][nc] == 0:
                            visited[nr][nc] = True
                            q.append((nr, nc))
    return holes


def _build_visual_object(
    obj_id: str,
    pixel_colors: list[tuple[int, int, int]],
    grid_h: int,
    grid_w: int,
    bg_color: int,
    *,
    ssp: LeeArcSSP = SHARED_SSP_2D,
    compute_hv: bool = True,
) -> VisualObject:
    pixel_colors.sort()
    pixels = tuple((r, c) for r, c, _ in pixel_colors)
    distinct_colors = tuple(sorted({col for _, _, col in pixel_colors}))
    sole_color = distinct_colors[0] if len(distinct_colors) == 1 else -1
    area = len(pixels)

    if area == 1:
        r0, c0, col = pixel_colors[0]
        ssp_pos, ssp_int = cached_ssp_point(r0, c0, ssp)
        touches_border = r0 == 0 or c0 == 0 or r0 == grid_h - 1 or c0 == grid_w - 1
        obj_hv = 0
        if compute_hv:
            feat_hv = hv10240_of(f"obj_single_dot:{col}")
            obj_hv = bind10240(feat_hv, ssp_int)
        return VisualObject(
            obj_id=obj_id,
            color=col,
            colors=distinct_colors,
            pixels=pixels,
            pixel_colors=tuple(pixel_colors),
            bbox=(r0, c0, r0, c0),
            height=1,
            width=1,
            area=1,
            bbox_area=1,
            centroid=(r0, c0),
            is_rect=True,
            is_square=True,
            is_single_pixel=True,
            is_line=False,
            is_frame=False,
            holes=0,
            sym_h=True,
            sym_v=True,
            sym_rot90=True,
            sym_rot180=True,
            touches_border=touches_border,
            shape_hash="dot_1x1",
            d4_shape_hash="dot_1x1",
            subgrid=((col,),),
            ssp_pos=ssp_pos,
            hv_10240=obj_hv,
        )

    r0 = min(r for r, _ in pixels)
    r1 = max(r for r, _ in pixels)
    c0 = min(c for _, c in pixels)
    c1 = max(c for _, c in pixels)
    oh = r1 - r0 + 1
    ow = c1 - c0 + 1
    bbox_area = oh * ow

    cy = round(sum(r for r, _ in pixels) / area)
    cx = round(sum(c for _, c in pixels) / area)

    mask = [[0] * ow for _ in range(oh)]
    sub = [[bg_color] * ow for _ in range(oh)]
    for r, c, col in pixel_colors:
        mask[r - r0][c - c0] = 1
        sub[r - r0][c - c0] = col

    mask_t = tuple(tuple(row) for row in mask)
    sub_t = tuple(tuple(row) for row in sub)

    is_rect = area == bbox_area
    is_square = oh == ow
    is_single = False
    is_line = (oh == 1 or ow == 1) and area > 1
    holes = 0 if (is_rect or oh < 3 or ow < 3) else _count_enclosed_holes(mask, oh, ow)
    is_frame = False
    if oh >= 3 and ow >= 3 and holes >= 1:
        border_ok = all(mask[0][c] == 1 and mask[oh - 1][c] == 1 for c in range(ow)) and all(
            mask[r][0] == 1 and mask[r][ow - 1] == 1 for r in range(oh)
        )
        inner_empty = all(mask[r][c] == 0 for r in range(1, oh - 1) for c in range(1, ow - 1))
        is_frame = border_ok and inner_empty

    sym_h = all(mask[r] == list(reversed(mask[r])) for r in range(oh))
    sym_v = all(mask[r] == mask[oh - 1 - r] for r in range(oh))
    sym_rot180 = all(mask[r][c] == mask[oh - 1 - r][ow - 1 - c] for r in range(oh) for c in range(ow))
    sym_rot90 = is_square and all(mask[r][c] == mask[ow - 1 - c][r] for r in range(oh) for c in range(ow))
    touches_border = r0 == 0 or c0 == 0 or r1 == grid_h - 1 or c1 == grid_w - 1

    if is_rect:
        shape_hash = f"rect_{oh}x{ow}"
        lo, hi = (oh, ow) if oh <= ow else (ow, oh)
        d4_shape_hash = f"rect_{lo}x{hi}"
    else:
        raw_shape = f"{oh}x{ow}:" + "".join("".join(str(x) for x in row) for row in mask_t)
        shape_hash = hashlib.blake2b(raw_shape.encode("utf-8"), digest_size=8).hexdigest()
        d4_keys = []
        for var in _mask_variants_d4(mask_t):
            vh, vw = len(var), len(var[0])
            d4_keys.append(f"{vh}x{vw}:" + "".join("".join(str(x) for x in row) for row in var))
        d4_shape_hash = hashlib.blake2b(min(d4_keys).encode("utf-8"), digest_size=8).hexdigest()

    ssp_pos, ssp_int = cached_ssp_point(cy, cx, ssp)

    obj_hv = 0
    if compute_hv:
        bd = BitSlicedBundle10240()
        bd.add(hv10240_of(f"obj_color:{sole_color}"), 2)
        bd.add(hv10240_of(f"obj_d4:{d4_shape_hash}"), 3)
        bd.add(hv10240_of(f"obj_holes:{min(holes, 4)}"), 2)
        bd.add(hv10240_of(f"obj_area_bucket:{min(area, 16) if area <= 16 else (area // 10) * 10}"), 1)
        if is_rect:
            bd.add(hv10240_of("obj_flag:rect"), 1)
        if is_frame:
            bd.add(hv10240_of("obj_flag:frame"), 2)
        if is_line:
            bd.add(hv10240_of("obj_flag:line"), 1)
        if sym_h:
            bd.add(hv10240_of("obj_flag:sym_h"), 1)
        if sym_v:
            bd.add(hv10240_of("obj_flag:sym_v"), 1)
        feat_hv = bd.binary()
        obj_hv = bind10240(feat_hv, ssp_int)

    return VisualObject(
        obj_id=obj_id,
        color=sole_color,
        colors=distinct_colors,
        pixels=pixels,
        pixel_colors=tuple(pixel_colors),
        bbox=(r0, c0, r1, c1),
        height=oh,
        width=ow,
        area=area,
        bbox_area=bbox_area,
        centroid=(cy, cx),
        is_rect=is_rect,
        is_square=is_square,
        is_single_pixel=is_single,
        is_line=is_line,
        is_frame=is_frame,
        holes=holes,
        sym_h=sym_h,
        sym_v=sym_v,
        sym_rot90=sym_rot90,
        sym_rot180=sym_rot180,
        touches_border=touches_border,
        shape_hash=shape_hash,
        d4_shape_hash=d4_shape_hash,
        subgrid=sub_t,
        ssp_pos=ssp_pos,
        hv_10240=obj_hv,
    )


def extract_connected_objects(
    grid: Grid,
    bg_color: int,
    *,
    connectivity: int = 4,
    multicolor: bool = False,
    prefix: str = "o4",
    compute_hv: bool = True,
) -> tuple[VisualObject, ...]:
    """Extract connected components (4-conn or 8-conn, monochrome or multicolor foreground)."""
    h, w = grid_shape(grid)
    visited = [[False] * w for _ in range(h)]
    if connectivity == 8:
        deltas = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    else:
        deltas = ((-1, 0), (1, 0), (0, -1), (0, 1))

    raw_comps: list[list[tuple[int, int, int]]] = []
    for r in range(h):
        for c in range(w):
            col = grid[r][c]
            if col == bg_color or visited[r][c]:
                continue
            visited[r][c] = True
            q: deque[tuple[int, int]] = deque([(r, c)])
            pix_cols: list[tuple[int, int, int]] = []
            while q:
                cr, cc = q.popleft()
                ccol = grid[cr][cc]
                pix_cols.append((cr, cc, ccol))
                for dr, dc in deltas:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc]:
                        ncol = grid[nr][nc]
                        if multicolor:
                            if ncol != bg_color:
                                visited[nr][nc] = True
                                q.append((nr, nc))
                        else:
                            if ncol == col:
                                visited[nr][nc] = True
                                q.append((nr, nc))
            raw_comps.append(pix_cols)

    # Cap per-object HV generation to top 24 largest objects so noisy grids stay fast
    hv_indices: set[int] = set()
    if compute_hv:
        ranked = sorted(range(len(raw_comps)), key=lambda i: -len(raw_comps[i]))[:24]
        hv_indices = set(ranked)

    objs: list[VisualObject] = [
        _build_visual_object(
            f"{prefix}_{idx}",
            pix_cols,
            h,
            w,
            bg_color,
            compute_hv=(idx in hv_indices),
        )
        for idx, pix_cols in enumerate(raw_comps)
    ]

    # Deterministic canonical order: top-to-bottom, left-to-right, larger area first
    objs.sort(key=lambda o: (o.bbox[0], o.bbox[1], -o.area, o.color))
    return tuple(objs)


@lru_cache(maxsize=4096)
def detect_grid_separators(grid: Grid, bg_color: int) -> GridSeparatorInfo:
    """Detect uniform separator rows/columns dividing the grid into panels."""
    h, w = grid_shape(grid)
    if h < 3 and w < 3:
        return GridSeparatorInfo((), (), None, 1, 1, (), False)

    # Candidate separator colors: any color forming a full uniform row or full uniform column
    row_uniform: dict[int, list[int]] = {}
    col_uniform: dict[int, list[int]] = {}
    for r in range(h):
        c0 = grid[r][0]
        if all(grid[r][c] == c0 for c in range(w)):
            row_uniform.setdefault(c0, []).append(r)
    for c in range(w):
        r0 = grid[0][c]
        if all(grid[r][c] == r0 for r in range(h)):
            col_uniform.setdefault(r0, []).append(c)

    best: GridSeparatorInfo | None = None
    best_score = -1

    cand_colors = sorted(set(row_uniform.keys()) | set(col_uniform.keys()))
    for col in cand_colors:
        r_seps = [r for r in row_uniform.get(col, []) if 0 < r < h - 1]
        c_seps = [c for c in col_uniform.get(col, []) if 0 < c < w - 1]
        if not r_seps and not c_seps:
            continue
        # Reject adjacent separator lines that leave 0-height or 0-width strips
        row_spans: list[tuple[int, int]] = []
        prev = 0
        for rs in r_seps:
            if rs > prev:
                row_spans.append((prev, rs))
            prev = rs + 1
        if prev < h:
            row_spans.append((prev, h))

        col_spans: list[tuple[int, int]] = []
        prev = 0
        for cs in c_seps:
            if cs > prev:
                col_spans.append((prev, cs))
            prev = cs + 1
        if prev < w:
            col_spans.append((prev, w))

        if len(row_spans) * len(col_spans) < 2:
            continue

        heights = {b - a for a, b in row_spans}
        widths = {b - a for a, b in col_spans}
        uniform = len(heights) == 1 and len(widths) == 1
        # If separator color IS background, require strictly uniform lattice of >=2x2 panels
        # (prevents blank margins around floating objects from being misclassified as panel dividers!)
        if col == bg_color:
            if not uniform:
                continue
            ph = next(iter(heights))
            pw = next(iter(widths))
            if ph < 2 or pw < 2:
                continue
            # Also require most panels to contain non-bg pixels
            non_empty_panels = 0
            total_panels = len(row_spans) * len(col_spans)
            for ra, rb in row_spans:
                for ca, cb in col_spans:
                    if any(grid[r][c] != bg_color for r in range(ra, rb) for c in range(ca, cb)):
                        non_empty_panels += 1
            if non_empty_panels * 2 < total_panels:
                continue
        # Prefer non-bg uniform separators with >= 2 panels
        score = (100 if col != bg_color else 10) + (50 if uniform else 0) + len(row_spans) * len(col_spans)
        if score > best_score:
            panels: list[tuple[Grid, ...]] = []
            for ra, rb in row_spans:
                prow: list[Grid] = []
                for ca, cb in col_spans:
                    prow.append(tuple(tuple(grid[r][ca:cb]) for r in range(ra, rb)))
                panels.append(tuple(prow))
            best = GridSeparatorInfo(
                sep_rows=tuple(r_seps),
                sep_cols=tuple(c_seps),
                sep_color=col,
                panel_rows=len(row_spans),
                panel_cols=len(col_spans),
                panels=tuple(panels),
                uniform_panels=uniform,
            )
            best_score = score

    if best is not None:
        return best
    return GridSeparatorInfo((), (), None, 1, 1, (), False)


def build_scene_triples(objs: Sequence[VisualObject], max_objs: int = 20) -> tuple[tuple[str, str, str], ...]:
    """Build directed labeled relational triples over primary objects for 1-WL structural mapping."""
    if not objs:
        return ()
    # Cap to top-K largest objects so 1-WL remains O(1) fast on noisy dot-filled grids
    selected = sorted(objs, key=lambda o: (-o.area, o.bbox[0], o.bbox[1]))[:max_objs]
    triples: list[tuple[str, str, str]] = []

    max_area = max(o.area for o in selected)
    min_area = min(o.area for o in selected)
    color_freq = Counter(o.color for o in selected)
    shape_freq = Counter(o.d4_shape_hash for o in selected)

    for o in selected:
        oid = o.obj_id
        # Unary topological/geometric structural role markers (independent of raw color names!)
        if o.area == max_area and len(selected) > 1:
            triples.append((oid, "role_largest", "ROLE_MAX_AREA"))
        if o.area == min_area and len(selected) > 1:
            triples.append((oid, "role_smallest", "ROLE_MIN_AREA"))
        if o.is_rect:
            triples.append((oid, "is_shape", "SHAPE_RECT"))
        if o.is_frame:
            triples.append((oid, "is_shape", "SHAPE_FRAME"))
        if o.is_line:
            triples.append((oid, "is_shape", "SHAPE_LINE"))
        if o.is_single_pixel:
            triples.append((oid, "is_shape", "SHAPE_DOT"))
        if o.holes > 0:
            triples.append((oid, "has_holes", f"HOLES_{min(o.holes, 3)}"))
        if o.sym_h and o.sym_v:
            triples.append((oid, "has_sym", "SYM_HV"))
        elif o.sym_h:
            triples.append((oid, "has_sym", "SYM_H"))
        elif o.sym_v:
            triples.append((oid, "has_sym", "SYM_V"))
        if o.touches_border:
            triples.append((oid, "at_boundary", "GRID_BORDER"))
        if color_freq[o.color] == 1 and len(selected) > 1:
            triples.append((oid, "rarity", "UNIQUE_COLOR"))
        if shape_freq[o.d4_shape_hash] == 1 and len(selected) > 1:
            triples.append((oid, "rarity", "UNIQUE_SHAPE"))

    n = len(selected)
    for i in range(n):
        a = selected[i]
        ar0, ac0, ar1, ac1 = a.bbox
        for j in range(i + 1, n):
            b = selected[j]
            br0, bc0, br1, bc1 = b.bbox
            # Containment
            if ar0 <= br0 and ac0 <= bc0 and ar1 >= br1 and ac1 >= bc1:
                triples.append((b.obj_id, "inside", a.obj_id))
            elif br0 <= ar0 and bc0 <= ac0 and br1 >= ar1 and bc1 >= ac1:
                triples.append((a.obj_id, "inside", b.obj_id))
            # Cardinal spatial ordering
            if ar1 < br0:
                triples.append((a.obj_id, "above", b.obj_id))
            elif br1 < ar0:
                triples.append((b.obj_id, "above", a.obj_id))
            if ac1 < bc0:
                triples.append((a.obj_id, "left_of", b.obj_id))
            elif bc1 < ac0:
                triples.append((b.obj_id, "left_of", a.obj_id))
            # Row / col alignment
            if not (ar1 < br0 or br1 < ar0):
                triples.append((a.obj_id, "row_aligned", b.obj_id))
            if not (ac1 < bc0 or bc1 < ac0):
                triples.append((a.obj_id, "col_aligned", b.obj_id))
            # Structural similarity
            if a.d4_shape_hash == b.d4_shape_hash:
                triples.append((a.obj_id, "same_shape", b.obj_id))
            if a.color == b.color and a.color >= 0:
                triples.append((a.obj_id, "same_color", b.obj_id))
            if a.area > b.area:
                triples.append((a.obj_id, "larger_than", b.obj_id))
            elif b.area > a.area:
                triples.append((b.obj_id, "larger_than", a.obj_id))

    return tuple(triples)


@lru_cache(maxsize=2048)
def parse_scene_graph(grid: Grid) -> SceneGraph:
    """Parse an ARC grid into a complete multi-connectivity SceneGraph with LeeArcSSP & BSC HVs."""
    h, w = grid_shape(grid)
    bg = detect_background_color(grid)
    counts = Counter(c for row in grid for c in row)
    color_counts = tuple(counts.most_common())

    objs_4 = extract_connected_objects(grid, bg, connectivity=4, multicolor=False, prefix="o4", compute_hv=True)
    objs_8 = extract_connected_objects(grid, bg, connectivity=8, multicolor=False, prefix="o8", compute_hv=False)
    objs_fg = extract_connected_objects(grid, bg, connectivity=8, multicolor=True, prefix="fg", compute_hv=(len(objs_4) > 24))
    seps = detect_grid_separators(grid, bg)

    # Prefer 4-connected objects for 1-WL if reasonable count, else multicolor fg components
    wl_objs = objs_4 if 0 < len(objs_4) <= 24 else (objs_fg if objs_fg else objs_4)
    triples = build_scene_triples(wl_objs)

    flags: set[str] = set()
    if h == w:
        flags.add("square_grid")
    if all(grid[r] == tuple(reversed(grid[r])) for r in range(h)):
        flags.add("grid_sym_h")
    if all(grid[r] == grid[h - 1 - r] for r in range(h)):
        flags.add("grid_sym_v")
    if seps.uniform_panels:
        flags.add("has_uniform_panels")
    if seps.sep_rows or seps.sep_cols:
        flags.add("has_separators")
    if any(o.holes > 0 for o in objs_4):
        flags.add("has_holes")
    if any(o.is_frame for o in objs_4):
        flags.add("has_frame")
    if len(color_counts) <= 2:
        flags.add("binary_grid")
    if h % 2 == 0:
        flags.add("even_height")
    if w % 2 == 0:
        flags.add("even_width")

    bd = BitSlicedBundle10240()
    bd.add(hv10240_of(f"grid_bg:{bg}"), 1)
    bd.add(hv10240_of(f"grid_ncolors:{min(len(color_counts), 10)}"), 2)
    bd.add(hv10240_of(f"grid_nobjs:{min(len(objs_4), 12)}"), 2)
    for fl in sorted(flags):
        bd.add(hv10240_of(f"grid_flag:{fl}"), 2)
    for o in wl_objs[:16]:
        bd.add(o.hv_10240, 1)
    scene_hv = bd.binary()

    return SceneGraph(
        grid=grid,
        height=h,
        width=w,
        bg_color=bg,
        color_counts=color_counts,
        objects_4=objs_4,
        objects_8=objs_8,
        objects_fg=objs_fg,
        separators=seps,
        triples=triples,
        scene_hv=scene_hv,
        global_flags=frozenset(flags),
    )


def align_scenes_wl(
    src: SceneGraph,
    tgt: SceneGraph,
    *,
    wl_mapper: WeisfeilerLemanAnalogicalMapper = SHARED_WL_MAPPER,
    ssp: LeeArcSSP = SHARED_SSP_2D,
) -> ObjectCorrespondenceResult:
    """Align input-grid objects -> output-grid objects via Mirror 7's 1-WL analogical mapper
    and verify object displacements with 0-drift LeeArcSSP."""
    src_objs = {o.obj_id: o for o in (src.objects_4 if 0 < len(src.objects_4) <= 24 else src.objects_fg)}
    tgt_objs = {o.obj_id: o for o in (tgt.objects_4 if 0 < len(tgt.objects_4) <= 24 else tgt.objects_fg)}

    if not src_objs or not tgt_objs or not src.triples or not tgt.triples:
        return ObjectCorrespondenceResult({}, 0, (), (), 0, True)

    res = wl_mapper.align_and_transfer(
        "input_grid",
        src.triples,
        "output_grid",
        tgt.triples,
    )
    # Filter mapping strictly to real visual object IDs (exclude auxiliary ROLE_*/SHAPE_* nodes)
    obj_map: dict[str, str] = {
        s: t for s, t in res.entity_mapping.items() if s in src_objs and t in tgt_objs
    }

    displacements: list[tuple[str, str, int, int]] = []
    color_changes: list[tuple[int, int]] = []
    preserved_shapes = 0
    zero_drift_ok = True

    for s_id, t_id in sorted(obj_map.items()):
        so = src_objs[s_id]
        to = tgt_objs[t_id]
        dr = to.centroid[0] - so.centroid[0]
        dc = to.centroid[1] - so.centroid[1]
        # Verify 0-drift LeeArcSSP translation equivalence
        shifted = ssp.translate(so.ssp_pos, (dr, dc))
        if shifted.hamming_distance(to.ssp_pos) != 0:
            zero_drift_ok = False
        displacements.append((s_id, t_id, dr, dc))
        if so.color >= 0 and to.color >= 0:
            color_changes.append((so.color, to.color))
        if so.d4_shape_hash == to.d4_shape_hash:
            preserved_shapes += 1

    return ObjectCorrespondenceResult(
        mapping=obj_map,
        structural_match_q16=res.structural_match_q16,
        displacements=tuple(displacements),
        color_changes=tuple(color_changes),
        preserved_shape_count=preserved_shapes,
        ssp_zero_drift_verified=zero_drift_ok,
    )


def profile_arc_task(task: ArcTask) -> tuple[TaskVisualProfile, list[tuple[SceneGraph, SceneGraph]]]:
    """Compute full perception graphs, 1-WL object correspondences, and 10,240-bit task HV."""
    pair_scenes: list[tuple[SceneGraph, SceneGraph]] = []
    correspondences: list[ObjectCorrespondenceResult] = []

    for pair in task.train:
        assert pair.output is not None
        sg_in = parse_scene_graph(pair.input)
        sg_out = parse_scene_graph(pair.output)
        pair_scenes.append((sg_in, sg_out))
        correspondences.append(align_scenes_wl(sg_in, sg_out))

    # Infer size relation
    in_shapes = [(sg_in.height, sg_in.width) for sg_in, _ in pair_scenes]
    out_shapes = [(sg_out.height, sg_out.width) for _, sg_out in pair_scenes]

    same_shape = all(a == b for a, b in zip(in_shapes, out_shapes))
    const_out = len(set(out_shapes)) == 1
    scale_factors: tuple[int, int] | None = None
    div_factors: tuple[int, int] | None = None

    if all(oh % ih == 0 and ow % iw == 0 and (oh > ih or ow > iw) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        ratios = {(oh // ih, ow // iw) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)}
        if len(ratios) == 1:
            scale_factors = next(iter(ratios))

    if all(ih % oh == 0 and iw % ow == 0 and (ih > oh or iw > ow) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        ratios = {(ih // oh, iw // ow) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)}
        if len(ratios) == 1:
            div_factors = next(iter(ratios))

    if same_shape:
        size_rel = "same_shape"
    elif scale_factors is not None or all(
        oh % ih == 0 and ow % iw == 0 and (oh > ih or ow > iw) for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)
    ):
        size_rel = "scale_up"
    elif div_factors is not None:
        size_rel = "scale_down"
    elif all(oh <= ih and ow <= iw for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        size_rel = "crop_smaller"
    elif all(oh >= ih and ow >= iw for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes)):
        size_rel = "expand_larger"
    elif const_out:
        size_rel = "const_out"
    else:
        size_rel = "crop_smaller"

    # Color relation across demos
    in_csets = [{c for c, _ in sg_in.color_counts} for sg_in, _ in pair_scenes]
    out_csets = [{c for c, _ in sg_out.color_counts} for _, sg_out in pair_scenes]
    if all(len(oc) <= 2 for oc in out_csets):
        color_rel = "color_binary"
    elif all(ic == oc for ic, oc in zip(in_csets, out_csets)):
        color_rel = "color_preserved"
    elif all(oc.issubset(ic) for ic, oc in zip(in_csets, out_csets)):
        color_rel = "color_reduced"
    elif all(len(ic) == len(oc) for ic, oc in zip(in_csets, out_csets)):
        color_rel = "color_recolored"
    else:
        color_rel = "color_added"

    # Structural delta flags
    flags: set[str] = {f"size:{size_rel}", f"color:{color_rel}"}
    if all(
        sg_in.separators.uniform_panels and sg_in.separators.sep_color is not None
        for sg_in, _ in pair_scenes
    ):
        flags.add("all_have_uniform_panels")
    if all(
        sg_in.separators.sep_color is not None
        and (sg_in.separators.sep_color != sg_in.bg_color or sg_in.separators.uniform_panels)
        and (sg_in.separators.sep_rows or sg_in.separators.sep_cols)
        for sg_in, _ in pair_scenes
    ):
        flags.add("all_have_separators")
    if all("grid_sym_h" in sg_out.global_flags for _, sg_out in pair_scenes):
        flags.add("out_sym_h")
    if all("grid_sym_v" in sg_out.global_flags for _, sg_out in pair_scenes):
        flags.add("out_sym_v")
    if all(len(sg_in.objects_4) == len(sg_out.objects_4) for sg_in, sg_out in pair_scenes):
        flags.add("obj_count_preserved")
    elif all(len(sg_out.objects_4) < len(sg_in.objects_4) for sg_in, sg_out in pair_scenes):
        flags.add("obj_count_decreased")
    elif all(len(sg_out.objects_4) > len(sg_in.objects_4) for sg_in, sg_out in pair_scenes):
        flags.add("obj_count_increased")

    if all("has_holes" in sg_in.global_flags for sg_in, _ in pair_scenes):
        flags.add("in_has_holes")
    if all("has_holes" not in sg_out.global_flags for _, sg_out in pair_scenes) and "in_has_holes" in flags:
        flags.add("holes_filled")
    if all(
        sum(1 for _, _, dr, dc in corr.displacements if (dr, dc) != (0, 0)) > 0
        for corr in correspondences
    ):
        flags.add("objects_moved")
    if all(
        corr.preserved_shape_count > 0 and corr.preserved_shape_count == len(corr.mapping)
        for corr in correspondences
        if corr.mapping
    ):
        flags.add("shapes_preserved")
    if all(
        sg_in.height == sg_out.width and sg_in.width == sg_out.height and sg_in.height != sg_in.width
        for sg_in, sg_out in pair_scenes
    ):
        flags.add("transposed_dims")
    if const_out:
        flags.add("const_out_shape")

    # Infer dominant spatial hint for Resonator target composite
    if ("all_have_uniform_panels" in flags or "all_have_separators" in flags) and size_rel != "same_shape":
        spatial_hint = "panel_partition"
    elif size_rel == "scale_up":
        spatial_hint = "periodic_tile"
    elif size_rel == "crop_smaller" or size_rel == "scale_down":
        spatial_hint = "object_filter_crop"
    elif "out_sym_h" in flags or "out_sym_v" in flags:
        spatial_hint = "symmetry_complete"
    elif "transposed_dims" in flags:
        spatial_hint = "geometric_d4"
    elif "objects_moved" in flags:
        spatial_hint = "object_motion_gravity"
    elif "holes_filled" in flags or color_rel in ("color_recolored", "color_reduced"):
        spatial_hint = "object_recolor_topo"
    elif "all_have_uniform_panels" in flags:
        spatial_hint = "panel_partition"
    else:
        spatial_hint = "cellular_line_fill"

    # Build 10,240-bit Task Delta HV (bundling bound scene differences + structural flags)
    bd = BitSlicedBundle10240()
    for sg_in, sg_out in pair_scenes:
        diff_hv = bind10240(sg_in.scene_hv, permute10240(sg_out.scene_hv, 13))
        bd.add(diff_hv, 2)
    for fl in sorted(flags):
        bd.add(hv10240_of(f"s20_delta_flag:{fl}"), 3)
    bd.add(RESONATOR_CODEBOOKS["size"][size_rel], 3)
    bd.add(RESONATOR_CODEBOOKS["color"][color_rel], 3)
    bd.add(RESONATOR_CODEBOOKS["spatial"][spatial_hint], 3)
    task_delta_hv = bd.binary()

    # Exact 3-factor bound composite for BitSlicedStochasticResonator factorization
    factor_composite_hv = bind10240(
        bind10240(RESONATOR_CODEBOOKS["size"][size_rel], RESONATOR_CODEBOOKS["color"][color_rel]),
        RESONATOR_CODEBOOKS["spatial"][spatial_hint],
    )

    profile = TaskVisualProfile(
        size_relation=size_rel,
        color_relation=color_rel,
        spatial_hint=spatial_hint,
        scale_factors=scale_factors,
        div_factors=div_factors,
        const_out_shape=out_shapes[0] if const_out else None,
        bg_colors=tuple(sg_in.bg_color for sg_in, _ in pair_scenes),
        correspondences=tuple(correspondences),
        delta_flags=frozenset(flags),
        task_delta_hv=task_delta_hv,
        factor_composite_hv=factor_composite_hv,
    )
    return profile, pair_scenes
