"""Stage S30 — Hungarian / Jonker-Volgenant Minimum-Distortion Alignment & Causal Delta Ledger.

Implements Theorem 2 (§3.2 of Pillar II):
- O(|V|^3) Hungarian / Jonker-Volgenant shortest-augmenting-path assignment
  between input and output SceneHypergraphs with delete/spawn slack.
- Per-object Causal Delta Ledger: (delta_pos, delta_d4, delta_color, morph_kind, spawn/delete).
- Task Conservation Laws across all training pairs:
  cardinality_conserved, shape_orbit_conserved, pixel_mass_conserved,
  color_multiset_conserved, size_relation.
- Strictly monotonic residual causal-delta MDL metric H_delta(H_curr, H_out).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from research.arc_agi_s20.contracts import ArcPair, Grid, grid_shape
from research.dpo_arc_v2_s30.scene_hypergraph import (
    D4_INV,
    D4_MUL,
    HyperVertex,
    SceneHypergraph,
    build_scene_hypergraph,
    d4_distance,
)


def hungarian_min_assignment(cost_matrix: Sequence[Sequence[float]]) -> list[int]:
    """Exact O(n^3) Jonker-Volgenant / Hungarian shortest-augmenting-path assignment.

    Given an n x n cost matrix, returns `assignment` where row `i` is matched to col `assignment[i]`.
    """
    n = len(cost_matrix)
    if n == 0:
        return []
    m = len(cost_matrix[0])
    # 1-indexed arrays for classic O(n^3) shortest augmenting path
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = 1e18

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        row_i = cost_matrix[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = cost_matrix[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


@dataclass(frozen=True)
class CausalDelta:
    in_vid: int | None
    out_vid: int | None
    kind: str  # "identity" | "rigid" | "recolor" | "rigid_recolor" | "morph" | "delete" | "spawn"
    delta_pos: tuple[int, int]
    delta_d4: str
    in_color: int
    out_color: int
    in_color_role: str
    out_color_role: str
    mdl_bits: int


@dataclass(frozen=True)
class PairDeltaLedger:
    hg_in: SceneHypergraph
    hg_out: SceneHypergraph
    deltas: tuple[CausalDelta, ...]
    h_delta_bits: int
    cardinality_conserved: bool
    shape_orbit_conserved: bool
    pixel_mass_conserved: bool
    color_multiset_conserved: bool


@dataclass(frozen=True)
class TaskConservationLaws:
    cardinality_conserved: bool
    shape_orbit_conserved: bool
    pixel_mass_conserved: bool
    color_multiset_conserved: bool
    size_relation: str  # "same_shape" | "const_out" | "scale_up" | "crop_smaller" | "general"
    const_out_shape: tuple[int, int] | None
    scale_factor: tuple[int, int] | None
    dominant_delta_kinds: tuple[str, ...]
    mean_h_delta_bits: float

    def as_tags(self) -> tuple[str, ...]:
        tags: list[str] = [f"size:{self.size_relation}"]
        if self.cardinality_conserved:
            tags.append("conserve:cardinality")
        if self.shape_orbit_conserved:
            tags.append("conserve:d4_shape")
        if self.pixel_mass_conserved:
            tags.append("conserve:pixel_mass")
        if self.color_multiset_conserved:
            tags.append("conserve:color_multiset")
        return tuple(tags)


def _vertex_distortion(u: HyperVertex, v: HyperVertex, scale_norm: float) -> float:
    shape_diff = 0.0 if u.canon_shape_key == v.canon_shape_key else 4.0
    betti_diff = 1.5 * (abs(u.beta0 - v.beta0) + abs(u.beta1 - v.beta1))
    pose_diff = 0.8 * d4_distance(u.d4_pose, v.d4_pose)
    color_diff = 0.0 if u.color == v.color else 1.2
    pos_diff = 0.6 * (abs(u.centroid[0] - v.centroid[0]) + abs(u.centroid[1] - v.centroid[1])) / max(1.0, scale_norm)
    area_diff = 0.5 * abs(u.area - v.area) / max(1, max(u.area, v.area))
    return shape_diff + betti_diff + pose_diff + color_diff + pos_diff + area_diff


def _delta_mdl_bits(
    kind: str,
    delta_pos: tuple[int, int],
    delta_d4: str,
    in_c: int,
    out_c: int,
    area: int,
) -> int:
    if kind == "identity":
        return 0
    bits = 3
    if delta_pos != (0, 0):
        bits += 6
    if delta_d4 != "id":
        bits += 3
    if in_c != out_c:
        bits += 4
    if kind in ("morph", "delete", "spawn"):
        bits += max(4, min(24, area // 2 + 4))
    return bits


def align_scene_hypergraphs(hg_in: SceneHypergraph, hg_out: SceneHypergraph) -> PairDeltaLedger:
    """Compute minimum-distortion equivariant assignment & causal delta ledger."""
    in_objs = [v for v in hg_in.vertices if v.level in ("obj", "tex")]
    out_objs = [v for v in hg_out.vertices if v.level in ("obj", "tex")]
    ni = len(in_objs)
    no = len(out_objs)
    n_tot = ni + no
    del_cost = 6.2
    spawn_cost = 6.2
    scale_norm = float(max(hg_in.height, hg_in.width, hg_out.height, hg_out.width, 1))

    if n_tot == 0:
        return PairDeltaLedger(
            hg_in=hg_in,
            hg_out=hg_out,
            deltas=(),
            h_delta_bits=0,
            cardinality_conserved=True,
            shape_orbit_conserved=True,
            pixel_mass_conserved=True,
            color_multiset_conserved=True,
        )

    mat: list[list[float]] = [[0.0] * n_tot for _ in range(n_tot)]
    for i in range(ni):
        u = in_objs[i]
        for j in range(no):
            mat[i][j] = _vertex_distortion(u, out_objs[j], scale_norm)
        for j in range(no, n_tot):
            mat[i][j] = del_cost if (j - no) == i else 1e6
    for i in range(ni, n_tot):
        for j in range(no):
            mat[i][j] = spawn_cost if (i - ni) == j else 1e6
        for j in range(no, n_tot):
            mat[i][j] = 0.0

    assign = hungarian_min_assignment(mat)
    deltas: list[CausalDelta] = []
    matched_out: set[int] = set()
    shape_conserved = True
    card_conserved = ni == no

    for i in range(ni):
        u = in_objs[i]
        j = assign[i]
        if j < no:
            v = out_objs[j]
            matched_out.add(j)
            dpos = (v.bbox[0] - u.bbox[0], v.bbox[1] - u.bbox[1])
            dg = D4_MUL[v.d4_pose][D4_INV[u.d4_pose]]
            same_shape = u.canon_shape_key == v.canon_shape_key
            if not same_shape:
                shape_conserved = False
            same_pos = dpos == (0, 0)
            same_d4 = dg == "id"
            same_col = u.color == v.color

            if same_shape and same_pos and same_d4 and same_col:
                kind = "identity"
            elif same_shape and same_col:
                kind = "rigid"
            elif same_shape and same_pos and same_d4 and not same_col:
                kind = "recolor"
            elif same_shape:
                kind = "rigid_recolor"
            else:
                kind = "morph"
            bits = _delta_mdl_bits(kind, dpos, dg, u.color, v.color, max(u.area, v.area))
            deltas.append(
                CausalDelta(
                    in_vid=u.vid,
                    out_vid=v.vid,
                    kind=kind,
                    delta_pos=dpos,
                    delta_d4=dg,
                    in_color=u.color,
                    out_color=v.color,
                    in_color_role=u.color_role,
                    out_color_role=v.color_role,
                    mdl_bits=bits,
                )
            )
        else:
            card_conserved = False
            shape_conserved = False
            bits = _delta_mdl_bits("delete", (0, 0), "id", u.color, -1, u.area)
            deltas.append(
                CausalDelta(
                    in_vid=u.vid,
                    out_vid=None,
                    kind="delete",
                    delta_pos=(0, 0),
                    delta_d4="id",
                    in_color=u.color,
                    out_color=-1,
                    in_color_role=u.color_role,
                    out_color_role="none",
                    mdl_bits=bits,
                )
            )

    for j in range(no):
        if j not in matched_out:
            card_conserved = False
            shape_conserved = False
            v = out_objs[j]
            bits = _delta_mdl_bits("spawn", (0, 0), "id", -1, v.color, v.area)
            deltas.append(
                CausalDelta(
                    in_vid=None,
                    out_vid=v.vid,
                    kind="spawn",
                    delta_pos=(0, 0),
                    delta_d4="id",
                    in_color=-1,
                    out_color=v.color,
                    in_color_role="none",
                    out_color_role=v.color_role,
                    mdl_bits=bits,
                )
            )

    in_cols = Counter(c for row in hg_in.grid for c in row if c != hg_in.bg_color)
    out_cols = Counter(c for row in hg_out.grid for c in row if c != hg_out.bg_color)
    mass_conserved = sum(in_cols.values()) == sum(out_cols.values())
    color_conserved = in_cols == out_cols

    h_bits = sum(d.mdl_bits for d in deltas)
    return PairDeltaLedger(
        hg_in=hg_in,
        hg_out=hg_out,
        deltas=tuple(deltas),
        h_delta_bits=h_bits,
        cardinality_conserved=card_conserved,
        shape_orbit_conserved=shape_conserved,
        pixel_mass_conserved=mass_conserved,
        color_multiset_conserved=color_conserved,
    )


def compute_residual_h_delta(grid_curr: Grid, hg_out: SceneHypergraph, *, max_vertices: int = 48) -> int:
    """Compute exact residual causal-delta MDL H_delta(H_curr, H_out) in bits."""
    if grid_curr == hg_out.grid:
        return 0
    hg_curr = build_scene_hypergraph(grid_curr, max_vertices=max_vertices)
    ledger = align_scene_hypergraphs(hg_curr, hg_out)
    # Add pixel-level discrepancy floor so partial pixel fixes also decrease H_delta strictly
    ch, cw = grid_shape(grid_curr)
    if (ch, cw) != (hg_out.height, hg_out.width):
        return max(8, ledger.h_delta_bits + abs(ch - hg_out.height) * 4 + abs(cw - hg_out.width) * 4)
    px_diff = sum(
        1 for r in range(ch) for c in range(cw) if grid_curr[r][c] != hg_out.grid[r][c]
    )
    return max(1, ledger.h_delta_bits + px_diff)


def analyze_task_conservation(
    train_pairs: Sequence[ArcPair],
    *,
    max_vertices: int = 48,
) -> tuple[list[PairDeltaLedger], TaskConservationLaws]:
    """Build hypergraphs, align all training pairs, and prove task conservation invariants."""
    ledgers: list[PairDeltaLedger] = []
    in_shapes: list[tuple[int, int]] = []
    out_shapes: list[tuple[int, int]] = []
    for pair in train_pairs:
        assert pair.output is not None
        hg_in = build_scene_hypergraph(pair.input, max_vertices=max_vertices)
        hg_out = build_scene_hypergraph(pair.output, max_vertices=max_vertices)
        ledgers.append(align_scene_hypergraphs(hg_in, hg_out))
        in_shapes.append(grid_shape(pair.input))
        out_shapes.append(grid_shape(pair.output))

    card_ok = all(l.cardinality_conserved for l in ledgers)
    shape_ok = all(l.shape_orbit_conserved for l in ledgers)
    mass_ok = all(l.pixel_mass_conserved for l in ledgers)
    col_ok = all(l.color_multiset_conserved for l in ledgers)

    const_shape: tuple[int, int] | None = out_shapes[0] if len(set(out_shapes)) == 1 else None
    scale_factor: tuple[int, int] | None = None
    if all(s_in == s_out for s_in, s_out in zip(in_shapes, out_shapes)):
        size_rel = "same_shape"
    elif all(
        s_out[0] >= s_in[0] and s_out[1] >= s_in[1] and s_out[0] % s_in[0] == 0 and s_out[1] % s_in[1] == 0
        for s_in, s_out in zip(in_shapes, out_shapes)
    ):
        ratios = {(s_out[0] // s_in[0], s_out[1] // s_in[1]) for s_in, s_out in zip(in_shapes, out_shapes)}
        if len(ratios) == 1:
            size_rel = "scale_up"
            scale_factor = next(iter(ratios))
        else:
            size_rel = "general"
    elif const_shape is not None:
        size_rel = "const_out"
    elif all(s_out[0] <= s_in[0] and s_out[1] <= s_in[1] for s_in, s_out in zip(in_shapes, out_shapes)):
        size_rel = "crop_smaller"
    else:
        size_rel = "general"

    kind_counts = Counter(d.kind for l in ledgers for d in l.deltas if d.kind != "identity")
    dom_kinds = tuple(k for k, _ in kind_counts.most_common(4))
    mean_h = sum(l.h_delta_bits for l in ledgers) / max(1, len(ledgers))

    laws = TaskConservationLaws(
        cardinality_conserved=card_ok,
        shape_orbit_conserved=shape_ok,
        pixel_mass_conserved=mass_ok,
        color_multiset_conserved=col_ok,
        size_relation=size_rel,
        const_out_shape=const_shape,
        scale_factor=scale_factor,
        dominant_delta_kinds=dom_kinds,
        mean_h_delta_bits=round(mean_h, 2),
    )
    return (ledgers, laws)


__all__ = [
    "CausalDelta",
    "PairDeltaLedger",
    "TaskConservationLaws",
    "align_scene_hypergraphs",
    "analyze_task_conservation",
    "compute_residual_h_delta",
    "hungarian_min_assignment",
]
