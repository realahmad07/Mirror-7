"""Stage S30 — Equivariant 2-WL Double-Pushout (DPO) Graph Rewrite Search.

Implements Theorem 2 (§3.2 of Pillar II):
- DPO rules R_t = (L_t <- K_t -> R_t) where L_t is a 2-WL conjunctive pattern
  selector over HyperVertices/HyperEdges and R_t applies an equivariant causal-delta
  action (kinematics, ray/socket docking, topological hole/symmetry fill,
  relational color rewrite, or D4 cellular step).
- Symmetry Quotienting over D4 x S10 color-role cosets.
- Strictly monotonic residual-MDL H_delta descent for q <= 4 steps.
- 0-pixel-error RDC validation across 100% of training pairs, returning top-2
  distinct test-output equivalence classes for Pass@2.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import time
from typing import Callable, Sequence

from research.arc_agi_s20.contracts import ArcTask, Grid, grid_key, grid_shape, to_grid
from research.dpo_arc_v2_s30.delta_alignment import (
    PairDeltaLedger,
    TaskConservationLaws,
    analyze_task_conservation,
    compute_residual_h_delta,
)
from research.dpo_arc_v2_s30.scene_hypergraph import (
    D4_ELEMENTS,
    HyperVertex,
    SceneHypergraph,
    apply_d4_grid,
    build_scene_hypergraph,
)

# ---------------------------------------------------------------------------
# 2-WL Conjunctive Pattern Selectors (L_t)
# ---------------------------------------------------------------------------

WL2_SELECTORS: tuple[str, ...] = (
    "all_fg",
    "largest_area",
    "smallest_area",
    "has_hole",
    "no_hole",
    "is_rect",
    "not_rect",
    "is_frame",
    "is_line",
    "is_marker_dot",
    "non_dot",
    "touches_border",
    "interior_only",
    "wl2_unique_role",
    "wl2_repeated_role",
    "color_role:most_fg",
    "color_role:least_fg",
    "color_role:second_fg",
    "color_role:unique_color",
    "has_d4_congruent",
    "has_complement_socket",
)


def match_wl2_pattern(hg: SceneHypergraph, pattern: str) -> list[HyperVertex]:
    """Evaluate a 2-WL conjunctive pattern selector L_t on SceneHypergraph."""
    objs = [v for v in hg.vertices if v.level in ("obj", "tex")]
    if not objs:
        return []
    if pattern == "all_fg":
        return objs
    if pattern == "largest_area":
        mx = max(v.area for v in objs)
        return [v for v in objs if v.area == mx]
    if pattern == "smallest_area":
        mn = min(v.area for v in objs)
        return [v for v in objs if v.area == mn]
    if pattern == "has_hole":
        return [v for v in objs if v.beta1 > 0]
    if pattern == "no_hole":
        return [v for v in objs if v.beta1 == 0]
    if pattern == "is_rect":
        return [v for v in objs if v.is_rect]
    if pattern == "not_rect":
        return [v for v in objs if not v.is_rect]
    if pattern == "is_frame":
        return [v for v in objs if v.is_frame]
    if pattern == "is_line":
        return [v for v in objs if v.is_line]
    if pattern == "is_marker_dot":
        return [v for v in objs if v.area == 1]
    if pattern == "non_dot":
        return [v for v in objs if v.area >= 2]
    if pattern == "touches_border":
        return [v for v in objs if v.touches_border]
    if pattern == "interior_only":
        return [v for v in objs if not v.touches_border]
    if pattern == "wl2_unique_role":
        rc = Counter(v.wl2_role for v in objs)
        return [v for v in objs if rc[v.wl2_role] == 1]
    if pattern == "wl2_repeated_role":
        rc = Counter(v.wl2_role for v in objs)
        return [v for v in objs if rc[v.wl2_role] > 1]
    if pattern.startswith("color_role:"):
        target_role = pattern.split(":", 1)[1]
        if target_role == "unique_color":
            cc = Counter(v.color for v in objs if v.color >= 0)
            return [v for v in objs if v.color >= 0 and cc[v.color] == 1]
        return [v for v in objs if v.color_role == target_role]
    if pattern == "has_d4_congruent":
        con_ids = {e.src for e in hg.edges if e.rel == "d4_congruent"}
        return [v for v in objs if v.vid in con_ids]
    if pattern == "has_complement_socket":
        sock_ids = {e.src for e in hg.edges if e.rel == "complement_socket"}
        return [v for v in objs if v.vid in sock_ids]
    return []


# ---------------------------------------------------------------------------
# DPO Rule Specification & Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DpoRule:
    """An equivariant Double-Pushout rewrite rule R = (L <- K -> R)."""

    pattern: str
    action: str
    param: str = ""
    mdl_bits: int = 8

    def short_repr(self) -> str:
        return f"DPO({self.pattern} -> {self.action}:{self.param})" if self.param else f"DPO({self.pattern} -> {self.action})"


@dataclass(frozen=True)
class DpoCandidate:
    rules: tuple[DpoRule, ...]
    mdl_bits: int
    test_outputs: tuple[Grid, ...]
    test_sig: tuple[bytes, ...]
    used_lifted_macro: bool = False


def _resolve_color_param(hg: SceneHypergraph, param: str, fallback_color: int = 1) -> int:
    if param.startswith("const:"):
        return int(param.split(":", 1)[1])
    if param in hg.role_to_color:
        return hg.role_to_color[param]
    if param == "bg":
        return hg.bg_color
    return fallback_color


def _paint_objects(
    h: int,
    w: int,
    bg: int,
    objs: Sequence[tuple[int, int, tuple[tuple[int, int, int], ...]]],
) -> Grid:
    canvas = [[bg] * w for _ in range(h)]
    for dr, dc, pcols in objs:
        for r, c, col in pcols:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and col != bg:
                canvas[nr][nc] = col
    return to_grid(canvas)


def apply_dpo_rule(grid: Grid, rule: DpoRule, *, max_vertices: int = 48) -> Grid | None:
    """Execute a single DPO rewrite rule on `grid`."""
    h, w = grid_shape(grid)
    if h == 0 or w == 0:
        return None
    action = rule.action
    param = rule.param

    # Global D4 transforms
    if action == "global_d4":
        return apply_d4_grid(grid, param)

    # Global D4-equivariant 3x3 cellular rules
    if action == "d4_cellular":
        hg = build_scene_hypergraph(grid, max_vertices=max_vertices)
        bg = hg.bg_color
        out = [list(row) for row in grid]
        fg_cols = [c for row in grid for c in row if c != bg]
        dom_fg = Counter(fg_cols).most_common(1)[0][0] if fg_cols else 1
        for r in range(h):
            for c in range(w):
                nbrs = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        nbrs.append(grid[nr][nc])
                fg_nbrs = [v for v in nbrs if v != bg]
                if param == "fill_3_nbrs" and grid[r][c] == bg and len(fg_nbrs) >= 3:
                    out[r][c] = Counter(fg_nbrs).most_common(1)[0][0]
                elif param == "fill_4_nbrs" and grid[r][c] == bg and len(fg_nbrs) == 4:
                    out[r][c] = Counter(fg_nbrs).most_common(1)[0][0]
                elif param == "hollow_4_nbrs" and grid[r][c] != bg and len(fg_nbrs) == 4:
                    out[r][c] = bg
                elif param == "outline_bg" and grid[r][c] == bg and any(v != bg for v in nbrs):
                    out[r][c] = dom_fg
        return to_grid(out)

    hg = build_scene_hypergraph(grid, max_vertices=max_vertices)
    bg = hg.bg_color
    all_objs = [v for v in hg.vertices if v.level in ("obj", "tex")]
    matched = match_wl2_pattern(hg, rule.pattern)
    if not matched:
        return None
    matched_ids = {v.vid for v in matched}

    if action == "crop_to_matched":
        if len(matched) == 1:
            return matched[0].subgrid
        r0 = min(v.bbox[0] for v in matched)
        c0 = min(v.bbox[1] for v in matched)
        r1 = max(v.bbox[2] for v in matched)
        c1 = max(v.bbox[3] for v in matched)
        return to_grid([grid[r][c0 : c1 + 1] for r in range(r0, r1 + 1)])

    if action == "delete_matched":
        out = [list(row) for row in grid]
        for v in matched:
            for r, c in v.pixels:
                out[r][c] = bg
        return to_grid(out)

    if action == "recolor_matched":
        out = [list(row) for row in grid]
        if param == "swap_most_least":
            c_most = hg.role_to_color.get("most_fg", -1)
            c_least = hg.role_to_color.get("least_fg", -1)
            if c_most < 0 or c_least < 0:
                return None
            for v in matched:
                for r, c in v.pixels:
                    if out[r][c] == c_most:
                        out[r][c] = c_least
                    elif out[r][c] == c_least:
                        out[r][c] = c_most
            return to_grid(out)
        if param == "from_touches_marker":
            adj_map: dict[int, list[int]] = {}
            for e in hg.edges:
                if e.rel in ("touches_4", "touches_8"):
                    adj_map.setdefault(e.src, []).append(e.dst)
            v_by_id = {v.vid: v for v in hg.vertices}
            for v in matched:
                nbr_cols = [
                    v_by_id[nid].color
                    for nid in adj_map.get(v.vid, ())
                    if nid in v_by_id and v_by_id[nid].color >= 0 and v_by_id[nid].vid not in matched_ids
                ]
                if nbr_cols:
                    new_c = Counter(nbr_cols).most_common(1)[0][0]
                    for r, c in v.pixels:
                        out[r][c] = new_c
            return to_grid(out)
        target_c = _resolve_color_param(hg, param)
        for v in matched:
            for r, c in v.pixels:
                out[r][c] = target_c
        return to_grid(out)

    if action == "fill_enclosed_holes":
        out = [list(row) for row in grid]
        # Find part-level holes inside matched objects
        inside_parts = {
            e.src
            for e in hg.edges
            if e.rel == "inside" and e.dst in matched_ids
        }
        parts = [v for v in hg.vertices if v.level == "part" and v.vid in inside_parts]
        if not parts:
            return None
        for p in parts:
            if param == "parent_color":
                parents = [v for v in matched if p.bbox[0] >= v.bbox[0] and p.bbox[2] <= v.bbox[2] and p.bbox[1] >= v.bbox[1] and p.bbox[3] <= v.bbox[3]]
                fill_c = parents[0].color if parents and parents[0].color >= 0 else hg.role_to_color.get("most_fg", 1)
            else:
                fill_c = _resolve_color_param(hg, param)
            for r, c in p.pixels:
                out[r][c] = fill_c
        return to_grid(out)

    if action == "hollow_interior":
        out = [list(row) for row in grid]
        for v in matched:
            pset = set(v.pixels)
            for r, c in v.pixels:
                if all((r + dr, c + dc) in pset for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                    out[r][c] = bg
        return to_grid(out)

    if action == "translate_const":
        dr_s, dc_s = param.split(",", 1)
        dr, dc = int(dr_s), int(dc_s)
        placed = []
        for v in all_objs:
            if v.vid in matched_ids:
                placed.append((dr, dc, v.pixel_colors))
            else:
                placed.append((0, 0, v.pixel_colors))
        return _paint_objects(h, w, bg, placed)

    if action == "slide_until_obstacle":
        dirs = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
        if param not in dirs:
            return None
        dr, dc = dirs[param]
        static_px = {p for v in all_objs if v.vid not in matched_ids for p in v.pixels}
        placed = [(0, 0, v.pixel_colors) for v in all_objs if v.vid not in matched_ids]
        # Order movers in direction of motion so they stack cleanly
        movers = sorted(
            matched,
            key=lambda v: -(v.centroid[0] * dr + v.centroid[1] * dc),
        )
        occupied = set(static_px)
        for v in movers:
            steps = 0
            while True:
                nxt = [(r + (steps + 1) * dr, c + (steps + 1) * dc) for r, c in v.pixels]
                if all(0 <= nr < h and 0 <= nc < w and (nr, nc) not in occupied for nr, nc in nxt):
                    steps += 1
                else:
                    break
            for r, c in v.pixels:
                occupied.add((r + steps * dr, c + steps * dc))
            placed.append((steps * dr, steps * dc, v.pixel_colors))
        return _paint_objects(h, w, bg, placed)

    if action == "d4_local":
        out = [list(row) for row in grid]
        for v in matched:
            for r, c in v.pixels:
                out[r][c] = bg
        for v in matched:
            tsub = apply_d4_grid(v.subgrid, param)
            r0, c0, _, _ = v.bbox
            th, tw = grid_shape(tsub)
            for dr in range(th):
                for dc in range(tw):
                    if tsub[dr][dc] != bg and 0 <= r0 + dr < h and 0 <= c0 + dc < w:
                        out[r0 + dr][c0 + dc] = tsub[dr][dc]
        return to_grid(out)

    if action == "complete_local_sym":
        out = [list(row) for row in grid]
        for v in matched:
            r0, c0, r1, c1 = v.bbox
            sh, sw = r1 - r0 + 1, c1 - c0 + 1
            sub = v.subgrid
            for dr in range(sh):
                for dc in range(sw):
                    if out[r0 + dr][c0 + dc] == bg:
                        if param in ("h", "hv") and sub[dr][sw - 1 - dc] != bg:
                            out[r0 + dr][c0 + dc] = sub[dr][sw - 1 - dc]
                        elif param in ("v", "hv") and sub[sh - 1 - dr][dc] != bg:
                            out[r0 + dr][c0 + dc] = sub[sh - 1 - dr][dc]
                        elif param in ("hv", "rot180") and sub[sh - 1 - dr][sw - 1 - dc] != bg:
                            out[r0 + dr][c0 + dc] = sub[sh - 1 - dr][sw - 1 - dc]
        return to_grid(out)

    if action == "connect_aligned_pairs":
        axis, col_spec = param.split(":", 1)
        out = [list(row) for row in grid]
        fill_c = _resolve_color_param(hg, col_spec)
        target_rel = f"ray_los_{axis}"
        for e in hg.edges:
            if e.src < e.dst and e.src in matched_ids and e.dst in matched_ids and e.rel == target_rel and e.clear:
                u = hg.vertices[e.src]
                v = hg.vertices[e.dst]
                if axis == "row":
                    r_mid = (max(u.bbox[0], v.bbox[0]) + min(u.bbox[2], v.bbox[2])) // 2
                    c_start = min(u.bbox[3], v.bbox[3]) + 1
                    c_end = max(u.bbox[1], v.bbox[1])
                    for c in range(c_start, c_end):
                        if out[r_mid][c] == bg:
                            out[r_mid][c] = fill_c if col_spec != "src_color" else (u.color if u.color >= 0 else fill_c)
                elif axis == "col":
                    c_mid = (max(u.bbox[1], v.bbox[1]) + min(u.bbox[3], v.bbox[3])) // 2
                    r_start = min(u.bbox[2], v.bbox[2]) + 1
                    r_end = max(u.bbox[0], v.bbox[0])
                    for r in range(r_start, r_end):
                        if out[r][c_mid] == bg:
                            out[r][c_mid] = fill_c if col_spec != "src_color" else (u.color if u.color >= 0 else fill_c)
                elif axis == "diag":
                    dr = v.centroid[0] - u.centroid[0]
                    dc = v.centroid[1] - u.centroid[1]
                    sr = 1 if dr > 0 else -1
                    sc = 1 if dc > 0 else -1
                    for k in range(1, abs(dr)):
                        nr, nc = u.centroid[0] + k * sr, u.centroid[1] + k * sc
                        if out[nr][nc] == bg:
                            out[nr][nc] = fill_c if col_spec != "src_color" else (u.color if u.color >= 0 else fill_c)
        return to_grid(out)

    if action == "dock_complement_socket":
        out = [list(row) for row in grid]
        v_by_id = {v.vid: v for v in hg.vertices}
        moved = False
        for e in hg.edges:
            if e.rel == "complement_socket" and e.src in matched_ids:
                u = v_by_id[e.src]
                sock = v_by_id[e.dst]
                tsub = apply_d4_grid(u.subgrid, e.param)
                th, tw = grid_shape(tsub)
                sr0, sc0, sr1, sc1 = sock.bbox
                if th == sr1 - sr0 + 1 and tw == sc1 - sc0 + 1:
                    for r, c in u.pixels:
                        out[r][c] = bg
                    for dr in range(th):
                        for dc in range(tw):
                            if tsub[dr][dc] != bg and out[sr0 + dr][sc0 + dc] == bg:
                                out[sr0 + dr][sc0 + dc] = tsub[dr][dc]
                    moved = True
        return to_grid(out) if moved else None

    return None


# ---------------------------------------------------------------------------
# Equivariant Candidate Rule Proposal & Monotonic H_delta Search
# ---------------------------------------------------------------------------


def propose_dpo_rules_from_ledger(
    ledgers: Sequence[PairDeltaLedger],
    laws: TaskConservationLaws,
    *,
    use_symmetry_quotient: bool = True,
) -> list[DpoRule]:
    """Generate candidate DPO rules quotiented by D4 x S10 and causal-delta ledger."""
    rules: list[DpoRule] = []
    seen: set[DpoRule] = set()

    def _add(r: DpoRule) -> None:
        if r not in seen:
            seen.add(r)
            rules.append(r)

    if use_symmetry_quotient:
        # 1. Rules directly induced by CausalDelta ledger
        pos_deltas = Counter(d.delta_pos for l in ledgers for d in l.deltas if d.kind in ("rigid", "rigid_recolor") and d.delta_pos != (0, 0))
        for (dr, dc), _ in pos_deltas.most_common(4):
            for pat in ("all_fg", "largest_area", "smallest_area", "wl2_unique_role", "color_role:least_fg", "color_role:most_fg"):
                _add(DpoRule(pat, "translate_const", f"{dr},{dc}", mdl_bits=9))

        d4_deltas = Counter(d.delta_d4 for l in ledgers for d in l.deltas if d.delta_d4 != "id")
        for dg, _ in d4_deltas.most_common(4):
            _add(DpoRule("all_fg", "global_d4", dg, mdl_bits=5))
            for pat in ("all_fg", "largest_area", "smallest_area", "wl2_unique_role"):
                _add(DpoRule(pat, "d4_local", dg, mdl_bits=8))

        # 2. Relational color rewrites from S10 color roles
        out_roles = Counter(d.out_color_role for l in ledgers for d in l.deltas if d.kind in ("recolor", "rigid_recolor") and d.out_color_role != "none")
        for role, _ in out_roles.most_common(3):
            for pat in ("all_fg", "largest_area", "smallest_area", "has_hole", "is_rect", "is_marker_dot", "wl2_unique_role", "color_role:least_fg"):
                _add(DpoRule(pat, "recolor_matched", role, mdl_bits=8))
        _add(DpoRule("all_fg", "recolor_matched", "swap_most_least", mdl_bits=7))
        _add(DpoRule("non_dot", "recolor_matched", "from_touches_marker", mdl_bits=9))

        # 3. Structural / topological / projective rules
        if laws.size_relation in ("crop_smaller", "const_out"):
            for pat in ("largest_area", "smallest_area", "has_hole", "wl2_unique_role", "color_role:unique_color", "color_role:least_fg", "is_frame"):
                _add(DpoRule(pat, "crop_to_matched", "", mdl_bits=7))

        for dname in ("down", "up", "left", "right"):
            for pat in ("all_fg", "smallest_area", "is_marker_dot", "non_dot"):
                _add(DpoRule(pat, "slide_until_obstacle", dname, mdl_bits=9))

        for fill_law in ("parent_color", "most_fg", "least_fg", "second_fg"):
            _add(DpoRule("has_hole", "fill_enclosed_holes", fill_law, mdl_bits=8))
            _add(DpoRule("all_fg", "fill_enclosed_holes", fill_law, mdl_bits=8))

        for pat in ("all_fg", "largest_area", "is_rect"):
            _add(DpoRule(pat, "hollow_interior", "", mdl_bits=7))

        for sym_m in ("h", "v", "hv", "rot180"):
            _add(DpoRule("all_fg", "complete_local_sym", sym_m, mdl_bits=8))

        for pat in ("is_marker_dot", "smallest_area", "touches_border", "no_hole"):
            _add(DpoRule(pat, "delete_matched", "", mdl_bits=7))

        for axis in ("row", "col", "diag"):
            for col_law in ("src_color", "most_fg", "least_fg"):
                for pat in ("all_fg", "is_marker_dot", "wl2_repeated_role"):
                    _add(DpoRule(pat, "connect_aligned_pairs", f"{axis}:{col_law}", mdl_bits=9))

        _add(DpoRule("has_complement_socket", "dock_complement_socket", "", mdl_bits=9))

        for cell_p in ("fill_3_nbrs", "fill_4_nbrs", "hollow_4_nbrs", "outline_bg"):
            _add(DpoRule("all_fg", "d4_cellular", cell_p, mdl_bits=8))
    else:
        # Unquotiented concrete enumeration (ablation: no D4 x S10 quotienting)
        for g in D4_ELEMENTS[1:]:
            _add(DpoRule("all_fg", "global_d4", g, mdl_bits=8))
        for dname in ("down", "up", "left", "right"):
            _add(DpoRule("all_fg", "slide_until_obstacle", dname, mdl_bits=10))
        for col in range(1, 10):
            for pat in ("all_fg", "largest_area", "smallest_area", "has_hole"):
                _add(DpoRule(pat, "recolor_matched", f"const:{col}", mdl_bits=10))
                _add(DpoRule(pat, "fill_enclosed_holes", f"const:{col}", mdl_bits=10))
        for cell_p in ("fill_3_nbrs", "fill_4_nbrs", "hollow_4_nbrs"):
            _add(DpoRule("all_fg", "d4_cellular", cell_p, mdl_bits=10))
        for pat in ("largest_area", "smallest_area"):
            _add(DpoRule(pat, "crop_to_matched", "", mdl_bits=9))
            _add(DpoRule(pat, "delete_matched", "", mdl_bits=9))

    return rules


def solve_task_dpo(
    task: ArcTask,
    *,
    max_dpo_steps: int = 4,
    max_vertices: int = 48,
    max_search_ms: float = 250.0,
    max_beam: int = 12,
    use_symmetry_quotient: bool = True,
    priority_rule_chains: Sequence[tuple[DpoRule, ...]] = (),
    precomputed_conservation: tuple[list[PairDeltaLedger], TaskConservationLaws] | None = None,
) -> tuple[list[DpoCandidate], TaskConservationLaws, int, int]:
    """Run strictly monotonic H_delta DPO rewrite search on `task`."""
    t0 = time.perf_counter()
    train_pairs = [p for p in task.train if p.output is not None]
    if not train_pairs:
        return ([], TaskConservationLaws(False, False, False, False, "general", None, None, (), 0.0), 0, 0)

    if precomputed_conservation is not None:
        ledgers, laws = precomputed_conservation
    else:
        ledgers, laws = analyze_task_conservation(train_pairs, max_vertices=max_vertices)
    out_hgs = [l.hg_out for l in ledgers]
    init_h = sum(l.h_delta_bits for l in ledgers)

    candidates: list[DpoCandidate] = []
    seen_test_sigs: set[tuple[bytes, ...]] = set()
    best_h_final = init_h

    def _eval_chain(chain: Sequence[DpoRule]) -> tuple[list[Grid], int] | None:
        cur_grids = [p.input for p in train_pairs]
        for rule in chain:
            nxt_grids: list[Grid] = []
            for g in cur_grids:
                res = apply_dpo_rule(g, rule, max_vertices=max_vertices)
                if res is None:
                    return None
                nxt_grids.append(res)
            cur_grids = nxt_grids
        h_tot = sum(compute_residual_h_delta(cg, ohg, max_vertices=max_vertices) for cg, ohg in zip(cur_grids, out_hgs))
        return (cur_grids, h_tot)

    def _record_solved(chain: Sequence[DpoRule], used_macro: bool = False) -> None:
        test_outs: list[Grid] = []
        for tp in task.test:
            cur = tp.input
            for rule in chain:
                nxt = apply_dpo_rule(cur, rule, max_vertices=max_vertices)
                if nxt is None:
                    return
                cur = nxt
            test_outs.append(cur)
        sig = tuple(grid_key(g) for g in test_outs)
        if sig in seen_test_sigs:
            return
        seen_test_sigs.add(sig)
        mdl = sum(r.mdl_bits for r in chain) + (0 if used_macro else 2)
        candidates.append(
            DpoCandidate(
                rules=tuple(chain),
                mdl_bits=mdl,
                test_outputs=tuple(test_outs),
                test_sig=sig,
                used_lifted_macro=used_macro,
            )
        )

    # 1. Try priority Wake-Sleep lifted DPO rule chains first
    for chain in priority_rule_chains:
        if (time.perf_counter() - t0) * 1000.0 > max_search_ms:
            break
        ev = _eval_chain(chain)
        if ev is not None:
            _, h_tot = ev
            if h_tot < best_h_final:
                best_h_final = h_tot
            if h_tot == 0:
                _record_solved(chain, used_macro=True)

    # 2. Monotonic H_delta Beam Search up to q <= max_dpo_steps
    proposed = propose_dpo_rules_from_ledger(ledgers, laws, use_symmetry_quotient=use_symmetry_quotient)
    # Beam state: (h_delta, mdl, train_grids, rule_chain)
    beam: list[tuple[int, int, tuple[Grid, ...], tuple[DpoRule, ...]]] = [
        (init_h, 0, tuple(p.input for p in train_pairs), ())
    ]
    visited_train_sigs: set[tuple[bytes, ...]] = {tuple(grid_key(p.input) for p in train_pairs)}

    for _step in range(max_dpo_steps):
        if (time.perf_counter() - t0) * 1000.0 > max_search_ms or not beam:
            break
        next_beam: list[tuple[int, int, tuple[Grid, ...], tuple[DpoRule, ...]]] = []
        for cur_h, cur_mdl, cur_grids, cur_chain in beam:
            if cur_h == 0:
                continue
            for rule in proposed:
                if (time.perf_counter() - t0) * 1000.0 > max_search_ms:
                    break
                nxt_list: list[Grid] = []
                ok = True
                for g in cur_grids:
                    res = apply_dpo_rule(g, rule, max_vertices=max_vertices)
                    if res is None:
                        ok = False
                        break
                    nxt_list.append(res)
                if not ok:
                    continue
                nxt_grids = tuple(nxt_list)
                tsig = tuple(grid_key(g) for g in nxt_grids)
                if tsig in visited_train_sigs:
                    continue
                # Fast exact-match shortcut before full hypergraph H_delta
                if all(cg == p.output for cg, p in zip(nxt_grids, train_pairs)):
                    h_new = 0
                else:
                    h_new = sum(
                        compute_residual_h_delta(cg, ohg, max_vertices=max_vertices)
                        for cg, ohg in zip(nxt_grids, out_hgs)
                    )
                # Strictly monotonic H_delta descent!
                if h_new >= cur_h:
                    continue
                visited_train_sigs.add(tsig)
                if h_new < best_h_final:
                    best_h_final = h_new
                new_chain = cur_chain + (rule,)
                new_mdl = cur_mdl + rule.mdl_bits
                if h_new == 0:
                    _record_solved(new_chain, used_macro=False)
                else:
                    next_beam.append((h_new, new_mdl, nxt_grids, new_chain))
        next_beam.sort(key=lambda x: (x[0], x[1]))
        beam = next_beam[:max_beam]

    candidates.sort(key=lambda c: (c.mdl_bits, len(c.rules), tuple(r.short_repr() for r in c.rules)))
    return (candidates, laws, init_h, best_h_final)


__all__ = [
    "DpoCandidate",
    "DpoRule",
    "WL2_SELECTORS",
    "apply_dpo_rule",
    "match_wl2_pattern",
    "propose_dpo_rules_from_ledger",
    "solve_task_dpo",
]
