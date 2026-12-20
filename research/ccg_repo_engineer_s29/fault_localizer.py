"""Spectrum Fault Localization (Ochiai + D*^2) + Interprocedural Dynamic Thin Slicing.

Combines:
  - Ochiai suspiciousness: e_f / sqrt((e_f + n_f) * (e_f + e_p))
  - D*^2 suspiciousness:   e_f^2 / (e_p + n_f)
  - Backward Interprocedural Dynamic Thin Slicing along CCG-Repo Layer-2 SSA Def-Use,
    `call_ret`, `call_arg`, `attr_def_use`, and enclosing control-guard edges intersected
    with Layer-4 failing-test coverage bitsets.
  - Coupled cross-file multi-hunk target pairing along Layer-2 interprocedural paths.
"""
from __future__ import annotations

import ast
from collections import defaultdict, deque
import math
from pathlib import Path
from typing import Sequence

from research.ccg_repo_engineer_s29.ccg_repo_graph import CCGRepoGraph
from research.ccg_repo_engineer_s29.contracts import SuspiciousHunk


def _is_test_file(rel_path: str) -> bool:
    name = Path(rel_path).name
    return name.startswith("test_") or "/tests/" in f"/{rel_path}"


def _enclosing_guard_lines(graph: CCGRepoGraph, rel_path: str, lineno: int) -> list[int]:
    """Return `if`/`elif`/`while` condition lines inside the same function that guard `lineno`."""
    tree = graph.file_asts.get(rel_path)
    if tree is None:
        return []
    guards: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While)):
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            if start < lineno <= end:
                guards.append(start)
    return guards


class FaultLocalizer:
    """Ranks suspicious statements and coupled cross-file hunks using SBFL + Dynamic Thin Slicing."""

    def __init__(self, graph: CCGRepoGraph) -> None:
        self.graph = graph

    def compute_dynamic_thin_slice(self, max_hops: int = 16) -> dict[tuple[str, int], int]:
        """Compute shortest backward interprocedural dynamic thin-slice distance from failing assertions."""
        spectrum = self.graph.spectrum
        dist: dict[tuple[str, int], int] = {}

        failing_records = [r for r in spectrum.records if not r.passed]
        if not failing_records:
            return dist

        for rec in failing_records:
            fail_mask = rec.covered_bitmask
            queue: deque[tuple[str, int, int]] = deque()
            visited_local: dict[tuple[str, int], int] = {}

            def _push(rp: str, ln: int, d: int) -> None:
                if d > max_hops:
                    return
                key = (rp, ln)
                if key in visited_local and visited_local[key] <= d:
                    return
                # Dynamic check: non-test statements MUST have been executed in this failing test
                if not _is_test_file(rp):
                    s_idx = spectrum.stmt_to_idx.get(key)
                    if s_idx is None or not (fail_mask & (1 << s_idx)):
                        return
                visited_local[key] = d
                if key not in dist or d < dist[key]:
                    dist[key] = d
                queue.append((rp, ln, d))

            # Seed 1: Failing assertion line in test file (or deepest repo frame)
            if rec.failure_file and rec.failure_line > 0:
                _push(rec.failure_file, rec.failure_line, 0)

                # Also seed calls directly invoked on the failing assertion line
                for call_name in rec.failure_called_funcs:
                    for fq in self.graph.short_name_to_fqns.get(call_name, ()):
                        sym = self.graph.symbols.get(fq)
                        if sym and not _is_test_file(sym.rel_path):
                            for rln in self.graph.func_return_lines.get(fq) or [sym.end_lineno]:
                                _push(sym.rel_path, rln, 1)

            # BFS backwards along L2 thin-slice edges (SSA def-use, call_ret, attr_def_use, enclosing guards)
            while queue:
                rp, ln, d = queue.popleft()

                # 1. Reverse dataflow edges (`ssa_def_use`, `call_ret`, `attr_def_use`, `call_arg`)
                for edge in self.graph.reverse_edges_by_stmt.get((rp, ln), ()):
                    # Prefer value-producer edges (`ssa_def_use`, `call_ret`, `attr_def_use`, `call_arg`)
                    step = 1 if edge.kind in {"ssa_def_use", "call_ret", "attr_def_use"} else 2
                    _push(edge.src_file, edge.src_line, d + step)

                # 2. Enclosing branch guard (`if`/`while`) inside the same non-test function
                if not _is_test_file(rp):
                    for g_ln in _enclosing_guard_lines(self.graph, rp, ln):
                        _push(rp, g_ln, d + 1)

                    # 3. If we reached a function's `def` header line (via param use), step to its callers
                    ffqn = self.graph.stmt_to_func.get((rp, ln))
                    if ffqn:
                        sym = self.graph.symbols.get(ffqn)
                        if sym and ln == sym.lineno:
                            for edge in self.graph.reverse_edges_by_stmt.get((rp, ln), ()):
                                if edge.kind == "call_arg":
                                    _push(edge.src_file, edge.src_line, d + 1)

        return dist

    def localize(
        self,
        *,
        enable_thin_slicing: bool = True,
        top_k: int = 20,
    ) -> list[SuspiciousHunk]:
        """Rank executable non-test statements by Ochiai + D*^2 (+ dynamic thin slice when enabled)."""
        spectrum = self.graph.spectrum
        total_f = spectrum.total_failed
        total_p = spectrum.total_passed
        if total_f == 0:
            return []

        thin_dist_map = self.compute_dynamic_thin_slice() if enable_thin_slicing else {}

        raw_entries: list[tuple[str, int, str, int, int, int, int, float, float, int, int]] = []
        max_dstar2 = 0.0

        for s_idx, (rel_path, lineno) in enumerate(spectrum.idx_to_stmt):
            if _is_test_file(rel_path):
                continue
            ef = spectrum.stmt_fail_counts.get(s_idx, 0)
            if ef <= 0:
                continue
            ep = spectrum.stmt_pass_counts.get(s_idx, 0)
            nf = max(0, total_f - ef)
            np = max(0, total_p - ep)

            src_line = self.graph.get_source_line(rel_path, lineno)
            stripped = src_line.strip()
            # Skip non-executable/boilerplate lines (`def `, `class `, `import `, empty, comments)
            if (
                not stripped
                or stripped.startswith("#")
                or stripped.startswith(("import ", "from ", "class ", "def ", "async def ", "@"))
            ):
                continue

            denom_ochiai = math.sqrt((ef + nf) * (ef + ep))
            ochiai = (ef / denom_ochiai) if denom_ochiai > 0.0 else 0.0
            dstar2 = (ef * ef) / (ep + nf + 0.05)
            if dstar2 > max_dstar2:
                max_dstar2 = dstar2

            ffqn = self.graph.stmt_to_func.get((rel_path, lineno), rel_path)
            t_dist = thin_dist_map.get((rel_path, lineno), 999)
            raw_entries.append((rel_path, lineno, ffqn, ef, ep, nf, np, ochiai, dstar2, t_dist, s_idx))

        hunks: list[SuspiciousHunk] = []
        has_slice = bool(thin_dist_map)
        for rel_path, lineno, ffqn, ef, ep, nf, np, ochiai, dstar2, t_dist, s_idx in raw_entries:
            dstar2_norm = (dstar2 / max_dstar2) if max_dstar2 > 0.0 else 0.0
            if enable_thin_slicing:
                thin_bonus = (2.0 ** (-min(t_dist, 12))) if t_dist < 999 else 0.0
                combined = 0.40 * ochiai + 0.25 * dstar2_norm + 0.35 * thin_bonus
                # Dynamic thin-slice filter: statements off the backward thin slice from the
                # failing assertion are down-weighted when a non-empty thin slice was found.
                if has_slice and t_dist >= 999:
                    combined *= 0.45
            else:
                combined = 0.60 * ochiai + 0.40 * dstar2_norm

            hunks.append(
                SuspiciousHunk(
                    rel_path=rel_path,
                    func_fqn=ffqn,
                    lineno=lineno,
                    source_line=self.graph.get_source_line(rel_path, lineno),
                    ochiai=round(ochiai, 5),
                    dstar2=round(dstar2, 4),
                    dstar2_norm=round(dstar2_norm, 5),
                    thin_slice_dist=t_dist,
                    combined_score=round(combined, 5),
                    ef=ef,
                    ep=ep,
                    nf=nf,
                    np=np,
                    stmt_index=s_idx,
                )
            )

        # Deterministic tie-breaking: score desc, thin_dist asc, rel_path asc, lineno asc
        hunks.sort(key=lambda h: (-h.combined_score, h.thin_slice_dist, h.rel_path, h.lineno))
        return hunks[:top_k]

    def rank_coupled_hunk_pairs(
        self,
        top_hunks: Sequence[SuspiciousHunk],
        max_pairs: int = 12,
    ) -> list[tuple[SuspiciousHunk, SuspiciousHunk, float]]:
        """Identify coupled cross-file / cross-function 2-hunk repair targets along Layer-2 edges."""
        if len(top_hunks) < 2:
            return []

        # Precompute 2-hop undirected call-graph neighborhood for functions in `top_hunks`
        func_neighbors: dict[str, set[str]] = defaultdict(set)
        for h in top_hunks:
            fq = h.func_fqn
            direct = self.graph.callees_of.get(fq, set()) | self.graph.callers_of.get(fq, set())
            func_neighbors[fq].update(direct)
            for mid in list(direct):
                func_neighbors[fq].update(self.graph.callees_of.get(mid, set()))
                func_neighbors[fq].update(self.graph.callers_of.get(mid, set()))

        def _expr_richness(h: SuspiciousHunk) -> float:
            s = h.source_line.strip()
            if s.startswith(("if ", "elif ", "while ")) or any(
                op in s for op in (" + ", " - ", " * ", " / ", " // ", " < ", " <= ", " > ", " >= ", " and ", " or ", "min(", "max(", "sorted(")
            ):
                return 0.45
            return 0.0

        # Prioritize hunks with actual operators/conditions/returns over bare call-assignments
        ordered_hunks = sorted(
            top_hunks[:14],
            key=lambda h: (-(h.combined_score + _expr_richness(h)), h.rel_path, h.lineno),
        )

        pairs: list[tuple[SuspiciousHunk, SuspiciousHunk, float]] = []
        n = len(ordered_hunks)
        for i in range(n):
            hi = ordered_hunks[i]
            for j in range(i + 1, n):
                hj = ordered_hunks[j]
                # Coupled multi-hunk targets should be in distinct functions (ideally distinct files)
                if hi.func_fqn == hj.func_fqn:
                    continue
                cross_file_bonus = 0.25 if hi.rel_path != hj.rel_path else 0.05
                call_coupled = (hj.func_fqn in func_neighbors.get(hi.func_fqn, set())) or (
                    hi.func_fqn in func_neighbors.get(hj.func_fqn, set())
                )
                coupling_bonus = 0.35 if call_coupled else 0.0
                if not call_coupled and hi.rel_path == hj.rel_path:
                    continue
                score = hi.combined_score + hj.combined_score + cross_file_bonus + coupling_bonus + _expr_richness(hi) + _expr_richness(hj)
                pairs.append((hi, hj, round(score, 5)))

        pairs.sort(key=lambda it: (-it[2], it[0].rel_path, it[0].lineno, it[1].rel_path, it[1].lineno))
        return pairs[:max_pairs]


__all__ = ["FaultLocalizer"]
