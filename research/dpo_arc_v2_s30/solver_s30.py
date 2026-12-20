"""Stage S30 — Unified Equivariant DPO + S23 Solver (`s30_full = DPO (+) S23`).

Supports all 5 preregistered ablations:
- `s30_full` (DPO + symmetry quotient + lifted library + S23 fallback)
- `dpo_only` (DPO + symmetry quotient + lifted library, no S23 fallback)
- `no_symmetry_quotient` (DPO without D4 x S10 quotient + lifted library + S23 fallback)
- `no_lifted_library` (DPO + symmetry quotient, no lifted library + S23 fallback)
- `s23_baseline` (pure S23 ObjectCentricArcSolver)
"""
from __future__ import annotations

import time
from typing import Sequence

from research.arc_agi_s20.contracts import ArcTask, Grid, TaskPrediction, grid_key, pixel_accuracy
from research.disambiguated_synthesis_arc_s23.lifted_wake_sleep import ArgumentLiftedWakeSleepLibrary
from research.disambiguated_synthesis_arc_s23.object_arc_solver import (
    ObjectArcConfig,
    ObjectCentricArcSolver,
)
from research.dpo_arc_v2_s30.contracts import S30DpoArcConfig, S30Prediction
from research.dpo_arc_v2_s30.delta_alignment import analyze_task_conservation
from research.dpo_arc_v2_s30.dpo_rewrite import DpoCandidate, solve_task_dpo
from research.dpo_arc_v2_s30.lifted_dpo_library import LiftedDpoLibrary


class EquivariantDpoArcSolver:
    """Equivariant 2-WL DPO Causal-Delta Solver fused with S23 (`DPO (+) S23`)."""

    def __init__(
        self,
        config: S30DpoArcConfig | None = None,
        *,
        dpo_library: LiftedDpoLibrary | None = None,
        s23_library: ArgumentLiftedWakeSleepLibrary | None = None,
        s23_cache: dict[tuple[bool, str], TaskPrediction] | None = None,
    ) -> None:
        self.config = config or S30DpoArcConfig()
        self.dpo_library = dpo_library
        self.s23_library = s23_library
        self._s23_cache = s23_cache
        self._s23_solver = ObjectCentricArcSolver(
            config=ObjectArcConfig(
                name="s23_arc_full" if self.config.use_lifted_library else "no_lifted_wake_sleep",
                use_object_subpanel_combinators=True,
                use_lifted_wake_sleep=self.config.use_lifted_library,
            ),
            library=s23_library if self.config.use_lifted_library else None,
        )

    def solve_task(self, task: ArcTask, *, record_for_wake_sleep: bool = False) -> S30Prediction:
        t0 = time.perf_counter()
        cfg = self.config

        dpo_cands: list[DpoCandidate] = []
        laws_tags: tuple[str, ...] = ()
        init_h = 0
        final_h = 0
        v_count = 0

        if cfg.use_dpo:
            train_pairs = [p for p in task.train if p.output is not None]
            precomp = None
            if train_pairs:
                ledgers, laws = analyze_task_conservation(train_pairs, max_vertices=cfg.max_vertices)
                precomp = (ledgers, laws)
                laws_tags = laws.as_tags()
                v_count = max((len(l.hg_in.vertices) for l in ledgers), default=0)
                prio = (
                    self.dpo_library.get_priority_chains(laws.size_relation)
                    if (cfg.use_lifted_library and self.dpo_library is not None)
                    else ()
                )
            else:
                prio = ()
            dpo_cands, laws, init_h, final_h = solve_task_dpo(
                task,
                max_dpo_steps=cfg.max_dpo_steps,
                max_vertices=cfg.max_vertices,
                max_search_ms=cfg.max_search_ms,
                max_beam=cfg.max_dpo_beam,
                use_symmetry_quotient=cfg.use_symmetry_quotient,
                priority_rule_chains=prio,
                precomputed_conservation=precomp,
            )
            if not laws_tags:
                laws_tags = laws.as_tags()

        dpo_solved = len(dpo_cands) > 0
        s23_pred: TaskPrediction | None = None
        s23_fallback_used = False

        # Fuse with S23: run S23 when DPO didn't find >= 2 distinct classes (or during Wake-Sleep)
        need_s23 = cfg.use_s23_fallback and (len(dpo_cands) < 2 or record_for_wake_sleep)
        if need_s23:
            cache_key = (cfg.use_lifted_library, task.task_id)
            if not record_for_wake_sleep and self._s23_cache is not None and cache_key in self._s23_cache:
                s23_pred = self._s23_cache[cache_key]
            else:
                s23_pred = self._s23_solver.solve_task(task, record_for_wake_sleep=record_for_wake_sleep)
                if not record_for_wake_sleep and self._s23_cache is not None:
                    self._s23_cache[cache_key] = s23_pred
            if not dpo_solved and s23_pred.train_exact_1:
                s23_fallback_used = True

        # Merge candidate pool for Pass@1 and Pass@2 (distinct output equivalence classes!)
        # Each entry: (mdl_bits, source, repr_str, outputs, sig, used_macro)
        pool: list[tuple[int, str, str, tuple[Grid | None, ...], tuple[bytes, ...] | None, bool]] = []
        for dc in dpo_cands:
            rstr = " -> ".join(r.short_repr() for r in dc.rules)
            pool.append((dc.mdl_bits, "dpo", rstr, dc.test_outputs, dc.test_sig, dc.used_lifted_macro))

        if s23_pred is not None and s23_pred.train_exact_1:
            sig1 = tuple(grid_key(g) for g in s23_pred.attempt_1 if g is not None)
            pool.append(
                (
                    max(1, s23_pred.program_1_mdl),
                    "s23",
                    s23_pred.program_1_repr,
                    s23_pred.attempt_1,
                    sig1 if len(sig1) == len(task.test) else None,
                    s23_pred.used_macro,
                )
            )
            if s23_pred.train_exact_2 and s23_pred.attempt_2 != s23_pred.attempt_1:
                sig2 = tuple(grid_key(g) for g in s23_pred.attempt_2 if g is not None)
                pool.append(
                    (
                        max(1, s23_pred.program_2_mdl),
                        "s23",
                        s23_pred.program_2_repr,
                        s23_pred.attempt_2,
                        sig2 if len(sig2) == len(task.test) else None,
                        s23_pred.used_macro,
                    )
                )

        pool.sort(key=lambda x: (x[0], 0 if x[1] == "dpo" else 1, x[2]))

        att1: tuple[Grid | None, ...] = tuple(None for _ in task.test)
        att2: tuple[Grid | None, ...] = tuple(None for _ in task.test)
        rep1 = "none"
        rep2 = "none"
        mdl1 = 0
        mdl2 = 0
        used_macro = False
        t_ex1 = False
        t_ex2 = False

        if pool:
            mdl1, _src1, rep1, att1, sig1, m1 = pool[0]
            t_ex1 = True
            used_macro = used_macro or m1
            for cm, _cs, cr, ca, csig, cmac in pool[1:]:
                if csig != sig1:
                    mdl2, rep2, att2 = cm, cr, ca
                    t_ex2 = True
                    used_macro = used_macro or cmac
                    break
            if not t_ex2:
                mdl2, rep2, att2, t_ex2 = mdl1, rep1, att1, True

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

        if record_for_wake_sleep and self.dpo_library is not None and not self.dpo_library.is_frozen and dpo_cands:
            for dc in dpo_cands[:3]:
                gen_ok = has_truth and all(cg == tp.output for cg, tp in zip(dc.test_outputs, task.test) if tp.output is not None)
                self.dpo_library.record_training_solve(task.task_id, dc.rules, laws, gen_ok)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        base = TaskPrediction(
            task_id=task.task_id,
            attempt_1=att1,
            attempt_2=att2,
            program_1_repr=rep1,
            program_2_repr=rep2,
            program_1_mdl=mdl1,
            program_2_mdl=mdl2,
            train_exact_1=t_ex1,
            train_exact_2=t_ex2,
            pass_at_1=pass_at_1,
            pass_at_2=pass_at_2,
            pair_acc_at_1=round(acc_1_sum / max(1, n_test), 4),
            pair_acc_at_2=round(acc_2_sum / max(1, n_test), 4),
            evals_used=(s23_pred.evals_used if s23_pred else 0) + len(dpo_cands),
            eclasses_merged=s23_pred.eclasses_merged if s23_pred else 0,
            used_macro=used_macro,
            elapsed_ms=round(elapsed_ms, 2),
        )
        rules_used = tuple(r.short_repr() for r in dpo_cands[0].rules) if dpo_cands else ()
        return S30Prediction(
            base=base,
            dpo_solved=dpo_solved,
            dpo_rules_used=rules_used,
            dpo_h_delta_initial=init_h,
            dpo_h_delta_final=final_h,
            s23_fallback_used=s23_fallback_used,
            conservation_laws=laws_tags,
            vertex_count=v_count,
        )


__all__ = ["EquivariantDpoArcSolver"]
