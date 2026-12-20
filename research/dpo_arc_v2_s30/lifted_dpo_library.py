"""Stage S30 — Wake-Sleep LiftedDpoRule Library (Train-Only, Frozen Before Eval).

Implements §3.2(3) of Pillar II:
- Lifts solved training DPO rule chains into `LiftedDpoRule` schemas over
  (2-WL pattern, action schema, D4/color-role variable).
- Compresses recurring DPO pipelines via greedy Shannon MDL bit-gain strictly
  on the 400 ARC-AGI-1 training tasks (`after_mdl_bits < before_mdl_bits`).
- Records empirical train-split generalization precision (`train_demos -> train_test`).
- Permanently locks (`freeze()`) before any zero-shot evaluation task is seen.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from research.dpo_arc_v2_s30.delta_alignment import TaskConservationLaws
from research.dpo_arc_v2_s30.dpo_rewrite import DpoRule


@dataclass(frozen=True)
class LiftedDpoRule:
    """A Wake-Sleep induced lifted DPO rule chain."""

    name: str
    rules: tuple[DpoRule, ...]
    size_relation: str
    support_count: int
    mdl_gain_bits: int
    train_gen_precision: float


class LiftedDpoLibrary:
    """Train-only Wake-Sleep library of `LiftedDpoRule`s, frozen before eval."""

    def __init__(self) -> None:
        self._frozen: bool = False
        self.macros: list[LiftedDpoRule] = []
        self._records: list[tuple[str, tuple[DpoRule, ...], str, bool]] = []
        self.before_mdl_bits: int = 0
        self.after_mdl_bits: int = 0
        self.compression_ratio: float = 1.0

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        """Permanently lock the library prior to zero-shot evaluation."""
        self._frozen = True

    def _guard_mutable(self) -> None:
        if self._frozen:
            raise RuntimeError("LiftedDpoLibrary is frozen: zero eval updates allowed!")

    def record_training_solve(
        self,
        task_id: str,
        rules: tuple[DpoRule, ...],
        laws: TaskConservationLaws,
        generalized_on_train_test: bool,
    ) -> None:
        """Record a 0-train-error DPO solve strictly from the 400-task training split."""
        self._guard_mutable()
        if not rules:
            return
        self._records.append((task_id, rules, laws.size_relation, generalized_on_train_test))

    def sleep_compress(self, *, max_macros: int = 24, min_support: int = 2) -> dict[str, Any]:
        """Induce `LiftedDpoRule`s by greedy Shannon MDL compression gain."""
        self._guard_mutable()
        if not self._records:
            self.before_mdl_bits = 0
            self.after_mdl_bits = 0
            self.compression_ratio = 1.0
            return {
                "recorded_solves": 0,
                "invented_lifted_dpo_rules": 0,
                "before_mdl_bits": 0,
                "after_mdl_bits": 0,
                "compression_ratio": 1.0,
            }

        before_bits = sum(sum(r.mdl_bits for r in rec[1]) for rec in self._records)
        by_chain: dict[tuple[DpoRule, ...], list[int]] = defaultdict(list)
        for idx, (_tid, chain, _srel, _gok) in enumerate(self._records):
            by_chain[chain].append(idx)

        candidates: list[tuple[int, tuple[DpoRule, ...], list[int]]] = []
        for chain, idxs in by_chain.items():
            distinct_tids = {self._records[i][0] for i in idxs}
            if len(distinct_tids) < min_support:
                continue
            raw_sum = sum(sum(r.mdl_bits for r in self._records[i][1]) for i in idxs)
            def_bits = max(6, sum(r.mdl_bits for r in chain) - 1)
            call_cost = 4
            after_sum = def_bits + len(idxs) * call_cost
            gain = raw_sum - after_sum
            if gain > 0:
                candidates.append((gain, chain, idxs))

        candidates.sort(key=lambda x: (-x[0], -len(x[2]), repr(x[1])))
        self.macros = []
        used_indices: set[int] = set()
        total_saved = 0

        for idx_m, (gain, chain, idxs) in enumerate(candidates):
            if len(self.macros) >= max_macros:
                break
            fresh = [i for i in idxs if i not in used_indices]
            if len(fresh) < min_support:
                continue
            used_indices.update(fresh)
            total_saved += gain
            srel = Counter(self._records[i][2] for i in fresh).most_common(1)[0][0]
            gen_hits = sum(1 for i in fresh if self._records[i][3])
            gen_prec = round((gen_hits + 0.5) / (len(fresh) + 1.0), 4)
            self.macros.append(
                LiftedDpoRule(
                    name=f"lifted_dpo_{idx_m + 1:02d}",
                    rules=chain,
                    size_relation=srel,
                    support_count=len({self._records[i][0] for i in fresh}),
                    mdl_gain_bits=gain,
                    train_gen_precision=gen_prec,
                )
            )

        self.before_mdl_bits = before_bits
        self.after_mdl_bits = max(1, before_bits - total_saved)
        self.compression_ratio = round(self.after_mdl_bits / max(1, before_bits), 4)
        return {
            "recorded_solves": len(self._records),
            "invented_lifted_dpo_rules": len(self.macros),
            "before_mdl_bits": self.before_mdl_bits,
            "after_mdl_bits": self.after_mdl_bits,
            "compression_ratio": self.compression_ratio,
        }

    def get_priority_chains(self, size_relation: str) -> list[tuple[DpoRule, ...]]:
        """Return frozen LiftedDpoRule chains ranked by size-relation match and MDL gain."""
        scored = []
        for m in self.macros:
            bonus = 1000 if m.size_relation == size_relation else 0
            scored.append((bonus + m.mdl_gain_bits + int(m.train_gen_precision * 100), m.rules))
        scored.sort(key=lambda x: (-x[0], repr(x[1])))
        return [r for _, r in scored]


__all__ = ["LiftedDpoLibrary", "LiftedDpoRule"]
