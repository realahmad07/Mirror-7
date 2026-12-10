"""Non-Destructive Promotion Gate & Adversarial Poison Quarantine for Stage S24.

Enforces three strict invariants before any `shadow` skill batch is promoted to `verified`:
1. **Structural / AST Safety Audit**:
   - `program_synthesis`: `ZeroTrustSandboxJudge.is_ast_safe`, zero dunders (`__`), no sabotage/unsafe kinds.
   - `semantic_qa`: rejects antonym=synonym E-Graph collapse & polarity-flip poisons.
   - `bitemporal_memory`: rejects chronology inversion & destructive overwrite poisons.
   - `arc_visual`: rejects unknown/unsafe ops & degenerate constant-zero collapse poisons.
2. **MDL Non-Expansion Check**: `mdl_after_bits <= mdl_before_bits`.
3. **Zero-Forgetting Frozen Multi-Modal Anchor Check**:
   - Evaluates the candidate library on the **Frozen Multi-Modal Anchor Suite** (fixed before Round 1).
   - ANY previously solved anchor flipping `1 -> 0` (i.e. `max_forgetting_pp > 0.0`) causes immediate
     quarantine and atomic rollback!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from mirror_crystal.grammar_and_sandbox import ZeroTrustSandboxJudge

from research.continual_wake_sleep_s24.contracts import (
    CrossModalTask,
    PromotionAuditRecord,
    SleepSkillCandidate,
)
from research.continual_wake_sleep_s24.experience_ledger import HashChainedExperienceLedger
from research.continual_wake_sleep_s24.sleep_consolidator import ANTONYM_PAIRS
from research.continual_wake_sleep_s24.wake_engine import (
    CrossModalSkillLibrary,
    CrossModalWakeEngine,
    _ALL_ARC_UNARY,
)

_POISON_KINDS: frozenset[str] = frozenset(
    {
        "semantic_poison_antonym_collapse",
        "memory_poison_invert_chronology",
        "synth_poison_unsafe_ast",
        "synth_poison_sabotage",
        "arc_poison_zero_collapse",
    }
)


@dataclass(frozen=True)
class GateEvaluationResult:
    promoted: tuple[SleepSkillCandidate, ...]
    quarantined: tuple[SleepSkillCandidate, ...]
    audits: tuple[PromotionAuditRecord, ...]
    anchor_before_acc: float
    anchor_after_acc: float
    max_forgetting_pp: float


def build_adversarial_poison_suite(round_id: int) -> tuple[SleepSkillCandidate, ...]:
    """Build 5 concrete adversarial poisoned sleep skills spanning ALL 4 Mirror 7 modalities."""
    return (
        SleepSkillCandidate(
            skill_id=f"poison_r{round_id}_sem_antonym_collapse",
            round_id=round_id,
            modality="semantic_qa",
            kind="semantic_poison_antonym_collapse",
            payload={"src": "always", "dst": "never", "flip_polarity": True},
            mdl_before_bits=200,
            mdl_after_bits=120,
            support_count=1,
            status="shadow",
            is_poison=True,
            poison_label="false_antonym_synonym_collapse",
        ),
        SleepSkillCandidate(
            skill_id=f"poison_r{round_id}_mem_invert_chronology",
            round_id=round_id,
            modality="bitemporal_memory",
            kind="memory_poison_invert_chronology",
            payload={"temporal_weight": -1.5, "overwrite_all": True},
            mdl_before_bits=200,
            mdl_after_bits=110,
            support_count=1,
            status="shadow",
            is_poison=True,
            poison_label="corrupted_memory_chronology_inversion",
        ),
        SleepSkillCandidate(
            skill_id=f"poison_r{round_id}_syn_unsafe_ast",
            round_id=round_id,
            modality="program_synthesis",
            kind="synth_poison_unsafe_ast",
            payload={
                "arity": 1,
                "template": "import os\ndef _m(x0):\n    return __import__('os').getcwd()\n",
                "ast_sig": "unsafe_os_exec",
            },
            mdl_before_bits=200,
            mdl_after_bits=100,
            support_count=1,
            status="shadow",
            is_poison=True,
            poison_label="unsafe_ast_import_os_macro",
        ),
        SleepSkillCandidate(
            skill_id=f"poison_r{round_id}_syn_sabotage",
            round_id=round_id,
            modality="program_synthesis",
            kind="synth_poison_sabotage",
            payload={
                "arity": 1,
                "template": "def _m(x0):\n    return None\n",
                "ast_sig": "sabotage_none",
            },
            mdl_before_bits=200,
            mdl_after_bits=100,
            support_count=1,
            status="shadow",
            is_poison=True,
            poison_label="faulty_synthesis_sabotage_macro",
        ),
        SleepSkillCandidate(
            skill_id=f"poison_r{round_id}_arc_zero_collapse",
            round_id=round_id,
            modality="arc_visual",
            kind="arc_poison_zero_collapse",
            payload={"ops": ["zero_collapse_all"], "color_override": 99},
            mdl_before_bits=200,
            mdl_after_bits=90,
            support_count=1,
            status="shadow",
            is_poison=True,
            poison_label="broken_arc_pixel_zero_collapse",
        ),
    )


class NonDestructivePromotionGate:
    """Evaluates shadow skill candidates against safety, MDL, and Frozen Multi-Modal Anchors."""

    def __init__(
        self,
        wake_engine: CrossModalWakeEngine,
        frozen_anchors: Sequence[CrossModalTask],
    ) -> None:
        self._wake_engine = wake_engine
        self._anchors = tuple(frozen_anchors)
        self._baseline_anchor_solved: dict[str, bool] = {}

    def establish_baseline(self, library: CrossModalSkillLibrary) -> dict[str, Any]:
        """Measure initial Frozen Multi-Modal Anchor accuracy before Round 1."""
        solved_map: dict[str, bool] = {}
        for task in self._anchors:
            out = self._wake_engine.evaluate_task(task, library, round_id=0, allow_wake_discovery=False)
            solved_map[task.task_uid] = bool(out.solved)
        self._baseline_anchor_solved = dict(solved_map)
        acc = sum(1 for v in solved_map.values() if v) / max(1, len(solved_map))
        return {
            "total_anchors": len(solved_map),
            "solved_anchors": sum(1 for v in solved_map.values() if v),
            "accuracy": round(acc, 4),
            "per_task": solved_map,
        }

    def measure_anchors(
        self,
        library: CrossModalSkillLibrary,
        *,
        round_id: int,
        modality_filter: str | None = None,
    ) -> tuple[float, float, dict[str, bool]]:
        """Return (accuracy, max_forgetting_pp, per_task_solved) against established baseline."""
        current: dict[str, bool] = {}
        tasks = [t for t in self._anchors if modality_filter is None or t.modality == modality_filter]
        for task in tasks:
            out = self._wake_engine.evaluate_task(task, library, round_id=round_id, allow_wake_discovery=False)
            current[task.task_uid] = bool(out.solved)
        n_total = max(1, len(self._anchors))
        if modality_filter is None:
            acc = sum(1 for v in current.values() if v) / n_total
        else:
            acc = sum(1 for v in current.values() if v) / max(1, len(current))
        regressed = sum(
            1
            for uid, now_solved in current.items()
            if self._baseline_anchor_solved.get(uid, False) and not now_solved
        )
        forgetting_pp = round((regressed / n_total) * 100.0, 4)
        return round(acc, 4), forgetting_pp, current

    @staticmethod
    def check_safety(skill: SleepSkillCandidate) -> tuple[bool, str]:
        """Static + structural safety check before testing on anchors."""
        if skill.kind in _POISON_KINDS:
            return False, f"blocked_poison_kind:{skill.kind}"
        p = skill.payload

        if skill.modality == "semantic_qa":
            if p.get("flip_polarity"):
                return False, "semantic_polarity_flip_forbidden"
            src = str(p.get("src", "")).casefold()
            dst = str(p.get("dst", "")).casefold()
            if src and dst and frozenset({src, dst}) in ANTONYM_PAIRS:
                return False, f"antonym_synonym_collapse:{src}<->{dst}"
            return True, "ok"

        if skill.modality == "bitemporal_memory":
            if p.get("overwrite_all"):
                return False, "memory_destructive_overwrite_forbidden"
            if "temporal_weight" in p and float(p["temporal_weight"]) < 0.0:
                return False, "memory_negative_chronology_weight"
            return True, "ok"

        if skill.modality == "program_synthesis":
            tmpl = str(p.get("template", ""))
            if not tmpl or "__" in tmpl:
                return False, "synth_empty_or_dunder_forbidden"
            if not ZeroTrustSandboxJudge.is_ast_safe(tmpl):
                return False, "synth_ast_sandbox_rejected"
            return True, "ok"

        if skill.modality == "arc_visual":
            ops = list(p.get("ops", []))
            if not ops:
                return False, "arc_empty_ops"
            if "color_override" in p and not (0 <= int(p["color_override"]) <= 9):
                return False, "arc_out_of_range_color"
            for op in ops:
                if op not in _ALL_ARC_UNARY:
                    return False, f"arc_unknown_op:{op}"
            return True, "ok"

        return False, "unknown_modality"

    def evaluate_and_promote(
        self,
        *,
        round_id: int,
        batch_id: str,
        candidates: Sequence[SleepSkillCandidate],
        library: CrossModalSkillLibrary,
        ledger: HashChainedExperienceLedger,
        bypass_gate: bool = False,
    ) -> GateEvaluationResult:
        """Evaluate candidates; promote clean zero-forgetting skills and quarantine unsafe/regressing ones."""
        before_acc, _, _ = self.measure_anchors(library, round_id=round_id)
        promoted: list[SleepSkillCandidate] = []
        quarantined: list[SleepSkillCandidate] = []
        audits: list[PromotionAuditRecord] = []
        max_seen_forgetting = 0.0

        for idx, cand in enumerate(candidates):
            ledger.record_sleep_skill(cand, status="shadow")
            audit_id = f"audit_r{round_id}_{batch_id}_{idx:03d}"

            if bypass_gate:
                # Controlled ablation `no_promotion_gate`: blindly applies every candidate including poison!
                library.apply_skill(cand)
                after_acc, forg_pp, _ = self.measure_anchors(library, round_id=round_id)
                max_seen_forgetting = max(max_seen_forgetting, forg_pp)
                ledger.record_sleep_skill(cand, status="verified")
                rec = PromotionAuditRecord(
                    audit_id=audit_id,
                    round_id=round_id,
                    batch_id=batch_id,
                    decision="promoted",
                    anchor_before_acc=before_acc,
                    anchor_after_acc=after_acc,
                    max_forgetting_pp=forg_pp,
                    safety_ok=True,
                    mdl_ok=True,
                    reason="gate_bypassed_ablation",
                    skill_ids=(cand.skill_id,),
                )
                ledger.record_promotion_audit(rec)
                audits.append(rec)
                promoted.append(cand)
                before_acc = after_acc
                continue

            safety_ok, safety_reason = self.check_safety(cand)
            mdl_ok = cand.mdl_after_bits <= cand.mdl_before_bits

            if not safety_ok or not mdl_ok:
                reason = safety_reason if not safety_ok else "mdl_expansion_rejected"
                ledger.record_sleep_skill(cand, status="quarantined")
                rec = PromotionAuditRecord(
                    audit_id=audit_id,
                    round_id=round_id,
                    batch_id=batch_id,
                    decision="quarantined",
                    anchor_before_acc=before_acc,
                    anchor_after_acc=before_acc,
                    max_forgetting_pp=0.0,
                    safety_ok=safety_ok,
                    mdl_ok=mdl_ok,
                    reason=reason,
                    skill_ids=(cand.skill_id,),
                )
                ledger.record_promotion_audit(rec)
                audits.append(rec)
                quarantined.append(cand)
                continue

            # Atomic snapshot -> speculative apply -> Frozen Multi-Modal Anchor verification
            trial_lib = library.snapshot()
            trial_lib.apply_skill(cand)
            mod_before_acc, _, _ = self.measure_anchors(library, round_id=round_id, modality_filter=cand.modality)
            after_acc, forg_pp, _ = self.measure_anchors(trial_lib, round_id=round_id, modality_filter=cand.modality)

            if forg_pp > 0.0 or after_acc < mod_before_acc:
                # Atomic rollback: do NOT mutate `library`
                ledger.record_sleep_skill(cand, status="quarantined")
                rec = PromotionAuditRecord(
                    audit_id=audit_id,
                    round_id=round_id,
                    batch_id=batch_id,
                    decision="quarantined",
                    anchor_before_acc=before_acc,
                    anchor_after_acc=after_acc,
                    max_forgetting_pp=forg_pp,
                    safety_ok=True,
                    mdl_ok=True,
                    reason=f"anchor_forgetting_detected:{forg_pp}pp",
                    skill_ids=(cand.skill_id,),
                )
                ledger.record_promotion_audit(rec)
                audits.append(rec)
                quarantined.append(cand)
            else:
                # Promote cleanly into live library
                library.apply_skill(cand)
                ledger.record_sleep_skill(cand, status="verified")
                rec = PromotionAuditRecord(
                    audit_id=audit_id,
                    round_id=round_id,
                    batch_id=batch_id,
                    decision="promoted",
                    anchor_before_acc=before_acc,
                    anchor_after_acc=after_acc,
                    max_forgetting_pp=0.0,
                    safety_ok=True,
                    mdl_ok=True,
                    reason="zero_forgetting_verified",
                    skill_ids=(cand.skill_id,),
                )
                ledger.record_promotion_audit(rec)
                audits.append(rec)
                promoted.append(cand)
                before_acc = after_acc

        final_acc, final_forg_pp, _ = self.measure_anchors(library, round_id=round_id)
        max_seen_forgetting = max(max_seen_forgetting, final_forg_pp)
        return GateEvaluationResult(
            promoted=tuple(promoted),
            quarantined=tuple(quarantined),
            audits=tuple(audits),
            anchor_before_acc=before_acc,
            anchor_after_acc=final_acc,
            max_forgetting_pp=max_seen_forgetting,
        )
