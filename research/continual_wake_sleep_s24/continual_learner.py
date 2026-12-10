"""Unified 3-Round Continual Cross-Modal Wake-Sleep Learner for Stage S24."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from research.continual_wake_sleep_s24.contracts import (
    MODALITIES,
    CrossModalTask,
    CuriosityItem,
    S24Config,
    bootstrap_rate_ci95,
    clear_organ_caches,
)
from research.continual_wake_sleep_s24.experience_ledger import HashChainedExperienceLedger
from research.continual_wake_sleep_s24.promotion_gate import (
    NonDestructivePromotionGate,
    build_adversarial_poison_suite,
)
from research.continual_wake_sleep_s24.sleep_consolidator import CrossModalSleepConsolidator
from research.continual_wake_sleep_s24.wake_engine import (
    CrossModalSkillLibrary,
    CrossModalWakeEngine,
    MultiModalStreamBundle,
    load_multimodal_streams,
)


@dataclass(frozen=True)
class S24RunResult:
    ablation_mode: str
    anchor_baseline: dict[str, Any]
    round_metrics: list[dict[str, Any]]
    round1_heldout_outcomes: list[int]
    round3_heldout_outcomes: list[int]
    overall_round1_acc: float
    overall_round3_acc: float
    round3_minus_round1_pp: float
    round3_ci95: dict[str, float]
    max_anchor_forgetting_pp: float
    mdl_before_total_bits: int
    mdl_after_total_bits: int
    mdl_ratio: float
    poison_injected: int
    poison_quarantined: int
    poison_promoted: int
    poison_quarantine_rate: float
    verified_skills_count: int
    ledger_integrity: dict[str, Any]
    ledger_counts: dict[str, int]
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ablation_mode": self.ablation_mode,
            "anchor_baseline": self.anchor_baseline,
            "round_metrics": self.round_metrics,
            "overall_round1_acc": self.overall_round1_acc,
            "overall_round3_acc": self.overall_round3_acc,
            "round3_minus_round1_pp": self.round3_minus_round1_pp,
            "round3_ci95": self.round3_ci95,
            "max_anchor_forgetting_pp": self.max_anchor_forgetting_pp,
            "mdl_before_total_bits": self.mdl_before_total_bits,
            "mdl_after_total_bits": self.mdl_after_total_bits,
            "mdl_ratio": self.mdl_ratio,
            "poison_injected": self.poison_injected,
            "poison_quarantined": self.poison_quarantined,
            "poison_promoted": self.poison_promoted,
            "poison_quarantine_rate": self.poison_quarantine_rate,
            "verified_skills_count": self.verified_skills_count,
            "ledger_integrity": self.ledger_integrity,
            "ledger_counts": self.ledger_counts,
            "provenance": self.provenance,
        }


class ContinualCrossModalWakeSleepLearner:
    """Orchestrates 3-Round Continual Wake -> Sleep -> Zero-Forgetting Promotion Gate."""

    def __init__(self, repo_root: Path, cfg: S24Config) -> None:
        self._repo_root = repo_root
        self._cfg = cfg
        self._wake_engine = CrossModalWakeEngine()
        self._sleep_consolidator = CrossModalSleepConsolidator()

    def _evaluate_heldout(
        self,
        heldout_tasks: Sequence[CrossModalTask],
        library: CrossModalSkillLibrary,
        *,
        round_id: int,
    ) -> tuple[float, dict[str, dict[str, Any]], list[int]]:
        per_mod_hits: dict[str, list[int]] = {m: [] for m in MODALITIES}
        all_outcomes: list[int] = []
        for task in heldout_tasks:
            out = self._wake_engine.evaluate_task(task, library, round_id=round_id, allow_wake_discovery=False)
            hit = 1 if out.solved else 0
            per_mod_hits[task.modality].append(hit)
            all_outcomes.append(hit)
        overall_acc = round(sum(all_outcomes) / max(1, len(all_outcomes)), 4)
        per_mod: dict[str, dict[str, Any]] = {}
        for m in MODALITIES:
            xs = per_mod_hits[m]
            per_mod[m] = {
                "solved": sum(xs),
                "total": len(xs),
                "accuracy": round(sum(xs) / max(1, len(xs)), 4),
            }
        return overall_acc, per_mod, all_outcomes

    def run(self, bundle: MultiModalStreamBundle | None = None) -> S24RunResult:
        streams = bundle or load_multimodal_streams(self._repo_root, self._cfg)
        ablation = self._cfg.ablation_mode
        enable_sleep = ablation != "no_sleep_consolidation"
        bypass_gate = ablation == "no_promotion_gate"
        enabled_modalities: tuple[str, ...] = (
            (self._cfg.single_modality_target,) if ablation == "single_modality_only" else MODALITIES
        )

        library = CrossModalSkillLibrary()
        gate = NonDestructivePromotionGate(self._wake_engine, streams.anchors)
        anchor_baseline = gate.establish_baseline(library)

        round_metrics: list[dict[str, Any]] = []
        r1_outcomes: list[int] = []
        r3_outcomes: list[int] = []
        max_forgetting_pp = 0.0
        total_mdl_before = 0
        total_mdl_after = 0
        poison_injected = 0
        poison_quarantined = 0
        poison_promoted = 0

        with HashChainedExperienceLedger(self._cfg.ledger_path) as ledger:
            for round_idx in range(1, self._cfg.rounds + 1):
                wake_tasks = streams.wake_rounds[round_idx - 1]

                # 1. Wake Phase: route incoming multi-modal stream & log episodes + curiosity queue
                wake_solved = 0
                curiosity_logged = 0
                for task in wake_tasks:
                    out = self._wake_engine.evaluate_task(
                        task, library, round_id=round_idx, allow_wake_discovery=True
                    )
                    ledger.record_wake_episode(out)
                    if out.solved:
                        wake_solved += 1
                    if out.curiosity_priority > 0.0:
                        c_item = CuriosityItem(
                            task_uid=task.task_uid,
                            modality=task.modality,
                            round_id=round_idx,
                            priority=out.curiosity_priority,
                            reason=out.curiosity_reason,
                            signature=f"{task.modality}:{out.curiosity_reason}",
                        )
                        ledger.record_curiosity_item(c_item)
                        curiosity_logged += 1

                # Evaluate Round 1 BEFORE Sleep 1 so Round 1 is the true pre-consolidation baseline
                if round_idx == 1:
                    ho_acc, ho_per_mod, ho_outcomes = self._evaluate_heldout(
                        streams.heldout, library, round_id=round_idx
                    )
                    r1_outcomes = list(ho_outcomes)

                # 2. Sleep Consolidation & Non-Destructive Promotion Gate
                promoted_n = 0
                quarantined_n = 0
                cycle_mdl_before = 0
                cycle_mdl_after = 0
                cycle_mdl_ratio = 1.0

                if enable_sleep:
                    round_eps = ledger.get_wake_episodes(round_id=round_idx)
                    sleep_rep = self._sleep_consolidator.consolidate(
                        round_id=round_idx,
                        wake_episodes=round_eps,
                        enabled_modalities=enabled_modalities,
                    )
                    cycle_mdl_before = sleep_rep.corpus_mdl_before_bits
                    cycle_mdl_after = sleep_rep.corpus_mdl_after_bits
                    cycle_mdl_ratio = sleep_rep.mdl_ratio
                    total_mdl_before += cycle_mdl_before
                    total_mdl_after += cycle_mdl_after

                    gate_res = gate.evaluate_and_promote(
                        round_id=round_idx,
                        batch_id=f"sleep_r{round_idx}",
                        candidates=sleep_rep.candidates,
                        library=library,
                        ledger=ledger,
                        bypass_gate=bypass_gate,
                    )
                    promoted_n += len(gate_res.promoted)
                    quarantined_n += len(gate_res.quarantined)
                    max_forgetting_pp = max(max_forgetting_pp, gate_res.max_forgetting_pp)

                    # 3. Adversarial Poison Stress Test in Rounds 2 & 3 across ALL 4 modalities
                    if round_idx in (2, 3):
                        poisons = build_adversarial_poison_suite(round_idx)
                        poison_injected += len(poisons)
                        p_res = gate.evaluate_and_promote(
                            round_id=round_idx,
                            batch_id=f"poison_stress_r{round_idx}",
                            candidates=poisons,
                            library=library,
                            ledger=ledger,
                            bypass_gate=bypass_gate,
                        )
                        poison_quarantined += len(p_res.quarantined)
                        poison_promoted += len(p_res.promoted)
                        max_forgetting_pp = max(max_forgetting_pp, p_res.max_forgetting_pp)

                # Evaluate Rounds 2 and 3 AFTER Sleep + Promotion Gate
                if round_idx > 1:
                    ho_acc, ho_per_mod, ho_outcomes = self._evaluate_heldout(
                        streams.heldout, library, round_id=round_idx
                    )
                    if round_idx == self._cfg.rounds:
                        r3_outcomes = list(ho_outcomes)

                anc_acc, anc_forg_pp, _ = gate.measure_anchors(library, round_id=round_idx)
                max_forgetting_pp = max(max_forgetting_pp, anc_forg_pp)

                round_metrics.append(
                    {
                        "round_id": round_idx,
                        "wake_total": len(wake_tasks),
                        "wake_solved": wake_solved,
                        "curiosity_logged": curiosity_logged,
                        "sleep_promoted": promoted_n,
                        "sleep_quarantined": quarantined_n,
                        "mdl_before_bits": cycle_mdl_before,
                        "mdl_after_bits": cycle_mdl_after,
                        "mdl_ratio": cycle_mdl_ratio,
                        "anchor_accuracy": anc_acc,
                        "anchor_forgetting_pp": anc_forg_pp,
                        "heldout_accuracy": ho_acc,
                        "heldout_per_modality": ho_per_mod,
                    }
                )
                clear_organ_caches()

            ledger_integrity = ledger.verify_chain_integrity()
            ledger_counts = ledger.summary_counts()

        r1_acc = round_metrics[0]["heldout_accuracy"]
        r3_acc = round_metrics[-1]["heldout_accuracy"]
        mdl_ratio = round(total_mdl_after / total_mdl_before, 4) if total_mdl_before > 0 else 1.0
        poison_q_rate = round(poison_quarantined / poison_injected, 4) if poison_injected > 0 else 1.0

        return S24RunResult(
            ablation_mode=ablation,
            anchor_baseline={
                "total_anchors": anchor_baseline["total_anchors"],
                "solved_anchors": anchor_baseline["solved_anchors"],
                "accuracy": anchor_baseline["accuracy"],
            },
            round_metrics=round_metrics,
            round1_heldout_outcomes=r1_outcomes,
            round3_heldout_outcomes=r3_outcomes,
            overall_round1_acc=r1_acc,
            overall_round3_acc=r3_acc,
            round3_minus_round1_pp=round((r3_acc - r1_acc) * 100.0, 2),
            round3_ci95=bootstrap_rate_ci95(r3_outcomes, n_boot=2000, seed=24),
            max_anchor_forgetting_pp=round(max_forgetting_pp, 4),
            mdl_before_total_bits=total_mdl_before,
            mdl_after_total_bits=total_mdl_after,
            mdl_ratio=mdl_ratio,
            poison_injected=poison_injected,
            poison_quarantined=poison_quarantined,
            poison_promoted=poison_promoted,
            poison_quarantine_rate=poison_q_rate,
            verified_skills_count=len(library.verified_skill_ids),
            ledger_integrity=ledger_integrity,
            ledger_counts=ledger_counts,
            provenance=streams.provenance,
        )
