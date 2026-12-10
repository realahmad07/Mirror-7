"""Stage S24 — Unified Continual Cross-Modal Wake-Sleep Learner with Zero-Forgetting Promotion Gate."""
from __future__ import annotations

from research.continual_wake_sleep_s24.continual_learner import (
    ContinualCrossModalWakeSleepLearner,
    S24RunResult,
)
from research.continual_wake_sleep_s24.contracts import (
    DCRYSTAL_EXPECTED_SHA256,
    MODALITIES,
    PEAK_RAM_CEILING_MB,
    PROTOCOL_VERSION,
    CrossModalTask,
    CuriosityItem,
    PromotionAuditRecord,
    S24Config,
    SleepSkillCandidate,
    WakeOutcome,
    audit_s24_isolation,
    bootstrap_rate_ci95,
    get_process_peak_rss_mb,
    paired_bootstrap_diff_ci95,
    verify_dcrystal_untouched,
)
from research.continual_wake_sleep_s24.experience_ledger import (
    GENESIS_HASH,
    HashChainedExperienceLedger,
)
from research.continual_wake_sleep_s24.promotion_gate import (
    NonDestructivePromotionGate,
    build_adversarial_poison_suite,
)
from research.continual_wake_sleep_s24.sleep_consolidator import (
    CrossModalSleepConsolidator,
    SleepCycleReport,
)
from research.continual_wake_sleep_s24.wake_engine import (
    CrossModalSkillLibrary,
    CrossModalWakeEngine,
    MultiModalStreamBundle,
    load_multimodal_streams,
)

__all__ = [
    "ContinualCrossModalWakeSleepLearner",
    "CrossModalSkillLibrary",
    "CrossModalSleepConsolidator",
    "CrossModalTask",
    "CrossModalWakeEngine",
    "CuriosityItem",
    "DCRYSTAL_EXPECTED_SHA256",
    "GENESIS_HASH",
    "HashChainedExperienceLedger",
    "MODALITIES",
    "MultiModalStreamBundle",
    "NonDestructivePromotionGate",
    "PEAK_RAM_CEILING_MB",
    "PROTOCOL_VERSION",
    "PromotionAuditRecord",
    "S24Config",
    "S24RunResult",
    "SleepCycleReport",
    "SleepSkillCandidate",
    "WakeOutcome",
    "audit_s24_isolation",
    "bootstrap_rate_ci95",
    "build_adversarial_poison_suite",
    "get_process_peak_rss_mb",
    "load_multimodal_streams",
    "paired_bootstrap_diff_ci95",
    "verify_dcrystal_untouched",
]
