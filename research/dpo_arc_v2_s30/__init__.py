"""Stage S30 — Equivariant 2-WL Double-Pushout (DPO) Causal-Delta ARC-AGI v2 Solver."""
from research.dpo_arc_v2_s30.contracts import (
    DCRYSTAL_EXPECTED_SHA256,
    S30DpoArcConfig,
    S30Prediction,
    audit_s30_isolation,
    bootstrap_rate_ci95,
    clear_s30_caches,
    get_process_peak_rss_mb,
    paired_bootstrap_diff_ci95,
    verify_dcrystal_untouched,
)

__all__ = [
    "DCRYSTAL_EXPECTED_SHA256",
    "S30DpoArcConfig",
    "S30Prediction",
    "audit_s30_isolation",
    "bootstrap_rate_ci95",
    "clear_s30_caches",
    "get_process_peak_rss_mb",
    "paired_bootstrap_diff_ci95",
    "verify_dcrystal_untouched",
]
