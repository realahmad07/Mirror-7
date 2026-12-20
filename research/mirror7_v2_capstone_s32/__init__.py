"""Stage S32: Mirror 7 v2 Unified Assistant, PersonalCrystal_v2 & Capstone Rollup."""
from __future__ import annotations

from research.mirror7_v2_capstone_s32.contracts import (
    DCRYSTAL_PATH,
    DOCS_REPORT_PATH,
    EXPECTED_DCRYSTAL_SHA256,
    PKG_ROOT,
    REPORTS_DIR,
    REPO_ROOT,
    REQUIRED_S32_VARIANTS,
    S32AblationConfig,
    S32_PROTOCOL_VERSION,
    S32_STAGE_ID,
    audit_s32_isolation,
    bootstrap_ci95,
    get_memory_snapshot,
    get_process_peak_rss_mb,
    paired_bootstrap_delta_ci,
    scan_ast_isolation,
    verify_dcrystal_integrity,
)
from research.mirror7_v2_capstone_s32.personal_crystal_v2 import (
    ALLEN_RELATIONS,
    MemoryClaim,
    PersonalCrystalV2,
    PersonalCrystalV2LongMemSolver,
    QuotientAliasBridge,
    allen_relation,
)
from research.mirror7_v2_capstone_s32.v2_assistant import Mirror7V2Assistant

__all__ = [
    "ALLEN_RELATIONS",
    "DCRYSTAL_PATH",
    "DOCS_REPORT_PATH",
    "EXPECTED_DCRYSTAL_SHA256",
    "MemoryClaim",
    "Mirror7V2Assistant",
    "PKG_ROOT",
    "PersonalCrystalV2",
    "PersonalCrystalV2LongMemSolver",
    "QuotientAliasBridge",
    "REPORTS_DIR",
    "REPO_ROOT",
    "REQUIRED_S32_VARIANTS",
    "S32AblationConfig",
    "S32_PROTOCOL_VERSION",
    "S32_STAGE_ID",
    "allen_relation",
    "audit_s32_isolation",
    "bootstrap_ci95",
    "get_memory_snapshot",
    "get_process_peak_rss_mb",
    "paired_bootstrap_delta_ci",
    "scan_ast_isolation",
    "verify_dcrystal_integrity",
]
