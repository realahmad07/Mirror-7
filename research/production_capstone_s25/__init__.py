"""Stage S25: Production Mirror 7 Non-Neural Runtime Unification & Release Capstone."""
from __future__ import annotations

from .contracts import (
    EXPECTED_DCRYSTAL_SHA256,
    MEMORY_CEILING_MB,
    S25_PROTOCOL_VERSION,
    S25_STAGE_ID,
    audit_ast_isolation,
    get_peak_process_rss_mb,
    get_process_rss_mb,
    verify_dcrystal_integrity,
)
from .runtime_bridge import (
    Mirror7ProductionNonNeuralRuntime,
    ProductionAskResponse,
    get_production_runtime_status,
)

__all__ = [
    "EXPECTED_DCRYSTAL_SHA256",
    "MEMORY_CEILING_MB",
    "Mirror7ProductionNonNeuralRuntime",
    "ProductionAskResponse",
    "S25_PROTOCOL_VERSION",
    "S25_STAGE_ID",
    "audit_ast_isolation",
    "get_peak_process_rss_mb",
    "get_process_rss_mb",
    "get_production_runtime_status",
    "verify_dcrystal_integrity",
]
