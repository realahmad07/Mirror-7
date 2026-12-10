"""Stage S22: Cross-Organ Fusion, Dynamic Discourse Entity-State Binding & S11.1 Gate Closure Re-Audit.

Pure CPU-native, non-neural Python 3.11+ package fusing Mirror 7's symbolic & information-theoretic
organs (Stage S15 Natural Logic + TwinEGraph/TropicalJTMS, Stage S16 Quotient EventualityKB +
Latent-Fluent ITL, Stage S17 Suffix-Array Infini-Gram LM, and Stage S19 Bi-Temporal Structured Memory).
"""
from __future__ import annotations

from research.cross_organ_fusion_s22.contracts import (
    S22_PROTOCOL_VERSION,
    S22_STAGE_ID,
    S22AblationConfig,
    TokenOnlyInfiniGramAdapter,
    audit_s22_isolation,
    bootstrap_ci95,
    clear_shared_hv_caches,
    measure_os_memory_mb,
    paired_bootstrap_delta_ci,
    verify_vault_sha256,
)
from research.cross_organ_fusion_s22.discourse_binder import (
    DiscourseClauseDecomposition,
    DynamicDiscourseBinder,
    EntityStateFrame,
    ParagraphCorefResolution,
    S22DiscourseWinoSolver,
)
from research.cross_organ_fusion_s22.memory_fusion import (
    CrossOrganLongMemEvalSolver,
    CrossOrganLongMemEvalStreamingSolver,
    S22SemanticMemoryVerifierHook,
)
from research.cross_organ_fusion_s22.mirrored_copa import (
    ContrastiveChoiceDeltaCOPASolver,
)
from research.cross_organ_fusion_s22.squad_fusion import (
    CrossOrganSquadV2Solver,
)

__all__ = [
    "S22_PROTOCOL_VERSION",
    "S22_STAGE_ID",
    "S22AblationConfig",
    "TokenOnlyInfiniGramAdapter",
    "DiscourseClauseDecomposition",
    "EntityStateFrame",
    "ParagraphCorefResolution",
    "DynamicDiscourseBinder",
    "S22DiscourseWinoSolver",
    "ContrastiveChoiceDeltaCOPASolver",
    "CrossOrganSquadV2Solver",
    "S22SemanticMemoryVerifierHook",
    "CrossOrganLongMemEvalSolver",
    "CrossOrganLongMemEvalStreamingSolver",
    "audit_s22_isolation",
    "bootstrap_ci95",
    "clear_shared_hv_caches",
    "measure_os_memory_mb",
    "paired_bootstrap_delta_ci",
    "verify_vault_sha256",
]
