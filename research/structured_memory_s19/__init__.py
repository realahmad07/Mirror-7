"""Stage S19: Structured Bi-Temporal Memory & Operator-Routed Long-Term Reasoning Engine.

Pure Python 3.11+ stdlib + Mirror 7 organs (`TropicalJTMS`, `QuotientEGraph`, 10,240-bit BSC).
ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural training.
"""
from __future__ import annotations

S19_STAGE_ID: str = "S19"
S19_PROTOCOL_VERSION: str = "s19-structured-bitemporal-memory-v1"

from research.structured_memory_s19.memory_records import (
    AttributeEGraphNormalizer,
    BiTemporalDateResolver,
    BiTemporalMemoryStore,
    MemoryBeliefEdge,
    MemoryRecord,
    ParsedQuantity,
    S19Config,
    SessionMemoryExtractor,
)
from research.structured_memory_s19.operator_router import (
    ExecutableMemoryOperatorRouter,
    OperatorExecutionResult,
)
from research.structured_memory_s19.abstention_verifier import (
    PrincipledStructuralAbstentionVerifier,
    StructuralAbstentionReport,
)
from research.structured_memory_s19.solver import (
    LongMemEvalS19StreamingSolver,
    StructuredMemoryS19Solver,
)

__all__ = [
    "S19_STAGE_ID",
    "S19_PROTOCOL_VERSION",
    "S19Config",
    "ParsedQuantity",
    "MemoryRecord",
    "MemoryBeliefEdge",
    "AttributeEGraphNormalizer",
    "BiTemporalDateResolver",
    "SessionMemoryExtractor",
    "BiTemporalMemoryStore",
    "OperatorExecutionResult",
    "ExecutableMemoryOperatorRouter",
    "StructuralAbstentionReport",
    "PrincipledStructuralAbstentionVerifier",
    "StructuredMemoryS19Solver",
    "LongMemEvalS19StreamingSolver",
]
