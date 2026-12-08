"""Stage S15: 1-WL Micro-E-Graph Predicate-Argument & MacCartney Natural-Logic Entailment Engine."""
from __future__ import annotations

from research.semantic_logic_s15.counterfactual import (
    CounterfactualCandidate,
    CounterfactualDefeatProof,
    TwinEGraphCounterfactualDefeater,
)
from research.semantic_logic_s15.engine import (
    LinearProofCalibrator,
    NaturalLogicVerdict,
    S15AblationConfig,
    S15SquadV2Solver,
    SemanticAssessment,
    SemanticNaturalLogicEngine,
    SemanticQAResult,
)
from research.semantic_logic_s15.hotpot import S15HotpotMultiHopSolver
from research.semantic_logic_s15.lexicon import (
    SemanticLexicon,
    VerbNetIndex,
    load_semantic_lexicon,
)
from research.semantic_logic_s15.natural_logic import (
    Monotonicity,
    NatLogRel,
    NaturalLogicAligner,
    NaturalLogicAlignment,
    RoleMatchDetail,
    compose_relation_chain,
    join_relations,
    project_monotonicity,
    quantifier_relation,
)
from research.semantic_logic_s15.parser import (
    ClauseFrame,
    MicroEGraph,
    MicroEGraphParser,
    ModifierEdge,
    ParsedDate,
    TokenInfo,
)
from research.semantic_logic_s15.span_extractor import (
    RoleDirectedSpanExtractor,
    RoleSpanCandidate,
)

__all__ = [
    "SemanticLexicon",
    "VerbNetIndex",
    "load_semantic_lexicon",
    "TokenInfo",
    "ParsedDate",
    "ModifierEdge",
    "ClauseFrame",
    "MicroEGraph",
    "MicroEGraphParser",
    "NatLogRel",
    "Monotonicity",
    "project_monotonicity",
    "join_relations",
    "compose_relation_chain",
    "quantifier_relation",
    "RoleMatchDetail",
    "NaturalLogicAlignment",
    "NaturalLogicAligner",
    "CounterfactualCandidate",
    "CounterfactualDefeatProof",
    "TwinEGraphCounterfactualDefeater",
    "RoleSpanCandidate",
    "RoleDirectedSpanExtractor",
    "S15AblationConfig",
    "NaturalLogicVerdict",
    "SemanticAssessment",
    "SemanticQAResult",
    "LinearProofCalibrator",
    "SemanticNaturalLogicEngine",
    "S15SquadV2Solver",
    "S15HotpotMultiHopSolver",
]
