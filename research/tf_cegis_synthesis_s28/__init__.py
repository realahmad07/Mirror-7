"""Stage S28 — Trace-Factored Bidirectional `egglog` CEGIS, 12 Algorithmic Skeletons & Code Crystal."""
from __future__ import annotations

from research.tf_cegis_synthesis_s28.code_crystal import PermissiveCodeCrystal
from research.tf_cegis_synthesis_s28.contracts import (
    ArgPrecondition,
    CodeCrystalEntry,
    CompiledTaskSpec,
    EdgeCaseContract,
    GaloisDescriptor32B,
    PublicIOExample,
    PublicSynthesisTask,
    SynthesizedCandidate,
    TrainCodeExample,
    ZeroLeakageAuditCounter,
    audit_s28_isolation,
    verify_dcrystal_untouched,
)
from research.tf_cegis_synthesis_s28.skeletons_stun import (
    compile_compositional_nl_regexes,
    stun_branch_unify,
    synthesize_from_12_skeletons,
)
from research.tf_cegis_synthesis_s28.spec_compiler import (
    compile_liquid_spec,
    extract_s28_public_examples,
    generate_precondition_valid_inline_probes,
)
from research.tf_cegis_synthesis_s28.synthesizer_s28 import (
    TraceFactoredCEGISSynthesizer,
    run_liquid_guarded_tournament,
)
from research.tf_cegis_synthesis_s28.tf_cegis import (
    BidirectionalSynthesisHit,
    EgglogTerm,
    ProbeAugmentedEgglogEGraph,
    bidirectional_witness_join,
)

__all__ = [
    "ArgPrecondition",
    "BidirectionalSynthesisHit",
    "CodeCrystalEntry",
    "CompiledTaskSpec",
    "EdgeCaseContract",
    "EgglogTerm",
    "GaloisDescriptor32B",
    "PermissiveCodeCrystal",
    "ProbeAugmentedEgglogEGraph",
    "PublicIOExample",
    "PublicSynthesisTask",
    "SynthesizedCandidate",
    "TraceFactoredCEGISSynthesizer",
    "TrainCodeExample",
    "ZeroLeakageAuditCounter",
    "audit_s28_isolation",
    "bidirectional_witness_join",
    "compile_compositional_nl_regexes",
    "compile_liquid_spec",
    "extract_s28_public_examples",
    "generate_precondition_valid_inline_probes",
    "run_liquid_guarded_tournament",
    "stun_branch_unify",
    "synthesize_from_12_skeletons",
    "verify_dcrystal_untouched",
]
