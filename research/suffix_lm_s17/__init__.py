"""Stage S17: Corpus-Scale Memory-Mapped Suffix-Array Infini-Gram + Bayesian CTW Non-Neural LM.

Public API exports for Stage S16 (COPA / WinoGrande), Stage S14 (discourse), and external callers:
- ``SuffixArrayInfiniGramLM`` (``load``, ``bits_per_byte``, ``next_token_logp``, ``score_conditional_logp``, ``conditional_pmi``)
- ``build_suffix_lm_index``
- ``tokenize_words``
- ``DEFAULT_INDEX_DIR``
- ``audit_s17_isolation``
"""
from __future__ import annotations

from research.suffix_lm_s17.contracts import (
    DEFAULT_INDEX_DIR,
    S17_PROTOCOL_VERSION,
    audit_s17_isolation,
    tokenize_words,
)
from research.suffix_lm_s17.infinigram_lm import (
    SuffixArrayInfiniGramLM,
    build_suffix_lm_index,
)

__all__ = [
    "DEFAULT_INDEX_DIR",
    "S17_PROTOCOL_VERSION",
    "SuffixArrayInfiniGramLM",
    "audit_s17_isolation",
    "build_suffix_lm_index",
    "tokenize_words",
]
