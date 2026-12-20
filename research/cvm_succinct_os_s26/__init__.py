"""Stage S26: Multi-GB In-RAM Succinct Wavelet Infini-Gram (`sr-index`) & SIMD `H-MIH` Engine.

Public reusable API exports for Stage S27 (Commonsense/QA PMI), Stage S31 (CCG/RST Fluency),
and external callers:
- ``InfinigramCTWv2LM`` (``load``, ``count_pattern``, ``locate_samples``, ``score_bpb``,
  ``bits_per_byte``, ``score_conditional_logp``, ``score_contrastive_pmi``, ``predict_byte_probs``)
- ``compile_cvm2_container``
- ``CVM2ContainerWriter``, ``CVMPager``, ``CLOCKProPagePool``
- ``WaveletMatrix4Ary``, ``WaveletSRIndex``, ``HeavyBWTKNAndDeepCTWStore``, ``LexiconByteTrie``
- ``HMIHIndex``, ``HMIHMatch``, ``encode_phrase_dual_hv10240``, ``hamming_dual10240``,
  ``pack_dual_fiber_10240``, ``unpack_dual_fiber_10240``, ``invert_polarity_fiber``
- ``DEFAULT_S26_CACHE_DIR``, ``DEFAULT_CVM2_PATH``, ``S26_PROTOCOL_VERSION``, ``audit_s26_isolation``
"""
from __future__ import annotations

from research.cvm_succinct_os_s26.contracts import (
    DEFAULT_CVM2_PATH,
    DEFAULT_S26_CACHE_DIR,
    S26_PROTOCOL_VERSION,
    S26_STAGE_ID,
    audit_s26_isolation,
    get_memory_snapshot,
    tokenize_words,
    verify_dcrystal_integrity,
)
from research.cvm_succinct_os_s26.cvm_pager import (
    CLOCKProPagePool,
    CVM2ContainerWriter,
    CVMPager,
    PAGE_SIZE,
)
from research.cvm_succinct_os_s26.hmih_index import (
    BitSlicedFiberBundle,
    HMIHIndex,
    HMIHMatch,
    encode_phrase_dual_hv10240,
    hamming_dual10240,
    invert_polarity_fiber,
    pack_dual_fiber_10240,
    permute_fiber_hv,
    unpack_dual_fiber_10240,
)
from research.cvm_succinct_os_s26.infinigram_ctw_v2 import (
    InfinigramCTWv2LM,
    compile_cvm2_container,
)
from research.cvm_succinct_os_s26.wavelet_sr_index import (
    HeavyBWTKNAndDeepCTWStore,
    LexiconByteTrie,
    WaveletMatrix4Ary,
    WaveletSRIndex,
)

__all__ = [
    "BitSlicedFiberBundle",
    "CLOCKProPagePool",
    "CVM2ContainerWriter",
    "CVMPager",
    "DEFAULT_CVM2_PATH",
    "DEFAULT_S26_CACHE_DIR",
    "HMIHIndex",
    "HMIHMatch",
    "HeavyBWTKNAndDeepCTWStore",
    "InfinigramCTWv2LM",
    "LexiconByteTrie",
    "PAGE_SIZE",
    "S26_PROTOCOL_VERSION",
    "S26_STAGE_ID",
    "WaveletMatrix4Ary",
    "WaveletSRIndex",
    "audit_s26_isolation",
    "compile_cvm2_container",
    "encode_phrase_dual_hv10240",
    "get_memory_snapshot",
    "hamming_dual10240",
    "invert_polarity_fiber",
    "pack_dual_fiber_10240",
    "permute_fiber_hv",
    "tokenize_words",
    "unpack_dual_fiber_10240",
    "verify_dcrystal_integrity",
]
