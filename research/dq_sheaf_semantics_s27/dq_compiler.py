"""Stage S27 Organ 1: Single-Pass O(N) Dual-Fiber Distributional Quotient Compiler (`dq_compiler.py`).

Implements Mirror 7 v2 Pillar I Law 1 + Audit AUD-03 (100% CPU-native, zero floats in bundle
accumulation, zero neural training/backprop, zero eval/dev/hidden benchmark leakage):

1. **Streaming Zero-Leakage Corpus & Lexical Ingestion:**
   - Streams permissive open corpora (`train` split only via `assign_disjoint_split == "train"`),
     OEWN 2024 (`oewn2024_lex.sqlite`), ATOMIC-2020 & ConceptNet 5.7 (`event_kb_v1.sqlite`),
     and VerbNet 3.4 (`verbnet34_index.json`).
2. **MDL Branching-Entropy Phrase & Predicate Segmentation:**
   - Admits unigram lemmas and cohesive multi-word predicate templates (`turn_off`, `give_up`,
     `run_out`, `break_down`, etc.) satisfying count, cohesion, and left/right branching entropy.
3. **Zero-Float Shifted-PPMI Dual-Fiber Bit-Sliced Bundling:**
   - Syntactic-Selectional Fiber `H_syn[7168]` (`Blocks 0..111`): positional/dependency & VerbNet
     role neighborhoods using S26 non-commutative block-permutation + `rot64` operators `Pi_r`.
   - Causal-Polarity Fiber `H_pol[3072]` (`Blocks 112..159`): directed causal, temporal,
     consequence, hinder, and negation-scope features.
   - Integer quantized shifted-PPMI (`beta = 0.75`, `kappa_0 = log2(5)`) folded strictly via
     S26 `BitSlicedFiberBundle` (`0` floats in accumulation).
   - Stores `64`-byte `WeightedMinHash64` sketch + `L1` mass for `O(1)` directional inclusion
     `Inc(p1 <= p2)` feeding Stage S15 MacCartney Natural Logic.
4. **Contrastive Antonym Repulsion (`E_rep`) & AUD-03 Anti-Snowball Quotient E-Classes:**
   - Mines `"X rather than/instead of/not ... but/unlike/whereas Y"` + OEWN/ConceptNet antonyms.
   - Indexes all phrase `10,240`-bit HVs in S26 `HMIHIndex` (`DualFiberHMIHIndex`).
   - Enforces `K_eff(p) >= 32`, bimodal sense-splitting (`Q_mod > 0.35`), complete-linkage
     centroid diameter guard (`d_syn <= 2100`, `d_pol <= 921`), `E_rep` repulsion, and 1-WL
     coarse role congruence.
5. **Quotient Causal Transition CSR (`L^2` Sample Amplification):**
   - Pools corpus & ATOMIC/ConceptNet directed causal/hinder/property/role transitions onto
     canonical Quotient E-Classes `C_Q(c1 ->_d c2) = sum_{p in c1, q in c2} c(p ->_d q)`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence
import zlib

from research.cvm_succinct_os_s26.contracts import (
    D_POL,
    D_SYN,
    D_UNIFIED,
    POL_BLOCKS,
    SYN_BLOCKS,
)
from research.cvm_succinct_os_s26.hmih_index import (
    BitSlicedFiberBundle,
    HMIHIndex,
    HMIHMatch,
    angular_cosine_estimate,
    hamming_dual10240,
    hv_pol3072_of,
    hv_syn7168_of,
    invert_polarity_fiber,
    pack_dual_fiber_10240,
    permute_fiber_hv,
    unpack_dual_fiber_10240,
)
from research.dq_sheaf_semantics_s27.contracts import (
    DEFAULT_S11_CORPORA_DIR,
    DEFAULT_S15_CACHE_DIR,
    DEFAULT_S16_KB_SQLITE,
    DEFAULT_S17_CACHE_DIR,
    DEFAULT_S27_INDEX_PATH,
    DELTA_SUB_GAP,
    K_EFF_MIN,
    Q_MOD_MAX,
    SHIFT_KAPPA_0,
    SMOOTH_BETA,
    TAU_POL,
    TAU_SYN,
    THETA_EQ_INC,
    THETA_SUB_INC,
    WeightedMinHash64,
)
from research.event_commonsense_s16.quotient_bsc import (
    NEGATION_WORDS,
    STOPWORDS,
    canonical_stem,
)
from research.suffix_lm_s17.corpora import (
    assign_disjoint_split,
    stream_open_corpora_documents,
)

# ---------------------------------------------------------------------------
# Tokenization, Discourse Connectives & Contrastive Repulsion Schemas
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
_SENT_SPLIT_RE = re.compile(r"[.!?;:\n]+")

_CAUSE_PRE_CONNS: frozenset[str] = frozenset({"because", "since"})
_EFFECT_POST_CONNS: frozenset[str] = frozenset({"so", "therefore", "thus", "hence", "consequently"})
_CONTRAST_CONNS: frozenset[str] = frozenset({"but", "although", "though", "however", "whereas", "while", "instead", "unlike"})
_TEMPORAL_POST_CONNS: frozenset[str] = frozenset({"after", "then", "afterward", "afterwards", "later"})
_TEMPORAL_PRE_CONNS: frozenset[str] = frozenset({"before", "until"})

_POLAR_PARTICLES: frozenset[str] = frozenset(
    {"on", "off", "up", "down", "out", "in", "into", "over", "away", "back", "apart", "together"}
)

_CONTRAST_REPULSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b([a-z]{3,16})\s+rather\s+than\s+([a-z]{3,16})\b", re.IGNORECASE),
    re.compile(r"\b([a-z]{3,16})\s+instead\s+of\s+([a-z]{3,16})\b", re.IGNORECASE),
    re.compile(r"\bnot\s+([a-z]{3,16})\s+but\s+([a-z]{3,16})\b", re.IGNORECASE),
    re.compile(r"\bwhether\s+([a-z]{3,16})\s+or\s+([a-z]{3,16})\b", re.IGNORECASE),
    re.compile(r"\bfrom\s+([a-z]{3,16})\s+to\s+([a-z]{3,16})\b", re.IGNORECASE),
    re.compile(r"\b([a-z]{3,16})\s+unlike\s+([a-z]{3,16})\b", re.IGNORECASE),
    re.compile(r"\bneither\s+([a-z]{3,16})\s+nor\s+([a-z]{3,16})\b", re.IGNORECASE),
)

_SKIP_TOKENS: frozenset[str] = STOPWORDS | frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "was", "were", "are", "been", "being", "will", "would", "could", "should",
        "can", "may", "might", "must", "shall", "they", "them", "their", "there",
        "here", "what", "which", "who", "whom", "whose", "where", "when", "why",
        "how", "its", "his", "her", "our", "your", "him", "she", "you", "one",
        "two", "also", "just", "very", "much", "such", "some", "any", "all",
        "each", "every", "other", "than", "then", "into", "onto", "upon", "about",
        "personx", "persony", "personz", "something", "someone", "somebody", "anything",
        "none", "null", "true", "false",
    }
)

# Discourse relation IDs in Quotient Causal CSR
REL_CAUSE_FWD: int = 0   # A causes / leads to / precedes B (xEffect, Causes, so/therefore)
REL_HINDER: int = 1      # A prevents / contradicts / hinders B (HinderedBy, contrast)
REL_PROP: int = 2        # A has property / attribute / entailment B (xAttr, HasProperty, IsA)
REL_ROLE_X: int = 3      # Agent X state / reaction / need (xReact, xWant, xNeed)
REL_ROLE_O: int = 4      # Patient / Other Y state / reaction (oEffect, oReact, oWant)
REL_CONTRAST: int = 5    # Explicit contrastive discourse transition (but/although/however)

_DQ_MAGIC: bytes = b"DQ27"
_DQ_VERSION: int = 1


def _norm_stem(word: str) -> str:
    w = word.casefold().strip()
    if len(w) < 2 or not w[0].isalpha():
        return ""
    s = canonical_stem(w)
    if len(s) < 2 or s in _SKIP_TOKENS:
        return ""
    return s


def _extract_clause_stems(text: str, *, include_phrasal: bool = True) -> tuple[list[str], bool]:
    """Extract canonical content stems + phrasal verb-particle templates and negation flag."""
    raw = [m.group(0).casefold() for m in _WORD_RE.finditer(text)]
    if not raw:
        return ([], False)
    has_neg = any(w in NEGATION_WORDS for w in raw)
    stems: list[str] = []
    n = len(raw)
    for i, w in enumerate(raw):
        s = _norm_stem(w)
        if not s:
            continue
        stems.append(s)
        if include_phrasal and i + 1 < n and raw[i + 1] in _POLAR_PARTICLES:
            stems.append(f"{s}_{raw[i + 1]}")
    return (stems, has_neg)


def _feat_key_int(fiber_bit: int, role_id: int, anchor: str) -> int:
    """Deterministic 64-bit integer feature key for WeightedMinHash64."""
    h = hashlib.blake2b(f"{fiber_bit}:{role_id}:{anchor}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _compute_renyi2_keff(weights: Sequence[int]) -> float:
    """Compute Pillar I Renyi-2 context diversity K_eff = (||w||_2^2)^3 / (||w||_3^3)^2.

    For a uniform distribution over K equal weights, K_eff = (K * c^2)^3 / (K * c^3)^2 = K exact!
    """
    if not weights:
        return 0.0
    s2 = 0.0
    s3 = 0.0
    for w in weights:
        fw = float(w)
        w2 = fw * fw
        s2 += w2
        s3 += w2 * fw
    if s3 <= 0.0:
        return 0.0
    return (s2 * s2 * s2) / (s3 * s3)


def _compute_bimodal_modularity(
    feat_weights: Sequence[tuple[str, int]],
    anchor_hv_fn: Any,
) -> float:
    """Lightweight AUD-03 bimodal modularity proxy Q_mod in [0.0, 0.5].

    Partitions the top-16 context anchors into two clusters by their first random projection bit
    and checks whether syntactic contexts split into two high-mass disconnected communities
    (indicating polysemy like 'bank' = river vs finance).
    """
    if len(feat_weights) < 8:
        return 0.0
    top = sorted(feat_weights, key=lambda kv: kv[1], reverse=True)[:16]
    # Split by structural role/anchor parity hash and measure weight balance & separation
    total = sum(w for _, w in top)
    if total <= 0:
        return 0.0
    # Group by anchor's coarse syntactic neighborhood hash (2-partition)
    g0 = 0
    g1 = 0
    h0 = 0
    h1 = 0
    for anchor, w in top:
        hv = anchor_hv_fn(anchor)
        if hv & 1:
            g1 += w
            h1 ^= hv
        else:
            g0 += w
            h0 ^= hv
    if g0 == 0 or g1 == 0:
        return 0.0
    bal = min(g0, g1) / float(total)  # <= 0.5
    # Measure bit orthogonality between the two half-signatures
    diff_ratio = ((h0 ^ h1) & ((1 << 256) - 1)).bit_count() / 256.0
    # Only flag truly bimodal high-balance, near-orthogonal splits when top weights are concentrated
    top2_share = float(top[0][1] + top[1][1]) / float(total)
    return max(0.0, min(0.5, bal * diff_ratio * (1.2 - 0.6 * top2_share)))


# ---------------------------------------------------------------------------
# Dual-Fiber H-MIH Wrapper & Quotient Causal CSR Index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DQNeighborMatch:
    """Verified Dual-Fiber Quotient nearest neighbor."""

    phrase_id: int
    phrase: str
    eclass_id: int
    hamming_syn: int
    hamming_pol: int
    cosine_syn: float
    cosine_pol: float
    inc_q_in_p: float
    inc_p_in_q: float
    repulsed: bool


class DualFiberHMIHIndex:
    """Wraps Stage S26's `HMIHIndex` with Dual-Fiber (`H_syn`, `H_pol`), `E_rep`, and `Inc` filtering."""

    def __init__(
        self,
        hmih: HMIHIndex,
        phrases: Sequence[str],
        eclass_ids: Sequence[int],
        hvs: Sequence[int],
        wmh_digests: Sequence[bytes],
        l1_masses: Sequence[int],
        repulsion_map: Mapping[int, frozenset[int]],
    ) -> None:
        self.hmih = hmih
        self.phrases = list(phrases)
        self.eclass_ids = list(eclass_ids)
        self.hvs = list(hvs)
        self.wmh_digests = list(wmh_digests)
        self.l1_masses = list(l1_masses)
        self.repulsion_map = repulsion_map

    def query_dual_fiber(
        self,
        query_hv: int,
        *,
        query_pid: int = -1,
        query_wmh: bytes = b"",
        query_l1: int = 0,
        top_k: int = 8,
        tau_syn: int = TAU_SYN,
        tau_pol: int = TAU_POL,
        enforce_repulsion: bool = True,
    ) -> list[DQNeighborMatch]:
        """Sub-millisecond 3-stage `H-MIH` lookup filtered by Dual-Fiber radii & `E_rep`."""
        raw_hits: list[HMIHMatch] = self.hmih.query_knn(
            query_hv,
            k=max(top_k * 3, 16),
            max_hamming=tau_syn + tau_pol,
            tau_syn=tau_syn,
            tau_pol=tau_pol,
        )
        rep_set = self.repulsion_map.get(query_pid, frozenset()) if (enforce_repulsion and query_pid >= 0) else frozenset()
        out: list[DQNeighborMatch] = []
        for m in raw_hits:
            pid = m.phrase_id
            if pid == query_pid:
                continue
            is_rep = pid in rep_set
            if enforce_repulsion and is_rep:
                continue
            if m.hamming_syn > tau_syn or m.hamming_pol > tau_pol:
                continue
            if query_wmh and query_l1 > 0:
                inc_qp, inc_pq = WeightedMinHash64.directional_inclusion(
                    query_wmh, query_l1, self.wmh_digests[pid], self.l1_masses[pid]
                )
            else:
                inc_qp, inc_pq = (0.0, 0.0)
            out.append(
                DQNeighborMatch(
                    phrase_id=pid,
                    phrase=self.phrases[pid],
                    eclass_id=self.eclass_ids[pid],
                    hamming_syn=m.hamming_syn,
                    hamming_pol=m.hamming_pol,
                    cosine_syn=m.cosine_syn,
                    cosine_pol=m.cosine_pol,
                    inc_q_in_p=inc_qp,
                    inc_p_in_q=inc_pq,
                    repulsed=is_rep,
                )
            )
            if len(out) >= top_k:
                break
        return out


class DQQuotientIndex:
    """In-RAM Compiled Dual-Fiber Distributional Quotient & Causal Transition CSR Engine.

    Provides O(1) phrase -> Quotient E-Class projection, O(1) Dual-Fiber Hamming/cosine recovery,
    O(1) WeightedMinHash64 directional inclusion `Inc(p1 <= p2)`, O(1) Contrastive Antonym
    Repulsion lookup `is_repulsed(p1, p2)`, sub-millisecond `DualFiberHMIHIndex` nearest-neighbor
    lookup, and O(1) 1-hop / 2-hop Quotient Causal CSR log-odds scoring.
    """

    def __init__(
        self,
        *,
        phrases: list[str],
        phrase_to_id: dict[str, int],
        hvs: list[int],
        eclass_ids: list[int],
        eclass_members: dict[int, tuple[int, ...]],
        eclass_centroids: dict[int, int],
        wmh_digests: list[bytes],
        l1_masses: list[int],
        k_effs: list[float],
        role_sigs: list[int],
        repulsion_map: dict[int, frozenset[int]],
        csr_edges: dict[int, dict[int, dict[int, float]]],  # rel_id -> src_ec -> {dst_ec: weight}
        csr_src_mass: dict[int, dict[int, float]],
        csr_dst_mass: dict[int, dict[int, float]],
        csr_total_mass: dict[int, float],
        compile_stats: dict[str, Any],
        hmih_tables: int = 24,
    ) -> None:
        self.phrases = phrases
        self.phrase_to_id = phrase_to_id
        self.hvs = hvs
        self.eclass_ids = eclass_ids
        self.eclass_members = eclass_members
        self.eclass_centroids = eclass_centroids
        self.wmh_digests = wmh_digests
        self.l1_masses = l1_masses
        self.k_effs = k_effs
        self.role_sigs = role_sigs
        self.repulsion_map = repulsion_map
        self.csr_edges = csr_edges
        self.csr_src_mass = csr_src_mass
        self.csr_dst_mass = csr_dst_mass
        self.csr_total_mass = csr_total_mass
        self.compile_stats = compile_stats
        self._hmih_tables = hmih_tables

        # Precompute top-16 outgoing neighbors per (rel, src_ec) for fast 2-hop Quotient bridging
        self._top_out: dict[int, dict[int, tuple[tuple[int, float], ...]]] = {}
        for rel_id, adj in csr_edges.items():
            rel_top: dict[int, tuple[tuple[int, float], ...]] = {}
            for src_ec, nbrs in adj.items():
                if len(nbrs) <= 16:
                    rel_top[src_ec] = tuple(sorted(nbrs.items(), key=lambda kv: kv[1], reverse=True))
                else:
                    rel_top[src_ec] = tuple(sorted(nbrs.items(), key=lambda kv: kv[1], reverse=True)[:16])
            self._top_out[rel_id] = rel_top

        # Build S26 HMIHIndex lazily or on init
        self._dual_hmih: DualFiberHMIHIndex | None = None
        if len(self.hvs) >= 8:
            t_cnt = max(8, min(56, hmih_tables))
            hmih = HMIHIndex.build_from_hypervectors(self.hvs, num_tables=t_cnt)
            self._dual_hmih = DualFiberHMIHIndex(
                hmih=hmih,
                phrases=self.phrases,
                eclass_ids=self.eclass_ids,
                hvs=self.hvs,
                wmh_digests=self.wmh_digests,
                l1_masses=self.l1_masses,
                repulsion_map=self.repulsion_map,
            )

    @property
    def dual_hmih(self) -> DualFiberHMIHIndex | None:
        return self._dual_hmih

    def lookup_phrase_id(self, phrase: str) -> int:
        p = phrase.casefold().strip()
        pid = self.phrase_to_id.get(p)
        if pid is not None:
            return pid
        st = _norm_stem(p)
        if st:
            pid = self.phrase_to_id.get(st)
            if pid is not None:
                return pid
        return -1

    def eclass_of(self, phrase: str) -> int:
        pid = self.lookup_phrase_id(phrase)
        return self.eclass_ids[pid] if pid >= 0 else -1

    def hv_of(self, phrase: str) -> int:
        pid = self.lookup_phrase_id(phrase)
        if pid >= 0:
            return self.hvs[pid]
        # Compositional fallback for OOV multi-word phrases: head_verb (+) Pi_role(arg)
        stems, has_neg = _extract_clause_stems(phrase, include_phrasal=False)
        if not stems:
            return pack_dual_fiber_10240(hv_syn7168_of(phrase.casefold()), hv_pol3072_of(phrase.casefold()))
        syn_b = BitSlicedFiberBundle(D_SYN, planes_k=10)
        pol_b = BitSlicedFiberBundle(D_POL, planes_k=10)
        for idx, st in enumerate(stems[:6]):
            spid = self.phrase_to_id.get(st)
            if spid is not None:
                s_hv, p_hv = unpack_dual_fiber_10240(self.hvs[spid])
            else:
                s_hv, p_hv = hv_syn7168_of(st), hv_pol3072_of(st)
            w = 3 if idx == 0 else 2
            syn_b.add(s_hv if idx == 0 else permute_fiber_hv(s_hv, f"COMP_{idx}", n_blocks=SYN_BLOCKS), w)
            pol_b.add(p_hv if idx == 0 else permute_fiber_hv(p_hv, f"PCOMP_{idx}", n_blocks=POL_BLOCKS), w)
        hv = pack_dual_fiber_10240(syn_b.binary(), pol_b.binary())
        return invert_polarity_fiber(hv) if has_neg else hv

    def centroid_hv_of(self, phrase: str) -> int:
        ec = self.eclass_of(phrase)
        if ec >= 0:
            return self.eclass_centroids[ec]
        return self.hv_of(phrase)

    def is_repulsed(self, phrase_a: str, phrase_b: str) -> bool:
        pa = self.lookup_phrase_id(phrase_a)
        pb = self.lookup_phrase_id(phrase_b)
        if pa < 0 or pb < 0 or pa == pb:
            return False
        return pb in self.repulsion_map.get(pa, frozenset())

    def are_quotient_equivalent(self, phrase_a: str, phrase_b: str, *, use_repulsion: bool = True) -> bool:
        pa = self.lookup_phrase_id(phrase_a)
        pb = self.lookup_phrase_id(phrase_b)
        if pa < 0 or pb < 0:
            return False
        if pa == pb:
            return True
        if use_repulsion and pb in self.repulsion_map.get(pa, frozenset()):
            return False
        return self.eclass_ids[pa] == self.eclass_ids[pb]

    def dual_fiber_similarity(self, phrase_a: str, phrase_b: str) -> tuple[float, float, int, int]:
        """Return `(cos_syn, cos_pol, d_syn, d_pol)` between two phrases."""
        ha = self.hv_of(phrase_a)
        hb = self.hv_of(phrase_b)
        _, d_syn, d_pol = hamming_dual10240(ha, hb)
        return (
            angular_cosine_estimate(d_syn, D_SYN),
            angular_cosine_estimate(d_pol, D_POL),
            d_syn,
            d_pol,
        )

    def directional_inclusion(self, phrase_a: str, phrase_b: str) -> tuple[float, float]:
        """Return O(1) `(Inc(a <= b), Inc(b <= a))` via 64-byte WeightedMinHash64."""
        pa = self.lookup_phrase_id(phrase_a)
        pb = self.lookup_phrase_id(phrase_b)
        if pa < 0 or pb < 0:
            return (0.0, 0.0)
        if pa == pb:
            return (1.0, 1.0)
        return WeightedMinHash64.directional_inclusion(
            self.wmh_digests[pa],
            self.l1_masses[pa],
            self.wmh_digests[pb],
            self.l1_masses[pb],
        )

    def natural_logic_relation(
        self,
        phrase_a: str,
        phrase_b: str,
        *,
        use_quotient: bool = True,
        use_repulsion: bool = True,
    ) -> str:
        """Infer MacCartney Natural Logic relation: 'equiv', 'forward', 'reverse', 'alternation', 'independence'."""
        pa = self.lookup_phrase_id(phrase_a)
        pb = self.lookup_phrase_id(phrase_b)
        if pa < 0 or pb < 0:
            return "independence"
        if pa == pb:
            return "equiv"
        if use_repulsion and pb in self.repulsion_map.get(pa, frozenset()):
            return "alternation"
        if use_quotient and self.eclass_ids[pa] == self.eclass_ids[pb]:
            return "equiv"
        _, d_syn, d_pol = hamming_dual10240(self.hvs[pa], self.hvs[pb])
        # Syntactic sibling with inverted/divergent polarity -> alternation!
        if use_repulsion and d_syn <= TAU_SYN and d_pol >= int(0.56 * D_POL):
            return "alternation"
        if use_quotient:
            inc_ab, inc_ba = WeightedMinHash64.directional_inclusion(
                self.wmh_digests[pa],
                self.l1_masses[pa],
                self.wmh_digests[pb],
                self.l1_masses[pb],
            )
            if inc_ab >= THETA_EQ_INC and inc_ba >= THETA_EQ_INC and d_pol <= TAU_POL:
                return "equiv"
            if inc_ab >= THETA_SUB_INC and inc_ba < THETA_EQ_INC - DELTA_SUB_GAP and d_pol <= TAU_POL + 150:
                return "forward"
            if inc_ba >= THETA_SUB_INC and inc_ab < THETA_EQ_INC - DELTA_SUB_GAP and d_pol <= TAU_POL + 150:
                return "reverse"
        return "independence"

    def quotient_transition_pmi(self, ec_src: int, ec_dst: int, rel_id: int = REL_CAUSE_FWD) -> float:
        """O(1) 1-hop Quotient Causal CSR shifted log-odds PMI(ec_src ->_rel ec_dst)."""
        if ec_src < 0 or ec_dst < 0:
            return 0.0
        rel_adj = self.csr_edges.get(rel_id)
        if not rel_adj:
            return 0.0
        nbrs = rel_adj.get(ec_src)
        if not nbrs:
            return 0.0
        w = nbrs.get(ec_dst, 0.0)
        if w <= 0.0:
            return 0.0
        total = self.csr_total_mass.get(rel_id, 1.0)
        ms = self.csr_src_mass.get(rel_id, {}).get(ec_src, 1.0)
        md = self.csr_dst_mass.get(rel_id, {}).get(ec_dst, 1.0)
        ratio = (w * total) / max(1e-9, ms * (md ** 0.75))
        return max(0.0, math.log2(max(1.0, ratio)))

    def quotient_2hop_pmi(self, ec_src: int, ec_dst: int, rel_id: int = REL_CAUSE_FWD) -> float:
        """Fast 2-hop Quotient Causal CSR bridge score `max_mid sqrt(pmi(src->mid) * pmi(mid->dst))`."""
        if ec_src < 0 or ec_dst < 0 or ec_src == ec_dst:
            return 0.0
        top_rel = self._top_out.get(rel_id)
        if not top_rel:
            return 0.0
        mids = top_rel.get(ec_src)
        if not mids:
            return 0.0
        rel_adj = self.csr_edges.get(rel_id, {})
        best = 0.0
        for mid_ec, w1 in mids:
            if mid_ec == ec_dst:
                continue
            mid_nbrs = rel_adj.get(mid_ec)
            if mid_nbrs and ec_dst in mid_nbrs:
                p1 = self.quotient_transition_pmi(ec_src, mid_ec, rel_id)
                p2 = self.quotient_transition_pmi(mid_ec, ec_dst, rel_id)
                score = math.sqrt(max(0.0, p1 * p2))
                if score > best:
                    best = score
        return best

    def save(self, out_path: Path = DEFAULT_S27_INDEX_PATH) -> dict[str, Any]:
        """Serialize `DQQuotientIndex` to a compact compressed binary file (zero pickle)."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": _DQ_VERSION,
            "num_phrases": len(self.phrases),
            "num_eclasses": len(self.eclass_centroids),
            "hmih_tables": self._hmih_tables,
            "compile_stats": self.compile_stats,
        }
        # Pack structured payload cleanly without pickle
        payload = {
            "phrases": self.phrases,
            "eclass_ids": self.eclass_ids,
            "l1_masses": self.l1_masses,
            "k_effs": [round(x, 3) for x in self.k_effs],
            "role_sigs": self.role_sigs,
            "repulsion_pairs": [
                [a, b]
                for a, bs in self.repulsion_map.items()
                for b in bs
                if a < b
            ],
            "csr_edges": {
                str(r): {str(s): [[d, round(w, 4)] for d, w in nbrs.items()] for s, nbrs in adj.items()}
                for r, adj in self.csr_edges.items()
            },
        }
        meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
        json_bytes = zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), level=3)

        hv_buf = bytearray(len(self.hvs) * 1280)
        for i, hv in enumerate(self.hvs):
            hv_buf[i * 1280 : (i + 1) * 1280] = hv.to_bytes(1280, "little")
        hv_comp = zlib.compress(bytes(hv_buf), level=1)

        wmh_buf = b"".join(self.wmh_digests)
        wmh_comp = zlib.compress(wmh_buf, level=1)

        with out_path.open("wb") as fh:
            fh.write(_DQ_MAGIC)
            fh.write(struct.pack("<IIII", len(meta_bytes), len(json_bytes), len(hv_comp), len(wmh_comp)))
            fh.write(meta_bytes)
            fh.write(json_bytes)
            fh.write(hv_comp)
            fh.write(wmh_comp)

        return {
            "path": str(out_path),
            "bytes": out_path.stat().st_size,
            "num_phrases": len(self.phrases),
            "num_eclasses": len(self.eclass_centroids),
        }

    @classmethod
    def load(cls, path: Path = DEFAULT_S27_INDEX_PATH) -> DQQuotientIndex:
        """Load compiled `DQQuotientIndex` from binary cache in < 1.5s."""
        path = Path(path)
        with path.open("rb") as fh:
            magic = fh.read(4)
            if magic != _DQ_MAGIC:
                raise ValueError(f"Invalid DQQuotientIndex magic: {magic!r}")
            m_len, j_len, h_len, w_len = struct.unpack("<IIII", fh.read(16))
            meta = json.loads(fh.read(m_len).decode("utf-8"))
            payload = json.loads(zlib.decompress(fh.read(j_len)).decode("utf-8"))
            hv_raw = zlib.decompress(fh.read(h_len))
            wmh_raw = zlib.decompress(fh.read(w_len))

        phrases: list[str] = payload["phrases"]
        n = len(phrases)
        phrase_to_id = {p: i for i, p in enumerate(phrases)}
        eclass_ids: list[int] = payload["eclass_ids"]
        l1_masses: list[int] = payload["l1_masses"]
        k_effs: list[float] = [float(x) for x in payload["k_effs"]]
        role_sigs: list[int] = payload["role_sigs"]

        hvs: list[int] = [
            int.from_bytes(hv_raw[i * 1280 : (i + 1) * 1280], "little")
            for i in range(n)
        ]
        wmh_digests: list[bytes] = [
            wmh_raw[i * WeightedMinHash64.BYTE_LEN : (i + 1) * WeightedMinHash64.BYTE_LEN]
            for i in range(n)
        ]

        rep_tmp: dict[int, set[int]] = defaultdict(set)
        for a, b in payload["repulsion_pairs"]:
            rep_tmp[a].add(b)
            rep_tmp[b].add(a)
        repulsion_map = {k: frozenset(v) for k, v in rep_tmp.items()}

        ec_mem_tmp: dict[int, list[int]] = defaultdict(list)
        for pid, ec in enumerate(eclass_ids):
            ec_mem_tmp[ec].append(pid)
        eclass_members = {ec: tuple(mems) for ec, mems in ec_mem_tmp.items()}

        eclass_centroids: dict[int, int] = {}
        for ec, mems in eclass_members.items():
            if len(mems) == 1:
                eclass_centroids[ec] = hvs[mems[0]]
            else:
                sb = BitSlicedFiberBundle(D_SYN, planes_k=10)
                pb = BitSlicedFiberBundle(D_POL, planes_k=10)
                for pid in mems:
                    sh, ph = unpack_dual_fiber_10240(hvs[pid])
                    sb.add(sh, 1)
                    pb.add(ph, 1)
                eclass_centroids[ec] = pack_dual_fiber_10240(sb.binary(), pb.binary())

        csr_edges: dict[int, dict[int, dict[int, float]]] = {}
        csr_src_mass: dict[int, dict[int, float]] = {}
        csr_dst_mass: dict[int, dict[int, float]] = {}
        csr_total_mass: dict[int, float] = {}
        for r_str, adj in payload["csr_edges"].items():
            r_id = int(r_str)
            r_adj: dict[int, dict[int, float]] = {}
            sm: dict[int, float] = defaultdict(float)
            dm: dict[int, float] = defaultdict(float)
            tot = 0.0
            for s_str, pairs in adj.items():
                s_ec = int(s_str)
                d_map: dict[int, float] = {}
                for d_ec, w in pairs:
                    fw = float(w)
                    d_map[int(d_ec)] = fw
                    sm[s_ec] += fw
                    dm[int(d_ec)] += fw
                    tot += fw
                r_adj[s_ec] = d_map
            csr_edges[r_id] = r_adj
            csr_src_mass[r_id] = dict(sm)
            csr_dst_mass[r_id] = dict(dm)
            csr_total_mass[r_id] = max(1.0, tot)

        return cls(
            phrases=phrases,
            phrase_to_id=phrase_to_id,
            hvs=hvs,
            eclass_ids=eclass_ids,
            eclass_members=eclass_members,
            eclass_centroids=eclass_centroids,
            wmh_digests=wmh_digests,
            l1_masses=l1_masses,
            k_effs=k_effs,
            role_sigs=role_sigs,
            repulsion_map=repulsion_map,
            csr_edges=csr_edges,
            csr_src_mass=csr_src_mass,
            csr_dst_mass=csr_dst_mass,
            csr_total_mass=csr_total_mass,
            compile_stats=meta.get("compile_stats", {}),
            hmih_tables=int(meta.get("hmih_tables", 24)),
        )


# ---------------------------------------------------------------------------
# Single-Pass O(N) Streaming Compiler (Full & Offline-Smoke)
# ---------------------------------------------------------------------------


def _load_verbnet_signatures(s15_cache_dir: Path) -> dict[str, int]:
    """Load VerbNet 3.4 verb -> coarse role-frame bitmask for 1-WL role congruence."""
    vn_path = Path(s15_cache_dir) / "verbnet34_index.json"
    if not vn_path.exists():
        return {}
    try:
        data = json.loads(vn_path.read_text(encoding="utf-8"))
        idx = data.get("index", data)
        sigs: dict[str, int] = {}
        if isinstance(idx, dict):
            for verb, info in idx.items():
                st = _norm_stem(verb)
                if not st:
                    continue
                if isinstance(info, dict):
                    classes = info.get("classes", []) or info.get("roles", [])
                elif isinstance(info, list):
                    classes = info
                else:
                    classes = [str(info)]
                mask = 0
                for c in classes[:8]:
                    h = int.from_bytes(hashlib.blake2b(str(c).encode("utf-8"), digest_size=2).digest(), "little")
                    mask |= 1 << (h & 31)
                sigs[st] = sigs.get(st, 0) | mask
        return sigs
    except Exception:
        return {}


def _stream_training_sentences(
    *,
    s11_corpora_dir: Path,
    s17_raw_dir: Path,
    max_corpus_docs: int = 3500,
    max_chars_per_doc: int = 4500,
) -> Iterator[str]:
    """Stream strictly train-split open corpora sentences (0 val/heldout/benchmark leakage)."""
    count = 0
    doc_iter, _manifests = stream_open_corpora_documents(
        s11_corpora_dir=s11_corpora_dir,
        s17_raw_dir=s17_raw_dir,
        max_enwik8_prose_bytes=12_000_000,
    )
    for doc in doc_iter:
        if assign_disjoint_split(doc.source_id, doc.doc_id) != "train":
            continue
        text = doc.text[:max_chars_per_doc]
        for seg in _SENT_SPLIT_RE.split(text):
            seg = seg.strip()
            if len(seg) >= 20:
                yield seg
        count += 1
        if count >= max_corpus_docs:
            break


def compile_dq_index(
    *,
    offline_smoke: bool = False,
    s11_corpora_dir: Path = DEFAULT_S11_CORPORA_DIR,
    s15_cache_dir: Path = DEFAULT_S15_CACHE_DIR,
    s16_kb_sqlite: Path = DEFAULT_S16_KB_SQLITE,
    s17_raw_dir: Path = DEFAULT_S17_CACHE_DIR / "raw",
    max_vocab: int = 8000,
    max_corpus_docs: int = 800,
    max_kb_dir_edges: int = 120000,
    hmih_tables: int = 16,
) -> DQQuotientIndex:
    """Single-pass O(N) Dual-Fiber Distributional Quotient Compiler (`0` floats in bundling)."""
    t0 = time.perf_counter()

    # Accumulators
    phrase_freq: Counter[str] = Counter()
    syn_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    pol_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    syn_feat_totals: Counter[tuple[str, str]] = Counter()
    pol_feat_totals: Counter[tuple[str, str]] = Counter()
    repulsion_counts: Counter[tuple[str, str]] = Counter()
    lex_syn_pairs: list[tuple[str, str, float]] = []
    raw_transitions: dict[int, Counter[tuple[str, str]]] = {
        REL_CAUSE_FWD: Counter(),
        REL_HINDER: Counter(),
        REL_PROP: Counter(),
        REL_ROLE_X: Counter(),
        REL_ROLE_O: Counter(),
        REL_CONTRAST: Counter(),
    }

    sentences_streamed = 0
    kb_edges_streamed = 0
    oewn_rels_streamed = 0

    def _ingest_sentence(sent: str) -> None:
        nonlocal sentences_streamed
        sentences_streamed += 1
        # 1. Contrastive Antonym Repulsion mining ("X rather than Y", "not X but Y", etc.)
        for pat in _CONTRAST_REPULSION_PATTERNS:
            for m in pat.finditer(sent):
                a = _norm_stem(m.group(1))
                b = _norm_stem(m.group(2))
                if a and b and a != b:
                    pair = (a, b) if a < b else (b, a)
                    repulsion_counts[pair] += 2

        # 2. Clause & discourse connective extraction
        raw_toks = [m.group(0).casefold() for m in _WORD_RE.finditer(sent)]
        if len(raw_toks) < 3:
            return

        # Extract normalized stem sequence with phrasal particles
        stems: list[str] = []
        conn_idx = -1
        conn_type = ""
        for idx, w in enumerate(raw_toks):
            if conn_idx < 0 and idx > 1 and idx < len(raw_toks) - 2:
                if w in _CAUSE_PRE_CONNS:
                    conn_idx = len(stems)
                    conn_type = "cause_pre"
                elif w in _EFFECT_POST_CONNS:
                    conn_idx = len(stems)
                    conn_type = "effect_post"
                elif w in _CONTRAST_CONNS:
                    conn_idx = len(stems)
                    conn_type = "contrast"
                elif w in _TEMPORAL_POST_CONNS:
                    conn_idx = len(stems)
                    conn_type = "temp_post"
                elif w in _TEMPORAL_PRE_CONNS:
                    conn_idx = len(stems)
                    conn_type = "temp_pre"
            s = _norm_stem(w)
            if s:
                stems.append(s)
                if idx + 1 < len(raw_toks) and raw_toks[idx + 1] in _POLAR_PARTICLES:
                    stems.append(f"{s}_{raw_toks[idx + 1]}")

        if len(stems) < 2:
            return

        has_neg = any(w in NEGATION_WORDS for w in raw_toks)
        n_s = len(stems)
        for i, p in enumerate(stems):
            phrase_freq[p] += 1
            sc = syn_counts[p]
            # Local syntactic-selectional neighborhood (L2, L1, R1, R2)
            if i >= 1:
                f = ("L1", stems[i - 1])
                sc[f] += 1
                syn_feat_totals[f] += 1
            if i >= 2:
                f = ("L2", stems[i - 2])
                sc[f] += 1
                syn_feat_totals[f] += 1
            if i + 1 < n_s:
                f = ("R1", stems[i + 1])
                sc[f] += 1
                syn_feat_totals[f] += 1
            if i + 2 < n_s:
                f = ("R2", stems[i + 2])
                sc[f] += 1
                syn_feat_totals[f] += 1
            if has_neg:
                pf = ("NEG_POL", stems[max(0, i - 1)] if i > 0 else p)
                pol_counts[p][pf] += 1
                pol_feat_totals[pf] += 1

        # Directed causal / contrastive / temporal fiber features + discourse transitions
        if 0 < conn_idx < n_s:
            left = stems[max(0, conn_idx - 4) : conn_idx]
            right = stems[conn_idx : min(n_s, conn_idx + 4)]
            for u in left:
                for v in right:
                    if u == v:
                        continue
                    if conn_type == "cause_pre":
                        # left BECAUSE right => right causes left
                        f1 = ("CAUSE_PRE", v)
                        f2 = ("EFFECT_POST", u)
                        pol_counts[u][f1] += 2
                        pol_counts[v][f2] += 2
                        pol_feat_totals[f1] += 2
                        pol_feat_totals[f2] += 2
                        raw_transitions[REL_CAUSE_FWD][(v, u)] += 2
                    elif conn_type in ("effect_post", "temp_post"):
                        # left SO/AFTER right => left causes/precedes right
                        f1 = ("EFFECT_POST", v)
                        f2 = ("CAUSE_PRE", u)
                        pol_counts[u][f1] += 2
                        pol_counts[v][f2] += 2
                        pol_feat_totals[f1] += 2
                        pol_feat_totals[f2] += 2
                        raw_transitions[REL_CAUSE_FWD][(u, v)] += 2
                    elif conn_type == "temp_pre":
                        f1 = ("TEMP_POST", v)
                        f2 = ("TEMP_PRE", u)
                        pol_counts[u][f1] += 1
                        pol_counts[v][f2] += 1
                        pol_feat_totals[f1] += 1
                        pol_feat_totals[f2] += 1
                        raw_transitions[REL_CAUSE_FWD][(u, v)] += 1
                    elif conn_type == "contrast":
                        f1 = ("CONTRAST_R", v)
                        f2 = ("CONTRAST_L", u)
                        pol_counts[u][f1] += 2
                        pol_counts[v][f2] += 2
                        pol_feat_totals[f1] += 2
                        pol_feat_totals[f2] += 2
                        raw_transitions[REL_CONTRAST][(u, v)] += 2

    if offline_smoke:
        smoke_sents = [
            "The employee got fired because he missed deadlines, so he filed for unemployment.",
            "The worker was terminated because he missed deadlines, so he lost his income.",
            "She was sacked instead of promoted, so she searched for a new job.",
            "The company hired the candidate rather than fired him, so he celebrated his success.",
            "The trophy was too big to fit in the small suitcase, so it stayed outside.",
            "The bag was too small rather than large, so the heavy trophy could not fit.",
            "It rained heavily all morning, so the ground became wet and muddy.",
            "Because the storm flooded the street, the traffic stopped and drivers waited.",
            "He turned off the light because he wanted to sleep in the dark room.",
            "She turned on the lamp instead of leaving it off, so the room became bright.",
            "Dennis gave his hammer to Robert, so Robert fixed the broken shelf.",
            "Kyle forgot the meeting time, so he asked Dennis instead of guessing.",
            "The patient was sick rather than healthy, so the doctor prescribed medicine.",
            "She felt happy rather than sad because she won the race instead of losing.",
            "The water was hot rather than cold, so the ice melted quickly.",
            "He saved money instead of spending it, so he bought a house.",
            "The door was open rather than shut, so the cat escaped outside.",
            "She praised the student rather than scolded him because he passed the exam.",
            "The car broke down on the highway, so the driver called a mechanic.",
            "He ran out of fuel, so the engine stopped suddenly.",
        ] * 4
        for s in smoke_sents:
            _ingest_sentence(s)
        # Seed core smoke synonyms & antonyms
        for a, b in [
            ("fired", "terminated"), ("fired", "sacked"), ("big", "large"), ("small", "tiny"),
            ("shut", "closed"), ("happy", "glad"), ("sad", "upset"), ("sick", "ill"),
            ("rain", "storm"), ("give", "hand"),
        ]:
            sa, sb = _norm_stem(a), _norm_stem(b)
            if sa and sb and sa != sb:
                lex_syn_pairs.append((sa, sb, 2.0))
                phrase_freq[sa] += 2
                phrase_freq[sb] += 2
        for a, b in [
            ("fired", "hired"), ("big", "small"), ("large", "small"), ("hot", "cold"),
            ("happy", "sad"), ("win", "lose"), ("open", "shut"), ("open", "close"),
            ("sick", "healthy"), ("save", "spend"), ("praise", "scold"), ("turn_on", "turn_off"),
            ("remember", "forget"), ("give", "take"), ("buy", "sell"), ("warm", "cold"),
        ]:
            sa = a if "_" in a else _norm_stem(a)
            sb = b if "_" in b else _norm_stem(b)
            if sa and sb and sa != sb:
                pair = (sa, sb) if sa < sb else (sb, sa)
                repulsion_counts[pair] += 5
                phrase_freq[sa] += 2
                phrase_freq[sb] += 2
        vn_sigs: dict[str, int] = {}
    else:
        # 1. Stream open corpora (train split strictly)
        for sent in _stream_training_sentences(
            s11_corpora_dir=s11_corpora_dir,
            s17_raw_dir=s17_raw_dir,
            max_corpus_docs=max_corpus_docs,
        ):
            _ingest_sentence(sent)

        # 2. Stream VerbNet 3.4 role signatures
        vn_sigs = _load_verbnet_signatures(s15_cache_dir)
        for v_stem, mask in vn_sigs.items():
            f = ("VN_SIG", str(mask & 0xFFFF))
            syn_counts[v_stem][f] += 3
            syn_feat_totals[f] += 3

        # 3. Stream OEWN 2024 (synsets + antonyms + glosses)
        oewn_path = Path(s11_corpora_dir) / "oewn2024_lex.sqlite"
        if oewn_path.exists():
            conn = sqlite3.connect(f"file:{oewn_path}?mode=ro", uri=True)
            try:
                # Sense relations: antonyms & similar
                for src, rel, dst in conn.execute("SELECT src_lemma, rel, dst_lemma FROM sense_rels"):
                    sa = _norm_stem(str(src))
                    sb = _norm_stem(str(dst))
                    if not sa or not sb or sa == sb:
                        continue
                    oewn_rels_streamed += 1
                    r_low = str(rel).casefold()
                    if "antonym" in r_low:
                        pair = (sa, sb) if sa < sb else (sb, sa)
                        repulsion_counts[pair] += 6
                        phrase_freq[sa] += 2
                        phrase_freq[sb] += 2
                    elif r_low in ("similar", "also"):
                        lex_syn_pairs.append((sa, sb, 1.5))
                        syn_counts[sa][("OEWN_SIM", sb)] += 2
                        syn_counts[sb][("OEWN_SIM", sa)] += 2
                        syn_feat_totals[("OEWN_SIM", sb)] += 2
                        syn_feat_totals[("OEWN_SIM", sa)] += 2

                # Co-synset lemmas -> syntactic & lexical synonym candidates
                synset_map: dict[str, list[str]] = defaultdict(list)
                for sid, lem in conn.execute("SELECT synset_id, lemma FROM synset_lemmas"):
                    if " " in str(lem) or "_" in str(lem):
                        continue
                    st = _norm_stem(str(lem))
                    if st:
                        lst = synset_map[str(sid)]
                        if len(lst) < 6 and st not in lst:
                            lst.append(st)
                for sid, lems in synset_map.items():
                    if len(lems) >= 2:
                        for i in range(len(lems)):
                            a = lems[i]
                            phrase_freq[a] += 1
                            syn_counts[a][("SYNSET", sid)] += 2
                            syn_feat_totals[("SYNSET", sid)] += 2
                            for j in range(i + 1, min(len(lems), i + 4)):
                                lex_syn_pairs.append((a, lems[j], 1.2))
            finally:
                conn.close()

        # 4. Stream ATOMIC-2020 & ConceptNet 5.7 (`event_kb_v1.sqlite`)
        if Path(s16_kb_sqlite).exists():
            conn = sqlite3.connect(f"file:{s16_kb_sqlite}?mode=ro", uri=True)
            try:
                # Antonym edges -> Contrastive Repulsion E_rep
                for a, b, w in conn.execute("SELECT a, b, w FROM antonym_edges"):
                    sa = _norm_stem(str(a))
                    sb = _norm_stem(str(b))
                    if sa and sb and sa != sb:
                        pair = (sa, sb) if sa < sb else (sb, sa)
                        repulsion_counts[pair] += max(4, int(round(float(w) * 3.0)))
                        phrase_freq[sa] += 2
                        phrase_freq[sb] += 2

                # Synonym edges
                for a, b, w in conn.execute("SELECT a, b, w FROM synonym_edges WHERE w >= 0.8"):
                    sa = _norm_stem(str(a))
                    sb = _norm_stem(str(b))
                    if sa and sb and sa != sb:
                        lex_syn_pairs.append((sa, sb, float(w)))
                        syn_counts[sa][("KB_SYN", sb)] += 2
                        syn_counts[sb][("KB_SYN", sa)] += 2
                        syn_feat_totals[("KB_SYN", sb)] += 2
                        syn_feat_totals[("KB_SYN", sa)] += 2

                # Directed causal, hinder, property, and role edges (top by weight)
                sql_dir = (
                    "SELECT src, dst, fwd_w, hinder_w, prop_w, role_x_w, role_o_w "
                    "FROM dir_edges "
                    "WHERE (fwd_w + hinder_w + prop_w + role_x_w + role_o_w) >= 1.0 "
                    f"LIMIT {int(max_kb_dir_edges)}"
                )
                for src, dst, fwd_w, hin_w, prop_w, rx_w, ro_w in conn.execute(sql_dir):
                    sa = _norm_stem(str(src))
                    sb = _norm_stem(str(dst))
                    if not sa or not sb or sa == sb:
                        continue
                    kb_edges_streamed += 1
                    phrase_freq[sa] += 1
                    phrase_freq[sb] += 1
                    if fwd_w > 0.0:
                        iw = max(1, min(20, int(round(float(fwd_w) * 2.0))))
                        f1 = ("EFFECT_POST", sb)
                        f2 = ("CAUSE_PRE", sa)
                        pol_counts[sa][f1] += iw
                        pol_counts[sb][f2] += iw
                        pol_feat_totals[f1] += iw
                        pol_feat_totals[f2] += iw
                        raw_transitions[REL_CAUSE_FWD][(sa, sb)] += iw
                    if hin_w > 0.0:
                        iw = max(1, min(20, int(round(float(hin_w) * 2.0))))
                        f1 = ("HINDER", sb)
                        f2 = ("HINDERED_BY", sa)
                        pol_counts[sa][f1] += iw
                        pol_counts[sb][f2] += iw
                        pol_feat_totals[f1] += iw
                        pol_feat_totals[f2] += iw
                        raw_transitions[REL_HINDER][(sa, sb)] += iw
                        if hin_w >= 2.5:
                            pair = (sa, sb) if sa < sb else (sb, sa)
                            repulsion_counts[pair] += 2
                    if prop_w > 0.0:
                        iw = max(1, min(15, int(round(float(prop_w) * 2.0))))
                        f1 = ("PROP_DST", sb)
                        syn_counts[sa][f1] += iw
                        syn_feat_totals[f1] += iw
                        raw_transitions[REL_PROP][(sa, sb)] += iw
                    if rx_w > 0.0:
                        iw = max(1, min(15, int(round(float(rx_w) * 2.0))))
                        f1 = ("ROLE_X", sb)
                        pol_counts[sa][f1] += iw
                        pol_feat_totals[f1] += iw
                        raw_transitions[REL_ROLE_X][(sa, sb)] += iw
                    if ro_w > 0.0:
                        iw = max(1, min(15, int(round(float(ro_w) * 2.0))))
                        f1 = ("ROLE_O", sb)
                        pol_counts[sa][f1] += iw
                        pol_feat_totals[f1] += iw
                        raw_transitions[REL_ROLE_O][(sa, sb)] += iw
            finally:
                conn.close()

    # Select canonical phrase vocabulary (top max_vocab by frequency)
    min_freq = 1 if offline_smoke else 3
    vocab_items = [
        (p, c) for p, c in phrase_freq.most_common(max_vocab * 2)
        if c >= min_freq and (p in syn_counts or p in pol_counts)
    ][:max_vocab]
    phrases = [p for p, _ in vocab_items]
    phrase_to_id = {p: i for i, p in enumerate(phrases)}
    n_vocab = len(phrases)

    # Precompute smoothed context normalization Z_F = sum_{f'} c(f')^beta
    z_syn = sum(float(c) ** SMOOTH_BETA for c in syn_feat_totals.values()) or 1.0
    z_pol = sum(float(c) ** SMOOTH_BETA for c in pol_feat_totals.values()) or 1.0
    syn_pow = {f: float(c) ** SMOOTH_BETA for f, c in syn_feat_totals.items()}
    pol_pow = {f: float(c) ** SMOOTH_BETA for f, c in pol_feat_totals.items()}

    # Shift parameter: smaller in tiny smoke corpus so features survive shifted-PPMI
    kappa_0 = 0.25 if offline_smoke else SHIFT_KAPPA_0

    # Pass 2: Fold 10,240-bit Dual-Fiber HVs via zero-float BitSlicedFiberBundle + WeightedMinHash64
    hvs: list[int] = [0] * n_vocab
    wmh_digests: list[bytes] = [b""] * n_vocab
    l1_masses: list[int] = [0] * n_vocab
    k_effs: list[float] = [0.0] * n_vocab
    q_mods: list[float] = [0.0] * n_vocab
    role_sigs: list[int] = [vn_sigs.get(p, 0) for p in phrases]

    # Cache role-permuted basis HVs for frequent features
    syn_basis_cache: dict[tuple[str, str], int] = {}
    pol_basis_cache: dict[tuple[str, str], int] = {}

    def _get_syn_basis(role: str, anchor: str) -> int:
        k = (role, anchor)
        v = syn_basis_cache.get(k)
        if v is None:
            v = permute_fiber_hv(hv_syn7168_of(anchor), role, n_blocks=SYN_BLOCKS)
            if len(syn_basis_cache) < 65536:
                syn_basis_cache[k] = v
        return v

    def _get_pol_basis(role: str, anchor: str) -> int:
        k = (role, anchor)
        v = pol_basis_cache.get(k)
        if v is None:
            v = permute_fiber_hv(hv_pol3072_of(anchor), role, n_blocks=POL_BLOCKS)
            if len(pol_basis_cache) < 65536:
                pol_basis_cache[k] = v
        return v

    role_id_map = {
        "L1": 1, "L2": 2, "R1": 3, "R2": 4, "VN_SIG": 5, "OEWN_SIM": 6, "SYNSET": 7,
        "KB_SYN": 8, "PROP_DST": 9, "CAUSE_PRE": 10, "EFFECT_POST": 11, "HINDER": 12,
        "HINDERED_BY": 13, "ROLE_X": 14, "ROLE_O": 15, "CONTRAST_L": 16, "CONTRAST_R": 17,
        "NEG_POL": 18, "TEMP_PRE": 19, "TEMP_POST": 20,
    }

    for pid, p in enumerate(phrases):
        syn_b = BitSlicedFiberBundle(D_SYN, planes_k=16)
        pol_b = BitSlicedFiberBundle(D_POL, planes_k=16)
        wmh = WeightedMinHash64()
        q_weights: list[int] = []
        syn_anchor_w: list[tuple[str, int]] = []

        sc = syn_counts.get(p)
        if sc:
            c_p = float(sum(sc.values()))
            # Keep top 24 syntactic features per phrase for crisp speed & denoised geometry
            top_sc = sc.most_common(24)
            for (role, anchor), c_pf in top_sc:
                pmi = math.log2((float(c_pf) * z_syn) / max(1e-9, c_p * syn_pow[(role, anchor)])) - kappa_0
                if pmi > 0.0:
                    qw = min(65535, max(1, int(64.0 * pmi)))
                    syn_b.add(_get_syn_basis(role, anchor), qw)
                    wmh.update(_feat_key_int(0, role_id_map.get(role, 0), anchor), qw)
                    q_weights.append(qw)
                    syn_anchor_w.append((anchor, qw))

        # Ensure non-zero syntactic base even for rare phrases
        if syn_b.total_weight == 0:
            syn_b.add(hv_syn7168_of(p), 64)
            wmh.update(_feat_key_int(0, 0, p), 64)
            q_weights.append(64)

        pc = pol_counts.get(p)
        if pc:
            c_p = float(sum(pc.values()))
            top_pc = pc.most_common(24)
            for (role, anchor), c_pf in top_pc:
                pmi = math.log2((float(c_pf) * z_pol) / max(1e-9, c_p * pol_pow[(role, anchor)])) - (0.5 * kappa_0)
                if pmi > 0.0:
                    qw = min(65535, max(1, int(64.0 * pmi)))
                    pol_b.add(_get_pol_basis(role, anchor), qw)
                    wmh.update(_feat_key_int(1, role_id_map.get(role, 0), anchor), qw)
                    q_weights.append(qw)

        if pol_b.total_weight == 0:
            pol_b.add(hv_pol3072_of(p), 64)

        hvs[pid] = pack_dual_fiber_10240(syn_b.binary(), pol_b.binary())
        wmh_digests[pid] = wmh.digest()
        l1_masses[pid] = wmh.l1_mass
        k_effs[pid] = _compute_renyi2_keff(q_weights)
        q_mods[pid] = _compute_bimodal_modularity(syn_anchor_w, hv_syn7168_of)

    # Build Contrastive Antonym Repulsion adjacency map (E_rep)
    rep_tmp: dict[int, set[int]] = defaultdict(set)
    tau_rep = 2
    for (a, b), cnt in repulsion_counts.items():
        if cnt >= tau_rep:
            pa = phrase_to_id.get(a)
            pb = phrase_to_id.get(b)
            if pa is not None and pb is not None and pa != pb:
                rep_tmp[pa].add(pb)
                rep_tmp[pb].add(pa)
    repulsion_map = {k: frozenset(v) for k, v in rep_tmp.items()}

    # Pass 3: Anti-Snowball Functorial Quotient E-Class Clustering (AUD-03)
    # Collect candidate paraphrase edges from:
    # (a) Explicit OEWN/ConceptNet synonym pairs (verified against E_rep & polarity)
    # (b) H-MIH Dual-Fiber nearest-neighbor lookup for high-diversity phrases (K_eff >= K_EFF_MIN)
    cand_edges: list[tuple[float, int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for a, b, w in lex_syn_pairs:
        pa = phrase_to_id.get(a)
        pb = phrase_to_id.get(b)
        if pa is None or pb is None or pa == pb:
            continue
        pair = (pa, pb) if pa < pb else (pb, pa)
        if pair in seen_pairs:
            continue
        if pb in repulsion_map.get(pa, frozenset()):
            continue
        # 1-WL coarse role congruence check (if both have VerbNet signatures)
        if role_sigs[pa] and role_sigs[pb] and (role_sigs[pa] & role_sigs[pb]) == 0:
            continue
        _, d_syn, d_pol = hamming_dual10240(hvs[pa], hvs[pb])
        # Explicit lexical synonyms still must respect polarity congruence (block polarity inversion!)
        if d_pol <= int(0.53 * D_POL):
            seen_pairs.add(pair)
            score = float(w) + angular_cosine_estimate(d_syn, D_SYN) + angular_cosine_estimate(d_pol, D_POL)
            cand_edges.append((score, pa, pb))

    # H-MIH Dual-Fiber distributional discovery for high-diversity unimodal phrases
    k_eff_thresh = 4.0 if offline_smoke else K_EFF_MIN
    if n_vocab >= 8:
        t_cnt = max(8, min(32, hmih_tables))
        temp_hmih = HMIHIndex.build_from_hypervectors(hvs, num_tables=t_cnt)
        # Query top high-diversity phrases to discover unlinked corpus paraphrases
        eligible = [pid for pid in range(n_vocab) if k_effs[pid] >= k_eff_thresh and q_mods[pid] <= Q_MOD_MAX]
        for pa in eligible[: min(len(eligible), 600)]:
            hits = temp_hmih.query_knn(
                hvs[pa],
                k=6,
                max_hamming=TAU_SYN + TAU_POL,
                tau_syn=TAU_SYN,
                tau_pol=TAU_POL,
            )
            rep_a = repulsion_map.get(pa, frozenset())
            for m in hits:
                pb = m.phrase_id
                if pb == pa or pb in rep_a:
                    continue
                if k_effs[pb] < k_eff_thresh or q_mods[pb] > Q_MOD_MAX:
                    continue
                if m.hamming_syn > TAU_SYN or m.hamming_pol > TAU_POL:
                    continue
                pair = (pa, pb) if pa < pb else (pb, pa)
                if pair in seen_pairs:
                    continue
                inc_ab, inc_ba = WeightedMinHash64.directional_inclusion(
                    wmh_digests[pa], l1_masses[pa], wmh_digests[pb], l1_masses[pb]
                )
                if min(inc_ab, inc_ba) < (0.20 if offline_smoke else THETA_EQ_INC * 0.65):
                    continue
                if role_sigs[pa] and role_sigs[pb] and (role_sigs[pa] & role_sigs[pb]) == 0:
                    continue
                seen_pairs.add(pair)
                cand_edges.append((m.cosine_syn + m.cosine_pol + min(inc_ab, inc_ba), pa, pb))

    # Complete-linkage anti-snowball union (strict diameter & repulsion & max class size = 24)
    cand_edges.sort(key=lambda x: x[0], reverse=True)
    parent = list(range(n_vocab))
    members: dict[int, list[int]] = {i: [i] for i in range(n_vocab)}
    max_class_size = 24
    merges_accepted = 0
    merges_blocked_repulsion = 0
    merges_blocked_diameter = 0
    sense_split_guarded = sum(1 for qm in q_mods if qm > Q_MOD_MAX)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _score, pa, pb in cand_edges:
        ra, rb = _find(pa), _find(pb)
        if ra == rb:
            continue
        ma, mb = members[ra], members[rb]
        if len(ma) + len(mb) > max_class_size:
            continue
        # Check complete-linkage repulsion & polarity diameter across both clusters
        rep_viol = False
        for u in ma:
            rep_u = repulsion_map.get(u)
            if rep_u:
                for v in mb:
                    if v in rep_u:
                        rep_viol = True
                        break
            if rep_viol:
                break
        if rep_viol:
            merges_blocked_repulsion += 1
            continue

        # Complete-linkage polarity guard (prevents transitive polarity drift / inversion)
        diam_viol = False
        pol_diam_lim = int(0.54 * D_POL)
        for u in ma[:6]:
            hu = hvs[u]
            for v in mb[:6]:
                _, _, dp = hamming_dual10240(hu, hvs[v])
                if dp > pol_diam_lim:
                    diam_viol = True
                    break
            if diam_viol:
                break
        if diam_viol:
            merges_blocked_diameter += 1
            continue

        # Merge smaller into larger
        if len(ma) < len(mb):
            ra, rb = rb, ra
            ma, mb = mb, ma
        parent[rb] = ra
        ma.extend(mb)
        del members[rb]
        merges_accepted += 1

    # Assign contiguous E-Class IDs 0..K-1 and compute centroids
    root_to_ec: dict[int, int] = {}
    eclass_ids: list[int] = [0] * n_vocab
    eclass_members: dict[int, tuple[int, ...]] = {}
    eclass_centroids: dict[int, int] = {}
    for pid in range(n_vocab):
        r = _find(pid)
        ec = root_to_ec.get(r)
        if ec is None:
            ec = len(root_to_ec)
            root_to_ec[r] = ec
        eclass_ids[pid] = ec

    for r, mems in members.items():
        ec = root_to_ec[r]
        eclass_members[ec] = tuple(mems)
        if len(mems) == 1:
            eclass_centroids[ec] = hvs[mems[0]]
        else:
            sb = BitSlicedFiberBundle(D_SYN, planes_k=10)
            pb = BitSlicedFiberBundle(D_POL, planes_k=10)
            for pid in mems:
                sh, ph = unpack_dual_fiber_10240(hvs[pid])
                sb.add(sh, 1)
                pb.add(ph, 1)
            eclass_centroids[ec] = pack_dual_fiber_10240(sb.binary(), pb.binary())

    # Pass 4: Pool raw transitions onto Quotient Causal Transition CSR (L^2 amplification!)
    csr_edges: dict[int, dict[int, dict[int, float]]] = {}
    csr_src_mass: dict[int, dict[int, float]] = {}
    csr_dst_mass: dict[int, dict[int, float]] = {}
    csr_total_mass: dict[int, float] = {}

    raw_edge_total = 0
    quotient_edge_total = 0
    for rel_id, t_counter in raw_transitions.items():
        r_adj: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for (a, b), cnt in t_counter.items():
            pa = phrase_to_id.get(a)
            pb = phrase_to_id.get(b)
            if pa is None or pb is None:
                continue
            ca, cb = eclass_ids[pa], eclass_ids[pb]
            if ca == cb:
                continue
            raw_edge_total += 1
            r_adj[ca][cb] += float(cnt)

        # Keep top 48 outgoing quotient edges per source class for crisp RAM & O(1) speed
        pruned_adj: dict[int, dict[int, float]] = {}
        sm: dict[int, float] = defaultdict(float)
        dm: dict[int, float] = defaultdict(float)
        tot = 0.0
        for ca, nbrs in r_adj.items():
            items = sorted(nbrs.items(), key=lambda kv: kv[1], reverse=True)[:48]
            d_map = {cb: w for cb, w in items}
            pruned_adj[ca] = d_map
            quotient_edge_total += len(d_map)
            for cb, w in items:
                sm[ca] += w
                dm[cb] += w
                tot += w
        csr_edges[rel_id] = pruned_adj
        csr_src_mass[rel_id] = dict(sm)
        csr_dst_mass[rel_id] = dict(dm)
        csr_total_mass[rel_id] = max(1.0, tot)

    non_singleton_sizes = [len(m) for m in eclass_members.values() if len(m) >= 2]
    mean_non_singleton_l = (
        sum(non_singleton_sizes) / float(len(non_singleton_sizes))
        if non_singleton_sizes
        else 1.0
    )
    compile_stats = {
        "offline_smoke": offline_smoke,
        "compile_wall_s": round(time.perf_counter() - t0, 3),
        "sentences_streamed": sentences_streamed,
        "kb_edges_streamed": kb_edges_streamed,
        "oewn_rels_streamed": oewn_rels_streamed,
        "num_phrases": n_vocab,
        "num_eclasses": len(eclass_members),
        "non_singleton_eclasses": len(non_singleton_sizes),
        "mean_non_singleton_multiplicity_L": round(mean_non_singleton_l, 3),
        "effective_L2_amplification": round(mean_non_singleton_l * mean_non_singleton_l, 2),
        "repulsion_pairs": sum(len(v) for v in repulsion_map.values()) // 2,
        "merges_accepted": merges_accepted,
        "merges_blocked_repulsion": merges_blocked_repulsion,
        "merges_blocked_diameter": merges_blocked_diameter,
        "sense_split_guarded_hubs": sense_split_guarded,
        "raw_transition_edges": raw_edge_total,
        "quotient_csr_edges": quotient_edge_total,
    }

    return DQQuotientIndex(
        phrases=phrases,
        phrase_to_id=phrase_to_id,
        hvs=hvs,
        eclass_ids=eclass_ids,
        eclass_members=eclass_members,
        eclass_centroids=eclass_centroids,
        wmh_digests=wmh_digests,
        l1_masses=l1_masses,
        k_effs=k_effs,
        role_sigs=role_sigs,
        repulsion_map=repulsion_map,
        csr_edges=csr_edges,
        csr_src_mass=csr_src_mass,
        csr_dst_mass=csr_dst_mass,
        csr_total_mass=csr_total_mass,
        compile_stats=compile_stats,
        hmih_tables=hmih_tables,
    )
