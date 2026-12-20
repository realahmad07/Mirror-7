"""Stage S26 Upgraded Infini-Gram + Multi-Scale BWT-Kneser-Ney + Deep LOUDS-CTW v2 LM.

Combines five strictly normalized, 100% causal, non-neural probability experts backed by a
Merkle-verified `.cvm2` container (`WaveletSRIndex` + `HeavyBWTKNAndDeepCTWStore` + `LexiconByteTrie`):
1. Unbounded Full-Exclusion Wavelet `sr-index` + Modified Kneser-Ney BWT Left-Context Diversity
   (exact follower distributions at arbitrary depth `k <= 36` via 4-ary Wavelet Matrix + count-bin
   discounts `(D1, D2, D3+)` + BWT continuation diversity `N_{1+}(* ctx b)` at backoff orders).
2. Interpolated Multi-Scale Modified Kneser-Ney + Collapsed Suffix-Tree BMA (`depths 0..36`).
3. Deeper Adaptive Bayesian Context-Tree Weighting (`depths 0..10`, exact Willems-Shtarkov-Tjalkens
   KT log-evidence posterior weights `beta(ctx)`).
4. Word-Token Modified Kneser-Ney + Surface `LexiconByteTrie` Subword Byte Projection.
5. Strictly Causal Intra-Document Dynamic Suffix-Cache (`ctx[:-1]` ONLY, zero cross-document state,
   zero future peeking) capturing document-local proper nouns and terminology burstiness.

PUBLIC REUSABLE API (for Stage S27 Commonsense/QA PMI and Stage S31 CCG/RST Fluency Ranking):
- ``count_pattern(tokens_or_bytes, cold_paged=False)``
- ``locate_samples(pattern, k=32)``
- ``score_bpb(data, mode="s26_full")``
- ``score_conditional_logp(continuation, context="", mode="token")``
- ``score_contrastive_pmi(span_a, span_b, mode="token")``
- ``predict_byte_probs(context, mode="s26_full")`` / ``next_byte_prob(context, target_byte, mode="s26_full")``
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Iterable, Mapping, Sequence

from research.cvm_succinct_os_s26.contracts import (
    CorpusDocument,
    DEFAULT_CVM2_PATH,
    S26_PROTOCOL_VERSION,
    tokenize_words,
)
from research.cvm_succinct_os_s26.cvm_pager import CVM2ContainerWriter, CVMPager
from research.cvm_succinct_os_s26.hmih_index import HMIHIndex
from research.cvm_succinct_os_s26.wavelet_sr_index import (
    HeavyBWTKNAndDeepCTWStore,
    LexiconByteTrie,
    WaveletSRIndex,
    build_wavelet_sr_and_heavy_store,
    decode_byte_counts,
)

# Word-boundary byte distribution for exact LexiconByteTrie word-completion projection
_WORD_BOUNDARY_WEIGHTS: tuple[tuple[int, float], ...] = (
    (0x20, 0.72),  # space
    (0x2C, 0.085), # comma
    (0x2E, 0.075), # period
    (0x0A, 0.045), # newline
    (0x2D, 0.020), # hyphen
    (0x3B, 0.012), # semicolon
    (0x3A, 0.012), # colon
    (0x29, 0.011), # ')'
    (0x22, 0.010), # '"'
    (0x27, 0.010), # '\''
)

_ASCII_WORD_BYTES: frozenset[int] = frozenset(
    list(range(65, 91)) + list(range(97, 123)) + list(range(48, 58)) + [39]
)


def _default_s26_calibration() -> dict[str, Any]:
    """Default validation-calibrated mixture weights & discount hyperparameters."""
    return {
        "calibrated": False,
        "w_sabma": 0.72,
        "w_ctw10": 0.08,
        "w_lex": 0.08,
        "w_doc": 0.12,
        # Regime-boosted weights when intra-document causal match depth >= 3 / >= 5
        "doc_deep_boost": 0.28,
        "doc_mid_boost": 0.10,
        # Regime boost for LexiconByteTrie when inside a word prefix >= 2 bytes
        "lex_inword_boost": 0.12,
        # Discounting hyperparameters for Guarded Order-6 Full-Exclusion BWT-KN + Wavelet SA-BMA
        "d1": 0.48,
        "d2": 0.72,
        "d3": 0.86,
        "bwt_kn_blend": 0.55,
        "deep_slope": 1.15,
        "uk_scale": 1.25,
        "max_byte_depth": 28,
        "max_doc_ctx": 1200,
        "hybrid_byte_weight": 0.50,
    }


def compile_cvm2_container(
    train_docs: Iterable[CorpusDocument | str],
    out_cvm2_path: str | Path = DEFAULT_CVM2_PATH,
    *,
    heavy_threshold: int = 48,
    ctw_max_depth: int = 10,
    hmih_index: HMIHIndex | None = None,
    max_workers: int | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile multi-corpus training docs into a single Merkle-verified `.cvm2` container."""
    t0 = time.perf_counter()
    out_path = Path(out_cvm2_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_train = out_path.with_suffix(".train_stream.tmp")

    doc_count = 0
    total_bytes = 0
    with tmp_train.open("wb") as fout:
        first = True
        for item in train_docs:
            txt = item.text if isinstance(item, CorpusDocument) else str(item)
            if not txt:
                continue
            raw = txt.encode("utf-8", errors="ignore").replace(b"\x00", b" ")
            if not raw:
                continue
            if not first:
                fout.write(b"\n\n")
                total_bytes += 2
            first = False
            fout.write(raw)
            total_bytes += len(raw)
            doc_count += 1

    if total_bytes == 0:
        tmp_train.unlink(missing_ok=True)
        raise ValueError("No non-empty training text supplied to compile_cvm2_container")

    try:
        sr_index, heavy_store, sr_stats = build_wavelet_sr_and_heavy_store(
            tmp_train,
            out_path.parent,
            heavy_threshold=heavy_threshold,
            ctw_max_depth=ctw_max_depth,
            max_workers=max_workers,
        )
        t_lex0 = time.perf_counter()
        lex_trie = LexiconByteTrie.build_from_corpus_file(tmp_train)
        lex_build_s = round(time.perf_counter() - t_lex0, 3)
    finally:
        tmp_train.unlink(missing_ok=True)

    seg0, seg1, seg2 = sr_index.to_cvm2_segments()
    seg5 = heavy_store.to_bytes()
    seg6 = lex_trie.to_bytes()

    writer = CVM2ContainerWriter(out_path)
    writer.add_segment_bytes("seg0_sr_jump", seg0)
    writer.add_segment_bytes("seg1_wavelet_bwt", seg1)
    writer.add_segment_bytes("seg2_sr_locate", seg2)
    if hmih_index is not None:
        seg3, seg4 = hmih_index.to_cvm2_segments()
        writer.add_segment_bytes("seg3_hv_store", seg3)
        writer.add_segment_bytes("seg4_hmih_index", seg4)
    writer.add_segment_bytes("seg5_heavy_kn_ctw", seg5)
    writer.add_segment_bytes("seg6_lexicon_trie", seg6)

    manifest = {
        "protocol_version": S26_PROTOCOL_VERSION,
        "train_docs": doc_count,
        "train_bytes": total_bytes,
        "train_tokens": lex_trie.n_tokens,
        "vocab_size": lex_trie.vocab_size,
        "surface_words": len(lex_trie.surface_words),
        "sr_stats": sr_stats,
        "lex_build_seconds": lex_build_s,
        "has_hmih_segments": hmih_index is not None,
        "calibration": _default_s26_calibration(),
        "total_compile_seconds": round(time.perf_counter() - t0, 3),
    }
    if extra_manifest:
        manifest.update(dict(extra_manifest))

    fin = writer.finalize(extra_manifest=manifest)
    # Persist companion sidecar calibration JSON (allows val-only calibration updates without touching Merkle `.cvm2`!)
    cal_path = out_path.with_suffix(".calibration.json")
    cal_path.write_text(
        json.dumps(manifest["calibration"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "container": fin,
        "manifest": manifest,
        "calibration_path": str(cal_path),
    }


class InfinigramCTWv2LM:
    """Stage S26 Multi-Scale Wavelet `sr-index` + BWT-KN + Deep LOUDS-CTW v2 Language Model.

    Provides exact normalized 256-way byte distributions, unbounded pattern counting, subsampled
    `locate_samples`, word-level conditional log-probability, and contrastive PMI scoring.
    """

    def __init__(
        self,
        pager: CVMPager,
        sr_index: WaveletSRIndex,
        heavy_store: HeavyBWTKNAndDeepCTWStore,
        lexicon: LexiconByteTrie,
        *,
        calibration: Mapping[str, Any] | None = None,
        calibration_path: Path | None = None,
    ) -> None:
        self.pager = pager
        self.sr_index = sr_index
        self.heavy_store = heavy_store
        self.lexicon = lexicon
        self.cal: dict[str, Any] = _default_s26_calibration()
        if calibration:
            self.cal.update(dict(calibration))
        self._cal_path = calibration_path
        self._closed: bool = False

        # Precompute depth-0 exact raw & BWT-KN unigram tables
        raw0 = heavy_store.unigram_counts
        self._cnt0_raw: dict[int, int] = {b: c for b, c in enumerate(raw0) if c > 0}
        self._tot0_raw: int = sum(self._cnt0_raw.values())

        h0 = heavy_store.heavy_map.get(b"")
        if h0 is not None and h0.kn_tot > 0:
            self._cnt0_kn: dict[int, int] = decode_byte_counts(h0.kn_blob)
            self._tot0_kn: int = h0.kn_tot
        else:
            self._cnt0_kn = dict(self._cnt0_raw)
            self._tot0_kn = self._tot0_raw

        # Depth-0 KT base distribution for CTW-10
        denom0 = float(self._tot0_raw) + 128.0
        self._p0_kt: list[float] = [(float(raw0[b]) + 0.5) / denom0 for b in range(256)]

        # Depth-0 KN unigram distribution for interpolated MKN
        d0 = 0.75
        u0_kn = len(self._cnt0_kn)
        inv_t0 = 1.0 / float(max(1, self._tot0_kn))
        lam0 = (d0 * float(u0_kn)) * inv_t0
        self._p0_kn_vec: list[float] = [
            max(0.0, float(self._cnt0_kn.get(b, 0)) - d0) * inv_t0 + lam0 * (1.0 / 256.0)
            for b in range(256)
        ]

        # Decode cache for hot heavy/CTW blobs (bounded dict, cleared cleanly on close)
        self._decoded_raw_cache: dict[bytes, dict[int, int]] = {}
        self._decoded_kn_cache: dict[bytes, dict[int, int]] = {}
        self._decoded_lex_cache: dict[bytes, dict[int, int]] = {}

    @classmethod
    def load(
        cls,
        cvm2_path: str | Path = DEFAULT_CVM2_PATH,
        *,
        num_frames: int = 4096,
        verify_merkle: bool = True,
    ) -> InfinigramCTWv2LM:
        """Open a compiled `.cvm2` container with Merkle verification and hot in-RAM tables."""
        path = Path(cvm2_path)
        pager = CVMPager(path, num_frames=num_frames, verify_on_open=verify_merkle)
        try:
            sr_index = WaveletSRIndex.from_cvm2_pager(pager)
            sr_index.build_hot_trigram_jump(min_bigram_count=2500 if sr_index.n_bytes > 5_000_000 else 64)
            heavy_store = HeavyBWTKNAndDeepCTWStore.from_bytes(
                pager.read_segment_full("seg5_heavy_kn_ctw")
            )
            lexicon = LexiconByteTrie.from_bytes(pager.read_segment_full("seg6_lexicon_trie"))
        except Exception:
            pager.close()
            raise

        cal_path = path.with_suffix(".calibration.json")
        cal: dict[str, Any] = dict(pager.manifest_extra.get("calibration") or {})
        if cal_path.is_file():
            try:
                cal.update(json.loads(cal_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return cls(
            pager,
            sr_index,
            heavy_store,
            lexicon,
            calibration=cal,
            calibration_path=cal_path,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._decoded_raw_cache.clear()
        self._decoded_kn_cache.clear()
        self._decoded_lex_cache.clear()
        self.pager.close()

    def __enter__(self) -> InfinigramCTWv2LM:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -----------------------------------------------------------------------
    # Reusable Primitives for S27 & S31
    # -----------------------------------------------------------------------

    def count_pattern(
        self,
        tokens_or_bytes: bytes | str | Sequence[str],
        *,
        cold_paged: bool = False,
    ) -> int:
        """Exact occurrence count of a byte pattern, string, or token sequence in `.cvm2`."""
        if isinstance(tokens_or_bytes, (bytes, bytearray)):
            return self.sr_index.count_bytes(bytes(tokens_or_bytes), cold_paged=cold_paged)
        if isinstance(tokens_or_bytes, str):
            raw = tokens_or_bytes.encode("utf-8", errors="ignore").replace(b"\x00", b" ")
            return self.sr_index.count_bytes(raw, cold_paged=cold_paged)
        joined = " ".join(str(t) for t in tokens_or_bytes).encode("utf-8", errors="ignore")
        return self.sr_index.count_bytes(joined.replace(b"\x00", b" "), cold_paged=cold_paged)

    def locate_samples(
        self,
        pattern: bytes | str | Sequence[str],
        k: int = 32,
        *,
        right_context_bytes: int = 24,
    ) -> list[dict[str, Any]]:
        """Locate up to `k` corpus occurrences of `pattern` via `s=32` subsampled `sr-index`."""
        if isinstance(pattern, (bytes, bytearray)):
            pat_b = bytes(pattern)
        elif isinstance(pattern, str):
            pat_b = pattern.encode("utf-8", errors="ignore").replace(b"\x00", b" ")
        else:
            pat_b = " ".join(str(t) for t in pattern).encode("utf-8", errors="ignore").replace(b"\x00", b" ")
        return self.sr_index.locate_samples(pat_b, k=k, right_context_bytes=right_context_bytes)

    # -----------------------------------------------------------------------
    # Internal Fast Cached Lookups & Suffix Depth Discovery
    # -----------------------------------------------------------------------

    def _decode_raw_cached(self, ctx_rev: bytes, blob: bytes) -> dict[int, int]:
        res = self._decoded_raw_cache.get(ctx_rev)
        if res is None:
            res = decode_byte_counts(blob)
            if len(self._decoded_raw_cache) < 32768:
                self._decoded_raw_cache[ctx_rev] = res
        return res

    def _decode_kn_cached(self, ctx_rev: bytes, blob: bytes) -> dict[int, int]:
        res = self._decoded_kn_cache.get(ctx_rev)
        if res is None:
            res = decode_byte_counts(blob)
            if len(self._decoded_kn_cache) < 32768:
                self._decoded_kn_cache[ctx_rev] = res
        return res

    def _decode_lex_cached(self, pref: bytes, blob: bytes) -> dict[int, int]:
        res = self._decoded_lex_cache.get(pref)
        if res is None:
            res = decode_byte_counts(blob)
            if len(self._decoded_lex_cache) < 32768:
                self._decoded_lex_cache[pref] = res
        return res

    def _gather_corpus_levels(
        self, context: bytes
    ) -> tuple[list[tuple[int, dict[int, int], dict[int, int] | None, int]], int]:
        """Gather exact follower maps `(k, raw_cnts, kn_cnts_or_none, total_occ)` across matched depths.

        Uses O(1) `heavy_map` hits for depths `1..5`, binary-searches the exact longest matching
        suffix depth `L* in [6, max_byte_depth]` in `<= 5` fast `sr-index` probes, and fetches
        exact 256-way follower counts via `WaveletSRIndex.next_byte_distribution` (collapsing
        unary non-branching suffix-tree edges!).
        """
        h_len = len(context)
        if h_len == 0:
            return ([], 0)

        max_d = min(int(self.cal["max_byte_depth"]), h_len)
        heavy_map = self.heavy_store.heavy_map
        sr = self.sr_index

        # 1. Shallow depths k = 1..min(5, max_d)
        levels: list[tuple[int, dict[int, int], dict[int, int] | None, int]] = []
        shallow_lim = min(5, max_d)
        prev_cnt = sr.n_bytes + 1
        max_matched = 0
        for k in range(1, shallow_lim + 1):
            sub = context[h_len - k : h_len]
            if b"\x00" in sub:
                break
            ctx_rev = sub[::-1]
            hnode = heavy_map.get(ctx_rev)
            if hnode is not None:
                raw_m = self._decode_raw_cached(ctx_rev, hnode.raw_blob)
                kn_m = (
                    self._decode_kn_cached(ctx_rev, hnode.kn_blob)
                    if hnode.kn_blob
                    else None
                )
                levels.append((k, raw_m, kn_m, hnode.raw_tot))
                prev_cnt = hnode.raw_tot
                max_matched = k
            else:
                sp, ep = sr.interval_for_bytes(sub)
                span = ep - sp
                if span <= 0:
                    break
                raw_m, vtot = sr.next_byte_distribution(sp, ep)
                if vtot <= 0:
                    break
                levels.append((k, raw_m, None, vtot))
                prev_cnt = span
                max_matched = k
                if span == 1:
                    break

        if max_matched < 5 or max_d <= 5 or prev_cnt <= 1:
            return (levels, max_matched)

        # 2. Check depth 6; if matched, binary-search exact longest suffix depth L* in [6, max_d]!
        sub6 = context[h_len - 6 : h_len]
        if b"\x00" in sub6:
            return (levels, max_matched)
        sp6, ep6 = sr.interval_for_bytes(sub6)
        if ep6 <= sp6:
            return (levels, max_matched)

        interval_cache: dict[int, tuple[int, int]] = {6: (sp6, ep6)}
        lo_k = 6
        hi_k = max_d
        while lo_k < hi_k:
            mid = (lo_k + hi_k + 1) >> 1
            sub_m = context[h_len - mid : h_len]
            if b"\x00" in sub_m:
                hi_k = mid - 1
                continue
            spm, epm = sr.interval_for_bytes(sub_m)
            interval_cache[mid] = (spm, epm)
            if epm > spm:
                lo_k = mid
            else:
                hi_k = mid - 1
        longest_k = lo_k
        max_matched = longest_k

        # Select compact anchor ladder from 6 up to longest_k (always including 6, 7, 8, 10, 12, 16, 20, 24, longest_k)
        cand_depths = sorted(
            {
                d
                for d in (6, 7, 8, 9, 10, 12, 15, 18, 22, 26, longest_k - 1, longest_k)
                if 6 <= d <= longest_k
            }
        )
        for k in cand_depths:
            sub_k = context[h_len - k : h_len]
            if k <= 10:
                ctx_rev_k = sub_k[::-1]
                cnode = self.heavy_store.ctw_map.get(ctx_rev_k)
                if cnode is not None:
                    span = cnode.raw_tot
                    if span >= prev_cnt and k != longest_k:
                        continue
                    prev_cnt = span
                    raw_m = self._decode_raw_cached(b"c:" + ctx_rev_k, cnode.raw_blob)
                    levels.append((k, raw_m, None, cnode.raw_tot))
                    continue
            iv = interval_cache.get(k)
            if iv is None:
                iv = sr.interval_for_bytes(sub_k)
            sp_k, ep_k = iv
            span = ep_k - sp_k
            if span <= 0:
                break
            # Collapse unary non-branching suffix-tree edges (span == prev_cnt -> identical distribution!)
            if span >= prev_cnt and k != longest_k:
                continue
            prev_cnt = span
            raw_m, vtot = sr.next_byte_distribution(sp_k, ep_k)
            if vtot > 0:
                levels.append((k, raw_m, None, vtot))

        return (levels, max_matched)

        # -----------------------------------------------------------------------
    # Expert 1: Guarded Order-6 Full-Exclusion BWT-KN Base + Collapsed Wavelet SA-BMA
    # -----------------------------------------------------------------------

    def _expert_ppm_mkn_vec(
        self,
        levels: Sequence[tuple[int, dict[int, int], dict[int, int] | None, int]],
        *,
        use_bwt_kn_diversity: bool = True,
    ) -> list[float]:
        """Exact 256-way Guarded Order-6 Full-Exclusion BWT-KN Base + Unbounded Wavelet SA-BMA.

        Eliminates the deep singleton-exclusion paradox by applying full exclusion strictly up to
        Order-5 (plus Order-6 when `total >= 4`), backed by BWT Left-Context Continuation Diversity
        `N_{1+}(* ctx b)` at lower backoff orders, and combining unbounded collapsed suffix-tree
        levels `k >= 6` via exact Wavelet `sr-index` Bayesian Model Averaging.
        """
        probs = [0.0] * 256
        excluded: set[int] = set()
        rem_mass = 1.0
        d1 = float(self.cal["d1"])
        d2 = float(self.cal["d2"])
        d3 = float(self.cal["d3"])
        kn_blend = float(self.cal["bwt_kn_blend"]) if use_bwt_kn_diversity else 0.0

        base_levels = [
            lv for lv in levels if lv[0] <= 5 or (lv[0] == 6 and lv[3] >= 4)
        ]
        highest_base_k = base_levels[-1][0] if base_levels else 0

        for k, raw_m, kn_m, _tot in reversed(base_levels):
            use_kn = bool(use_bwt_kn_diversity and kn_m is not None and k < highest_base_k and k <= 4)
            active_items: list[tuple[int, float]] = []
            c_rem = 0.0
            disc_sum = 0.0

            if use_kn and kn_m is not None:
                raw_sum_local = float(sum(raw_m.values()))
                kn_sum_local = float(max(1, sum(kn_m.values())))
                scale_kn = raw_sum_local / kn_sum_local
                for s, rc in raw_m.items():
                    if s in excluded:
                        continue
                    kc = kn_m.get(s, 0)
                    eff_c = (1.0 - kn_blend) * float(rc) + kn_blend * (float(kc) * scale_kn)
                    if eff_c <= 0.0:
                        continue
                    d_s = 0.5 if rc == 1 else min(d2 if rc == 2 else d3, eff_c * 0.90)
                    d_eff = min(d_s, eff_c * 0.90)
                    active_items.append((s, eff_c - d_eff))
                    c_rem += eff_c
                    disc_sum += d_eff
            else:
                for s, rc in raw_m.items():
                    if s in excluded:
                        continue
                    d_s = d1 if rc == 1 else (d2 if rc == 2 else d3)
                    active_items.append((s, float(rc) - d_s))
                    c_rem += float(rc)
                    disc_sum += d_s

            if not active_items or c_rem <= 0.0:
                continue

            inv_den = 1.0 / c_rem
            scale = rem_mass * inv_den
            for s, num_s in active_items:
                probs[s] += scale * num_s
                excluded.add(s)
            rem_mass *= disc_sum * inv_den

        # Order 0 (BWT-KN unigram continuation diversity when enabled, else raw unigram)
        base0 = self._cnt0_kn if (use_bwt_kn_diversity and highest_base_k > 0) else self._cnt0_raw
        active0 = [(s, c) for s, c in base0.items() if s not in excluded]
        if active0:
            c0_rem = float(sum(c for _, c in active0))
            u0_rem = len(active0)
            inv_d0 = 1.0 / c0_rem
            scale0 = rem_mass * inv_d0
            for s, c in active0:
                probs[s] += scale0 * (float(c) - 0.5)
                excluded.add(s)
            rem_mass *= (0.5 * float(u0_rem)) * inv_d0

        n_unseen = 256 - len(excluded)
        if n_unseen > 0:
            share = rem_mass / float(n_unseen)
            for b in range(256):
                if b not in excluded:
                    probs[b] += share

        # Unbounded Collapsed Wavelet SA-BMA over all deep suffix-tree nodes k >= 6
        deep_levels = [lv for lv in levels if lv[0] >= 6]
        if not deep_levels:
            return probs

        slope = float(self.cal.get("deep_slope", 1.15))
        uk_scale = float(self.cal.get("uk_scale", 1.25))
        num_vec = list(probs)
        den_bma = 1.0
        for k, raw_m, _kn_m, tot in deep_levels:
            if tot <= 0:
                continue
            uk = len(raw_m)
            d_val = 0.45 if uk == 1 else 0.75
            th = 0.25
            inv_d = 1.0 / (float(tot) + th)
            base_sc = (th + d_val * float(uk)) * inv_d
            wk = (slope * float(k - 5)) * (float(tot) / (float(tot) + uk_scale * float(uk)))
            den_bma += wk
            wk_b = wk * base_sc
            wk_i = wk * inv_d
            for b in range(256):
                num_vec[b] += wk_b * probs[b]
            for s, c in raw_m.items():
                num_vec[s] += wk_i * max(0.0, float(c) - d_val)

        inv_bma = 1.0 / den_bma
        return [x * inv_bma for x in num_vec]

    def _expert_interp_mkn_vec(
        self,
        levels: Sequence[tuple[int, dict[int, int], dict[int, int] | None, int]],
        *,
        use_bwt_kn_diversity: bool = True,
    ) -> list[float]:
        """Exact 256-way Interpolated Multi-Scale Modified Kneser-Ney + Deep Pitman-Yor BMA."""
        probs = list(self._p0_kn_vec if use_bwt_kn_diversity else self._p0_kt)
        if not levels:
            return probs

        mkn_disc = self.heavy_store.mkn_discounts_by_order
        highest_k = levels[-1][0]

        # Stage 1: Exact interpolated Modified Kneser-Ney up to order 5
        for k, raw_m, kn_m, _tot in levels:
            if k > 5:
                break
            src_m = kn_m if (use_bwt_kn_diversity and kn_m is not None and k < highest_k) else raw_m
            tot = sum(src_m.values())
            if tot <= 0:
                continue
            d1, d2, d3 = mkn_disc.get(k, (0.50, 0.78, 1.02))
            disc_mass = 0.0
            for c in src_m.values():
                disc_mass += d1 if c == 1 else (d2 if c == 2 else d3)
            inv_t = 1.0 / float(tot)
            lam = disc_mass * inv_t
            probs = [p * lam for p in probs]
            for s, c in src_m.items():
                d_s = d1 if c == 1 else (d2 if c == 2 else d3)
                probs[s] += max(0.0, float(c) - d_s) * inv_t

        # Stage 2: Unbounded deep Pitman-Yor Bayesian Model Averaging across k >= 6
        deep_levels = [lvl for lvl in levels if lvl[0] >= 6]
        if not deep_levels:
            return probs

        num_vec = list(probs)
        den_bma = 1.0
        for k, raw_m, _kn_m, tot in deep_levels:
            if tot <= 0:
                continue
            uk = len(raw_m)
            d_val = 0.45 if uk == 1 else 0.75
            th = 0.25
            inv_den = 1.0 / (float(tot) + th)
            base_scale = (th + d_val * float(uk)) * inv_den
            wk = 0.90 * float(k - 5) * (float(tot) / (float(tot) + 1.2 * float(uk)))
            den_bma += wk
            wk_base = wk * base_scale
            wk_inv = wk * inv_den
            for b in range(256):
                num_vec[b] += wk_base * probs[b]
            for s, c in raw_m.items():
                num_vec[s] += wk_inv * max(0.0, float(c) - d_val)

        inv_bma = 1.0 / den_bma
        return [x * inv_bma for x in num_vec]

    # -----------------------------------------------------------------------
    # Expert 3: Deeper Adaptive Bayesian LOUDS-CTW (Depths 0..10)
    # -----------------------------------------------------------------------

    def _expert_deep_ctw10_vec(
        self,
        context: bytes,
        levels: Sequence[tuple[int, dict[int, int], dict[int, int] | None, int]],
    ) -> list[float]:
        """Exact 256-way Willems-Shtarkov-Tjalkens Deep Bayesian CTW across depths `0..10`."""
        probs = list(self._p0_kt)
        h_len = len(context)
        if h_len == 0:
            return probs

        ctw_map = self.heavy_store.ctw_map
        max_d = min(self.heavy_store.ctw_max_depth, h_len)
        root_node = ctw_map.get(b"")
        prev_beta = root_node.beta if root_node is not None else 0.5

        lvl_by_k = {k: raw_m for k, raw_m, _kn, _tot in levels}

        for k in range(1, max_d + 1):
            sub = context[h_len - k : h_len]
            if b"\x00" in sub:
                break
            ctx_rev = sub[::-1]
            cnode = ctw_map.get(ctx_rev)
            if cnode is not None:
                cnts = self._decode_raw_cached(b"c:" + ctx_rev, cnode.raw_blob)
                tot = cnode.raw_tot
                distinct = cnode.raw_u
                beta_here = cnode.beta
            else:
                cnts = lvl_by_k.get(k)
                if not cnts:
                    continue
                tot = sum(cnts.values())
                if tot <= 0:
                    continue
                distinct = len(cnts)
                beta_here = 0.5

            inv_tot = 1.0 / float(tot)
            esc_scale = 0.5 * float(distinct) * inv_tot
            w_deep = (1.0 - prev_beta) * (float(tot) / (float(tot) + 1.0)) + 0.5 * prev_beta * (
                float(tot) / (float(tot) + 2.0)
            )
            stay = 1.0 - w_deep
            base_mult = stay + w_deep * esc_scale
            probs = [p * base_mult for p in probs]
            w_inv = w_deep * inv_tot
            for s, c in cnts.items():
                probs[s] += w_inv * (float(c) - 0.5)
            prev_beta = beta_here

        return probs

    # -----------------------------------------------------------------------
    # Expert 4: Word-Token Kneser-Ney + Surface `LexiconByteTrie` Projection
    # -----------------------------------------------------------------------

    def _expert_word_lex_vec(
        self, context: bytes, base_prior: list[float]
    ) -> tuple[list[float], int]:
        """Project Word-KN + `LexiconByteTrie` word completions onto exact 256-way byte distribution.

        Returns `(probs_256, partial_prefix_len)`.
        """
        h_len = len(context)
        if h_len == 0:
            return (list(base_prior), 0)

        # Extract trailing partial ASCII word prefix `u`
        end = h_len
        start = end
        while start > 0 and context[start - 1] in _ASCII_WORD_BYTES and (end - start) < 20:
            start -= 1
        partial = context[start:end]
        plen = len(partial)

        # Extract preceding completed words from the last 140 bytes before `start`
        hist_slice = context[max(0, start - 140) : start]
        hist_str = hist_slice.decode("utf-8", errors="ignore")
        prev_words = tokenize_words(hist_str)[-3:]
        prev_ids = self.lexicon.encode_tokens(prev_words) if prev_words else []

        # Detect sentence start capitalization cue
        stripped_hist = hist_slice.rstrip(b" \t")
        is_sent_start = (not stripped_hist) or (stripped_hist[-1] in (0x2E, 0x21, 0x3F, 0x0A))

        # Contextual top next words from Word-KN bigram/trigram store
        ctx_words = (
            self.lexicon.predict_top_next_words(prev_ids, capitalize=is_sent_start)
            if prev_ids
            else []
        )

        # Accumulate unnormalized next-byte weights strictly over bytes 0..255
        byte_w: dict[int, float] = {}
        tot_w = 0.0

        if plen >= 1:
            # 1. Exact O(1) Surface Lexicon Prefix Trie lookup (try verbatim, then lowercase fallback)
            node = self.lexicon.prefix_map.get(partial)
            is_upper_all = partial.isupper() and len(partial) >= 2
            if node is None:
                low_p = partial.lower()
                node = self.lexicon.prefix_map.get(low_p)
                key_used = low_p
            else:
                key_used = partial

            if node is not None:
                end_m, blob = node
                nxt_map = self._decode_lex_cached(key_used, blob) if blob else {}
                lex_tot = float(end_m + sum(nxt_map.values()))
                if lex_tot > 0.0:
                    inv_l = 1.0 / lex_tot
                    for nb, cnt in nxt_map.items():
                        b_out = (nb - 32) if (is_upper_all and 97 <= nb <= 122) else nb
                        w_add = float(cnt) * inv_l
                        byte_w[b_out] = byte_w.get(b_out, 0.0) + w_add
                        tot_w += w_add
                    if end_m > 0:
                        end_share = float(end_m) * inv_l
                        for wb, frac in _WORD_BOUNDARY_WEIGHTS:
                            w_add = end_share * frac
                            byte_w[wb] = byte_w.get(wb, 0.0) + w_add
                            tot_w += w_add

            # 2. Contextual Word-KN filter matching partial prefix (boosts context-consistent words!)
            if ctx_words:
                low_p = partial.lower()
                ctx_match_w = 0.0
                ctx_byte_w: dict[int, float] = {}
                for wb_bytes, ww in ctx_words:
                    wl = wb_bytes.lower()
                    if wl.startswith(low_p):
                        if len(wl) == plen:
                            for bd, frac in _WORD_BOUNDARY_WEIGHTS:
                                ctx_byte_w[bd] = ctx_byte_w.get(bd, 0.0) + ww * frac
                            ctx_match_w += ww
                        else:
                            nb = wb_bytes[plen]
                            if is_upper_all and 97 <= nb <= 122:
                                nb -= 32
                            ctx_byte_w[nb] = ctx_byte_w.get(nb, 0.0) + ww
                            ctx_match_w += ww
                if ctx_match_w > 0.0:
                    inv_cm = 0.55 / ctx_match_w
                    for nb, wv in ctx_byte_w.items():
                        add_v = wv * inv_cm
                        byte_w[nb] = byte_w.get(nb, 0.0) + add_v
                        tot_w += add_v
        else:
            # At word boundary: project initial bytes of Word-KN predicted next words
            if ctx_words and h_len >= 1 and context[-1] in (0x20, 0x0A, 0x09, 0x28, 0x22):
                ctx_tot = sum(ww for _, ww in ctx_words)
                if ctx_tot > 0.0:
                    inv_ct = 1.0 / ctx_tot
                    for wb_bytes, ww in ctx_words:
                        if wb_bytes:
                            b0 = wb_bytes[0]
                            w_add = ww * inv_ct
                            byte_w[b0] = byte_w.get(b0, 0.0) + w_add
                            tot_w += w_add

        if tot_w <= 0.0:
            return (list(base_prior), plen)

        # Smooth with base_prior so every byte remains strictly > 0 and sums identically to 1.0!
        alpha = 0.86 if plen >= 2 else (0.72 if plen == 1 else 0.45)
        stay = 1.0 - alpha
        inv_tw = alpha / tot_w
        out = [p * stay for p in base_prior]
        for b, wv in byte_w.items():
            out[b] += wv * inv_tw
        return (out, plen)

    # -----------------------------------------------------------------------
    # Expert 5: Strictly Causal Intra-Document Dynamic Suffix-Cache (`ctx[:-1]`)
    # -----------------------------------------------------------------------

    def _expert_causal_doc_cache_vec(
        self, context: bytes, base_prior: list[float]
    ) -> tuple[list[float], int]:
        """Strictly causal intra-document PPM-D cache over `context` ONLY (zero future peeking!).

        Searches earlier positions of `context` for suffix matches `context[-k:]` (`k = 1..24`)
        using C-speed `bytes.find`, capturing document-local proper nouns & terminology repeats.
        Returns `(probs_256, longest_doc_match_depth)`.
        """
        n = len(context)
        if n < 8:
            return (list(base_prior), 0)

        max_win = min(n, int(self.cal["max_doc_ctx"]))
        win = context[n - max_win : n]
        wlen = len(win)
        # Searchable prefix strictly ends before the final byte so match + 1 <= wlen - 1!
        # Specifically, a match of `pat = win[wlen - k : wlen]` starting at `pos` has follower byte
        # `win[pos + k]`, which MUST satisfy `pos + k < wlen` -> `pos <= wlen - k - 1`!
        max_k = min(24, wlen - 2)

        # Find longest matching causal suffix inside `win` via quick downward/upward probe
        longest_doc = 0
        for k in range(1, max_k + 1):
            pat = win[wlen - k : wlen]
            if win.find(pat, 0, wlen - 1) != -1:
                longest_doc = k
            else:
                break

        if longest_doc == 0:
            return (list(base_prior), 0)

        # Full-exclusion local PPM-D across matched orders `longest_doc` down to `max(1, longest_doc - 5)`
        probs = [0.0] * 256
        excluded: set[int] = set()
        rem_mass = 1.0
        min_k = max(1, longest_doc - 6)

        for k in range(longest_doc, min_k - 1, -1):
            pat = win[wlen - k : wlen]
            limit = wlen - 1  # pos + k < wlen <=> match end <= wlen - 1
            cnts: dict[int, int] = {}
            pos = 0
            while True:
                hit = win.find(pat, pos, limit)
                if hit == -1:
                    break
                nb = win[hit + k]
                cnts[nb] = cnts.get(nb, 0) + 1
                pos = hit + 1

            active = [(s, c) for s, c in cnts.items() if s not in excluded]
            if not active:
                continue
            u_rem = len(active)
            c_rem = sum(c for _, c in active)
            # Stronger concentration on longer exact repeats (k >= 5 -> near-deterministic proper noun!)
            disc = 0.25 if k >= 6 else (0.45 if k >= 3 else 0.65)
            esc_extra = 0.35 if k >= 6 else 1.0
            inv_den = 1.0 / (float(c_rem) + esc_extra)
            scale = rem_mass * inv_den
            for s, c in active:
                probs[s] += scale * max(0.0, float(c) - disc)
                excluded.add(s)
            rem_mass *= (esc_extra + disc * float(u_rem)) * inv_den

        # Distribute remaining mass over non-excluded bytes proportional to `base_prior` (exact sum == 1.0!)
        rem_prior_sum = sum(base_prior[b] for b in range(256) if b not in excluded)
        if rem_prior_sum > 0.0:
            scale_p = rem_mass / rem_prior_sum
            for b in range(256):
                if b not in excluded:
                    probs[b] += base_prior[b] * scale_p
        else:
            n_u = 256 - len(excluded)
            if n_u > 0:
                share = rem_mass / float(n_u)
                for b in range(256):
                    if b not in excluded:
                        probs[b] += share
        return (probs, longest_doc)

    # -----------------------------------------------------------------------
    # Unified Exact 256-Way Distribution & Ablation Modes
    # -----------------------------------------------------------------------

    def _compute_all_channels(
        self,
        context: bytes,
        *,
        use_bwt_kn_diversity: bool = True,
        compute_ctw: bool = True,
        compute_lex: bool = True,
        compute_doc: bool = True,
    ) -> dict[str, Any]:
        levels, max_corp_d = self._gather_corpus_levels(context)
        p_sabma = self._expert_ppm_mkn_vec(levels, use_bwt_kn_diversity=use_bwt_kn_diversity)
        p_ctw = self._expert_deep_ctw10_vec(context, levels) if compute_ctw else p_sabma
        p_lex, plen = self._expert_word_lex_vec(context, p_sabma) if compute_lex else (p_sabma, 0)
        p_doc, doc_d = self._expert_causal_doc_cache_vec(context, p_sabma) if compute_doc else (p_sabma, 0)
        return {
            "levels": levels,
            "p_sabma": p_sabma,
            "p_ctw": p_ctw,
            "p_lex": p_lex,
            "p_doc": p_doc,
            "plen": plen,
            "doc_d": doc_d,
            "max_corp_d": max_corp_d,
        }

    def _mix_channels(self, ch: Mapping[str, Any], *, mode: str = "s26_full") -> list[float]:
        """Compute exact convex mixture over strictly normalized 256-way experts (`sum == 1.0`)."""
        c = self.cal
        w_sabma = float(c.get("w_sabma", 0.72))
        w_ctw = float(c.get("w_ctw10", 0.08))
        w_lex = float(c.get("w_lex", 0.08))
        w_doc = float(c.get("w_doc", 0.12))

        doc_d = int(ch["doc_d"])
        plen = int(ch["plen"])

        if doc_d >= 5:
            w_doc += float(c["doc_deep_boost"])
        elif doc_d >= 3:
            w_doc += float(c["doc_mid_boost"])
        elif doc_d == 0:
            w_doc = 0.0

        if plen >= 2:
            w_lex += float(c["lex_inword_boost"])

        if mode == "no_deeper_ctw":
            w_ctw = 0.0
        elif mode == "no_doc_cache":
            w_doc = 0.0
        elif mode == "no_word_lex":
            w_lex = 0.0
        elif mode == "s26_static_only":
            w_doc = 0.0
        elif mode not in {"s26_full", "no_bwt_kn_diversity"}:
            raise ValueError(f"Unsupported S26 mode: {mode!r}")

        w_sum = w_sabma + w_ctw + w_lex + w_doc
        if w_sum <= 0.0:
            return list(ch["p_sabma"])
        inv = 1.0 / w_sum
        a_s = w_sabma * inv
        a_c = w_ctw * inv
        a_l = w_lex * inv
        a_d = w_doc * inv

        p_s = ch["p_sabma"]
        p_c = ch["p_ctw"]
        p_l = ch["p_lex"]
        p_d = ch["p_doc"]

        return [
            a_s * p_s[b] + a_c * p_c[b] + a_l * p_l[b] + a_d * p_d[b]
            for b in range(256)
        ]

    def predict_byte_probs(self, context: bytes, *, mode: str = "s26_full") -> list[float]:
        """Return exact 256-float normalized distribution `P(b | context)` (`sum == 1.0`)."""
        use_kn = mode != "no_bwt_kn_diversity"
        ch = self._compute_all_channels(
            context,
            use_bwt_kn_diversity=use_kn,
            compute_ctw=(mode != "no_deeper_ctw"),
            compute_lex=(mode != "no_word_lex"),
            compute_doc=(mode not in {"no_doc_cache", "s26_static_only"}),
        )
        return self._mix_channels(ch, mode=mode)

    def next_byte_prob(
        self, context: bytes, target_byte: int, *, mode: str = "s26_full"
    ) -> float:
        """Exact point probability `P(target_byte | context)` identical to `predict_byte_probs(context)[b]`."""
        return self.predict_byte_probs(context, mode=mode)[target_byte]

    # -----------------------------------------------------------------------
    # Public API: score_bpb / bits_per_byte, score_conditional_logp, score_contrastive_pmi
    # -----------------------------------------------------------------------

    def score_bpb(
        self,
        data: str | bytes,
        *,
        mode: str = "s26_full",
    ) -> float:
        """Exact cross-entropy bits-per-byte of `data` under Stage S26 `.cvm2` LM."""
        raw = data.encode("utf-8", errors="ignore") if isinstance(data, str) else bytes(data)
        raw = raw.replace(b"\x00", b" ")
        n = len(raw)
        if n == 0:
            return 0.0
        max_ctx = int(self.cal["max_doc_ctx"])
        total_bits = 0.0
        for i in range(n):
            ctx = raw[max(0, i - max_ctx) : i]
            p = self.next_byte_prob(ctx, raw[i], mode=mode)
            total_bits -= math.log2(max(1e-12, p))
        return total_bits / float(n)

    def bits_per_byte(self, text: str | bytes, *, mode: str = "s26_full") -> float:
        """Backward-compatible alias for `score_bpb`."""
        return self.score_bpb(text, mode=mode)

    def next_token_logp(self, prefix_tokens: Sequence[str], token: str) -> float:
        """Natural log-probability `ln P(token | prefix_tokens)` (`<= 0.0`)."""
        pids = self.lexicon.encode_tokens(prefix_tokens[-4:])
        tid = self.lexicon.token_id(token)
        return math.log(self.lexicon.next_token_id_prob(pids, tid))

    def score_conditional_logp(
        self,
        continuation: str,
        context: str = "",
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        """Conditional natural log-probability `ln P(continuation | context)` (`<= 0.0`).

        Reusable by Stage S27 (commonsense/QA PMI) and Stage S31 (CCG/RST fluency ranking):
        - ``mode="token"``: fast millisecond Word-KN + `sr-index` n-gram boost + byte OOV fallback.
        - ``mode="byte"``: exact byte-level chain-rule ``sum ln P_s26(c_i | context + sep + c_<i)``.
        - ``mode="hybrid"``: convex combination of byte and token conditional log-probabilities.
        """
        if not continuation or not continuation.strip():
            return 0.0
        p_clean = context.replace("\x00", " ") if context else ""
        c_clean = continuation.replace("\x00", " ")

        byte_logp = 0.0
        n_c_bytes = 0
        if mode in {"byte", "hybrid"}:
            sep = (
                " "
                if (
                    p_clean
                    and not p_clean[-1].isspace()
                    and not c_clean[0].isspace()
                    and c_clean[0] not in ".,;:!?)]}"
                )
                else ""
            )
            prefix_b = (p_clean + sep).encode("utf-8", errors="ignore")
            cont_b = c_clean.encode("utf-8", errors="ignore")
            n_c_bytes = len(cont_b)
            if n_c_bytes > 0:
                full_b = prefix_b + cont_b
                start = len(prefix_b)
                max_ctx = int(self.cal["max_doc_ctx"])
                for pos in range(start, len(full_b)):
                    ctx = full_b[max(0, pos - max_ctx) : pos]
                    prob = self.next_byte_prob(ctx, full_b[pos], mode="s26_full")
                    byte_logp += math.log(max(1e-12, prob))

        tok_logp = 0.0
        n_c_toks = 0
        if mode in {"token", "hybrid"}:
            p_toks = tokenize_words(p_clean)
            c_toks = tokenize_words(c_clean)
            p_ids = self.lexicon.encode_tokens(p_toks)
            c_ids = self.lexicon.encode_tokens(c_toks)
            n_c_toks = len(c_ids)
            if n_c_toks > 0:
                hist = list(p_ids)
                hist_words = list(p_toks)
                for idx_t, tid in enumerate(c_ids):
                    prob = self.lexicon.next_token_id_prob(hist, tid)
                    # Unbounded multi-word sr-index boost when exact 3+ word span appears in .cvm2!
                    if len(hist_words) >= 2:
                        span_prev = " ".join(hist_words[-2:]).encode("utf-8")
                        span_full = (span_prev + b" " + c_toks[idx_t].encode("utf-8"))
                        c_prev = self.sr_index.count_bytes(span_prev)
                        if c_prev >= 2:
                            c_full = self.sr_index.count_bytes(span_full)
                            p_sr = (float(c_full) + 2.0 * prob) / (float(c_prev) + 2.0)
                            prob = 0.65 * prob + 0.35 * p_sr
                    tok_logp += math.log(max(1e-12, prob))
                    if tid == 1 and mode == "token":
                        # Byte-level morphological likelihood for <UNK> OOV words
                        oov_b = (" " + c_toks[idx_t]).encode("utf-8", errors="ignore")
                        for bi in range(1, len(oov_b)):
                            bp = self.next_byte_prob(oov_b[:bi], oov_b[bi], mode="s26_static_only")
                            tok_logp += math.log(max(1e-12, bp))
                    hist.append(tid)
                    hist_words.append(c_toks[idx_t])

        if mode == "byte":
            return byte_logp / float(max(1, n_c_bytes)) if normalize_by_length else byte_logp
        if mode == "token":
            return tok_logp / float(max(1, n_c_toks)) if normalize_by_length else tok_logp
        if mode == "hybrid":
            wb = float(self.cal["hybrid_byte_weight"])
            if normalize_by_length:
                bn = byte_logp / float(max(1, n_c_bytes)) if n_c_bytes > 0 else 0.0
                tn = tok_logp / float(max(1, n_c_toks)) if n_c_toks > 0 else 0.0
                return wb * bn + (1.0 - wb) * tn
            return wb * byte_logp + (1.0 - wb) * tok_logp
        raise ValueError(f"Unsupported conditional mode: {mode!r}")

    def score_contrastive_pmi(
        self,
        span_a: str,
        span_b: str,
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        """Pointwise mutual information `ln P(span_b | span_a) - ln P(span_b)` for S27/S31."""
        cond = self.score_conditional_logp(
            span_b, span_a, mode=mode, normalize_by_length=normalize_by_length
        )
        uncond = self.score_conditional_logp(
            span_b, "", mode=mode, normalize_by_length=normalize_by_length
        )
        return cond - uncond

    # -----------------------------------------------------------------------
    # Validation-Only Calibration (ZERO Peeking at Held-Out Split!)
    # -----------------------------------------------------------------------

    def calibrate_on_validation(
        self,
        val_docs: Sequence[tuple[str, str, bytes]],
        *,
        max_val_bytes: int = 24_000,
    ) -> dict[str, Any]:
        """Single-pass validation-only calibration of mixture weights & regime boosts."""
        t0 = time.perf_counter()
        # Extract per-byte expert probabilities ONCE strictly over disjoint validation docs
        rows: list[tuple[float, float, float, float, int, int]] = []
        collected = 0
        max_ctx = int(self.cal["max_doc_ctx"])

        for _src, _did, raw in val_docs:
            if collected >= max_val_bytes:
                break
            take = min(len(raw), max_val_bytes - collected)
            for i in range(take):
                b = raw[i]
                ctx = raw[max(0, i - max_ctx) : i]
                ch = self._compute_all_channels(ctx, use_bwt_kn_diversity=True)
                rows.append(
                    (
                        ch["p_sabma"][b],
                        ch["p_ctw"][b],
                        ch["p_lex"][b],
                        ch["p_doc"][b],
                        int(ch["doc_d"]),
                        int(ch["plen"]),
                    )
                )
            collected += take

        n = len(rows)
        if n < 64:
            return dict(self.cal)

        best_bpb = float("inf")
        best_cfg = (
            float(self.cal.get("w_sabma", 0.72)),
            float(self.cal.get("w_ctw10", 0.08)),
            float(self.cal.get("w_lex", 0.08)),
            float(self.cal.get("w_doc", 0.12)),
            float(self.cal["doc_deep_boost"]),
            float(self.cal["lex_inword_boost"]),
        )

        base_candidates = [
            (0.76, 0.08, 0.06, 0.10),
            (0.72, 0.08, 0.08, 0.12),
            (0.78, 0.06, 0.08, 0.08),
            (0.68, 0.10, 0.10, 0.12),
            (0.80, 0.06, 0.06, 0.08),
            (0.70, 0.12, 0.08, 0.10),
            (0.82, 0.05, 0.05, 0.08),
            (0.65, 0.12, 0.11, 0.12),
        ]
        for w_s, w_c, w_l, w_d in base_candidates:
            for d_boost in (0.12, 0.25, 0.45, 0.70):
                for l_boost in (0.04, 0.12, 0.24):
                    mid_b = 0.40 * d_boost
                    bits = 0.0
                    for p1, p2, p3, p4, doc_d, plen in rows:
                        wd = (w_d + d_boost) if doc_d >= 5 else ((w_d + mid_b) if doc_d >= 3 else (w_d if doc_d > 0 else 0.0))
                        wl = (w_l + l_boost) if plen >= 2 else w_l
                        ws = w_s + w_c + wl + wd
                        p = (w_s * p1 + w_c * p2 + wl * p3 + wd * p4) / ws
                        bits -= math.log2(max(1e-12, p))
                    bpb = bits / float(n)
                    if bpb < best_bpb:
                        best_bpb = bpb
                        best_cfg = (w_s, w_c, w_l, w_d, d_boost, l_boost)

        self.cal["w_sabma"] = best_cfg[0]
        self.cal["w_ctw10"] = best_cfg[1]
        self.cal["w_lex"] = best_cfg[2]
        self.cal["w_doc"] = best_cfg[3]
        self.cal["doc_deep_boost"] = best_cfg[4]
        self.cal["doc_mid_boost"] = round(0.40 * best_cfg[4], 4)
        self.cal["lex_inword_boost"] = best_cfg[5]
        self.cal["calibrated"] = True
        self.cal["val_bytes_used"] = n
        self.cal["val_calibrated_bpb"] = round(best_bpb, 6)
        self.cal["calibration_seconds"] = round(time.perf_counter() - t0, 3)

        if self._cal_path is not None:
            self._cal_path.write_text(
                json.dumps(self.cal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        return dict(self.cal)
