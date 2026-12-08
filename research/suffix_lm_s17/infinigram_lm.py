"""Stage S17 Public API: Memory-Mapped Suffix-Array Infini-Gram + Bayesian CTW Mixture LM.

REUSABLE PUBLIC API (for Stage S16 COPA/WinoGrande, Stage S14 Discourse, and S17 eval):
    from research.suffix_lm_s17 import SuffixArrayInfiniGramLM, DEFAULT_INDEX_DIR

    lm = SuffixArrayInfiniGramLM.load(DEFAULT_INDEX_DIR)  # read-only mmap, < 64 MB heap!
    bpb = lm.bits_per_byte("The sun was rising over the grass.")
    lp  = lm.next_token_logp(["the", "sun", "was"], "rising")
    clp = lm.score_conditional_logp("My body cast a shadow over the grass.", "The sun was rising.")
    pmi = lm.conditional_pmi("My body cast a shadow over the grass.", "The sun was rising.")
    lm.close()

MATHEMATICAL GUARANTEES:
- Pure Python 3.11+ stdlib ONLY (ZERO GPU, ZERO LLMs, ZERO external AI APIs, ZERO neural weights).
- Exact byte-level probability normalization:
    ``len(predict_byte_probs(ctx)) == 256``, ``all(p > 0)``, ``abs(sum(p) - 1.0) <= 1e-9``,
    and ``abs(predict_byte_probs(ctx)[b] - next_byte_prob(ctx, b)) <= 1e-12`` across ALL modes!
- Validation-only calibration: mixture weights ``(w_sa_bma, w_infinigram, w_ctw)`` and unbounded
  depth hyperparameters are calibrated strictly on the source-disjoint validation split and saved
  frozen into ``index_dir/meta.json``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

from research.suffix_lm_s17.contracts import (
    CorpusDocument,
    DEFAULT_INDEX_DIR,
    S17_PROTOCOL_VERSION,
    tokenize_words,
)
from research.suffix_lm_s17.ctw_and_baselines import (
    CompactBayesianCTWByteLM,
    _walk_byte_intervals,
)
from research.suffix_lm_s17.suffix_array import (
    HeavyContextStore,
    MMapByteSuffixArray,
    MMapTokenSuffixArray,
    build_byte_suffix_array,
    build_heavy_context_and_ctw_store,
    build_token_suffix_array,
    lookup_byte_count_in_blob,
)


def _default_calibration() -> dict[str, Any]:
    return {
        "calibrated": False,
        "w_sa_bma": 0.65,
        "w_infinigram": 0.15,
        "w_ctw": 0.20,
        "deep_discount_det": 0.50,
        "deep_discount_branch": 0.75,
        "deep_theta": 0.25,
        "depth_slope": 0.45,
        "uk_scale": 1.50,
        "ig_min_count": 2,
        "tok_discount": 0.75,
        "tok_deep_slope": 0.35,
        "tok_deep_th": 2.0,
        "hybrid_byte_weight": 0.50,
        "max_byte_depth": 24,
        "max_token_depth": 32,
    }


def build_suffix_lm_index(
    train_docs: Iterable[CorpusDocument | str],
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    *,
    heavy_threshold: int = 128,
    ctw_max_depth: int = 6,
    min_vocab_freq: int = 2,
    max_vocab_size: int = 160_000,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream training documents to disk and build the complete read-only mmap S17 index."""
    t0 = time.perf_counter()
    idx_path = Path(index_dir)
    idx_path.mkdir(parents=True, exist_ok=True)
    tmp_train_path = idx_path / "_tmp_train_corpus.bin"

    doc_count = 0
    total_bytes = 0
    with tmp_train_path.open("wb") as fout:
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
        tmp_train_path.unlink(missing_ok=True)
        raise ValueError("No non-empty training text provided to build_suffix_lm_index")

    try:
        byte_sa_stats = build_byte_suffix_array(tmp_train_path, idx_path)
        tok_sa_stats = build_token_suffix_array(
            tmp_train_path,
            idx_path,
            min_vocab_freq=min_vocab_freq,
            max_vocab_size=max_vocab_size,
        )
    finally:
        tmp_train_path.unlink(missing_ok=True)

    with MMapByteSuffixArray(idx_path) as bsa:
        heavy_stats = build_heavy_context_and_ctw_store(
            bsa,
            idx_path,
            heavy_threshold=heavy_threshold,
            ctw_max_depth=ctw_max_depth,
        )

    index_files = [
        "byte_rev_corpus.bin",
        "byte_rev_sa.bin",
        "byte_c2.bin",
        "tok_rev_corpus.bin",
        "tok_rev_sa.bin",
        "tok_c1.bin",
        "tok_unigram.bin",
        "vocab.sqlite",
        "heavy_ctx.sqlite",
    ]
    disk_bytes = sum((idx_path / fn).stat().st_size for fn in index_files if (idx_path / fn).is_file())

    meta: dict[str, Any] = {
        "protocol_version": S17_PROTOCOL_VERSION,
        "train_docs": doc_count,
        "train_bytes": total_bytes,
        "byte_sa": byte_sa_stats,
        "token_sa": tok_sa_stats,
        "heavy_ctw": heavy_stats,
        "calibration": _default_calibration(),
        "index_disk_bytes": disk_bytes,
        "total_build_seconds": round(time.perf_counter() - t0, 3),
    }
    if extra_metadata:
        meta["corpus_metadata"] = extra_metadata

    (idx_path / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


class SuffixArrayInfiniGramLM:
    """Read-only memory-mapped Suffix-Array Infini-Gram + Bayesian CTW Mixture Language Model.

    Loads disk-backed byte & word-token suffix arrays via ``mmap`` with ``< 64 MB`` Python heap
    (typically ``< 15 MB``) and serves millisecond conditional plausibility & BPB queries.
    """

    def __init__(
        self,
        index_dir: Path,
        byte_sa: MMapByteSuffixArray,
        tok_sa: MMapTokenSuffixArray,
        heavy_store: HeavyContextStore,
        meta: dict[str, Any],
    ) -> None:
        self.index_dir: Path = Path(index_dir)
        self.byte_sa: MMapByteSuffixArray = byte_sa
        self.tok_sa: MMapTokenSuffixArray = tok_sa
        self.heavy_store: HeavyContextStore = heavy_store
        self.meta: dict[str, Any] = meta
        self.cal: dict[str, Any] = dict(_default_calibration())
        self.cal.update(meta.get("calibration") or {})

        self.ctw: CompactBayesianCTWByteLM = CompactBayesianCTWByteLM(byte_sa, heavy_store)
        self._heavy_threshold: int = heavy_store.heavy_threshold
        self._cnt0: dict[int, int] = {
            b: c for b, c in enumerate(byte_sa.unigram_counts) if c > 0
        }
        self._max_byte_depth: int = min(int(self.cal["max_byte_depth"]), 24)
        self._max_token_depth: int = int(self.cal["max_token_depth"])
        self._tok_uni_denom: float = float(tok_sa.n_tokens) + 0.5 * float(
            max(1, tok_sa.vocab_size - 1)
        )
        # Precompute O(1) rank of corpus tail (pos == 0 in rev_corpus) so valid_ck needs zero slicing!
        tail_pat = bytes(byte_sa.rev_mv[0 : min(32, byte_sa.n_bytes)])
        z_lo, z_hi = byte_sa.search_reversed(tail_pat)
        zero_rank = -1
        for r in range(z_lo, z_hi):
            if byte_sa.sa_mv[r] == 0:
                zero_rank = r
                break
        self._zero_rank: int = zero_rank
        self._closed: bool = False

    @classmethod
    def load(cls, index_dir: str | Path = DEFAULT_INDEX_DIR) -> SuffixArrayInfiniGramLM:
        """Open a built S17 index read-only via ``mmap`` (zero full-index heap allocation)."""
        idx_path = Path(index_dir)
        meta_path = idx_path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"S17 index metadata not found at {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        byte_sa = MMapByteSuffixArray(idx_path)
        try:
            tok_sa = MMapTokenSuffixArray(idx_path)
        except Exception:
            byte_sa.close()
            raise
        try:
            heavy_store = HeavyContextStore(idx_path)
        except Exception:
            tok_sa.close()
            byte_sa.close()
            raise
        return cls(idx_path, byte_sa, tok_sa, heavy_store, meta)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.heavy_store.close()
        self.tok_sa.close()
        self.byte_sa.close()

    def __enter__(self) -> SuffixArrayInfiniGramLM:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -----------------------------------------------------------------------
    # Internal Exact Normalized Byte Distribution Components
    # -----------------------------------------------------------------------

    def _get_order_counts(
        self,
        k: int,
        lo: int,
        hi: int,
        ctx_rev: bytes,
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> dict[int, int]:
        if k == 0:
            return self._cnt0
        if k == 1 or (hi - lo) > self._heavy_threshold:
            res = self.heavy_store.get_heavy_raw(ctx_rev)
            if res is not None:
                return res[0]
        if scan_cache is not None and k in scan_cache:
            return scan_cache[k][0]
        cnts, valid = self.byte_sa.scan_followers(lo, hi)
        if scan_cache is not None:
            scan_cache[k] = (cnts, valid)
        return cnts

    def _ppmd5_base_prob(
        self,
        levels: list[tuple[int, int, int, bytes]],
        target_byte: int,
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> float:
        """Exact Moffat/Howard PPM-D Order-5 full-exclusion probability (sums to 1.0 identically!)."""
        excluded: set[int] = set()
        rem_mass = 1.0
        heavy_lim = self._heavy_threshold
        get_blob = self.heavy_store.get_heavy_raw_blob

        for k, lo, hi, ctx_rev in reversed(levels):
            if k > 5:
                continue
            # Zero-dict fast path on the first matched level (when excluded is empty) for heavy contexts!
            if not excluded and (k == 1 or (hi - lo) > heavy_lim):
                bnode = get_blob(ctx_rev)
                if bnode is not None:
                    rtot, ru, rblob = bnode
                    if rtot > 0:
                        c_target = lookup_byte_count_in_blob(rblob, target_byte)
                        if c_target > 0:
                            return rem_mass * ((float(c_target) - 0.5) / float(rtot))
            cm = self._get_order_counts(k, lo, hi, ctx_rev, scan_cache=scan_cache)
            if not cm:
                continue
            if not excluded:
                u_rem = len(cm)
                c_rem = sum(cm.values())
                c_target = cm.get(target_byte, 0)
            else:
                u_rem = 0
                c_rem = 0
                c_target = 0
                for s, c in cm.items():
                    if s not in excluded:
                        u_rem += 1
                        c_rem += c
                        if s == target_byte:
                            c_target = c
            if u_rem == 0:
                continue
            denom = float(c_rem)
            if c_target > 0:
                return rem_mass * ((float(c_target) - 0.5) / denom)
            excluded.update(cm.keys())
            rem_mass *= (0.5 * float(u_rem)) / denom

        if self._cnt0:
            u_rem = 0
            c_rem = 0
            c_target = 0
            for s, c in self._cnt0.items():
                if s not in excluded:
                    u_rem += 1
                    c_rem += c
                    if s == target_byte:
                        c_target = c
            if u_rem > 0:
                denom = float(c_rem)
                if c_target > 0:
                    return rem_mass * ((float(c_target) - 0.5) / denom)
                excluded.update(self._cnt0.keys())
                rem_mass *= (0.5 * float(u_rem)) / denom

        return rem_mass / float(max(1, 256 - len(excluded)))

    def _ppmd5_base_probs_vec(
        self,
        levels: list[tuple[int, int, int, bytes]],
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> list[float]:
        """Exact 256-way PPM-D Order-5 full-exclusion distribution (consistent with ``_ppmd5_base_prob``)."""
        probs = [0.0] * 256
        excluded: set[int] = set()
        rem_mass = 1.0
        for k, lo, hi, ctx_rev in reversed(levels):
            if k > 5:
                continue
            cm = self._get_order_counts(k, lo, hi, ctx_rev, scan_cache=scan_cache)
            if not cm:
                continue
            active = [(s, c) for s, c in cm.items() if s not in excluded]
            if not active:
                continue
            u_rem = len(active)
            c_rem = sum(c for _s, c in active)
            denom = float(c_rem)
            for s, c in active:
                probs[s] += rem_mass * ((float(c) - 0.5) / denom)
                excluded.add(s)
            rem_mass *= (0.5 * float(u_rem)) / denom

        if self._cnt0:
            active = [(s, c) for s, c in self._cnt0.items() if s not in excluded]
            if active:
                u_rem = len(active)
                c_rem = sum(c for _s, c in active)
                denom = float(c_rem)
                for s, c in active:
                    probs[s] += rem_mass * ((float(c) - 0.5) / denom)
                    excluded.add(s)
                rem_mass *= (0.5 * float(u_rem)) / denom

        n_unseen = 256 - len(excluded)
        if n_unseen > 0:
            share = rem_mass / float(n_unseen)
            for b in range(256):
                if b not in excluded:
                    probs[b] += share
        return probs

    def _deep_collapsed_levels(
        self,
        levels: list[tuple[int, int, int, bytes]],
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> list[tuple[int, int, int, dict[int, int] | None, int, int]]:
        """Extract collapsed suffix-tree nodes at unbounded depths ``k >= 6``.

        Skips unary non-branching suffix-tree edges (``ck == prev_ck``) to prevent sequence-memoizer
        over-counting degeneracy! For ``ck <= heavy_threshold``, scans exact next-byte followers once.
        Returns ``(k, lo, hi, cnts_or_none, valid_ck, uk)``.
        """
        out: list[tuple[int, int, int, dict[int, int] | None, int, int]] = []
        prev_ck = self.byte_sa.n_bytes + 1
        # Keep deep-level random mmap scans bounded to <= 64 offsets; intervals > 64 use fast O(log N) narrow()!
        scan_lim = min(self._heavy_threshold, 64)
        z_rank = self._zero_rank
        for k, lo, hi, _ctx_rev in levels:
            ck = hi - lo
            if k <= 5:
                continue
            if ck >= prev_ck:
                continue
            prev_ck = ck
            if ck <= scan_lim:
                if scan_cache is not None and k in scan_cache:
                    cnts, valid_ck = scan_cache[k]
                else:
                    cnts, valid_ck = self.byte_sa.scan_followers(lo, hi)
                    if scan_cache is not None:
                        scan_cache[k] = (cnts, valid_ck)
                if valid_ck > 0:
                    out.append((k, lo, hi, cnts, valid_ck, len(cnts)))
            else:
                has_tail = lo <= z_rank < hi
                valid_ck = ck - 1 if has_tail else ck
                if valid_ck > 0:
                    out.append((k, lo, hi, None, valid_ck, 0))
        return out

    def _byte_channel_probs(
        self,
        context: bytes,
        target_byte: int,
        *,
        cal: dict[str, Any] | None = None,
        compute_ctw: bool = True,
    ) -> tuple[float, float, float]:
        """Compute ``(p_sa_bma, p_infinigram, p_ctw)`` for ``(context, target_byte)`` in one SA pass."""
        c = self.cal if cal is None else cal
        levels = _walk_byte_intervals(self.byte_sa, context, self._max_byte_depth)
        scan_cache: dict[int, tuple[dict[int, int], int]] = {}
        p_base = self._ppmd5_base_prob(levels, target_byte, scan_cache=scan_cache)
        p_ctw = (
            self.ctw.byte_prob(
                context, target_byte, precomputed_levels=levels, scan_cache=scan_cache
            )
            if compute_ctw
            else 0.0
        )

        deep = self._deep_collapsed_levels(levels, scan_cache=scan_cache)
        if not deep:
            return (p_base, p_base, p_ctw)

        d_det = float(c["deep_discount_det"])
        d_br = float(c["deep_discount_branch"])
        th = float(c["deep_theta"])
        slope = float(c["depth_slope"])
        uk_scale = float(c["uk_scale"])
        ig_min = int(c["ig_min_count"])

        # Precompute numerator narrowing ONLY if any deep level has ck > heavy_threshold (rare!)
        need_num_narrow = any(item[3] is None for item in deep)
        num_counts_by_k: dict[int, int] = {}
        if need_num_narrow and context:
            h_len = len(context)
            nlo, nhi = self.byte_sa.c2_range(target_byte, context[h_len - 1])
            max_need_k = max(item[0] for item in deep if item[3] is None)
            for k in range(2, max_need_k + 1):
                if nlo >= nhi:
                    break
                bk = context[h_len - k]
                if bk == 0:
                    nlo = nhi
                    break
                nlo, nhi = self.byte_sa.narrow(nlo, nhi, k, bk)
                if k >= 6:
                    num_counts_by_k[k] = nhi - nlo

        num_bma = p_base
        den_bma = 1.0
        p_ig = p_base

        for k, _lo, _hi, cnts, valid_ck, uk in deep:
            if cnts is not None:
                ckb = cnts.get(target_byte, 0)
                d_val = d_det if uk == 1 else d_br
                pk = (max(0.0, float(ckb) - d_val) + (th + d_val * float(uk)) * p_base) / (
                    float(valid_ck) + th
                )
                wk = (slope * float(k - 5)) * (
                    float(valid_ck) / (float(valid_ck) + uk_scale * float(uk))
                )
            else:
                ckb = num_counts_by_k.get(k, 0)
                gamma = 4.0
                pk = (float(ckb) + gamma * p_base) / (float(valid_ck) + gamma)
                wk = slope * float(k - 5)

            num_bma += wk * pk
            den_bma += wk
            if valid_ck >= ig_min:
                p_ig = pk

        p_sa_bma = num_bma / den_bma
        return (p_sa_bma, p_ig, p_ctw)

    def next_byte_prob(
        self,
        context: bytes,
        target_byte: int,
        *,
        mode: str = "full",
    ) -> float:
        """Return exact normalized next-byte probability ``P(target_byte | context)``."""
        if mode == "ctw_only":
            return self.ctw.byte_prob(context, target_byte)
        if mode == "full":
            w_bma = float(self.cal["w_sa_bma"])
            w_ig = float(self.cal["w_infinigram"])
            w_ctw = float(self.cal["w_ctw"])
            p_bma, p_ig, p_ctw = self._byte_channel_probs(
                context, target_byte, compute_ctw=(w_ctw > 0.0)
            )
            return w_bma * p_bma + w_ig * p_ig + w_ctw * p_ctw
        if mode == "no_ctw":
            w_bma = float(self.cal["w_sa_bma"])
            w_ig = float(self.cal["w_infinigram"])
            p_bma, p_ig, _ = self._byte_channel_probs(context, target_byte, compute_ctw=False)
            s = w_bma + w_ig
            return (w_bma * p_bma + w_ig * p_ig) / s if s > 0 else p_bma
        if mode == "no_infinigram":
            w_bma = float(self.cal["w_sa_bma"])
            w_ctw = float(self.cal["w_ctw"])
            p_bma, _, p_ctw = self._byte_channel_probs(
                context, target_byte, compute_ctw=(w_ctw > 0.0)
            )
            s = w_bma + w_ctw
            return (w_bma * p_bma + w_ctw * p_ctw) / s if s > 0 else p_bma
        if mode == "sa_bma_only":
            p_bma, _, _ = self._byte_channel_probs(context, target_byte, compute_ctw=False)
            return p_bma
        if mode == "infinigram_only":
            _, p_ig, _ = self._byte_channel_probs(context, target_byte, compute_ctw=False)
            return p_ig
        raise ValueError(f"Unsupported mode: {mode}")

    def predict_byte_probs(
        self,
        context: bytes,
        *,
        mode: str = "full",
    ) -> list[float]:
        """Return exact 256-float normalized distribution ``P(b | context)`` matching ``next_byte_prob``."""
        levels = _walk_byte_intervals(self.byte_sa, context, self._max_byte_depth)
        scan_cache: dict[int, tuple[dict[int, int], int]] = {}
        p_base_vec = self._ppmd5_base_probs_vec(levels, scan_cache=scan_cache)
        p_ctw_vec = self.ctw.predict_probs(context, precomputed_levels=levels, scan_cache=scan_cache)

        if mode == "ctw_only":
            return p_ctw_vec

        deep = self._deep_collapsed_levels(levels, scan_cache=scan_cache)
        if not deep:
            p_bma_vec = p_base_vec
            p_ig_vec = p_base_vec
        else:
            d_det = float(self.cal["deep_discount_det"])
            d_br = float(self.cal["deep_discount_branch"])
            th = float(self.cal["deep_theta"])
            slope = float(self.cal["depth_slope"])
            uk_scale = float(self.cal["uk_scale"])
            ig_min = int(self.cal["ig_min_count"])

            num_vec = list(p_base_vec)
            den_bma = 1.0
            p_ig_vec = list(p_base_vec)

            for k, lo, hi, cnts, valid_ck, uk in deep:
                if cnts is not None:
                    d_val = d_det if uk == 1 else d_br
                    inv_den = 1.0 / (float(valid_ck) + th)
                    base_scale = (th + d_val * float(uk)) * inv_den
                    pk_vec = [pb * base_scale for pb in p_base_vec]
                    for s, cnt_s in cnts.items():
                        pk_vec[s] += max(0.0, float(cnt_s) - d_val) * inv_den
                    wk = (slope * float(k - 5)) * (
                        float(valid_ck) / (float(valid_ck) + uk_scale * float(uk))
                    )
                else:
                    # Heavy deep context (ck > heavy_threshold): compute exact counts across [lo, hi)
                    full_cnts, full_valid = self.byte_sa.scan_followers(lo, hi)
                    gamma = 4.0
                    inv_den = 1.0 / (float(valid_ck) + gamma)
                    base_scale = gamma * inv_den
                    pk_vec = [pb * base_scale for pb in p_base_vec]
                    for s, cnt_s in full_cnts.items():
                        pk_vec[s] += float(cnt_s) * inv_den
                    _ = full_valid
                    wk = slope * float(k - 5)

                for b in range(256):
                    num_vec[b] += wk * pk_vec[b]
                den_bma += wk
                if valid_ck >= ig_min:
                    p_ig_vec = pk_vec

            inv_bma = 1.0 / den_bma
            p_bma_vec = [x * inv_bma for x in num_vec]

        if mode == "full":
            w_bma = float(self.cal["w_sa_bma"])
            w_ig = float(self.cal["w_infinigram"])
            w_ctw = float(self.cal["w_ctw"])
            return [w_bma * p_bma_vec[b] + w_ig * p_ig_vec[b] + w_ctw * p_ctw_vec[b] for b in range(256)]
        if mode == "no_ctw":
            w_bma = float(self.cal["w_sa_bma"])
            w_ig = float(self.cal["w_infinigram"])
            inv_s = 1.0 / max(1e-12, w_bma + w_ig)
            return [(w_bma * p_bma_vec[b] + w_ig * p_ig_vec[b]) * inv_s for b in range(256)]
        if mode == "no_infinigram":
            w_bma = float(self.cal["w_sa_bma"])
            w_ctw = float(self.cal["w_ctw"])
            inv_s = 1.0 / max(1e-12, w_bma + w_ctw)
            return [(w_bma * p_bma_vec[b] + w_ctw * p_ctw_vec[b]) * inv_s for b in range(256)]
        if mode == "sa_bma_only":
            return p_bma_vec
        if mode == "infinigram_only":
            return p_ig_vec
        raise ValueError(f"Unsupported mode: {mode}")

    # -----------------------------------------------------------------------
    # Public API Method 1: bits_per_byte(text)
    # -----------------------------------------------------------------------

    def bits_per_byte(
        self,
        text: str | bytes,
        *,
        mode: str = "full",
    ) -> float:
        """Exact cross-entropy bits-per-byte of ``text`` under the frozen S17 LM."""
        raw = text.encode("utf-8", errors="ignore") if isinstance(text, str) else bytes(text)
        raw = raw.replace(b"\x00", b" ")
        n = len(raw)
        if n == 0:
            return 0.0
        total_bits = 0.0
        max_ctx = self._max_byte_depth
        for i in range(n):
            ctx = raw[max(0, i - max_ctx) : i]
            p = self.next_byte_prob(ctx, raw[i], mode=mode)
            total_bits -= math.log2(max(1e-12, p))
        return total_bits / float(n)

    def longest_suffix_match(self, context: str | bytes) -> dict[str, Any]:
        """Inspect longest matching suffix depth and exact corpus frequency for ``context``."""
        raw = context.encode("utf-8", errors="ignore") if isinstance(context, str) else bytes(context)
        raw = raw.replace(b"\x00", b" ")
        levels = _walk_byte_intervals(self.byte_sa, raw, self._max_byte_depth)
        if not levels:
            return {"matched_depth_bytes": 0, "matched_count": self.byte_sa.n_bytes, "matched_suffix": ""}
        k, lo, hi, ctx_rev = levels[-1]
        return {
            "matched_depth_bytes": k,
            "matched_count": hi - lo,
            "matched_suffix": ctx_rev[::-1].decode("utf-8", errors="replace"),
        }

    # -----------------------------------------------------------------------
    # Public API Method 2: next_token_logp(prefix_tokens, token)
    # -----------------------------------------------------------------------

    def _p0_tok_id(self, tok_id: int) -> float:
        if tok_id <= 0 or tok_id >= self.tok_sa.vocab_size:
            tok_id = 1
        return (float(self.tok_sa.uni_mv[tok_id]) + 0.5) / self._tok_uni_denom

    def next_token_id_prob(
        self,
        prefix_ids: Sequence[int],
        target_id: int,
    ) -> float:
        """Unbounded-context Word-Token Suffix-Array Infini-Gram + SA-BMA probability ``P(target_id | prefix_ids)``."""
        if target_id <= 0 or target_id >= self.tok_sa.vocab_size:
            target_id = 1
        p_base = self._p0_tok_id(target_id)
        m = len(prefix_ids)
        if m == 0:
            return p_base

        tok_sa = self.tok_sa
        d = float(self.cal["tok_discount"])
        deep_slope = float(self.cal["tok_deep_slope"])
        deep_th = float(self.cal.get("tok_deep_th", 2.0))
        max_d = min(self._max_token_depth, m)

        t1 = prefix_ids[m - 1]
        lo, hi = tok_sa.c1_range(t1)
        if lo >= hi:
            return p_base
        nlo, nhi = tok_sa.c1_range(target_id)
        if nlo < nhi:
            nlo, nhi = tok_sa.narrow(nlo, nhi, 1, t1)

        # Stage 1: Exact interpolated base orders k = 1..4 (identical to Word KN-5 base!)
        # Stage 2: Unbounded collapsed suffix-tree SA-BMA across k = 5..max_d!
        num_bma = 0.0
        den_bma = 0.0
        prev_ck = tok_sa.n_tokens + 1
        scan_cap = 128

        for k in range(1, max_d + 1):
            ck = hi - lo
            ckb = nhi - nlo
            if k <= 4:
                if ck <= scan_cap:
                    cnts, valid = tok_sa.scan_followers(lo, hi)
                    if valid > 0:
                        uk = len(cnts)
                        c_t = cnts.get(target_id, 0)
                        p_base = (max(0.0, float(c_t) - d) + d * float(uk) * p_base) / float(valid)
                else:
                    alpha = 8.0
                    p_base = (float(ckb) + alpha * p_base) / (float(ck) + alpha)
                if k == 4:
                    num_bma = p_base
                    den_bma = 1.0
                    prev_ck = ck
            else:
                if den_bma == 0.0:
                    num_bma = p_base
                    den_bma = 1.0
                if ck < prev_ck and ck >= 2:
                    prev_ck = ck
                    if ck <= scan_cap:
                        cnts, valid = tok_sa.scan_followers(lo, hi)
                        if valid >= 2:
                            uk = len(cnts)
                            c_t = cnts.get(target_id, 0)
                            d_k = 0.5 if uk == 1 else d
                            pk = (max(0.0, float(c_t) - d_k) + (deep_th + d_k * float(uk)) * p_base) / (
                                float(valid) + deep_th
                            )
                            wk = deep_slope * float(k - 4) * (float(valid) / (float(valid) + 2.0 * float(uk)))
                            num_bma += wk * pk
                            den_bma += wk
                    else:
                        alpha = 4.0
                        pk = (float(ckb) + alpha * p_base) / (float(ck) + alpha)
                        wk = deep_slope * float(k - 4)
                        num_bma += wk * pk
                        den_bma += wk

            if (k >= 4 and ck == 1) or k >= max_d:
                break
            nxt_t = prefix_ids[m - k - 1]
            lo, hi = tok_sa.narrow(lo, hi, k, nxt_t)
            if lo >= hi:
                break
            if nlo < nhi:
                nlo, nhi = tok_sa.narrow(nlo, nhi, k + 1, nxt_t)

        p_final = (num_bma / den_bma) if den_bma > 0.0 else p_base
        return max(1e-12, p_final)

    def next_token_logp(self, prefix_tokens: Sequence[str], token: str) -> float:
        """Return natural log-probability ``ln P(token | prefix_tokens)`` (<= 0.0)."""
        pids = self.tok_sa.encode_tokens(prefix_tokens[-self._max_token_depth :])
        tid = self.tok_sa.token_to_id(token)
        return math.log(self.next_token_id_prob(pids, tid))

    def predict_top_token_ids(
        self, prefix_ids: Sequence[int], *, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """Fast single-walk top-k next token ID prediction using unbounded Word-Token Suffix Array."""
        m = len(prefix_ids)
        tok_sa = self.tok_sa
        cand_ids: set[int] = set(tok_sa.top_unigram_ids[:16])

        # Walk prefix ONCE up to max_token_depth, scanning light intervals once
        level_data: list[tuple[int, int, int, dict[int, int] | None, int]] = []
        scan_cap = 128
        if m > 0:
            lo, hi = tok_sa.c1_range(prefix_ids[m - 1])
            limit = min(self._max_token_depth, m)
            prev_ck = tok_sa.n_tokens + 1
            for k in range(1, limit + 1):
                if lo >= hi:
                    break
                span = hi - lo
                if k <= 4 or (span < prev_ck and span >= 2):
                    if k >= 5:
                        prev_ck = span
                    elif k == 4:
                        prev_ck = span
                    if span <= scan_cap:
                        cnts, valid = tok_sa.scan_followers(lo, hi)
                        level_data.append((k, lo, hi, cnts, valid))
                        cand_ids.update(cnts.keys())
                    else:
                        level_data.append((k, lo, hi, None, span))
                        step = max(1, span // 128)
                        for r in range(lo, hi, step):
                            pos = tok_sa.sa_mv[r]
                            if pos > 0:
                                cand_ids.add(int(tok_sa.tok_mv[pos - 1]))
                if (k >= 4 and span == 1) or k >= limit:
                    break
                lo, hi = tok_sa.narrow(lo, hi, k, prefix_ids[m - k - 1])

        cand_ids.discard(0)
        cand_ids.discard(1)

        d = float(self.cal["tok_discount"])
        deep_slope = float(self.cal["tok_deep_slope"])
        deep_th = float(self.cal.get("tok_deep_th", 2.0))
        scored: list[tuple[int, float]] = []
        for tid in cand_ids:
            p_base = self._p0_tok_id(tid)
            num_bma = 0.0
            den_bma = 0.0
            nlo = nhi = 0
            narrow_k = 0
            for k, _lo, _hi, cnts, valid in level_data:
                if k <= 4:
                    if cnts is not None:
                        if valid > 0:
                            uk = len(cnts)
                            c_t = cnts.get(tid, 0)
                            p_base = (max(0.0, float(c_t) - d) + d * float(uk) * p_base) / float(valid)
                    else:
                        if narrow_k == 0:
                            nlo, nhi = tok_sa.c1_range(tid)
                        while narrow_k < k and nlo < nhi:
                            narrow_k += 1
                            nlo, nhi = tok_sa.narrow(nlo, nhi, narrow_k, prefix_ids[m - narrow_k])
                        ckb = nhi - nlo
                        p_base = (float(ckb) + 8.0 * p_base) / (float(valid) + 8.0)
                    if k == 4:
                        num_bma = p_base
                        den_bma = 1.0
                else:
                    if den_bma == 0.0:
                        num_bma = p_base
                        den_bma = 1.0
                    if cnts is not None:
                        if valid >= 2:
                            uk = len(cnts)
                            c_t = cnts.get(tid, 0)
                            d_k = 0.5 if uk == 1 else d
                            pk = (max(0.0, float(c_t) - d_k) + (deep_th + d_k * float(uk)) * p_base) / (
                                float(valid) + deep_th
                            )
                            wk = deep_slope * float(k - 4) * (float(valid) / (float(valid) + 2.0 * float(uk)))
                            num_bma += wk * pk
                            den_bma += wk
                    else:
                        if narrow_k == 0:
                            nlo, nhi = tok_sa.c1_range(tid)
                        while narrow_k < k and nlo < nhi:
                            narrow_k += 1
                            nlo, nhi = tok_sa.narrow(nlo, nhi, narrow_k, prefix_ids[m - narrow_k])
                        ckb = nhi - nlo
                        pk = (float(ckb) + 4.0 * p_base) / (float(valid) + 4.0)
                        wk = deep_slope * float(k - 4)
                        num_bma += wk * pk
                        den_bma += wk
            p_final = (num_bma / den_bma) if den_bma > 0.0 else p_base
            scored.append((tid, p_final))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    def predict_top_tokens(
        self, prefix_tokens: Sequence[str], *, top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Return top-k predicted ``(token_str, probability)`` pairs given ``prefix_tokens``."""
        pids = self.tok_sa.encode_tokens(prefix_tokens[-self._max_token_depth :])
        top_ids = self.predict_top_token_ids(pids, top_k=top_k)
        return [(self.tok_sa.id_to_token(tid), prob) for tid, prob in top_ids]

    # -----------------------------------------------------------------------
    # Public API Method 3: score_conditional_logp(premise, continuation)
    # -----------------------------------------------------------------------

    def score_conditional_logp(
        self,
        premise: str,
        continuation: str,
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        """Fast conditional natural log-plausibility ``ln P(continuation | premise)`` (<= 0.0).

        Designed for millisecond scoring in Stage S16 (COPA / WinoGrande) and S14 discourse:
        - ``mode="token"`` (default): unbounded 32-token Word-Token Suffix-Array Infini-Gram with
          exact Byte-LM morphological log-probability fallback on ``<UNK>`` OOV tokens (``p95 << 20 ms``!).
        - ``mode="byte"``: exact byte-level chain-rule ``sum ln P_byte(c_i | premise + sep + c_<i)``.
        - ``mode="hybrid"``: calibrated convex combination of full byte & word-token log-probabilities.
        """
        if not continuation or not continuation.strip():
            return 0.0

        p_clean = premise.replace("\x00", " ") if premise else ""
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
                max_ctx = self._max_byte_depth
                for pos in range(start, len(full_b)):
                    ctx = full_b[max(0, pos - max_ctx) : pos]
                    prob = self.next_byte_prob(ctx, full_b[pos], mode="full")
                    byte_logp += math.log(max(1e-12, prob))

        tok_logp = 0.0
        n_c_toks = 0
        if mode in {"token", "hybrid"}:
            p_toks = tokenize_words(p_clean)
            c_toks = tokenize_words(c_clean)
            p_ids = self.tok_sa.encode_tokens(p_toks)
            c_ids = self.tok_sa.encode_tokens(c_toks)
            n_c_toks = len(c_ids)
            if n_c_toks > 0:
                hist = list(p_ids)
                for idx_t, tid in enumerate(c_ids):
                    prob = self.next_token_id_prob(hist, tid)
                    tok_logp += math.log(max(1e-12, prob))
                    # For <UNK> OOV words in default token mode, add exact Byte-LM subword cost
                    # (so unseen/gibberish words receive genuine byte-level morphological likelihood!)
                    if tid == 1 and mode == "token":
                        oov_b = (" " + c_toks[idx_t]).encode("utf-8", errors="ignore")
                        for bi in range(1, len(oov_b)):
                            bp = self.ctw.byte_prob(oov_b[:bi], oov_b[bi])
                            tok_logp += math.log(max(1e-12, bp))
                    hist.append(tid)

        if mode == "byte":
            score = byte_logp
            return score / float(max(1, n_c_bytes)) if normalize_by_length else score
        if mode == "token":
            score = tok_logp
            return score / float(max(1, n_c_toks)) if normalize_by_length else score
        if mode == "hybrid":
            wb = float(self.cal["hybrid_byte_weight"])
            if normalize_by_length:
                b_norm = byte_logp / float(max(1, n_c_bytes)) if n_c_bytes > 0 else 0.0
                t_norm = tok_logp / float(max(1, n_c_toks)) if n_c_toks > 0 else 0.0
                return wb * b_norm + (1.0 - wb) * t_norm
            return wb * byte_logp + (1.0 - wb) * tok_logp
        raise ValueError(f"Unsupported mode: {mode}")

    def conditional_pmi(
        self,
        premise: str,
        continuation: str,
        *,
        mode: str = "token",
        normalize_by_length: bool = False,
    ) -> float:
        """Pointwise mutual information ``ln P(continuation | premise) - ln P(continuation)``.

        Cancels continuation length and unigram frequency bias for choice ranking (COPA/WinoGrande).
        """
        cond = self.score_conditional_logp(
            premise, continuation, mode=mode, normalize_by_length=normalize_by_length
        )
        uncond = self.score_conditional_logp(
            "", continuation, mode=mode, normalize_by_length=normalize_by_length
        )
        return cond - uncond

    # -----------------------------------------------------------------------
    # Validation-Only Calibration (ZERO Peeking at Held-Out Test Split!)
    # -----------------------------------------------------------------------

    def calibrate_on_validation(
        self,
        val_bytes: bytes,
        *,
        max_val_bytes: int = 24_000,
    ) -> dict[str, Any]:
        """Single-pass validation calibration of ``(depth_slope, uk_scale, w_sa_bma, w_infinigram, w_ctw)``.

        Extracts per-byte deep-level sufficient statistics ONCE (ZERO redundant suffix-array walks!),
        evaluates all hyperparameter candidates in pure arithmetic, and persists frozen weights to ``meta.json``.
        """
        t0 = time.perf_counter()
        sample = val_bytes[:max_val_bytes].replace(b"\x00", b" ")
        n = len(sample)
        if n < 64:
            return dict(self.cal)

        d_det = float(self.cal["deep_discount_det"])
        d_br = float(self.cal["deep_discount_branch"])
        th = float(self.cal["deep_theta"])
        ig_min = int(self.cal["ig_min_count"])

        # SINGLE PASS over validation bytes to extract (p_base, p_ctw, p_ig, deep_pk_list)
        # where deep_pk_list holds (k, valid_ck, uk, pk) for each collapsed deep level!
        cached_rows: list[tuple[float, float, float, list[tuple[int, int, int, float]]]] = []
        for i in range(n):
            b = sample[i]
            ctx = sample[max(0, i - self._max_byte_depth) : i]
            levels = _walk_byte_intervals(self.byte_sa, ctx, self._max_byte_depth)
            sc: dict[int, tuple[dict[int, int], int]] = {}
            p_base = self._ppmd5_base_prob(levels, b, scan_cache=sc)
            p_ctw = self.ctw.byte_prob(ctx, b, precomputed_levels=levels, scan_cache=sc)
            deep = self._deep_collapsed_levels(levels, scan_cache=sc)

            if not deep:
                cached_rows.append((p_base, p_ctw, p_base, []))
                continue

            need_num = any(item[3] is None for item in deep)
            num_by_k: dict[int, int] = {}
            if need_num and ctx:
                hl = len(ctx)
                nlo, nhi = self.byte_sa.c2_range(b, ctx[hl - 1])
                max_nk = max(item[0] for item in deep if item[3] is None)
                for k in range(2, max_nk + 1):
                    if nlo >= nhi:
                        break
                    bk = ctx[hl - k]
                    if bk == 0:
                        nlo = nhi
                        break
                    nlo, nhi = self.byte_sa.narrow(nlo, nhi, k, bk)
                    if k >= 6:
                        num_by_k[k] = nhi - nlo

            p_ig = p_base
            d_list: list[tuple[int, int, int, float]] = []
            for k, _lo, _hi, cnts, valid_ck, uk in deep:
                if cnts is not None:
                    ckb = cnts.get(b, 0)
                    d_val = d_det if uk == 1 else d_br
                    pk = (max(0.0, float(ckb) - d_val) + (th + d_val * float(uk)) * p_base) / (
                        float(valid_ck) + th
                    )
                    d_list.append((k, valid_ck, uk, pk))
                else:
                    ckb = num_by_k.get(k, 0)
                    pk = (float(ckb) + 4.0 * p_base) / (float(valid_ck) + 4.0)
                    d_list.append((k, valid_ck, 0, pk))
                if valid_ck >= ig_min:
                    p_ig = pk
            cached_rows.append((p_base, p_ctw, p_ig, d_list))

        # Stage A: fast arithmetic grid over (depth_slope, uk_scale)
        best_slope = float(self.cal["depth_slope"])
        best_uk = float(self.cal["uk_scale"])
        best_sub_bpb = float("inf")
        for slope in (0.30, 0.50, 0.75, 1.00):
            for uk_sc in (1.0, 1.5, 2.5):
                bits = 0.0
                for p_base, _pctw, _pig, d_list in cached_rows:
                    if not d_list:
                        pb = p_base
                    else:
                        num = p_base
                        den = 1.0
                        for k, valid_ck, uk, pk in d_list:
                            wk = (
                                (slope * float(k - 5))
                                * (float(valid_ck) / (float(valid_ck) + uk_sc * float(uk)))
                                if uk > 0
                                else slope * float(k - 5)
                            )
                            num += wk * pk
                            den += wk
                        pb = num / den
                    bits -= math.log2(max(1e-12, pb))
                bpb = bits / float(n)
                if bpb < best_sub_bpb:
                    best_sub_bpb = bpb
                    best_slope = slope
                    best_uk = uk_sc
        self.cal["depth_slope"] = best_slope
        self.cal["uk_scale"] = best_uk

        # Stage B: compute final (p_bma, p_ig, p_ctw) triplets & grid-search simplex weights
        triplets: list[tuple[float, float, float]] = []
        for p_base, p_ctw, p_ig, d_list in cached_rows:
            if not d_list:
                pb = p_base
            else:
                num = p_base
                den = 1.0
                for k, valid_ck, uk, pk in d_list:
                    wk = (
                        (best_slope * float(k - 5))
                        * (float(valid_ck) / (float(valid_ck) + best_uk * float(uk)))
                        if uk > 0
                        else best_slope * float(k - 5)
                    )
                    num += wk * pk
                    den += wk
                pb = num / den
            triplets.append((pb, p_ig, p_ctw))

        best_w = (0.65, 0.15, 0.20)
        best_val_bpb = float("inf")
        for wb_i in range(0, 21):
            wb = wb_i * 0.05
            for wi_i in range(0, 21 - wb_i):
                wi = wi_i * 0.05
                wc = max(0.0, round(1.0 - wb - wi, 6))
                bits = 0.0
                for pb, pig, pctw in triplets:
                    bits -= math.log2(max(1e-12, wb * pb + wi * pig + wc * pctw))
                bpb = bits / float(n)
                if bpb < best_val_bpb:
                    best_val_bpb = bpb
                    best_w = (round(wb, 4), round(wi, 4), round(wc, 4))

        # Stage C: calibrate (tok_deep_slope, tok_deep_th) strictly on validation word tokens!
        val_toks = tokenize_words(sample.decode("utf-8", errors="ignore"))[:4500]
        if len(val_toks) >= 20:
            vtids = self.tok_sa.encode_tokens(val_toks)
            best_ts = float(self.cal["tok_deep_slope"])
            best_th = float(self.cal.get("tok_deep_th", 2.0))
            best_wnll = float("inf")
            for cand_ts in (0.10, 0.25, 0.50, 0.80):
                for cand_th in (1.0, 2.0, 4.0):
                    self.cal["tok_deep_slope"] = cand_ts
                    self.cal["tok_deep_th"] = cand_th
                    wnll = 0.0
                    for j in range(1, len(vtids)):
                        pref = vtids[max(0, j - self._max_token_depth) : j]
                        wnll -= math.log(max(1e-12, self.next_token_id_prob(pref, vtids[j])))
                    if wnll < best_wnll:
                        best_wnll = wnll
                        best_ts = cand_ts
                        best_th = cand_th
            self.cal["tok_deep_slope"] = best_ts
            self.cal["tok_deep_th"] = best_th

        self.cal["w_sa_bma"] = best_w[0]
        self.cal["w_infinigram"] = best_w[1]
        self.cal["w_ctw"] = best_w[2]
        self.cal["calibrated"] = True
        self.cal["val_bytes_used"] = n
        self.cal["val_calibrated_bpb"] = round(best_val_bpb, 6)
        self.cal["calibration_seconds"] = round(time.perf_counter() - t0, 3)

        self.meta["calibration"] = dict(self.cal)
        (self.index_dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return dict(self.cal)
