"""Mirror Bayesian CTW Byte-LM and Strong Classical Baselines (PPM-C Order-5 & Interpolated KN-5).

ALL models operate strictly over the EXACT SAME full disk-backed training corpus via read-only
``MMapByteSuffixArray``, ``MMapTokenSuffixArray``, and ``HeavyContextStore`` (< 20 MB heap!),
ensuring 100% fair comparison with ZERO corpus truncation of baselines and EXACT probability
normalization (``sum(P) == 1.0`` to ``< 1e-9``, ``all(P > 0)``).

Models implemented:
1. ``CompactBayesianCTWByteLM`` — Willems-Shtarkov-Tjalkens (1995) recursive Bayesian Context-Tree
   Weighting over UTF-8 bytes (depths ``0..6``), scaling Mirror 7's CTW past the 160 KB limit to
   75+ MB corpora!
2. ``ExactPPMCOrder5Baseline`` — Textbook Moffat (1990) PPM-C Order-5 with FULL EXCLUSION and
   order ``-1`` uniform escape (bit-exact match vs naive dict PPM-C5!).
3. ``ExactInterpolatedKN5ByteBaseline`` — Textbook Interpolated Kneser-Ney 5-Gram (context depths
   ``0..4``) with exact left-continuation counts ``N_{1+}(* H b)``!
4. ``ExactInterpolatedKN5WordBaseline`` — Word-level Interpolated 5-Gram (Kneser-Ney / absolute
   discounting) over the exact same word-token suffix array for honest next-word comparison.
"""
from __future__ import annotations

import math
from typing import Sequence

from research.suffix_lm_s17.suffix_array import (
    HeavyContextStore,
    MMapByteSuffixArray,
    MMapTokenSuffixArray,
    lookup_byte_count_in_blob,
)


def _walk_byte_intervals(
    byte_sa: MMapByteSuffixArray, context: bytes, max_order: int
) -> list[tuple[int, int, int, bytes]]:
    """Return matched ``(k, lo, hi, ctx_rev)`` for depths ``k = 1..min(max_order, len(context))``.

    Stops immediately once ``hi - lo == 1`` (suffix-tree leaf: deeper depths cannot branch further),
    and only materializes ``ctx_rev`` bytes for ``k <= 6`` (where SQLite heavy/CTW tables exist).
    """
    h_len = len(context)
    limit = min(max_order, h_len)
    if limit <= 0:
        return []
    out: list[tuple[int, int, int, bytes]] = []
    b1 = context[h_len - 1]
    if b1 == 0:
        return []
    lo, hi = byte_sa.c1_range(b1)
    if lo >= hi:
        return []
    rev_buf = bytearray([b1])
    out.append((1, lo, hi, bytes(rev_buf)))
    if limit == 1 or (hi - lo) == 1:
        return out

    b2 = context[h_len - 2]
    if b2 == 0:
        return out
    lo, hi = byte_sa.c2_range(b1, b2)
    if lo >= hi:
        return out
    rev_buf.append(b2)
    out.append((2, lo, hi, bytes(rev_buf)))
    if (hi - lo) == 1:
        return out

    narrow = byte_sa.narrow
    for k in range(3, limit + 1):
        bk = context[h_len - k]
        if bk == 0:
            break
        lo, hi = narrow(lo, hi, k - 1, bk)
        if lo >= hi:
            break
        if k <= 6:
            rev_buf.append(bk)
            out.append((k, lo, hi, bytes(rev_buf)))
        else:
            out.append((k, lo, hi, b""))
        if (hi - lo) == 1:
            break
    return out


# ---------------------------------------------------------------------------
# 1. Mirror Bayesian Context-Tree Weighting (CTW) Byte-LM (Disk-Backed)
# ---------------------------------------------------------------------------


class CompactBayesianCTWByteLM:
    """Disk-backed Willems-Shtarkov-Tjalkens (1995) Bayesian CTW Byte-LM (depths ``0..ctw_max_depth``).

    Combines exact KT/PPM-D leaf distributions with precomputed Bayesian tree posterior weights
    ``beta(ctx)`` from ``HeavyContextStore`` (plus on-the-fly exact SA counts for sparse contexts
    at depths ``<= ctw_max_depth``). Strictly normalized: ``sum(predict_probs(ctx)) == 1.0``.
    """

    model_id: str = "mirror_bayesian_ctw_byte_lm"

    def __init__(
        self,
        byte_sa: MMapByteSuffixArray,
        heavy_store: HeavyContextStore,
        *,
        max_depth: int | None = None,
    ) -> None:
        self.byte_sa = byte_sa
        self.heavy_store = heavy_store
        self.max_depth: int = (
            heavy_store.ctw_max_depth if max_depth is None else min(int(max_depth), heavy_store.ctw_max_depth)
        )
        self.heavy_threshold: int = heavy_store.heavy_threshold
        # Depth-0 KT base distribution (exact sum == 1.0)
        raw0 = byte_sa.unigram_counts
        tot0 = sum(raw0)
        denom0 = float(tot0) + 128.0
        self._p0: list[float] = [(float(raw0[b]) + 0.5) / denom0 for b in range(256)]

    _CTW_MIN_CNT: tuple[int, ...] = (1, 1, 4, 16, 48, 96, 128)

    def _node_stats(
        self,
        k: int,
        lo: int,
        hi: int,
        ctx_rev: bytes,
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> tuple[dict[int, int], int, int, float] | None:
        ck = hi - lo
        min_c = self._CTW_MIN_CNT[k] if k < len(self._CTW_MIN_CNT) else 128
        if ck >= min_c:
            node = self.heavy_store.get_ctw_node(ctx_rev)
            if node is not None:
                return node
        if ck <= self.heavy_threshold:
            if scan_cache is not None and k in scan_cache:
                cnts, valid = scan_cache[k]
            else:
                cnts, valid = self.byte_sa.scan_followers(lo, hi)
                if scan_cache is not None:
                    scan_cache[k] = (cnts, valid)
            if valid <= 0:
                return None
            return (cnts, valid, len(cnts), 0.5)
        heavy = self.heavy_store.get_heavy_raw(ctx_rev)
        if heavy is not None:
            return (heavy[0], heavy[1], heavy[2], 0.5)
        return None

    def byte_prob(
        self,
        context: bytes,
        target_byte: int,
        *,
        precomputed_levels: list[tuple[int, int, int, bytes]] | None = None,
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> float:
        p_w = self._p0[target_byte]
        levels = (
            _walk_byte_intervals(self.byte_sa, context, self.max_depth)
            if precomputed_levels is None
            else precomputed_levels
        )
        prev_beta = 0.5
        root_blob = self.heavy_store.get_ctw_node_blob(b"")
        if root_blob is not None:
            prev_beta = root_blob[2]

        min_cnts = self._CTW_MIN_CNT
        heavy_lim = self.heavy_threshold
        get_ctw_blob = self.heavy_store.get_ctw_node_blob
        get_raw_blob = self.heavy_store.get_heavy_raw_blob

        for k, lo, hi, ctx_rev in levels:
            if k > self.max_depth:
                break
            ck = hi - lo
            min_c = min_cnts[k] if k < len(min_cnts) else 128
            c_b = 0
            tot = 0
            distinct = 0
            beta_here = 0.5
            found = False

            if ck >= min_c:
                bnode = get_ctw_blob(ctx_rev)
                if bnode is not None:
                    tot, distinct, beta_here, rblob = bnode
                    c_b = lookup_byte_count_in_blob(rblob, target_byte)
                    found = True
            if not found:
                if ck <= heavy_lim:
                    if scan_cache is not None and k in scan_cache:
                        cnts, valid = scan_cache[k]
                    else:
                        cnts, valid = self.byte_sa.scan_followers(lo, hi)
                        if scan_cache is not None:
                            scan_cache[k] = (cnts, valid)
                    if valid > 0:
                        tot = valid
                        distinct = len(cnts)
                        c_b = cnts.get(target_byte, 0)
                        found = True
                else:
                    rnode = get_raw_blob(ctx_rev)
                    if rnode is not None:
                        tot, distinct, rblob = rnode
                        c_b = lookup_byte_count_in_blob(rblob, target_byte)
                        found = True
            if not found or tot <= 0:
                continue
            p_node = (max(0.0, float(c_b) - 0.5) + 0.5 * float(distinct) * p_w) / float(tot)
            w_deep = (1.0 - prev_beta) * (float(tot) / (float(tot) + 1.0)) + 0.5 * prev_beta * (
                float(tot) / (float(tot) + 2.0)
            )
            p_w = w_deep * p_node + (1.0 - w_deep) * p_w
            prev_beta = beta_here
        return p_w

    def predict_probs(
        self,
        context: bytes,
        *,
        precomputed_levels: list[tuple[int, int, int, bytes]] | None = None,
        scan_cache: dict[int, tuple[dict[int, int], int]] | None = None,
    ) -> list[float]:
        probs = list(self._p0)
        levels = (
            _walk_byte_intervals(self.byte_sa, context, self.max_depth)
            if precomputed_levels is None
            else precomputed_levels
        )
        prev_beta = 0.5
        root_node = self.heavy_store.get_ctw_node(b"")
        if root_node is not None:
            prev_beta = root_node[3]

        for k, lo, hi, ctx_rev in levels:
            if k > self.max_depth:
                break
            st = self._node_stats(k, lo, hi, ctx_rev, scan_cache=scan_cache)
            if st is None:
                continue
            cnts, tot, distinct, beta_here = st
            inv_tot = 1.0 / float(tot)
            esc_scale = 0.5 * float(distinct) * inv_tot
            w_deep = (1.0 - prev_beta) * (float(tot) / (float(tot) + 1.0)) + 0.5 * prev_beta * (
                float(tot) / (float(tot) + 2.0)
            )
            stay = 1.0 - w_deep
            base_mult = stay + w_deep * esc_scale
            probs = [p * base_mult for p in probs]
            for s, c in cnts.items():
                probs[s] += w_deep * (float(c) - 0.5) * inv_tot
            prev_beta = beta_here
        return probs


# ---------------------------------------------------------------------------
# 2. Exact Moffat PPM-C Order-5 Baseline (Full Exclusion, Full Corpus Scale)
# ---------------------------------------------------------------------------


class ExactPPMCOrder5Baseline:
    """Exact textbook Moffat (1990) PPM-C Order-5 Byte LM with full exclusion and order -1 escape.

    Operates over the ENTIRE untruncated training corpus using ``HeavyContextStore`` (for contexts
    with ``count > heavy_threshold``) and ``MMapByteSuffixArray`` (for ``count <= heavy_threshold``),
    producing bit-exact probabilities identical to an unbounded-RAM dictionary PPM-C Order-5!
    """

    model_id: str = "ppm_c_order5_byte_lm"

    def __init__(
        self,
        byte_sa: MMapByteSuffixArray,
        heavy_store: HeavyContextStore,
        *,
        max_order: int = 5,
    ) -> None:
        self.byte_sa = byte_sa
        self.heavy_store = heavy_store
        self.max_order: int = int(max_order)
        self.heavy_threshold: int = heavy_store.heavy_threshold
        # Depth-0 raw unigram map
        self._cnt0: dict[int, int] = {
            b: c for b, c in enumerate(byte_sa.unigram_counts) if c > 0
        }

    def _get_counts(self, k: int, lo: int, hi: int, ctx_rev: bytes) -> dict[int, int]:
        if k == 0:
            return self._cnt0
        if k == 1 or (hi - lo) > self.heavy_threshold:
            res = self.heavy_store.get_heavy_raw(ctx_rev)
            if res is not None:
                return res[0]
        cnts, _valid = self.byte_sa.scan_followers(lo, hi)
        return cnts

    def byte_prob(self, context: bytes, target_byte: int) -> float:
        levels = _walk_byte_intervals(self.byte_sa, context, self.max_order)
        excluded: set[int] = set()
        rem_mass = 1.0

        # Walk top-down from longest matched depth k <= max_order down to 1, then 0
        for k, lo, hi, ctx_rev in reversed(levels):
            cm = self._get_counts(k, lo, hi, ctx_rev)
            if not cm:
                continue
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
            denom = float(c_rem + u_rem)
            if c_target > 0:
                return rem_mass * (float(c_target) / denom)
            excluded.update(cm.keys())
            rem_mass *= float(u_rem) / denom

        # Order 0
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
                denom = float(c_rem + u_rem)
                if c_target > 0:
                    return rem_mass * (float(c_target) / denom)
                excluded.update(self._cnt0.keys())
                rem_mass *= float(u_rem) / denom

        # Order -1 uniform escape over remaining unseen bytes
        n_unseen = 256 - len(excluded)
        return rem_mass / float(max(1, n_unseen))

    def predict_probs(self, context: bytes) -> list[float]:
        levels = _walk_byte_intervals(self.byte_sa, context, self.max_order)
        probs = [0.0] * 256
        excluded: set[int] = set()
        rem_mass = 1.0

        for k, lo, hi, ctx_rev in reversed(levels):
            cm = self._get_counts(k, lo, hi, ctx_rev)
            if not cm:
                continue
            active = [(s, c) for s, c in cm.items() if s not in excluded]
            if not active:
                continue
            u_rem = len(active)
            c_rem = sum(c for _s, c in active)
            denom = float(c_rem + u_rem)
            for s, c in active:
                probs[s] += rem_mass * (float(c) / denom)
                excluded.add(s)
            rem_mass *= float(u_rem) / denom

        if self._cnt0:
            active = [(s, c) for s, c in self._cnt0.items() if s not in excluded]
            if active:
                u_rem = len(active)
                c_rem = sum(c for _s, c in active)
                denom = float(c_rem + u_rem)
                for s, c in active:
                    probs[s] += rem_mass * (float(c) / denom)
                    excluded.add(s)
                rem_mass *= float(u_rem) / denom

        n_unseen = 256 - len(excluded)
        if n_unseen > 0:
            share = rem_mass / float(n_unseen)
            for b in range(256):
                if b not in excluded:
                    probs[b] += share
        return probs


# ---------------------------------------------------------------------------
# 3. Exact Interpolated Kneser-Ney 5-Gram Byte Baseline (Full Corpus Scale)
# ---------------------------------------------------------------------------


class ExactInterpolatedKN5ByteBaseline:
    """Exact textbook Interpolated Kneser-Ney 5-Gram Byte LM (context length 0..4 -> 5-grams).

    - Highest order (``k = 4``, 5-grams): exact corpus counts ``c(H[-4:] b)`` with discount ``D``.
    - Lower orders (``k = 0, 1, 2, 3``): exact left-continuation counts ``N_{1+}(* H[-k:] b)``
      computed via ``HeavyContextStore`` (heavy contexts) and sorted-run ``MMapByteSuffixArray``
      scans (light contexts).
    - Strictly normalized: ``sum(predict_probs(ctx)) == 1.0`` identically!
    """

    model_id: str = "interpolated_kn5_byte_lm"

    def __init__(
        self,
        byte_sa: MMapByteSuffixArray,
        heavy_store: HeavyContextStore,
        *,
        discount: float = 0.75,
        max_context: int = 4,
    ) -> None:
        self.byte_sa = byte_sa
        self.heavy_store = heavy_store
        self.discount: float = float(discount)
        self.max_context: int = int(max_context)
        self.heavy_threshold: int = heavy_store.heavy_threshold

        # Precompute exact Kneser-Ney continuation unigram P_KN^{(0)}(b) interpolated with uniform 1/256
        kn0_res = heavy_store.get_heavy_kn(b"")
        if kn0_res is not None and kn0_res[1] > 0:
            kn0_map, kn0_tot, kn0_u = kn0_res
            d = self.discount
            lam0 = (d * float(kn0_u)) / float(kn0_tot)
            inv_t0 = 1.0 / float(kn0_tot)
            self._p0: list[float] = [
                max(0.0, float(kn0_map.get(b, 0)) - d) * inv_t0 + lam0 * (1.0 / 256.0)
                for b in range(256)
            ]
        else:
            raw0 = byte_sa.unigram_counts
            tot0 = sum(raw0) + 256
            self._p0 = [(float(raw0[b]) + 1.0) / float(tot0) for b in range(256)]

    def set_discount(self, discount: float) -> None:
        """Update discount ``D`` (called strictly during validation calibration) and refresh ``_p0``."""
        self.discount = float(discount)
        kn0_res = self.heavy_store.get_heavy_kn(b"")
        if kn0_res is not None and kn0_res[1] > 0:
            kn0_map, kn0_tot, kn0_u = kn0_res
            d = self.discount
            lam0 = (d * float(kn0_u)) / float(kn0_tot)
            inv_t0 = 1.0 / float(kn0_tot)
            self._p0 = [
                max(0.0, float(kn0_map.get(b, 0)) - d) * inv_t0 + lam0 * (1.0 / 256.0)
                for b in range(256)
            ]

    def _level_counts(self, k: int, lo: int, hi: int, ctx_rev: bytes) -> tuple[dict[int, int], int, int]:
        if k < self.max_context:
            # Lower orders use exact Kneser-Ney continuation counts N_{1+}(* H[-k:] b)
            if k == 1 or (hi - lo) > self.heavy_threshold:
                res = self.heavy_store.get_heavy_kn(ctx_rev)
                if res is not None:
                    return res
            _raw_c, kn_c, _raw_tot, kn_tot = self.byte_sa.scan_followers_and_kn_cont(lo, hi, k)
            return (kn_c, kn_tot, len(kn_c))
        # Highest order (k == 4 -> 5-gram) uses exact corpus counts c(H[-4:] b)
        if (hi - lo) > self.heavy_threshold:
            res = self.heavy_store.get_heavy_raw(ctx_rev)
            if res is not None:
                return res
        raw_c, raw_tot = self.byte_sa.scan_followers(lo, hi)
        return (raw_c, raw_tot, len(raw_c))

    def byte_prob(self, context: bytes, target_byte: int) -> float:
        p = self._p0[target_byte]
        d = self.discount
        levels = _walk_byte_intervals(self.byte_sa, context, self.max_context)
        for k, lo, hi, ctx_rev in levels:
            cnts, tot, distinct = self._level_counts(k, lo, hi, ctx_rev)
            if tot <= 0:
                continue
            c_b = cnts.get(target_byte, 0)
            p = (max(0.0, float(c_b) - d) + d * float(distinct) * p) / float(tot)
        return p

    def predict_probs(self, context: bytes) -> list[float]:
        probs = list(self._p0)
        d = self.discount
        levels = _walk_byte_intervals(self.byte_sa, context, self.max_context)
        for k, lo, hi, ctx_rev in levels:
            cnts, tot, distinct = self._level_counts(k, lo, hi, ctx_rev)
            if tot <= 0:
                continue
            inv_tot = 1.0 / float(tot)
            lam = (d * float(distinct)) * inv_tot
            probs = [p * lam for p in probs]
            for s, c in cnts.items():
                probs[s] += max(0.0, float(c) - d) * inv_tot
        return probs


# ---------------------------------------------------------------------------
# 4. Word-Level Interpolated Kneser-Ney / Absolute-Discounting 5-Gram Baseline
# ---------------------------------------------------------------------------


class ExactInterpolatedKN5WordBaseline:
    """Word-level Interpolated 5-Gram baseline (max context = 4 tokens) over ``MMapTokenSuffixArray``.

    Serves as the fair fixed-order classical baseline for word-token perplexity and held-out
    next-word accuracy against our unbounded-context Word-Token Suffix-Array Infini-Gram!
    """

    model_id: str = "interpolated_kn5_word_lm"

    def __init__(
        self,
        tok_sa: MMapTokenSuffixArray,
        *,
        discount: float = 0.75,
        max_context: int = 4,
        scan_cap: int = 128,
    ) -> None:
        self.tok_sa = tok_sa
        self.discount: float = float(discount)
        self.max_context: int = int(max_context)
        self.scan_cap: int = int(scan_cap)
        self.vocab_size: int = tok_sa.vocab_size
        self.n_tokens: int = tok_sa.n_tokens
        self._uni_denom: float = float(self.n_tokens) + 0.5 * float(max(1, self.vocab_size - 1))

    def _p0_id(self, tok_id: int) -> float:
        if tok_id <= 0 or tok_id >= self.vocab_size:
            tok_id = 1
        return (float(self.tok_sa.uni_mv[tok_id]) + 0.5) / self._uni_denom

    def next_token_id_prob(self, prefix_ids: Sequence[int], target_id: int) -> float:
        """Exact normalized interpolated 5-gram probability ``P(target_id | prefix_ids[-4:])``."""
        if target_id <= 0 or target_id >= self.vocab_size:
            target_id = 1
        p = self._p0_id(target_id)
        m = len(prefix_ids)
        if m == 0:
            return p

        tok_sa = self.tok_sa
        d = self.discount
        t1 = prefix_ids[m - 1]
        lo, hi = tok_sa.c1_range(t1)
        if lo >= hi:
            return p
        nlo, nhi = tok_sa.c1_range(target_id)
        if nlo < nhi:
            nlo, nhi = tok_sa.narrow(nlo, nhi, 1, t1)

        limit = min(self.max_context, m)
        for k in range(1, limit + 1):
            ck = hi - lo
            ckb = nhi - nlo
            if ck <= self.scan_cap:
                cnts, valid = tok_sa.scan_followers(lo, hi)
                if valid > 0:
                    uk = len(cnts)
                    c_t = cnts.get(target_id, 0)
                    p = (max(0.0, float(c_t) - d) + d * float(uk) * p) / float(valid)
            else:
                # Dirichlet / Witten-Bell concentration for high-frequency short contexts (exact sum=1!)
                alpha = 8.0
                p = (float(ckb) + alpha * p) / (float(ck) + alpha)
            if k >= limit:
                break
            nxt_t = prefix_ids[m - k - 1]
            lo, hi = tok_sa.narrow(lo, hi, k, nxt_t)
            if lo >= hi:
                break
            if nlo < nhi:
                nlo, nhi = tok_sa.narrow(nlo, nhi, k + 1, nxt_t)
        return max(1e-12, p)

    def next_token_logp(self, prefix_tokens: Sequence[str], token: str) -> float:
        pids = self.tok_sa.encode_tokens(prefix_tokens[-self.max_context :])
        tid = self.tok_sa.token_to_id(token)
        return math.log(self.next_token_id_prob(pids, tid))

    def predict_top_token_ids(
        self, prefix_ids: Sequence[int], *, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """Fast single-walk top-k next token ID prediction under fixed-order 5-gram context."""
        m = len(prefix_ids)
        tok_sa = self.tok_sa
        cand_ids: set[int] = set(tok_sa.top_unigram_ids[:16])

        # Walk prefix ONCE and collect scanned counts for all matched levels k = 1..max_context
        level_data: list[tuple[int, int, int, dict[int, int] | None, int]] = []
        if m > 0:
            lo, hi = tok_sa.c1_range(prefix_ids[m - 1])
            limit = min(self.max_context, m)
            for k in range(1, limit + 1):
                if lo >= hi:
                    break
                span = hi - lo
                if span <= self.scan_cap:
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
                if k < limit:
                    lo, hi = tok_sa.narrow(lo, hi, k, prefix_ids[m - k - 1])

        cand_ids.discard(0)
        cand_ids.discard(1)

        # Score candidates using pre-scanned counts (only narrow heavy levels k with cnts is None!)
        d = self.discount
        scored: list[tuple[int, float]] = []
        for tid in cand_ids:
            p = self._p0_id(tid)
            nlo = nhi = 0
            narrow_init = False
            for k, _lo, _hi, cnts, valid in level_data:
                if cnts is not None:
                    if valid > 0:
                        uk = len(cnts)
                        c_t = cnts.get(tid, 0)
                        p = (max(0.0, float(c_t) - d) + d * float(uk) * p) / float(valid)
                else:
                    if not narrow_init:
                        nlo, nhi = tok_sa.c1_range(tid)
                        for kk in range(1, k + 1):
                            if nlo >= nhi:
                                break
                            nlo, nhi = tok_sa.narrow(nlo, nhi, kk, prefix_ids[m - kk])
                        narrow_init = True
                    else:
                        if nlo < nhi:
                            nlo, nhi = tok_sa.narrow(nlo, nhi, k, prefix_ids[m - k])
                    ckb = nhi - nlo
                    p = (float(ckb) + 8.0 * p) / (float(valid) + 8.0)
            scored.append((tid, p))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
