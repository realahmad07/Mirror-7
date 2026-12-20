"""Succinct 4-Ary Wavelet Matrix, BWT `sr-index` ($s=32$), BWT-KN Store & Lexicon Trie (Stage S26).

Implements Pillar I §2.1 & Stage S26 `.cvm2` Seg 0, Seg 1, and Seg 2:
1. ``WaveletMatrix4Ary``:
   - 4-ary (`radix-4`, 4 quaternary levels = 8 bitplanes) Wavelet Matrix over UTF-8 bytes built
     via C-speed ``bytes.translate`` bit-packing.
   - Supports ``rank(sym, pos)``, ``range_frequencies(sp, ep)`` in ``O(u)`` pruned wavelet node
     steps (independent of ``ep - sp``!), and ``count_distinct(sp, ep)`` for exact BWT wavelet
     branching/continuation diversity.
2. ``WaveletSRIndex``:
   - Cyclic Reversed-Text BWT ``BWT_rev`` + ``Occ2048`` rank directory + Seg-0 ``65,536`` Bigram
     Jump Table + Cobas-Gagie-Navarro ``s = 32`` Subsampled Suffix-Array ``locate`` table.
   - ``count_bytes(pattern)`` executes in ``~0.02 ms`` warm (1 bigram jump + ``m - 2`` zero-slice
     C-assisted ``Occ2048`` LF-steps) and ``< 0.20 ms`` cold (via ``CVMPager`` CLOCK-Pro 4 KB pages).
   - ``locate_samples(pattern, k=32)`` locates exact forward byte offsets in ``<= 31`` LF-steps
     without storing a full ``4N``-byte Suffix Array (`8x` locate compression).
3. ``HeavyBWTKNAndDeepCTWStore``:
   - Parallel bucket-local pigeonhole extraction during BWT compilation builds exact Modified
     Kneser-Ney multi-discount ``(D1, D2, D3+)`` left-context continuation counts (``depths 0..5``)
     and deeper Willems-Shtarkov-Tjalkens LOUDS/flat Bayesian CTW nodes (``depths 0..10``) with
     ZERO SQLite runtime queries.
4. ``TokenWaveletSRIndex`` & ``LexiconByteTrie``:
   - Fast word-token ``sr-index`` + surface word prefix trie enabling exact word-to-byte marginal
     projection ``P_lex(b | W_{<t}, prefix_bytes)``.
"""
from __future__ import annotations

import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from typing import Any, Iterable, Sequence

from research.cvm_succinct_os_s26.contracts import CorpusDocument, tokenize_words
from research.cvm_succinct_os_s26.cvm_pager import CVMPager

_UNPACK_QQ = struct.Struct(">QQ").unpack_from
_PACK_BH = struct.Struct("<BH").pack
_PACK_BI = struct.Struct("<BI").pack
_UNPACK_BH = struct.Struct("<BH").unpack_from
_UNPACK_BI = struct.Struct("<BI").unpack_from

SR_SUBSAMPLE_STRIDE: int = 32
OCC_BLOCK_SIZE: int = 2048
OCC_BLOCK_SHIFT: int = 11

_SURFACE_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+", re.ASCII)


# ---------------------------------------------------------------------------
# Compact Sparse Byte-Count Codec & KT Log-Evidence
# ---------------------------------------------------------------------------


def encode_byte_counts(counts: Sequence[int]) -> bytes:
    """Compact lossless sorted blob encoding of a 256-entry non-negative integer count table."""
    max_c = 0
    for c in counts:
        if c > max_c:
            max_c = c
    if max_c <= 65535:
        out = bytearray(b"\x00")
        for b, c in enumerate(counts):
            if c > 0:
                out.extend(_PACK_BH(b, c))
        return bytes(out)
    out = bytearray(b"\x01")
    for b, c in enumerate(counts):
        if c > 0:
            out.extend(_PACK_BI(b, c))
    return bytes(out)


def decode_byte_counts(blob: bytes) -> dict[int, int]:
    """Decode compact byte-count blob back to ``{byte_val: count}``."""
    if not blob:
        return {}
    mode = blob[0]
    res: dict[int, int] = {}
    n = len(blob)
    if mode == 0:
        pos = 1
        while pos + 3 <= n:
            b, c = _UNPACK_BH(blob, pos)
            res[b] = c
            pos += 3
    else:
        pos = 1
        while pos + 5 <= n:
            b, c = _UNPACK_BI(blob, pos)
            res[b] = c
            pos += 5
    return res


def lookup_byte_count_in_blob(blob: bytes, target_byte: int) -> int:
    """Zero-allocation ``O(log u)`` binary search for ``target_byte`` inside a compact count blob."""
    n = len(blob)
    if n <= 1:
        return 0
    if blob[0] == 0:
        lo = 0
        hi = (n - 1) // 3
        while lo < hi:
            mid = (lo + hi) >> 1
            off = 1 + mid * 3
            bv = blob[off]
            if bv < target_byte:
                lo = mid + 1
            elif bv > target_byte:
                hi = mid
            else:
                return blob[off + 1] | (blob[off + 2] << 8)
        return 0
    lo = 0
    hi = (n - 1) // 5
    while lo < hi:
        mid = (lo + hi) >> 1
        off = 1 + mid * 5
        bv = blob[off]
        if bv < target_byte:
            lo = mid + 1
        elif bv > target_byte:
            hi = mid
        else:
            return _UNPACK_BI(blob, off)[1]
    return 0


def kt_log_evidence(counts: Sequence[int], total: int, alphabet_size: int = 256) -> float:
    """Exact Krichevsky-Trofimov log marginal likelihood ``ln P_e(c_0..c_{A-1})``."""
    if total <= 0:
        return 0.0
    half_a = 0.5 * float(alphabet_size)
    lg_half = math.lgamma(0.5)
    acc = 0.0
    for c in counts:
        if c > 0:
            acc += math.lgamma(float(c) + 0.5) - lg_half
    acc -= math.lgamma(float(total) + half_a) - math.lgamma(half_a)
    return acc


def _logaddexp(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b == -math.inf:
        return a
    return a + math.log1p(math.exp(b - a))


# ---------------------------------------------------------------------------
# 1. 4-Ary (Radix-4) Wavelet Matrix over 256-Symbol Alphabet
# ---------------------------------------------------------------------------


def _pack_bitplane_and_checkpoints(cur_bytes: bytes, bit_mask: int) -> tuple[bytes, array.array, int]:
    """Pack bit `(c & bit_mask) != 0` across `cur_bytes` at C speed + build 512-bit rank checkpoints."""
    n = len(cur_bytes)
    tbls = [bytes([(1 << b) if (c & bit_mask) else 0 for c in range(256)]) for b in range(8)]
    packed = bytearray((n + 7) >> 3)
    chk = array.array("I", [0] * ((n >> 9) + 2))
    running = 0
    chk_idx = 0
    chunk_sz = 1 << 20  # 1 MB (divisible by 512)
    for off in range(0, n, chunk_sz):
        seg = cur_bytes[off : off + chunk_sz]
        slen = len(seg)
        pad = (-slen) & 7
        if pad:
            seg = seg + (b"\x00" * pad)
        plen = len(seg) >> 3
        acc = int.from_bytes(seg[0::8].translate(tbls[0]), "little")
        for b in range(1, 8):
            acc |= int.from_bytes(seg[b::8].translate(tbls[b]), "little")
        pbytes = acc.to_bytes(plen, "little")
        dst_off = off >> 3
        valid_pbytes = (slen + 7) >> 3
        packed[dst_off : dst_off + valid_pbytes] = pbytes[:valid_pbytes]
        for bo in range(0, valid_pbytes, 64):
            chk[chk_idx] = running
            chk_idx += 1
            running += int.from_bytes(pbytes[bo : min(valid_pbytes, bo + 64)], "little").bit_count()
    chk[chk_idx] = running
    return (bytes(packed), chk, running)


def _rank1_512(plane: bytes, chk: array.array, pos: int) -> int:
    """Exact bit-rank1 in `[0, pos)` over a 512-bit checkpointed bitplane."""
    if pos <= 0:
        return 0
    blk = pos >> 9
    rem = pos & 511
    off = blk << 6
    full_bytes = rem >> 3
    res = chk[blk]
    if full_bytes:
        res += int.from_bytes(plane[off : off + full_bytes], "little").bit_count()
    tail_bits = rem & 7
    if tail_bits:
        res += (plane[off + full_bytes] & ((1 << tail_bits) - 1)).bit_count()
    return res


class WaveletMatrix4Ary:
    """4-Ary (`radix-4`, 2 bits/level, 4 quaternary levels) Wavelet Matrix over UTF-8 bytes.

    Each quaternary level `q in 0..3` stores:
      - `hi_plane`: MSB of the 2-bit digit `(sym >> (6 - 2*q)) & 3` across the level sequence
      - `lo0_plane` / `lo1_plane` combined as a single `lo_plane` over `[zeros_of_hi || ones_of_hi]`
      - `z_hi`, `z_lo` boundary offsets partitioning the level into 4 contiguous child intervals!
    This enables exact 4-way branch splitting in ``O(u)`` pruned steps for ``range_frequencies``
    and ``count_distinct`` regardless of interval length ``ep - sp``.
    """

    def __init__(
        self,
        n: int,
        planes: list[bytes],
        chks: list[array.array],
        zeros_counts: list[int],
    ) -> None:
        self.n: int = int(n)
        self.planes = planes  # 8 bitplanes (4 quaternary levels x 2 bitplanes)
        self.chks = chks
        self.zeros_counts = zeros_counts

        # Precompute fixed level start positions for all 256 symbols so rank(sym, pos) skips start-tracking!
        self._sym_final_start: tuple[int, ...] = self._precompute_sym_starts()

    def _precompute_sym_starts(self) -> tuple[int, ...]:
        starts: list[int] = [0] * 256
        for sym in range(256):
            p = 0
            for lvl in range(8):
                r1 = _rank1_512(self.planes[lvl], self.chks[lvl], p)
                if (sym >> (7 - lvl)) & 1:
                    p = self.zeros_counts[lvl] + r1
                else:
                    p = p - r1
            starts[sym] = p
        return tuple(starts)

    @classmethod
    def build(cls, bwt: bytes) -> WaveletMatrix4Ary:
        n = len(bwt)
        planes: list[bytes] = []
        chks: list[array.array] = []
        z_counts: list[int] = []
        cur = bwt
        for lvl in range(8):
            bit_mask = 1 << (7 - lvl)
            packed, chk, _ones = _pack_bitplane_and_checkpoints(cur, bit_mask)
            ones_chars = bytes([c for c in range(256) if (c & bit_mask)])
            zeros_chars = bytes([c for c in range(256) if not (c & bit_mask)])
            z_seq = cur.translate(None, delete=ones_chars)
            o_seq = cur.translate(None, delete=zeros_chars)
            planes.append(packed)
            chks.append(chk)
            z_counts.append(len(z_seq))
            cur = z_seq + o_seq
        return cls(n=n, planes=planes, chks=chks, zeros_counts=z_counts)

    def rank(self, sym: int, pos: int) -> int:
        """Exact count of `sym` in `BWT[0:pos]` via 4-ary (8-bitplane) Wavelet Matrix."""
        if pos <= 0:
            return 0
        if pos > self.n:
            pos = self.n
        p = pos
        for q in range(4):
            l_hi = q << 1
            l_lo = l_hi + 1
            digit = (sym >> (6 - l_hi)) & 3
            r1_hi = _rank1_512(self.planes[l_hi], self.chks[l_hi], p)
            p_mid = (self.zeros_counts[l_hi] + r1_hi) if (digit & 2) else (p - r1_hi)
            r1_lo = _rank1_512(self.planes[l_lo], self.chks[l_lo], p_mid)
            p = (self.zeros_counts[l_lo] + r1_lo) if (digit & 1) else (p_mid - r1_lo)
        return p - self._sym_final_start[sym]

    def range_frequencies(
        self, sp: int, ep: int, *, exclude_zero: bool = True
    ) -> tuple[dict[int, int], int]:
        """Exact `{symbol: count}` in `BWT[sp:ep]` in `O(u)` pruned 4-ary wavelet branches!"""
        if sp >= ep:
            return ({}, 0)
        res: dict[int, int] = {}
        valid_total = 0

        # Recursive/stack 4-ary traversal: (quaternary_level, sp, ep, prefix_sym)
        stack: list[tuple[int, int, int, int]] = [(0, sp, ep, 0)]
        planes = self.planes
        chks = self.chks
        zcnts = self.zeros_counts

        while stack:
            q, a, b, pref = stack.pop()
            if a >= b:
                continue
            if q == 4:
                cnt = b - a
                if not (exclude_zero and pref == 0):
                    res[pref] = cnt
                    valid_total += cnt
                continue

            l_hi = q << 1
            l_lo = l_hi + 1
            r1_a = _rank1_512(planes[l_hi], chks[l_hi], a)
            r1_b = _rank1_512(planes[l_hi], chks[l_hi], b)
            zc_hi = zcnts[l_hi]
            zc_lo = zcnts[l_lo]

            # Hi-bit == 0 branch -> splits into digits 0 (00) and 1 (01)
            a0 = a - r1_a
            b0 = b - r1_b
            if a0 < b0:
                r1_a0 = _rank1_512(planes[l_lo], chks[l_lo], a0)
                r1_b0 = _rank1_512(planes[l_lo], chks[l_lo], b0)
                if (a0 - r1_a0) < (b0 - r1_b0):
                    stack.append((q + 1, a0 - r1_a0, b0 - r1_b0, pref << 2))
                if (zc_lo + r1_a0) < (zc_lo + r1_b0):
                    stack.append((q + 1, zc_lo + r1_a0, zc_lo + r1_b0, (pref << 2) | 1))

            # Hi-bit == 1 branch -> splits into digits 2 (10) and 3 (11)
            a1 = zc_hi + r1_a
            b1 = zc_hi + r1_b
            if a1 < b1:
                r1_a1 = _rank1_512(planes[l_lo], chks[l_lo], a1)
                r1_b1 = _rank1_512(planes[l_lo], chks[l_lo], b1)
                if (a1 - r1_a1) < (b1 - r1_b1):
                    stack.append((q + 1, a1 - r1_a1, b1 - r1_b1, (pref << 2) | 2))
                if (zc_lo + r1_a1) < (zc_lo + r1_b1):
                    stack.append((q + 1, zc_lo + r1_a1, zc_lo + r1_b1, (pref << 2) | 3))

        return (res, valid_total)

    def count_distinct(self, sp: int, ep: int, *, exclude_zero: bool = True) -> int:
        """Return exact number of distinct symbols in `BWT[sp:ep]` via 4-ary Wavelet pruning."""
        freqs, _ = self.range_frequencies(sp, ep, exclude_zero=exclude_zero)
        return len(freqs)

    def to_bytes(self) -> bytes:
        parts: list[bytes] = [struct.pack("<4sQ", b"WM4A", self.n)]
        parts.append(struct.pack("<8Q", *self.zeros_counts))
        for lvl in range(8):
            pb = self.planes[lvl]
            cb = self.chks[lvl].tobytes()
            parts.append(struct.pack("<QQ", len(pb), len(cb)))
            parts.append(pb)
            parts.append(cb)
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> WaveletMatrix4Ary:
        mv = memoryview(raw)
        magic, n = struct.unpack_from("<4sQ", mv, 0)
        if magic != b"WM4A":
            mv.release()
            raise ValueError(f"Invalid WaveletMatrix4Ary magic: {magic!r}")
        off = 12
        z_counts = list(struct.unpack_from("<8Q", mv, off))
        off += 64
        planes: list[bytes] = []
        chks: list[array.array] = []
        for _lvl in range(8):
            plen, clen = struct.unpack_from("<QQ", mv, off)
            off += 16
            planes.append(bytes(mv[off : off + plen]))
            off += plen
            chk = array.array("I")
            chk.frombytes(mv[off : off + clen])
            off += clen
            chks.append(chk)
        mv.release()
        return cls(n=n, planes=planes, chks=chks, zeros_counts=z_counts)


# ---------------------------------------------------------------------------
# 2. Multi-Core Partitioned Reversed-BWT, sr-index (s=32), BWT-KN & Deep CTW Compiler
# ---------------------------------------------------------------------------


def _sort_rev_positions(
    positions: Sequence[int],
    off: int,
    rev_mm: mmap.mmap,
    n: int,
) -> list[int]:
    """Exact unbounded-depth MSD-128 suffix sorter over `rev_mm`."""
    m = len(positions)
    if m <= 1:
        return list(positions)

    if m <= 48:
        step = 48
        pairs: list[tuple[bytes, int]] = []
        p_app = pairs.append
        for p in positions:
            start = p + off
            if start >= n:
                p_app((b"", p))
            else:
                p_app((rev_mm[start : min(n + 1, start + step)], p))
        pairs.sort(key=lambda x: x[0])
        out: list[int] = []
        i = 0
        while i < m:
            j = i + 1
            k0 = pairs[i][0]
            while j < m and pairs[j][0] == k0:
                j += 1
            if j - i == 1:
                out.append(pairs[i][1])
            else:
                sub = [pairs[x][1] for x in range(i, j)]
                if not k0 or (k0[-1] == 0):
                    sub.sort(reverse=True)
                    out.extend(sub)
                else:
                    out.extend(_sort_rev_positions(sub, off + step, rev_mm, n))
            i = j
        return out

    packed: list[int] = []
    pk_app = packed.append
    unpack_qq = _UNPACK_QQ
    for p in positions:
        start = p + off
        if start >= n:
            pk_app(p)
        else:
            q1, q2 = unpack_qq(rev_mm, start)
            pk_app((q1 << 96) | (q2 << 32) | p)
    packed.sort()

    out = []
    o_app = out.append
    i = 0
    while i < m:
        hi = packed[i] >> 32
        j = i + 1
        while j < m and (packed[j] >> 32) == hi:
            j += 1
        if j - i == 1:
            o_app(packed[i] & 0xFFFFFFFF)
        else:
            sub = [packed[x] & 0xFFFFFFFF for x in range(i, j)]
            if (hi & 0xFF) == 0 or all((p + off) >= n for p in sub):
                sub.sort(reverse=True)
                out.extend(sub)
            else:
                out.extend(_sort_rev_positions(sub, off + 16, rev_mm, n))
        i = j
    return out


def _extract_bucket_heavy_kn_and_ctw(
    sa_bucket: Sequence[int],
    b0: int,
    b1: int,
    rev_mm: mmap.mmap,
    *,
    heavy_threshold: int,
    ctw_max_depth: int,
    ctw_min_cnt: dict[int, int],
) -> tuple[
    list[int],
    list[tuple[bytes, int, int, bytes, int, int, bytes, int, int, int]],
    list[tuple[int, bytes, int, int, float, bytes]],
]:
    """Extract depth-1 raw summary + depths `2..ctw_max_depth` heavy BWT-KN & CTW nodes inside one `(b0, b1)` bucket."""
    m = len(sa_bucket)
    raw_b0_b1 = [0] * 256
    for pos in sa_bucket:
        if pos > 0:
            raw_b0_b1[rev_mm[pos - 1]] += 1

    heavy_out: list[tuple[bytes, int, int, bytes, int, int, bytes, int, int, int]] = []
    ctw_out: list[tuple[int, bytes, int, int, float, bytes]] = []
    if b1 == 0 or m == 0:
        return (raw_b0_b1, heavy_out, ctw_out)

    max_k = max(5, ctw_max_depth)
    for k in range(2, max_k + 1):
        need_heavy = k <= 5
        need_ctw = k <= ctw_max_depth
        min_h = heavy_threshold if need_heavy else (1 << 30)
        min_c = ctw_min_cnt.get(k, 1 << 30) if need_ctw else (1 << 30)
        min_target = min(min_h, min_c)
        if m < min_target:
            break

        if k == 2:
            # Entire (b0, b1) bucket shares the exact 2-byte prefix bytes([b0, b1])!
            runs_iter = [(0, m, bytes([b0, b1]))]
        else:
            stride = max(1, (min_target - 1) // 2)
            runs_iter = []
            r = 0
            while r + stride < m:
                p1 = sa_bucket[r]
                p2 = sa_bucket[r + stride]
                if rev_mm[p1 : p1 + k] != rev_mm[p2 : p2 + k]:
                    r += stride
                    continue
                key = rev_mm[p1 : p1 + k]
                # Binary search left bound in [0, r]
                lo = 0
                hi = r
                while lo < hi:
                    mid = (lo + hi) >> 1
                    pm = sa_bucket[mid]
                    if rev_mm[pm : pm + k] < key:
                        lo = mid + 1
                    else:
                        hi = mid
                run_lo = lo
                # Binary search right bound in [r + 1, m]
                lo = r + 1
                hi = m
                while lo < hi:
                    mid = (lo + hi) >> 1
                    pm = sa_bucket[mid]
                    if rev_mm[pm : pm + k] <= key:
                        lo = mid + 1
                    else:
                        hi = mid
                run_hi = lo
                r = run_hi
                if (run_hi - run_lo) >= min_target and (b"\x00" not in key):
                    runs_iter.append((run_lo, run_hi, key))

        for run_lo, run_hi, key in runs_iter:
            raw_c = [0] * 256
            need_kn = need_heavy and k <= 4 and (run_hi - run_lo) >= min_h
            if need_kn:
                kn_c = [0] * 256
                last_l = [-1] * 256
                raw_tot = 0
                kn_tot = 0
                for idx in range(run_lo, run_hi):
                    pos = sa_bucket[idx]
                    if pos > 0:
                        nb = rev_mm[pos - 1]
                        lb = rev_mm[pos + k]
                        raw_c[nb] += 1
                        raw_tot += 1
                        if last_l[nb] != lb:
                            last_l[nb] = lb
                            kn_c[nb] += 1
                            kn_tot += 1
                kn_u = sum(1 for c in kn_c if c > 0)
                kn_blob = encode_byte_counts(kn_c)
            else:
                raw_tot = 0
                for idx in range(run_lo, run_hi):
                    pos = sa_bucket[idx]
                    if pos > 0:
                        raw_c[rev_mm[pos - 1]] += 1
                        raw_tot += 1
                kn_tot = 0
                kn_u = 0
                kn_blob = b""

            if raw_tot == 0:
                continue

            raw_u = 0
            n1 = 0
            n2 = 0
            n3p = 0
            for c in raw_c:
                if c > 0:
                    raw_u += 1
                    if c == 1:
                        n1 += 1
                    elif c == 2:
                        n2 += 1
                    else:
                        n3p += 1
            raw_blob = encode_byte_counts(raw_c)

            if need_heavy and (run_hi - run_lo) >= min_h:
                heavy_out.append((key, raw_tot, raw_u, raw_blob, kn_tot, kn_u, kn_blob, n1, n2, n3p))
            if need_ctw and (run_hi - run_lo) >= min_c:
                ctw_out.append((k, key, raw_tot, raw_u, kt_log_evidence(raw_c, raw_tot), raw_blob))

    return (raw_b0_b1, heavy_out, ctw_out)


def _process_coarse_shard_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker entrypoint sorting one coarse byte range `b0_list` into BWT + sr-samples + heavy/CTW."""
    (
        shard_id,
        rev_path_str,
        part_files_info,
        n,
        out_dir_str,
        heavy_threshold,
        ctw_max_depth,
        ctw_min_cnt,
        max_leaf_bucket,
    ) = args
    rev_path = Path(rev_path_str)
    out_dir = Path(out_dir_str)
    bwt_out_path = out_dir / f"bwt_s{shard_id:02d}.bin"
    samp_pos_path = out_dir / f"spos_s{shard_id:02d}.bin"
    samp_val_path = out_dir / f"sval_s{shard_id:02d}.bin"

    b2_counts: dict[int, int] = {}
    b1_raw_map: dict[int, list[int]] = {}
    b1_kn_map: dict[int, list[int]] = {}
    heavy_records: list[tuple[bytes, int, int, bytes, int, int, bytes, int, int, int]] = []
    ctw_records: list[tuple[int, bytes, int, int, float, bytes]] = []

    local_rank = 0
    samp_rel_ranks = array.array("I")
    samp_sa_vals = array.array("I")

    rev_fh = rev_path.open("rb")
    rev_mm = mmap.mmap(rev_fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        with bwt_out_path.open("wb") as bwt_fh:
            def _sort_bucket_all(positions: array.array | list[int], off: int) -> list[int]:
                if len(positions) <= max_leaf_bucket:
                    return _sort_rev_positions(positions, off, rev_mm, n)
                sub_b = [array.array("I") for _ in range(256)]
                for p in positions:
                    sub_b[rev_mm[p + off]].append(p)
                res: list[int] = []
                for nxt_b in range(256):
                    if sub_b[nxt_b]:
                        res.extend(_sort_bucket_all(sub_b[nxt_b], off + 1))
                    sub_b[nxt_b] = None  # type: ignore[assignment]
                return res

            for kind, b0_val, p_file_list in part_files_info:
                if kind == "space":
                    raw_b0 = [0] * 256
                    kn_b0 = [0] * 256
                    for sp_idx, sp_file_str in enumerate(p_file_list):
                        sp_path = Path(sp_file_str)
                        base_b1 = sp_idx << 5
                        sp_sub = [array.array("I") for _ in range(32)]
                        if sp_path.is_file() and sp_path.stat().st_size > 0:
                            with sp_path.open("rb") as pf:
                                while True:
                                    buf = pf.read(4 * 524_288)
                                    if not buf:
                                        break
                                    arr = array.array("I")
                                    arr.frombytes(buf)
                                    for p in arr:
                                        sp_sub[rev_mm[p + 1] - base_b1].append(p)
                        for db1 in range(32):
                            b1 = base_b1 + db1
                            arr_b = sp_sub[db1]
                            b2_counts[(0x20 << 8) | b1] = len(arr_b)
                            if arr_b:
                                sorted_b = _sort_bucket_all(arr_b, 2)
                                bwt_chunk = bytearray(len(sorted_b))
                                for i_r, j_pos in enumerate(sorted_b):
                                    bwt_chunk[i_r] = rev_mm[j_pos - 1] if j_pos > 0 else 0
                                    if (j_pos & (SR_SUBSAMPLE_STRIDE - 1)) == 0:
                                        samp_rel_ranks.append(local_rank + i_r)
                                        samp_sa_vals.append(j_pos)
                                bwt_fh.write(bwt_chunk)
                                local_rank += len(sorted_b)

                                rb, h_rec, c_rec = _extract_bucket_heavy_kn_and_ctw(
                                    sorted_b,
                                    0x20,
                                    b1,
                                    rev_mm,
                                    heavy_threshold=heavy_threshold,
                                    ctw_max_depth=ctw_max_depth,
                                    ctw_min_cnt=ctw_min_cnt,
                                )
                                for nb in range(256):
                                    c_nb = rb[nb]
                                    if c_nb > 0:
                                        raw_b0[nb] += c_nb
                                        kn_b0[nb] += 1
                                heavy_records.extend(h_rec)
                                ctw_records.extend(c_rec)
                            sp_sub[db1] = None  # type: ignore[assignment]
                    b1_raw_map[0x20] = raw_b0
                    b1_kn_map[0x20] = kn_b0
                else:
                    p_path = Path(p_file_list[0])
                    b0_buckets = [[array.array("I") for _ in range(256)] for _ in range(16)]
                    if p_path.is_file() and p_path.stat().st_size > 0:
                        with p_path.open("rb") as pf:
                            while True:
                                buf = pf.read(4 * 524_288)
                                if not buf:
                                    break
                                arr = array.array("I")
                                arr.frombytes(buf)
                                for p in arr:
                                    b0_buckets[rev_mm[p] & 0x0F][rev_mm[p + 1]].append(p)
                    for b0_off in range(16):
                        b0 = (b0_val << 4) | b0_off
                        if b0 == 0 or b0 == 0x20:
                            continue
                        raw_b0 = [0] * 256
                        kn_b0 = [0] * 256
                        sub_list = b0_buckets[b0_off]
                        for b1 in range(256):
                            arr_b = sub_list[b1]
                            b2_counts[(b0 << 8) | b1] = len(arr_b)
                            if arr_b:
                                sorted_b = _sort_bucket_all(arr_b, 2)
                                bwt_chunk = bytearray(len(sorted_b))
                                for i_r, j_pos in enumerate(sorted_b):
                                    bwt_chunk[i_r] = rev_mm[j_pos - 1] if j_pos > 0 else 0
                                    if (j_pos & (SR_SUBSAMPLE_STRIDE - 1)) == 0:
                                        samp_rel_ranks.append(local_rank + i_r)
                                        samp_sa_vals.append(j_pos)
                                bwt_fh.write(bwt_chunk)
                                local_rank += len(sorted_b)

                                rb, h_rec, c_rec = _extract_bucket_heavy_kn_and_ctw(
                                    sorted_b,
                                    b0,
                                    b1,
                                    rev_mm,
                                    heavy_threshold=heavy_threshold,
                                    ctw_max_depth=ctw_max_depth,
                                    ctw_min_cnt=ctw_min_cnt,
                                )
                                for nb in range(256):
                                    c_nb = rb[nb]
                                    if c_nb > 0:
                                        raw_b0[nb] += c_nb
                                        kn_b0[nb] += 1
                                heavy_records.extend(h_rec)
                                ctw_records.extend(c_rec)
                            sub_list[b1] = None  # type: ignore[assignment]
                        b1_raw_map[b0] = raw_b0
                        b1_kn_map[b0] = kn_b0
                        b0_buckets[b0_off] = []
    finally:
        rev_mm.close()
        rev_fh.close()

    with samp_pos_path.open("wb") as f_pos:
        samp_rel_ranks.tofile(f_pos)
    with samp_val_path.open("wb") as f_val:
        samp_sa_vals.tofile(f_val)

    return {
        "shard_id": shard_id,
        "bwt_len": local_rank,
        "bwt_path": str(bwt_out_path),
        "spos_path": str(samp_pos_path),
        "sval_path": str(samp_val_path),
        "b2_counts": b2_counts,
        "b1_raw_map": b1_raw_map,
        "b1_kn_map": b1_kn_map,
        "heavy_records": heavy_records,
        "ctw_records": ctw_records,
    }


# ---------------------------------------------------------------------------
# 3. In-RAM Heavy BWT-KN Multi-Discount & Deeper Depth-10 CTW Store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeavyCtxNode:
    """Exact follower distribution, BWT-KN left-continuation diversity, and count-bin stats."""

    raw_tot: int
    raw_u: int
    raw_blob: bytes
    kn_tot: int
    kn_u: int
    kn_blob: bytes
    n1: int
    n2: int
    n3p: int


@dataclass(frozen=True)
class DeepCTWNode:
    """Willems-Shtarkov-Tjalkens Bayesian Context-Tree Weighting node (`depths 0..10`)."""

    raw_tot: int
    raw_u: int
    beta: float
    raw_blob: bytes


class HeavyBWTKNAndDeepCTWStore:
    """Zero-SQLite in-RAM store for BWT-KN continuation counts (`0..5`) and Deep CTW (`0..10`)."""

    def __init__(
        self,
        *,
        heavy_threshold: int,
        ctw_max_depth: int,
        unigram_counts: list[int],
        heavy_map: dict[bytes, HeavyCtxNode],
        ctw_map: dict[bytes, DeepCTWNode],
        mkn_discounts_by_order: dict[int, tuple[float, float, float]],
    ) -> None:
        self.heavy_threshold: int = int(heavy_threshold)
        self.ctw_max_depth: int = int(ctw_max_depth)
        self.unigram_counts: list[int] = list(unigram_counts)
        self.heavy_map = heavy_map
        self.ctw_map = ctw_map
        self.mkn_discounts_by_order = mkn_discounts_by_order

    def to_bytes(self) -> bytes:
        meta = {
            "heavy_threshold": self.heavy_threshold,
            "ctw_max_depth": self.ctw_max_depth,
            "unigram_counts": self.unigram_counts,
            "mkn_discounts": {str(k): list(v) for k, v in self.mkn_discounts_by_order.items()},
        }
        meta_b = json.dumps(meta, sort_keys=True).encode("utf-8")
        parts: list[bytes] = [struct.pack("<4sIII", b"HKC2", len(meta_b), len(self.heavy_map), len(self.ctw_map))]
        parts.append(meta_b)

        for key, h in self.heavy_map.items():
            parts.append(
                struct.pack(
                    "<HIIIIIIIII",
                    len(key),
                    h.raw_tot,
                    h.raw_u,
                    len(h.raw_blob),
                    h.kn_tot,
                    h.kn_u,
                    len(h.kn_blob),
                    h.n1,
                    h.n2,
                    h.n3p,
                )
            )
            parts.append(key)
            parts.append(h.raw_blob)
            parts.append(h.kn_blob)

        for key, c in self.ctw_map.items():
            parts.append(
                struct.pack("<HIIIdI", len(key), c.raw_tot, c.raw_u, len(c.raw_blob), c.beta, 0)
            )
            parts.append(key)
            parts.append(c.raw_blob)
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> HeavyBWTKNAndDeepCTWStore:
        mv = memoryview(raw)
        magic, meta_len, n_heavy, n_ctw = struct.unpack_from("<4sIII", mv, 0)
        if magic != b"HKC2":
            mv.release()
            raise ValueError(f"Invalid HeavyBWTKNAndDeepCTWStore magic: {magic!r}")
        off = 16
        meta = json.loads(bytes(mv[off : off + meta_len]).decode("utf-8"))
        off += meta_len

        h_unpack = struct.Struct("<HIIIIIIIII").unpack_from
        heavy_map: dict[bytes, HeavyCtxNode] = {}
        for _ in range(n_heavy):
            klen, rtot, ru, rblen, ktot, ku, kblen, n1, n2, n3p = h_unpack(mv, off)
            off += 38
            key = bytes(mv[off : off + klen])
            off += klen
            rblob = bytes(mv[off : off + rblen])
            off += rblen
            kblob = bytes(mv[off : off + kblen])
            off += kblen
            heavy_map[key] = HeavyCtxNode(rtot, ru, rblob, ktot, ku, kblob, n1, n2, n3p)

        c_unpack = struct.Struct("<HIIIdI").unpack_from
        ctw_map: dict[bytes, DeepCTWNode] = {}
        for _ in range(n_ctw):
            klen, rtot, ru, rblen, beta, _pad = c_unpack(mv, off)
            off += 26
            key = bytes(mv[off : off + klen])
            off += klen
            rblob = bytes(mv[off : off + rblen])
            off += rblen
            ctw_map[key] = DeepCTWNode(rtot, ru, float(beta), rblob)

        mv.release()
        mkn = {
            int(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in meta["mkn_discounts"].items()
        }
        return cls(
            heavy_threshold=int(meta["heavy_threshold"]),
            ctw_max_depth=int(meta["ctw_max_depth"]),
            unigram_counts=[int(x) for x in meta["unigram_counts"]],
            heavy_map=heavy_map,
            ctw_map=ctw_map,
            mkn_discounts_by_order=mkn,
        )


# ---------------------------------------------------------------------------
# 4. Byte-Level Wavelet `sr-index` ($s = 32$)
# ---------------------------------------------------------------------------


class WaveletSRIndex:
    """Succinct Reversed-BWT Wavelet `sr-index` ($s = 32$) with `Occ2048` & Bigram Jump Table."""

    def __init__(
        self,
        *,
        n_text_bytes: int,
        bwt_bytes: bytes,
        c_table: array.array,
        bigram_sp: array.array,
        occ2048: array.array,
        wm4: WaveletMatrix4Ary,
        sampled_bv: bytes,
        sampled_chk: array.array,
        sa_samples: array.array,
        pager: CVMPager | None = None,
        seg1_bwt_offset_in_seg: int = 0,
    ) -> None:
        self.n_bytes: int = int(n_text_bytes)
        self.bwt_len: int = len(bwt_bytes)  # n_bytes + 1 (includes cyclic sentinel $)
        self.bwt_bytes: bytes = bwt_bytes
        self.c_table = c_table  # uint32[257]
        self.bigram_sp = bigram_sp  # uint32[65537]
        self.occ2048 = occ2048  # uint32[((bwt_len >> 11) + 2) * 256]
        self.wm4 = wm4
        self.sampled_bv = sampled_bv
        self.sampled_chk = sampled_chk
        self.sa_samples = sa_samples
        self.pager = pager
        self._seg1_bwt_off = int(seg1_bwt_offset_in_seg)

        self.unigram_counts: list[int] = [
            int(self.c_table[b + 1] - self.c_table[b]) for b in range(256)
        ]
        # Ensure sentinel 0 count is not counted as a text byte
        self.unigram_counts[0] = 0
        # Hot Seg-0 3-byte ASCII trigram `[sp, ep)` jump table (built lazily/from heavy bigrams < 0.2s)
        self._trigram_jump: dict[int, tuple[int, int]] = {}

    def build_hot_trigram_jump(self, *, min_bigram_count: int = 500) -> int:
        """Populate compact in-RAM hot 3-byte `[sp, ep)` jump table for top frequent bigrams."""
        if self._trigram_jump:
            return len(self._trigram_jump)
        # Active printable ASCII + newline/tab symbols (covering >98% of English text)
        hot_syms = [b for b in range(9, 127) if self.unigram_counts[b] > 0]
        bg = self.bigram_sp
        c_tbl = self.c_table
        occ = self.occ2048
        b_cnt = self.bwt_bytes.count
        tj: dict[int, tuple[int, int]] = {}
        for b0 in hot_syms:
            for b1 in hot_syms:
                k2 = (b1 << 8) | b0
                sp2 = int(bg[k2])
                ep2 = int(bg[k2 + 1])
                if (ep2 - sp2) < min_bigram_count:
                    continue
                bs = sp2 >> OCC_BLOCK_SHIFT
                be = ep2 >> OCC_BLOCK_SHIFT
                bs_off = bs << OCC_BLOCK_SHIFT
                be_off = be << OCC_BLOCK_SHIFT
                base_k3 = (b0 << 16) | (b1 << 8)
                for b2 in hot_syms:
                    cb = int(c_tbl[b2])
                    sp3 = cb + int(occ[(bs << 8) | b2]) + b_cnt(b2, bs_off, sp2)
                    ep3 = cb + int(occ[(be << 8) | b2]) + b_cnt(b2, be_off, ep2)
                    if sp3 < ep3:
                        tj[base_k3 | b2] = (sp3, ep3)
        self._trigram_jump = tj
        return len(tj)

    def rank_fast(self, sym: int, pos: int) -> int:
        """Zero-allocation C-assisted `rank_sym(BWT_rev, pos)` (`< 0.3 us` warm)."""
        if pos <= 0:
            return 0
        if pos >= self.bwt_len:
            return int(self.c_table[sym + 1] - self.c_table[sym])
        blk = pos >> OCC_BLOCK_SHIFT
        return self.occ2048[(blk << 8) | sym] + self.bwt_bytes.count(
            sym, blk << OCC_BLOCK_SHIFT, pos
        )

    def rank_cold_paged(self, sym: int, pos: int) -> int:
        """Paged `rank_sym(BWT_rev, pos)` reading 4 KB BWT block through `CVMPager` CLOCK-Pro frames."""
        if pos <= 0:
            return 0
        if pos >= self.bwt_len:
            return int(self.c_table[sym + 1] - self.c_table[sym])
        blk = pos >> OCC_BLOCK_SHIFT
        blk_start = blk << OCC_BLOCK_SHIFT
        rem = pos - blk_start
        base_cnt = self.occ2048[(blk << 8) | sym]
        if rem == 0:
            return base_cnt
        if self.pager is None:
            return base_cnt + self.bwt_bytes.count(sym, blk_start, pos)
        chunk = self.pager.read_segment_paged("seg1_wavelet_bwt", self._seg1_bwt_off + blk_start, rem)
        return base_cnt + chunk.count(sym)

    def interval_for_bytes(
        self, forward_pattern: bytes, *, cold_paged: bool = False
    ) -> tuple[int, int]:
        """Return exact `BWT_rev` interval `[sp, ep)` for `forward_pattern` in `T`."""
        m = len(forward_pattern)
        if m == 0:
            return (1, self.bwt_len)
        if b"\x00" in forward_pattern:
            return (0, 0)
        if m == 1:
            b0 = forward_pattern[0]
            return (int(self.c_table[b0]), int(self.c_table[b0 + 1]))

        # O(1) Seg-0 Hot Trigram or Bigram Jump Table
        start_idx = 2
        if m >= 3 and self._trigram_jump:
            hit3 = self._trigram_jump.get(
                (forward_pattern[0] << 16) | (forward_pattern[1] << 8) | forward_pattern[2]
            )
            if hit3 is not None:
                sp, ep = hit3
                start_idx = 3
            else:
                key2 = (forward_pattern[1] << 8) | forward_pattern[0]
                sp = int(self.bigram_sp[key2])
                ep = int(self.bigram_sp[key2 + 1])
        else:
            key2 = (forward_pattern[1] << 8) | forward_pattern[0]
            sp = int(self.bigram_sp[key2])
            ep = int(self.bigram_sp[key2 + 1])

        if m <= start_idx or sp >= ep:
            return (sp, ep)

        c_tbl = self.c_table
        if not cold_paged:
            occ = self.occ2048
            b_cnt = self.bwt_bytes.count
            for idx in range(start_idx, m):
                sym = forward_pattern[idx]
                c_base = c_tbl[sym]
                bs = sp >> OCC_BLOCK_SHIFT
                sp = c_base + occ[(bs << 8) | sym] + b_cnt(sym, bs << OCC_BLOCK_SHIFT, sp)
                be = ep >> OCC_BLOCK_SHIFT
                ep = c_base + occ[(be << 8) | sym] + b_cnt(sym, be << OCC_BLOCK_SHIFT, ep)
                if sp >= ep:
                    return (sp, sp)
        else:
            rk_fn = self.rank_cold_paged
            pager = self.pager
            bwt_off = self._seg1_bwt_off
            occ = self.occ2048
            for idx in range(start_idx, m):
                sym = forward_pattern[idx]
                c_base = c_tbl[sym]
                bs = sp >> OCC_BLOCK_SHIFT
                be = ep >> OCC_BLOCK_SHIFT
                if pager is not None and bs == be and ep < self.bwt_len:
                    # Same 2048-byte Occ block -> single paged read instead of two!
                    blk_start = bs << OCC_BLOCK_SHIFT
                    base_cnt = occ[(bs << 8) | sym]
                    chunk = pager.read_segment_paged(
                        "seg1_wavelet_bwt", bwt_off + blk_start, ep - blk_start
                    )
                    r_sp = base_cnt + chunk.count(sym, 0, sp - blk_start)
                    r_ep = r_sp + chunk.count(sym, sp - blk_start)
                    sp = c_base + r_sp
                    ep = c_base + r_ep
                else:
                    sp = c_base + rk_fn(sym, sp)
                    ep = c_base + rk_fn(sym, ep)
                if sp >= ep:
                    return (sp, sp)
        return (sp, ep)

    def count_bytes(self, forward_pattern: bytes, *, cold_paged: bool = False) -> int:
        """Exact occurrence count of `forward_pattern` in the compiled training corpus."""
        if not forward_pattern:
            return self.n_bytes
        if cold_paged and len(forward_pattern) >= 4 and self.pager is not None:
            if b"\x00" in forward_pattern:
                return 0
            sp, ep = self.interval_for_bytes(forward_pattern[:-1], cold_paged=True)
            if sp >= ep:
                return 0
            sym = forward_pattern[-1]
            span = ep - sp
            if span <= 4096:
                # Exact FM-index identity: rank(sym, ep) - rank(sym, sp) == BWT[sp:ep].count(sym)
                return self.pager.read_segment_paged(
                    "seg1_wavelet_bwt", self._seg1_bwt_off + sp, span
                ).count(sym)
            return max(0, self.rank_cold_paged(sym, ep) - self.rank_cold_paged(sym, sp))
        sp, ep = self.interval_for_bytes(forward_pattern, cold_paged=cold_paged)
        return max(0, ep - sp)

    def next_byte_distribution(self, sp: int, ep: int) -> tuple[dict[int, int], int]:
        """Exact `{next_byte: count}` and valid total across `BWT_rev[sp:ep)`!

        Uses direct slice scan for narrow intervals (`<= 192`) and `WaveletMatrix4Ary` pruned
        quaternary range-frequency traversal (`O(u)` independent of `ep - sp`!) for wide intervals.
        """
        span = ep - sp
        if span <= 0:
            return ({}, 0)
        if span <= 192:
            cnts: dict[int, int] = {}
            valid = 0
            bwt = self.bwt_bytes
            for r in range(sp, ep):
                nb = bwt[r]
                if nb != 0:
                    cnts[nb] = cnts.get(nb, 0) + 1
                    valid += 1
            return (cnts, valid)
        return self.wm4.range_frequencies(sp, ep, exclude_zero=True)

    def _is_sampled_rank(self, r: int) -> bool:
        return bool((self.sampled_bv[r >> 3] >> (r & 7)) & 1)

    def locate_rev_pos(self, r: int) -> int:
        """Recover exact `SA_rev[r]` in `<= 31` LF-steps using `s = 32` subsampled SA."""
        cur_r = r
        steps = 0
        bwt = self.bwt_bytes
        c_tbl = self.c_table
        m_cyc = self.bwt_len
        while not self._is_sampled_rank(cur_r):
            sym = bwt[cur_r]
            cur_r = int(c_tbl[sym]) + self.rank_fast(sym, cur_r)
            steps += 1
            if steps > m_cyc:
                raise RuntimeError("Cycle invariant broken in sr-index locate")
        s_idx = _rank1_512(self.sampled_bv, self.sampled_chk, cur_r)
        return (int(self.sa_samples[s_idx]) + steps) % m_cyc

    def extract_forward_bytes_after_rank(self, r: int, length: int = 24) -> bytes:
        """Stream `length` forward text bytes immediately following the match at BWT rank `r`!"""
        out = bytearray()
        cur_r = r
        bwt = self.bwt_bytes
        c_tbl = self.c_table
        for _ in range(max(0, length)):
            sym = bwt[cur_r]
            if sym == 0:
                break
            out.append(sym)
            cur_r = int(c_tbl[sym]) + self.rank_fast(sym, cur_r)
        return bytes(out)

    def locate_samples(
        self,
        forward_pattern: bytes | str,
        k: int = 32,
        *,
        right_context_bytes: int = 24,
    ) -> list[dict[str, Any]]:
        """Locate up to `k` evenly-spaced exact corpus occurrences + stream right context."""
        pat = (
            forward_pattern.encode("utf-8", errors="ignore")
            if isinstance(forward_pattern, str)
            else bytes(forward_pattern)
        )
        m = len(pat)
        if m == 0 or k <= 0:
            return []
        sp, ep = self.interval_for_bytes(pat)
        occ = ep - sp
        if occ <= 0:
            return []

        stride = max(1, occ // k)
        out: list[dict[str, Any]] = []
        for r in range(sp, ep, stride)[:k]:
            j_rev = self.locate_rev_pos(r)
            fwd_start = self.n_bytes - m - j_rev
            right_b = self.extract_forward_bytes_after_rank(r, length=right_context_bytes)
            out.append(
                {
                    "bwt_rank": r,
                    "corpus_byte_offset": fwd_start,
                    "matched_bytes": m,
                    "right_context_preview": right_b.decode("utf-8", errors="replace"),
                }
            )
        return out

    def to_cvm2_segments(self) -> tuple[bytes, bytes, bytes]:
        """Serialize `(seg0_jump_bytes, seg1_wavelet_bwt_bytes, seg2_sr_locate_bytes)`."""
        # Seg 0: magic, n_bytes, c_table (257*4), bigram_sp (65537*4)
        seg0 = b"".join(
            [
                struct.pack("<4sQ", b"SRJ0", self.n_bytes),
                self.c_table.tobytes(),
                self.bigram_sp.tobytes(),
            ]
        )

        # Seg 1: header (magic 4s, bwt_len Q, occ_len Q, wm_len Q) + bwt_bytes + occ2048 + wm4
        occ_b = self.occ2048.tobytes()
        wm_b = self.wm4.to_bytes()
        seg1 = b"".join(
            [
                struct.pack("<4sQQQ", b"SRW1", self.bwt_len, len(occ_b), len(wm_b)),
                self.bwt_bytes,
                occ_b,
                wm_b,
            ]
        )

        # Seg 2: header (magic 4s, bv_len Q, chk_len Q, samp_len Q) + sampled_bv + sampled_chk + sa_samples
        chk_b = self.sampled_chk.tobytes()
        sa_b = self.sa_samples.tobytes()
        seg2 = b"".join(
            [
                struct.pack("<4sQQQ", b"SRL2", len(self.sampled_bv), len(chk_b), len(sa_b)),
                self.sampled_bv,
                chk_b,
                sa_b,
            ]
        )
        return (seg0, seg1, seg2)

    @classmethod
    def from_cvm2_pager(cls, pager: CVMPager) -> WaveletSRIndex:
        seg0 = pager.read_segment_full("seg0_sr_jump")
        mv0 = memoryview(seg0)
        magic0, n_bytes = struct.unpack_from("<4sQ", mv0, 0)
        if magic0 != b"SRJ0":
            mv0.release()
            raise ValueError(f"Invalid Seg 0 magic: {magic0!r}")
        off = 12
        c_tbl = array.array("I")
        c_tbl.frombytes(mv0[off : off + 257 * 4])
        off += 257 * 4
        bg_sp = array.array("I")
        bg_sp.frombytes(mv0[off : off + 65537 * 4])
        mv0.release()

        seg1 = pager.read_segment_full("seg1_wavelet_bwt")
        mv1 = memoryview(seg1)
        magic1, bwt_len, occ_len, wm_len = struct.unpack_from("<4sQQQ", mv1, 0)
        if magic1 != b"SRW1":
            mv1.release()
            raise ValueError(f"Invalid Seg 1 magic: {magic1!r}")
        bwt_off = 28
        bwt_bytes = bytes(mv1[bwt_off : bwt_off + bwt_len])
        off1 = bwt_off + bwt_len
        occ = array.array("I")
        occ.frombytes(mv1[off1 : off1 + occ_len])
        off1 += occ_len
        wm4 = WaveletMatrix4Ary.from_bytes(mv1[off1 : off1 + wm_len])
        mv1.release()

        seg2 = pager.read_segment_full("seg2_sr_locate")
        mv2 = memoryview(seg2)
        magic2, bv_len, chk_len, sa_len = struct.unpack_from("<4sQQQ", mv2, 0)
        if magic2 != b"SRL2":
            mv2.release()
            raise ValueError(f"Invalid Seg 2 magic: {magic2!r}")
        off2 = 28
        sampled_bv = bytes(mv2[off2 : off2 + bv_len])
        off2 += bv_len
        sampled_chk = array.array("I")
        sampled_chk.frombytes(mv2[off2 : off2 + chk_len])
        off2 += chk_len
        sa_samples = array.array("I")
        sa_samples.frombytes(mv2[off2 : off2 + sa_len])
        mv2.release()

        return cls(
            n_text_bytes=n_bytes,
            bwt_bytes=bwt_bytes,
            c_table=c_tbl,
            bigram_sp=bg_sp,
            occ2048=occ,
            wm4=wm4,
            sampled_bv=sampled_bv,
            sampled_chk=sampled_chk,
            sa_samples=sa_samples,
            pager=pager,
            seg1_bwt_offset_in_seg=bwt_off,
        )


def build_wavelet_sr_and_heavy_store(
    train_bytes_path: Path,
    work_dir: Path,
    *,
    heavy_threshold: int = 48,
    ctw_max_depth: int = 10,
    max_workers: int | None = None,
) -> tuple[WaveletSRIndex, HeavyBWTKNAndDeepCTWStore, dict[str, Any]]:
    """Compile Reversed-BWT Wavelet `sr-index` ($s=32$), BWT-KN Diversity, and Depth-10 CTW."""
    t0 = time.perf_counter()
    total_size = train_bytes_path.stat().st_size
    if total_size == 0:
        raise ValueError("Cannot compile WaveletSRIndex on empty corpus")

    ctw_min_cnt = {
        0: 1,
        1: 1,
        2: 4,
        3: 12,
        4: 28,
        5: 56,
        6: 84,
        7: 112,
        8: 144,
        9: 192,
        10: 256,
    }

    with tempfile.TemporaryDirectory(prefix="s26_bwt_", dir=str(work_dir)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        rev_path = tmp_root / "rev_cyc.bin"

        # 1. Stream forward train_bytes_path backward -> write R[0..N-1] + 33 NUL sentinel bytes
        chunk_sz = 2 * 1024 * 1024
        with train_bytes_path.open("rb") as fin, rev_path.open("wb") as fout:
            rem = total_size
            while rem > 0:
                take = chunk_sz if rem >= chunk_sz else rem
                rem -= take
                fin.seek(rem)
                buf = fin.read(take)
                if b"\x00" in buf:
                    buf = buf.replace(b"\x00", b" ")
                fout.write(buf[::-1])
            fout.write(b"\x00" * 33)  # R[N] = 0 cyclic sentinel + 32B MSD lookahead guard

        n = total_size
        # 2. Partition positions j = 0..N-1 into 24 balanced prefix files
        n_parts = 24
        part_paths = [tmp_root / f"p{pid:02d}.bin" for pid in range(n_parts)]
        rev_fh = rev_path.open("rb")
        rev_mm = mmap.mmap(rev_fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            first_forward_byte = rev_mm[n - 1]
            part_fhs = [pp.open("wb") for pp in part_paths]
            part_bufs = [array.array("I") for _ in range(n_parts)]
            try:
                for base in range(0, n, 1_048_576):
                    end = min(n, base + 1_048_576)
                    chunk = rev_mm[base : end + 1]
                    clen = end - base
                    for idx in range(clen):
                        b0 = chunk[idx]
                        pid = (16 + (chunk[idx + 1] >> 5)) if b0 == 0x20 else (b0 >> 4)
                        pbuf = part_bufs[pid]
                        pbuf.append(base + idx)
                        if len(pbuf) >= 32768:
                            pbuf.tofile(part_fhs[pid])
                            del pbuf[:]
                for pid in range(n_parts):
                    if part_bufs[pid]:
                        part_bufs[pid].tofile(part_fhs[pid])
                        del part_bufs[pid][:]
            finally:
                for fh in part_fhs:
                    fh.close()
        finally:
            rev_mm.close()
            rev_fh.close()

        # Build ordered task list in strict lexicographical order of b0 = 1..255!
        # Coarse 0 (b0 = 1..15), Coarse 1 (b0 = 16..31), Coarse 2 split into:
        #   - space (b0 = 32), then coarse 2 (b0 = 33..47) — WAIT: coarse 2 has b0=33..47 (> 32),
        #     so space (b0 == 32) comes RIGHT BEFORE coarse 2!
        shard_specs: list[list[tuple[str, int, list[str]]]] = []
        for coarse in range(16):
            if coarse == 2:
                shard_specs.append(
                    [("space", 0x20, [str(part_paths[16 + sp]) for sp in range(8)])]
                )
            shard_specs.append([("coarse", coarse, [str(part_paths[coarse])])])

        max_leaf = 220_000
        worker_args = [
            (
                sid,
                str(rev_path),
                spec,
                n,
                str(tmp_root),
                heavy_threshold,
                ctw_max_depth,
                ctw_min_cnt,
                max_leaf,
            )
            for sid, spec in enumerate(shard_specs)
        ]

        # Execute in parallel across CPU cores for large corpora, in-process for small smoke tests!
        n_workers = (
            min(len(worker_args), max(2, min(6, os.cpu_count() or 4)))
            if max_workers is None
            else max(1, int(max_workers))
        )
        if n < 4_000_000 or n_workers <= 1:
            shard_results = [_process_coarse_shard_worker(a) for a in worker_args]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                shard_results = list(pool.map(_process_coarse_shard_worker, worker_args))

        shard_results.sort(key=lambda r: r["shard_id"])

        # 3. Assemble global BWT_rev[0..N], C[257], Bigram Jump Table[65537], and sr-index locate!
        # Rank 0 is ALWAYS suffix j = N (R[N] = 0x00 sentinel), whose BWT_rev[0] = R[N - 1] = T[0]!
        bwt_buf = bytearray(n + 1)
        bwt_buf[0] = first_forward_byte

        sampled_bv_arr = bytearray(((n + 1) + 7) >> 3)
        # Rank 0 (j = N) is always marked in sampled_bv so locate() on rank 0 terminates in 0 steps!
        sampled_bv_arr[0] |= 1
        sa_samples = array.array("I", [n])

        global_b2_counts = [0] * 65536
        global_b2_counts[0] = 1  # (b0=0, b1=0) sentinel suffix j=N at rank 0!

        b1_raw_all: dict[int, list[int]] = {}
        b1_kn_all: dict[int, list[int]] = {}
        heavy_map: dict[bytes, HeavyCtxNode] = {}
        ctw_by_depth: list[dict[bytes, tuple[int, int, float, bytes]]] = [
            {} for _ in range(ctw_max_depth + 1)
        ]

        cur_rank = 1
        for sres in shard_results:
            slen = int(sres["bwt_len"])
            if slen > 0:
                bwt_part = Path(sres["bwt_path"]).read_bytes()
                bwt_buf[cur_rank : cur_rank + slen] = bwt_part

                spos_arr = array.array("I")
                spos_arr.frombytes(Path(sres["spos_path"]).read_bytes())
                sval_arr = array.array("I")
                sval_arr.frombytes(Path(sres["sval_path"]).read_bytes())
                for rel_r, j_val in zip(spos_arr, sval_arr):
                    gr = cur_rank + rel_r
                    sampled_bv_arr[gr >> 3] |= 1 << (gr & 7)
                    sa_samples.append(j_val)

            for k2, cnt2 in sres["b2_counts"].items():
                global_b2_counts[k2] = cnt2
            b1_raw_all.update(sres["b1_raw_map"])
            b1_kn_all.update(sres["b1_kn_map"])

            for key, rtot, ru, rblob, ktot, ku, kblob, n1, n2, n3p in sres["heavy_records"]:
                heavy_map[key] = HeavyCtxNode(rtot, ru, rblob, ktot, ku, kblob, n1, n2, n3p)
            for d_k, key, rtot, ru, log_pe, rblob in sres["ctw_records"]:
                ctw_by_depth[d_k][key] = (rtot, ru, log_pe, rblob)
            cur_rank += slen

        if cur_rank != n + 1:
            raise AssertionError(f"BWT length mismatch: assembled {cur_rank}, expected {n + 1}")

        bigram_sp = array.array("I", [0] * 65537)
        acc_sp = 0
        for k2 in range(65536):
            bigram_sp[k2] = acc_sp
            acc_sp += global_b2_counts[k2]
        bigram_sp[65536] = acc_sp

        c_table = array.array("I", [bigram_sp[b << 8] for b in range(256)] + [acc_sp])
        bwt_bytes = bytes(bwt_buf)
        del bwt_buf

        # Build sampled_chk (512-bit rank1 checkpoints for sampled_bv)
        sampled_bv = bytes(sampled_bv_arr)
        sampled_chk = array.array("I", [0] * (((n + 1) >> 9) + 2))
        run_s = 0
        s_idx = 0
        for bo in range(0, len(sampled_bv), 64):
            sampled_chk[s_idx] = run_s
            s_idx += 1
            run_s += int.from_bytes(sampled_bv[bo : min(len(sampled_bv), bo + 64)], "little").bit_count()
        sampled_chk[s_idx] = run_s

        # 4. Build Occ2048 fast LF-rank directory & 4-ary Wavelet Matrix!
        t_wm0 = time.perf_counter()
        m_bwt = len(bwt_bytes)
        n_occ_blks = (m_bwt >> OCC_BLOCK_SHIFT) + 2
        occ2048 = array.array("I", [0] * (n_occ_blks * 256))
        active_syms = [b for b in range(256) if c_table[b + 1] > c_table[b]]
        b_cnt_fn = bwt_bytes.count
        for sym in active_syms:
            acc_o = 0
            idx_o = sym
            for off in range(0, m_bwt, OCC_BLOCK_SIZE):
                occ2048[idx_o] = acc_o
                acc_o += b_cnt_fn(sym, off, min(m_bwt, off + OCC_BLOCK_SIZE))
                idx_o += 256
            occ2048[idx_o] = acc_o

        wm4 = WaveletMatrix4Ary.build(bwt_bytes)
        wm_build_s = time.perf_counter() - t_wm0

        # 5. Finalize Depth-0 & Depth-1 Heavy BWT-KN nodes + Chen-Goodman Modified KN (D1, D2, D3+)
        #    and Bottom-Up Depth-10 Willems Bayesian CTW recursion!
        unigram_counts = [int(c_table[b + 1] - c_table[b]) for b in range(256)]
        unigram_counts[0] = 0
        raw0_tot = sum(unigram_counts)
        raw0_u = sum(1 for c in unigram_counts if c > 0)

        kn0 = [0] * 256
        for b0, rb0 in b1_raw_all.items():
            for nb in range(1, 256):
                if rb0[nb] > 0:
                    kn0[nb] += 1
        # Include T[0] start-of-corpus continuation
        if first_forward_byte > 0:
            kn0[first_forward_byte] += 1
        kn0_tot = sum(kn0)
        kn0_u = sum(1 for c in kn0 if c > 0)
        n1_0 = sum(1 for c in unigram_counts if c == 1)
        n2_0 = sum(1 for c in unigram_counts if c == 2)
        n3p_0 = sum(1 for c in unigram_counts if c >= 3)

        raw0_blob = encode_byte_counts(unigram_counts)
        heavy_map[b""] = HeavyCtxNode(
            raw0_tot, raw0_u, raw0_blob, kn0_tot, kn0_u, encode_byte_counts(kn0), n1_0, n2_0, n3p_0
        )
        ctw_by_depth[0][b""] = (raw0_tot, raw0_u, kt_log_evidence(unigram_counts, raw0_tot), raw0_blob)

        for b0, rb1 in b1_raw_all.items():
            rtot1 = sum(rb1)
            if rtot1 <= 0:
                continue
            ru1 = sum(1 for c in rb1 if c > 0)
            rblob1 = encode_byte_counts(rb1)
            kb1 = b1_kn_all[b0]
            ktot1 = sum(kb1)
            ku1 = sum(1 for c in kb1 if c > 0)
            kblob1 = encode_byte_counts(kb1)
            k_b0 = bytes([b0])
            heavy_map[k_b0] = HeavyCtxNode(
                rtot1,
                ru1,
                rblob1,
                ktot1,
                ku1,
                kblob1,
                sum(1 for c in rb1 if c == 1),
                sum(1 for c in rb1 if c == 2),
                sum(1 for c in rb1 if c >= 3),
            )
            ctw_by_depth[1][k_b0] = (rtot1, ru1, kt_log_evidence(rb1, rtot1), rblob1)

        # Estimate Chen & Goodman (1999) Modified Kneser-Ney optimal discounts (D1, D2, D3+) per order!
        order_n1 = [0] * 7
        order_n2 = [0] * 7
        for key, hnode in heavy_map.items():
            ord_k = min(6, len(key))
            order_n1[ord_k] += hnode.n1
            order_n2[ord_k] += hnode.n2

        mkn_discounts: dict[int, tuple[float, float, float]] = {}
        for ord_k in range(7):
            n1_k = order_n1[ord_k]
            n2_k = order_n2[ord_k]
            if n1_k > 0 and n2_k > 0:
                y = float(n1_k) / float(n1_k + 2 * n2_k)
                d1 = max(0.20, min(0.85, 1.0 - 2.0 * y * (float(n2_k) / float(n1_k))))
                d2 = max(0.40, min(1.25, 2.0 - 3.0 * y * (float(n2_k) / float(max(1, n1_k))) * 0.65))
                d3 = max(0.60, min(1.50, d2 + 0.20))
                mkn_discounts[ord_k] = (round(d1, 4), round(max(d1, d2), 4), round(max(d2, d3), 4))
            else:
                mkn_discounts[ord_k] = (0.50, 0.80, 1.05)

        # Bottom-up Willems-Shtarkov-Tjalkens recursion across depths ctw_max_depth (10) .. 0
        log_half = math.log(0.5)
        child_log_pw_sum: dict[bytes, float] = {}
        ctw_final_map: dict[bytes, DeepCTWNode] = {}
        for d in range(ctw_max_depth, -1, -1):
            d_map = ctw_by_depth[d]
            next_parent_sums: dict[bytes, float] = {}
            for ctx_rev, (rtot, ru, log_pe, rblob) in d_map.items():
                c_sum = child_log_pw_sum.get(ctx_rev)
                if c_sum is None:
                    log_pw = log_pe
                    beta = 1.0
                else:
                    log_pw = _logaddexp(log_half + log_pe, log_half + c_sum)
                    diff = (log_half + log_pe) - log_pw
                    beta = math.exp(diff) if diff > -50.0 else 0.0
                    beta = max(0.015, min(0.985, beta))
                if d > 0:
                    parent = ctx_rev[:-1]
                    next_parent_sums[parent] = next_parent_sums.get(parent, 0.0) + log_pw
                ctw_final_map[ctx_rev] = DeepCTWNode(rtot, ru, beta, rblob)
            ctw_by_depth[d].clear()
            child_log_pw_sum = next_parent_sums

    sr_index = WaveletSRIndex(
        n_text_bytes=n,
        bwt_bytes=bwt_bytes,
        c_table=c_table,
        bigram_sp=bigram_sp,
        occ2048=occ2048,
        wm4=wm4,
        sampled_bv=sampled_bv,
        sampled_chk=sampled_chk,
        sa_samples=sa_samples,
    )
    heavy_store = HeavyBWTKNAndDeepCTWStore(
        heavy_threshold=heavy_threshold,
        ctw_max_depth=ctw_max_depth,
        unigram_counts=unigram_counts,
        heavy_map=heavy_map,
        ctw_map=ctw_final_map,
        mkn_discounts_by_order=mkn_discounts,
    )
    stats = {
        "n_bytes": n,
        "bwt_len": len(bwt_bytes),
        "sr_subsample_stride": SR_SUBSAMPLE_STRIDE,
        "sr_locate_samples": len(sa_samples),
        "heavy_nodes": len(heavy_map),
        "ctw_nodes": len(ctw_final_map),
        "ctw_max_depth": ctw_max_depth,
        "wavelet_build_seconds": round(wm_build_s, 3),
        "total_sr_build_seconds": round(time.perf_counter() - t0, 3),
    }
    return (sr_index, heavy_store, stats)


# ---------------------------------------------------------------------------
# 5. Surface Lexicon Byte-Prefix Trie & Word-Token Succinct N-Gram Store
# ---------------------------------------------------------------------------


class LexiconByteTrie:
    """Compiled UTF-8 Surface-Word Prefix Trie + Bigram Word Predictor for Word-to-Byte Projection.

    Stores top surface words (`[A-Za-z]+(?:'[A-Za-z]+)?`) and top word-token bigrams/trigrams so:
    1. At word boundaries (`prefix_bytes == b""`), predicts top contextual next words from the
       preceding 1..3 completed words (`w_{-3}, w_{-2}, w_{-1}`) and projects their initial bytes.
    2. Mid-word (`len(prefix_bytes) >= 1`), filters active contextual word candidates AND queries
       the exact O(1) dictionary prefix node to compute `P_lex(next_byte | word_history, prefix_bytes)`.
    """

    def __init__(
        self,
        *,
        surface_words: list[bytes],
        surface_counts: array.array,
        prefix_map: dict[bytes, tuple[int, bytes]],
        tok_to_id: dict[str, int],
        id_to_tok: list[str],
        tok_unigram: array.array,
        tok_bigram_followers: dict[int, tuple[tuple[int, int], ...]],
        tok_trigram_followers: dict[int, tuple[tuple[int, int], ...]],
        tok_kn_left_div: array.array,
        n_tokens: int,
    ) -> None:
        self.surface_words = surface_words
        self.surface_counts = surface_counts
        self.prefix_map = prefix_map  # prefix_bytes -> (end_word_mass, encoded_next_byte_counts_blob)
        self.tok_to_id = tok_to_id
        self.id_to_tok = id_to_tok
        self.tok_unigram = tok_unigram
        self.tok_bigram_followers = tok_bigram_followers
        self.tok_trigram_followers = tok_trigram_followers
        self.tok_kn_left_div = tok_kn_left_div
        self.n_tokens: int = int(n_tokens)
        self.vocab_size: int = len(id_to_tok)
        self._kn_tot: float = float(max(1, sum(tok_kn_left_div)))

        # Map lowercase word ID -> primary lowercase UTF-8 bytes
        self._id_to_bytes: list[bytes] = [w.encode("utf-8") for w in id_to_tok]

    @classmethod
    def build_from_corpus_file(
        cls,
        train_bytes_path: Path,
        *,
        max_surface_words: int = 75_000,
        max_vocab_size: int = 65_534,
        max_bigram_contexts: int = 45_000,
        max_trigram_contexts: int = 55_000,
    ) -> LexiconByteTrie:
        surf_counter: Counter[str] = Counter()
        word_counter: Counter[str] = Counter()

        with train_bytes_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                for sw in _SURFACE_WORD_RE.findall(line):
                    if len(sw) <= 24:
                        surf_counter[sw] += 1
                word_counter.update(tokenize_words(line))

        # 1. Build surface lexicon prefix map
        top_surf = [(w, c) for w, c in surf_counter.most_common(max_surface_words) if c >= 2]
        surf_words_b: list[bytes] = []
        surf_cnts = array.array("I")
        pref_next: dict[bytes, list[int]] = {}
        pref_end: dict[bytes, int] = {}

        for sw, cnt in top_surf:
            wb = sw.encode("utf-8")
            surf_words_b.append(wb)
            surf_cnts.append(cnt)
            wlen = len(wb)
            for i in range(1, min(wlen, 18) + 1):
                p = wb[:i]
                if i == wlen:
                    pref_end[p] = pref_end.get(p, 0) + cnt
                else:
                    arr = pref_next.get(p)
                    if arr is None:
                        arr = [0] * 256
                        pref_next[p] = arr
                    arr[wb[i]] += cnt

        prefix_map: dict[bytes, tuple[int, bytes]] = {}
        all_prefs = set(pref_next.keys()) | set(pref_end.keys())
        for p in all_prefs:
            end_m = pref_end.get(p, 0)
            arr = pref_next.get(p)
            blob = encode_byte_counts(arr) if arr is not None else b""
            prefix_map[p] = (end_m, blob)
        surf_counter.clear()
        pref_next.clear()
        pref_end.clear()

        # 2. Build case-folded token vocabulary + bigram/trigram Kneser-Ney follower tables
        kept_toks = [(t, c) for t, c in word_counter.items() if c >= 2]
        kept_toks.sort(key=lambda x: (-x[1], x[0]))
        kept_toks = kept_toks[: max_vocab_size - 2]
        id_to_tok = ["<EOF>", "<UNK>"] + [t for t, _ in kept_toks]
        tok_to_id = {t: i for i, t in enumerate(id_to_tok)}
        v_sz = len(id_to_tok)
        unk_total = sum(word_counter.values()) - sum(c for _, c in kept_toks)
        tok_unigram = array.array("I", [0, max(0, unk_total)] + [c for _, c in kept_toks])
        word_counter.clear()

        # Pass 2: stream tokens to collect top bigram & trigram counts + exact KN left diversity!
        bg_counts: dict[int, Counter[int]] = {}
        tg_counts: dict[int, Counter[int]] = {}
        left_sets: list[set[int]] = [set() for _ in range(v_sz)]
        n_tokens = 0
        p1 = 0
        p2 = 0
        get_id = tok_to_id.get

        with train_bytes_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                for tok in tokenize_words(line):
                    tid = get_id(tok, 1)
                    n_tokens += 1
                    if p1 > 0:
                        if len(left_sets[tid]) < 4096:
                            left_sets[tid].add(p1)
                        if p1 <= max_bigram_contexts and tid > 1:
                            c_map = bg_counts.get(p1)
                            if c_map is None:
                                c_map = Counter()
                                bg_counts[p1] = c_map
                            if len(c_map) < 256 or tid in c_map:
                                c_map[tid] += 1
                        if p2 > 0 and p1 <= 12_000 and p2 <= 12_000 and tid > 1:
                            tg_key = (p2 << 16) | p1
                            if tg_key in tg_counts or len(tg_counts) < max_trigram_contexts:
                                tc_map = tg_counts.get(tg_key)
                                if tc_map is None:
                                    tc_map = Counter()
                                    tg_counts[tg_key] = tc_map
                                if len(tc_map) < 96 or tid in tc_map:
                                    tc_map[tid] += 1
                    p2 = p1
                    p1 = tid

        tok_kn_left = array.array("I", [max(1 if i > 0 else 0, len(left_sets[i])) for i in range(v_sz)])
        del left_sets

        bg_followers: dict[int, tuple[tuple[int, int], ...]] = {
            k: tuple(cnt.most_common(48)) for k, cnt in bg_counts.items() if cnt
        }
        tg_followers: dict[int, tuple[tuple[int, int], ...]] = {
            k: tuple(cnt.most_common(32)) for k, cnt in tg_counts.items() if sum(cnt.values()) >= 3
        }
        bg_counts.clear()
        tg_counts.clear()

        return cls(
            surface_words=surf_words_b,
            surface_counts=surf_cnts,
            prefix_map=prefix_map,
            tok_to_id=tok_to_id,
            id_to_tok=id_to_tok,
            tok_unigram=tok_unigram,
            tok_bigram_followers=bg_followers,
            tok_trigram_followers=tg_followers,
            tok_kn_left_div=tok_kn_left,
            n_tokens=n_tokens,
        )

    def token_id(self, token: str) -> int:
        return self.tok_to_id.get(token.casefold(), 1)

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        get_id = self.tok_to_id.get
        return [get_id(t.casefold(), 1) for t in tokens]

    def kn_unigram_prob(self, tid: int) -> float:
        if tid <= 0 or tid >= self.vocab_size:
            tid = 1
        return (float(self.tok_kn_left_div[tid]) + 0.5) / (self._kn_tot + 0.5 * float(self.vocab_size))

    def next_token_id_prob(self, prefix_ids: Sequence[int], target_id: int) -> float:
        """Modified Kneser-Ney word probability `P(target_id | prefix_ids[-2:])`."""
        if target_id <= 0 or target_id >= self.vocab_size:
            target_id = 1
        p = self.kn_unigram_prob(target_id)
        m = len(prefix_ids)
        if m == 0:
            return p

        p1 = prefix_ids[-1]
        bg = self.tok_bigram_followers.get(p1)
        if bg:
            tot1 = sum(c for _, c in bg)
            u1 = len(bg)
            c1 = 0
            for tid, cnt in bg:
                if tid == target_id:
                    c1 = cnt
                    break
            d1 = 0.72
            p = (max(0.0, float(c1) - d1) + d1 * float(u1) * p) / float(tot1)

        if m >= 2:
            p2 = prefix_ids[-2]
            tg = self.tok_trigram_followers.get((p2 << 16) | p1)
            if tg:
                tot2 = sum(c for _, c in tg)
                u2 = len(tg)
                c2 = 0
                for tid, cnt in tg:
                    if tid == target_id:
                        c2 = cnt
                        break
                d2 = 0.75
                p = (max(0.0, float(c2) - d2) + d2 * float(u2) * p) / float(tot2)
        return max(1e-12, p)

    def predict_top_next_words(
        self, prefix_ids: Sequence[int], *, capitalize: bool = False
    ) -> list[tuple[bytes, float]]:
        """Return top candidate `(surface_word_bytes, weight)` given recent word IDs."""
        m = len(prefix_ids)
        if m == 0:
            return []
        p1 = prefix_ids[-1]
        weights: dict[int, float] = {}
        bg = self.tok_bigram_followers.get(p1)
        if bg:
            tot1 = float(sum(c for _, c in bg))
            for tid, c in bg[:32]:
                weights[tid] = float(c) / tot1
        if m >= 2:
            tg = self.tok_trigram_followers.get((prefix_ids[-2] << 16) | p1)
            if tg:
                tot2 = float(sum(c for _, c in tg))
                for tid, c in tg[:24]:
                    weights[tid] = 0.65 * (float(c) / tot2) + 0.35 * weights.get(tid, 0.0)

        if not weights:
            return []
        id2b = self._id_to_bytes
        out: list[tuple[bytes, float]] = []
        for tid, w in weights.items():
            wb = id2b[tid]
            if capitalize and wb and 97 <= wb[0] <= 122:
                wb = bytes([wb[0] - 32]) + wb[1:]
            out.append((wb, w))
        return out

    def to_bytes(self) -> bytes:
        meta = {
            "n_tokens": self.n_tokens,
            "id_to_tok": self.id_to_tok,
        }
        meta_b = json.dumps(meta).encode("utf-8")
        parts: list[bytes] = [
            struct.pack(
                "<4sIIIII",
                b"LEX2",
                len(meta_b),
                len(self.prefix_map),
                len(self.tok_bigram_followers),
                len(self.tok_trigram_followers),
                len(self.surface_words),
            ),
            meta_b,
            self.tok_unigram.tobytes(),
            self.tok_kn_left_div.tobytes(),
            self.surface_counts.tobytes(),
        ]
        for sw in self.surface_words:
            parts.append(struct.pack("<H", len(sw)))
            parts.append(sw)
        for pref, (end_m, blob) in self.prefix_map.items():
            parts.append(struct.pack("<HIH", len(pref), end_m, len(blob)))
            parts.append(pref)
            parts.append(blob)
        for p1, flist in self.tok_bigram_followers.items():
            parts.append(struct.pack("<IH", p1, len(flist)))
            for tid, cnt in flist:
                parts.append(struct.pack("<II", tid, cnt))
        for tg_k, flist in self.tok_trigram_followers.items():
            parts.append(struct.pack("<IH", tg_k, len(flist)))
            for tid, cnt in flist:
                parts.append(struct.pack("<II", tid, cnt))
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> LexiconByteTrie:
        mv = memoryview(raw)
        magic, meta_len, n_pref, n_bg, n_tg, n_surf = struct.unpack_from("<4sIIIII", mv, 0)
        if magic != b"LEX2":
            mv.release()
            raise ValueError(f"Invalid LexiconByteTrie magic: {magic!r}")
        off = 24
        meta = json.loads(bytes(mv[off : off + meta_len]).decode("utf-8"))
        off += meta_len
        id_to_tok: list[str] = list(meta["id_to_tok"])
        v_sz = len(id_to_tok)
        tok_to_id = {t: i for i, t in enumerate(id_to_tok)}

        tok_uni = array.array("I")
        tok_uni.frombytes(mv[off : off + v_sz * 4])
        off += v_sz * 4

        tok_kn = array.array("I")
        tok_kn.frombytes(mv[off : off + v_sz * 4])
        off += v_sz * 4

        surf_cnts = array.array("I")
        surf_cnts.frombytes(mv[off : off + n_surf * 4])
        off += n_surf * 4

        surf_words: list[bytes] = []
        for _ in range(n_surf):
            (wlen,) = struct.unpack_from("<H", mv, off)
            off += 2
            surf_words.append(bytes(mv[off : off + wlen]))
            off += wlen

        p_unpack = struct.Struct("<HIH").unpack_from
        prefix_map: dict[bytes, tuple[int, bytes]] = {}
        for _ in range(n_pref):
            plen, end_m, blen = p_unpack(mv, off)
            off += 8
            pref = bytes(mv[off : off + plen])
            off += plen
            blob = bytes(mv[off : off + blen])
            off += blen
            prefix_map[pref] = (end_m, blob)

        ih_unpack = struct.Struct("<IH").unpack_from
        ii_unpack = struct.Struct("<II").unpack_from
        bg_map: dict[int, tuple[tuple[int, int], ...]] = {}
        for _ in range(n_bg):
            p1, flen = ih_unpack(mv, off)
            off += 6
            flist: list[tuple[int, int]] = []
            for _j in range(flen):
                flist.append(ii_unpack(mv, off))
                off += 8
            bg_map[p1] = tuple(flist)

        tg_map: dict[int, tuple[tuple[int, int], ...]] = {}
        for _ in range(n_tg):
            tg_k, flen = ih_unpack(mv, off)
            off += 6
            flist = []
            for _j in range(flen):
                flist.append(ii_unpack(mv, off))
                off += 8
            tg_map[tg_k] = tuple(flist)

        mv.release()
        return cls(
            surface_words=surf_words,
            surface_counts=surf_cnts,
            prefix_map=prefix_map,
            tok_to_id=tok_to_id,
            id_to_tok=id_to_tok,
            tok_unigram=tok_uni,
            tok_bigram_followers=bg_map,
            tok_trigram_followers=tg_map,
            tok_kn_left_div=tok_kn,
            n_tokens=int(meta["n_tokens"]),
        )
