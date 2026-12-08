"""Disk-backed, memory-mapped Byte & Word-Token Reversed Suffix Arrays (Stage S17).

Pure Python 3.11+ stdlib ONLY (``array``, ``math``, ``mmap``, ``os``, ``sqlite3``, ``struct``,
``tempfile``). ZERO neural libraries, ZERO third-party dependencies, ZERO full-index Python heap.

ALGORITHMIC DESIGN:
1. **Reversed-Corpus Suffix Array Bijection:**
   Given forward corpus ``T[0..N-1]`` (with ``0x00`` scrubbed), we store ``R[j] = T[N - 1 - j]``
   padded with trailing ``0x00`` sentinels and sort all suffixes of ``R`` lexicographically into
   ``sa.bin`` (``array('I')``). This single disk-backed index gives:
   - Exact arbitrary substring counts ``count(Q)`` via searching ``Q[::-1]`` in ``O(|Q| log N)``.
   - Incremental unbounded-depth context narrowing ``H[-1:], H[-2:], ..., H[-L*:]`` in a single
     ``O(log N)`` narrowing walk (plus ``O(1)`` start via 2-byte table ``byte_c2.bin``!).
   - Simultaneous numerator narrowing ``b || rev(H[-k:])`` for any target byte ``b``.
   - Direct next-byte inspection ``R[sa[r] - 1]`` AND monotonically-sorted left-context byte
     ``R[sa[r] + k]``, enabling O(1)-RAM exact Kneser-Ney continuation counts ``N_{1+}(* H b)``!
2. **External Partitioned MSD-128 Construction (< 128 MB RAM at 75+ MB scale):**
   Streams positions to coarse disk partitions, sub-buckets any large prefix so every leaf sort
   holds ``<= 180,000`` positions, sorts with 16-byte big-endian packed keys + recursive exact
   tie-breaking, and flushes sequentially to ``sa.bin``.
3. **Pigeonhole Stride Heavy-Context + Bayesian CTW + KN-5 Store Extractor:**
   Uses a stride-``T//2`` pigeonhole scan over the sorted suffix array to detect 100% of contexts
   at depths ``0..5`` with ``count > heavy_threshold`` (plus Bayesian CTW nodes at depths ``0..6``),
   recording exact raw follower counts, exact Kneser-Ney continuation counts, and exact
   Willems-Shtarkov-Tjalkens (1995) KT log-evidence / tree posterior weights in a compact read-only
   SQLite store (``< 15 MB`` heap on load!).
"""
from __future__ import annotations

import array
from collections import Counter
from functools import lru_cache
import math
import mmap
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
import time
from typing import Any, Iterator, Sequence

from research.suffix_lm_s17.contracts import tokenize_words

_UNPACK_QQ = struct.Struct(">QQ").unpack_from
_PACK_BH = struct.Struct("<BH").pack
_PACK_BI = struct.Struct("<BI").pack
_UNPACK_BH = struct.Struct("<BH").unpack_from
_UNPACK_BI = struct.Struct("<BI").unpack_from

_BYTE_SENTINEL_PAD: int = 32
_TOK_SENTINEL_PAD: int = 8


# ---------------------------------------------------------------------------
# Compact binary codec for sparse 256-way byte count maps
# ---------------------------------------------------------------------------


def encode_byte_counts(counts: list[int]) -> bytes:
    """Compact lossless encoding of a 256-entry non-negative integer count table.

    Header byte ``mode``:
      - ``0``: ``(byte: uint8, count: uint16)`` entries (all counts <= 65535)
      - ``1``: ``(byte: uint8, count: uint32)`` entries (at least one count > 65535)
    """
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
    """Decode compact byte count blob back to ``{byte_val: count}``."""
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
    """Zero-allocation O(log u) binary search for ``target_byte`` inside a sorted compact count blob."""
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
    """Exact Krichevsky-Trofimov log marginal likelihood ``ln P_e(c_0..c_{A-1})`` (base e)."""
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
# Disk-Backed Streaming Reversed Byte Suffix Array Builder
# ---------------------------------------------------------------------------


def _write_reversed_bytes_file(src_path: Path, dst_path: Path, chunk_size: int = 2 * 1024 * 1024) -> int:
    """Reverse ``src_path`` onto ``dst_path`` in bounded RAM, scrubbing NUL bytes and appending sentinel."""
    total_size = src_path.stat().st_size
    if total_size == 0:
        raise ValueError("Cannot build suffix array over empty byte corpus")
    if total_size >= (1 << 32) - 64:
        raise ValueError("Byte corpus exceeds uint32 suffix-array limit (4 GB)")

    with src_path.open("rb") as fin, dst_path.open("wb") as fout:
        rem = total_size
        while rem > 0:
            take = chunk_size if rem >= chunk_size else rem
            rem -= take
            fin.seek(rem)
            buf = fin.read(take)
            if b"\x00" in buf:
                buf = buf.replace(b"\x00", b" ")
            fout.write(buf[::-1])
        fout.write(b"\x00" * _BYTE_SENTINEL_PAD)
    return total_size


def _sort_byte_positions(
    positions: Sequence[int],
    off: int,
    rev_mm: mmap.mmap,
    n: int,
) -> list[int]:
    """Exact unbounded-depth MSD-128 suffix sorter over mmap-backed reversed corpus."""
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
                p_app((rev_mm[start : start + step], p))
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
                if not k0:
                    # Both past EOF -> shorter suffix (larger index) is lexicographically smaller
                    sub.sort(reverse=True)
                    out.extend(sub)
                else:
                    out.extend(_sort_byte_positions(sub, off + step, rev_mm, n))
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
            if hi == 0 and all((p + off) >= n for p in sub):
                sub.sort(reverse=True)
                out.extend(sub)
            else:
                out.extend(_sort_byte_positions(sub, off + 16, rev_mm, n))
        i = j
    return out


def build_byte_suffix_array(
    train_bytes_path: Path,
    index_dir: Path,
    *,
    max_leaf_bucket: int = 180_000,
) -> dict[str, Any]:
    """Build disk-backed memory-mapped reversed Byte Suffix Array under bounded RAM (< 128 MB)."""
    t0 = time.perf_counter()
    index_dir.mkdir(parents=True, exist_ok=True)
    rev_path = index_dir / "byte_rev_corpus.bin"
    sa_path = index_dir / "byte_rev_sa.bin"
    c2_path = index_dir / "byte_c2.bin"

    n = _write_reversed_bytes_file(train_bytes_path, rev_path)

    # Partition scheme: 16 coarse partitions by b0 >> 4, EXCEPT b0 == 0x20 (space, ~16% of English)
    # is split into 8 sub-partitions (IDs 16..23) by b1 >> 5 so every partition stays small (< 15 MB).
    n_parts = 24
    c2_start = array.array("I", [0] * 65537)
    written = 0

    with tempfile.TemporaryDirectory(prefix="s17_bsa_", dir=str(index_dir)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        part_paths = [tmp_root / f"p{pid:02d}.bin" for pid in range(n_parts)]

        # Pass 1: stream rev_corpus.bin into 24 disk partition files (< 16 MB RAM)
        rev_fh = rev_path.open("rb")
        rev_mm = mmap.mmap(rev_fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            part_fhs = [pp.open("wb") for pp in part_paths]
            part_bufs = [array.array("I") for _ in range(n_parts)]
            flush_lim = 32768
            chunk_sz = 1_048_576
            try:
                for base in range(0, n, chunk_sz):
                    end = min(n, base + chunk_sz)
                    # Read chunk + 1 trailing byte for b1 lookup on space
                    chunk = rev_mm[base : end + 1]
                    clen = end - base
                    for idx in range(clen):
                        b0 = chunk[idx]
                        if b0 == 0x20:
                            pid = 16 + (chunk[idx + 1] >> 5)
                        else:
                            pid = b0 >> 4
                        buf = part_bufs[pid]
                        buf.append(base + idx)
                        if len(buf) >= flush_lim:
                            buf.tofile(part_fhs[pid])
                            del buf[:]
                for pid in range(n_parts):
                    if part_bufs[pid]:
                        part_bufs[pid].tofile(part_fhs[pid])
                        del part_bufs[pid][:]
            finally:
                for fh in part_fhs:
                    fh.close()

            # Pass 2: sort each byte b0 = 0..255 in strict lexicographical order -> write byte_rev_sa.bin
            with sa_path.open("wb") as sa_out:
                def _flush_sorted_leaf(positions: array.array | list[int], off: int) -> None:
                    nonlocal written
                    if not positions:
                        return
                    if len(positions) > max_leaf_bucket:
                        sub_b = [array.array("I") for _ in range(256)]
                        sub_app = [x.append for x in sub_b]
                        for p in positions:
                            sub_app[rev_mm[p + off]](p)
                        for nxt_b in range(256):
                            sb = sub_b[nxt_b]
                            if sb:
                                _flush_sorted_leaf(sb, off + 1)
                            sub_b[nxt_b] = None  # type: ignore[assignment]
                        return
                    sorted_pos = _sort_byte_positions(positions, off, rev_mm, n)
                    arr_out = array.array("I", sorted_pos)
                    arr_out.tofile(sa_out)
                    written += len(arr_out)

                for coarse in range(16):
                    # Load coarse partition (all b0 in coarse*16 .. coarse*16+15 EXCEPT 0x20)
                    p_path = part_paths[coarse]
                    b0_buckets: list[list[array.array]] = [
                        [array.array("I") for _ in range(256)] for _ in range(16)
                    ]
                    if p_path.stat().st_size > 0:
                        with p_path.open("rb") as pf:
                            while True:
                                raw_u32 = pf.read(4 * 524_288)
                                if not raw_u32:
                                    break
                                pos_arr = array.array("I")
                                pos_arr.frombytes(raw_u32)
                                for p in pos_arr:
                                    b0_off = rev_mm[p] & 0x0F
                                    b1 = rev_mm[p + 1]
                                    b0_buckets[b0_off][b1].append(p)
                    p_path.unlink(missing_ok=True)

                    for b0_off in range(16):
                        b0 = (coarse << 4) | b0_off
                        if b0 == 0x20:
                            # Process the 8 space sub-partitions in strict b1 order (0..255)
                            for sp in range(8):
                                sp_path = part_paths[16 + sp]
                                sp_sub = [array.array("I") for _ in range(32)]
                                base_b1 = sp << 5
                                if sp_path.stat().st_size > 0:
                                    with sp_path.open("rb") as pf:
                                        while True:
                                            raw_u32 = pf.read(4 * 524_288)
                                            if not raw_u32:
                                                break
                                            pos_arr = array.array("I")
                                            pos_arr.frombytes(raw_u32)
                                            for p in pos_arr:
                                                b1 = rev_mm[p + 1]
                                                sp_sub[b1 - base_b1].append(p)
                                sp_path.unlink(missing_ok=True)
                                for db1 in range(32):
                                    b1 = base_b1 + db1
                                    c2_start[(b0 << 8) | b1] = written
                                    arr_b = sp_sub[db1]
                                    if arr_b:
                                        _flush_sorted_leaf(arr_b, 2)
                                    sp_sub[db1] = None  # type: ignore[assignment]
                        else:
                            sub_list = b0_buckets[b0_off]
                            for b1 in range(256):
                                c2_start[(b0 << 8) | b1] = written
                                arr_b = sub_list[b1]
                                if arr_b:
                                    _flush_sorted_leaf(arr_b, 2)
                                sub_list[b1] = None  # type: ignore[assignment]
                        b0_buckets[b0_off] = []
        finally:
            rev_mm.close()
            rev_fh.close()

    c2_start[65536] = written
    if written != n:
        raise AssertionError(f"Byte SA length mismatch: wrote {written}, expected {n}")
    with c2_path.open("wb") as fh:
        c2_start.tofile(fh)

    dt = time.perf_counter() - t0
    return {
        "n_bytes": n,
        "build_seconds": round(dt, 3),
        "byte_rev_corpus_bytes": rev_path.stat().st_size,
        "byte_rev_sa_bytes": sa_path.stat().st_size,
        "byte_c2_bytes": c2_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Disk-Backed Streaming Reversed Word-Token Suffix Array Builder
# ---------------------------------------------------------------------------


def _sort_token_positions(
    positions: Sequence[int],
    off: int,
    tok_mv: memoryview,
    n_tok: int,
) -> list[int]:
    """Exact unbounded-depth MSD-64 sorter over uint32 reversed token stream."""
    m = len(positions)
    if m <= 1:
        return list(positions)

    if m <= 32:
        step = 16
        pairs: list[tuple[tuple[int, ...], int]] = []
        for p in positions:
            start = p + off
            if start >= n_tok:
                pairs.append(((), p))
            else:
                end = min(n_tok, start + step)
                pairs.append((tuple(tok_mv[start:end]), p))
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
                if not k0:
                    sub.sort(reverse=True)
                    out.extend(sub)
                else:
                    out.extend(_sort_token_positions(sub, off + step, tok_mv, n_tok))
            i = j
        return out

    packed: list[int] = []
    pk_app = packed.append
    for p in positions:
        s = p + off
        if s >= n_tok:
            pk_app(p)
        else:
            t1 = tok_mv[s]
            t2 = tok_mv[s + 1]
            pk_app((t1 << 64) | (t2 << 32) | p)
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
            if hi == 0 and all((p + off) >= n_tok for p in sub):
                sub.sort(reverse=True)
                out.extend(sub)
            else:
                out.extend(_sort_token_positions(sub, off + 2, tok_mv, n_tok))
        i = j
    return out


def build_token_suffix_array(
    train_bytes_path: Path,
    index_dir: Path,
    *,
    min_vocab_freq: int = 2,
    max_vocab_size: int = 160_000,
    max_leaf_bucket: int = 160_000,
) -> dict[str, Any]:
    """Build disk-backed memory-mapped reversed Word-Token Suffix Array under bounded RAM (< 128 MB)."""
    t0 = time.perf_counter()
    index_dir.mkdir(parents=True, exist_ok=True)
    vocab_db_path = index_dir / "vocab.sqlite"
    tok_uni_path = index_dir / "tok_unigram.bin"
    tok_rev_path = index_dir / "tok_rev_corpus.bin"
    tok_sa_path = index_dir / "tok_rev_sa.bin"
    tok_c1_path = index_dir / "tok_c1.bin"

    # Pass 1: stream train_bytes_path line-by-line to build vocabulary
    counts: Counter[str] = Counter()
    with train_bytes_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.strip():
                counts.update(tokenize_words(line))

    # ID 0 = <EOF>, ID 1 = <UNK>, IDs 2..V-1 sorted by descending frequency then lexicographically
    kept = [
        (tok, freq)
        for tok, freq in counts.items()
        if freq >= min_vocab_freq
    ]
    kept.sort(key=lambda x: (-x[1], x[0]))
    if len(kept) > max_vocab_size - 2:
        kept = kept[: max_vocab_size - 2]

    tok_to_id: dict[str, int] = {"<EOF>": 0, "<UNK>": 1}
    for idx, (tok, _freq) in enumerate(kept, start=2):
        tok_to_id[tok] = idx
    vocab_size = len(tok_to_id)

    # Persist vocab.sqlite cleanly
    if vocab_db_path.exists():
        vocab_db_path.unlink()
    conn = sqlite3.connect(str(vocab_db_path))
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("CREATE TABLE vocab (tok TEXT PRIMARY KEY, id INTEGER NOT NULL, freq INTEGER NOT NULL)")
        conn.execute("CREATE INDEX idx_vocab_id ON vocab(id)")
        unk_total = sum(counts.values()) - sum(f for _, f in kept)
        rows = [("<EOF>", 0, 0), ("<UNK>", 1, unk_total)] + [
            (tok, idx, freq) for idx, (tok, freq) in enumerate(kept, start=2)
        ]
        conn.executemany("INSERT INTO vocab (tok, id, freq) VALUES (?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()
    counts.clear()
    kept.clear()

    # Pass 2: stream train_bytes_path -> write forward token IDs to temp file, then reverse to tok_rev_corpus.bin
    unk_id = 1
    unigram = array.array("I", [0] * vocab_size)
    with tempfile.TemporaryDirectory(prefix="s17_tsa_", dir=str(index_dir)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        fwd_path = tmp_root / "tok_fwd.bin"
        n_tok = 0
        buf = array.array("I")
        with train_bytes_path.open("r", encoding="utf-8", errors="ignore") as fin, fwd_path.open("wb") as fout:
            get_id = tok_to_id.get
            for line in fin:
                if not line.strip():
                    continue
                for tok in tokenize_words(line):
                    tid = get_id(tok, unk_id)
                    buf.append(tid)
                    unigram[tid] += 1
                    n_tok += 1
                    if len(buf) >= 131_072:
                        buf.tofile(fout)
                        del buf[:]
            if buf:
                buf.tofile(fout)
                del buf[:]

        # Release tok_to_id immediately so RAM stays tiny during SA build!
        tok_to_id.clear()

        if n_tok == 0:
            raise ValueError("Cannot build token suffix array over empty token stream")

        with tok_uni_path.open("wb") as fh:
            unigram.tofile(fh)

        # Reverse fwd_path in 1M-uint32 chunks into tok_rev_corpus.bin + 8 sentinel 0s
        chunk_toks = 1_048_576
        with fwd_path.open("rb") as fin, tok_rev_path.open("wb") as fout:
            rem = n_tok
            while rem > 0:
                take = chunk_toks if rem >= chunk_toks else rem
                rem -= take
                fin.seek(rem * 4)
                chunk = array.array("I")
                chunk.frombytes(fin.read(take * 4))
                chunk.reverse()
                chunk.tofile(fout)
            array.array("I", [0] * _TOK_SENTINEL_PAD).tofile(fout)
        fwd_path.unlink(missing_ok=True)

        # Pass 3: partition tok_rev_corpus.bin into balanced ID-range disk partitions (< 20 MB each)
        # Partition boundaries partition [0..vocab_size) into ~24 contiguous token-ID ranges of ~equal mass
        target_part_mass = max(50_000, n_tok // 24)
        part_ranges: list[tuple[int, int]] = []
        start_tid = 0
        acc_mass = 0
        for tid in range(vocab_size):
            c = unigram[tid]
            if acc_mass > 0 and acc_mass + c > target_part_mass and tid > start_tid:
                part_ranges.append((start_tid, tid))
                start_tid = tid
                acc_mass = 0
            acc_mass += c
        if start_tid < vocab_size:
            part_ranges.append((start_tid, vocab_size))

        n_parts = len(part_ranges)
        tid_to_part = array.array("H", [0] * vocab_size)
        for pid, (lo_t, hi_t) in enumerate(part_ranges):
            for tid in range(lo_t, hi_t):
                tid_to_part[tid] = pid

        part_paths = [tmp_root / f"tp{pid:03d}.bin" for pid in range(n_parts)]
        tok_fh = tok_rev_path.open("rb")
        tok_mm = mmap.mmap(tok_fh.fileno(), 0, access=mmap.ACCESS_READ)
        tok_mv = memoryview(tok_mm).cast("I")
        try:
            part_fhs = [pp.open("wb") for pp in part_paths]
            part_bufs = [array.array("I") for _ in range(n_parts)]
            try:
                for pos in range(n_tok):
                    pid = tid_to_part[tok_mv[pos]]
                    pbuf = part_bufs[pid]
                    pbuf.append(pos)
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

            # Sort each partition in exact token-ID order and write tok_rev_sa.bin + tok_c1.bin
            tok_c1 = array.array("I", [0] * (vocab_size + 1))
            written = 0
            with tok_sa_path.open("wb") as sa_out:
                def _flush_tok_leaf(positions: list[int] | array.array, off: int) -> None:
                    nonlocal written
                    if not positions:
                        return
                    if len(positions) > max_leaf_bucket:
                        sub_map: dict[int, array.array] = {}
                        for p in positions:
                            nt = tok_mv[p + off]
                            arr_s = sub_map.get(nt)
                            if arr_s is None:
                                arr_s = array.array("I")
                                sub_map[nt] = arr_s
                            arr_s.append(p)
                        for nt in sorted(sub_map.keys()):
                            _flush_tok_leaf(sub_map.pop(nt), off + 1)
                        return
                    sorted_p = _sort_token_positions(positions, off, tok_mv, n_tok)
                    arr_out = array.array("I", sorted_p)
                    arr_out.tofile(sa_out)
                    written += len(arr_out)

                for pid, (lo_t, hi_t) in enumerate(part_ranges):
                    pp = part_paths[pid]
                    buckets: dict[int, array.array] = {}
                    if pp.stat().st_size > 0:
                        with pp.open("rb") as pf:
                            while True:
                                raw_u32 = pf.read(4 * 524_288)
                                if not raw_u32:
                                    break
                                pos_arr = array.array("I")
                                pos_arr.frombytes(raw_u32)
                                for p in pos_arr:
                                    t0_id = tok_mv[p]
                                    arr_t = buckets.get(t0_id)
                                    if arr_t is None:
                                        arr_t = array.array("I")
                                        buckets[t0_id] = arr_t
                                    arr_t.append(p)
                    pp.unlink(missing_ok=True)
                    for tid in range(lo_t, hi_t):
                        tok_c1[tid] = written
                        arr_t = buckets.pop(tid, None)
                        if arr_t:
                            _flush_tok_leaf(arr_t, 1)
            tok_c1[vocab_size] = written
            if written != n_tok:
                raise AssertionError(f"Token SA length mismatch: wrote {written}, expected {n_tok}")
            with tok_c1_path.open("wb") as fh:
                tok_c1.tofile(fh)
        finally:
            tok_mv.release()
            tok_mm.close()
            tok_fh.close()

    dt = time.perf_counter() - t0
    return {
        "n_tokens": n_tok,
        "vocab_size": vocab_size,
        "build_seconds": round(dt, 3),
        "tok_rev_corpus_bytes": tok_rev_path.stat().st_size,
        "tok_rev_sa_bytes": tok_sa_path.stat().st_size,
        "vocab_sqlite_bytes": vocab_db_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Read-Only Memory-Mapped Query Engines (Zero Full-Index Python Heap!)
# ---------------------------------------------------------------------------


class MMapByteSuffixArray:
    """Read-only ``mmap`` reversed Byte Suffix Array (< 2 MB Python heap at any corpus size)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self._rev_fh = (self.index_dir / "byte_rev_corpus.bin").open("rb")
        self._sa_fh = (self.index_dir / "byte_rev_sa.bin").open("rb")
        self._c2_fh = (self.index_dir / "byte_c2.bin").open("rb")

        self._rev_mm = mmap.mmap(self._rev_fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._sa_mm = mmap.mmap(self._sa_fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._c2_mm = mmap.mmap(self._c2_fh.fileno(), 0, access=mmap.ACCESS_READ)

        self.rev_mv = memoryview(self._rev_mm)
        self.sa_mv = memoryview(self._sa_mm).cast("I")
        self.c2_mv = memoryview(self._c2_mm).cast("I")
        self.n_bytes: int = len(self.sa_mv)
        self._closed: bool = False

        # Exact unigram counts directly from c2_mv in O(256)
        self.unigram_counts: list[int] = [
            int(self.c2_mv[(b + 1) << 8] - self.c2_mv[b << 8]) for b in range(256)
        ]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for mv in (self.rev_mv, self.sa_mv, self.c2_mv):
            try:
                mv.release()
            except Exception:
                pass
        for mm in (self._rev_mm, self._sa_mm, self._c2_mm):
            try:
                mm.close()
            except Exception:
                pass
        for fh in (self._rev_fh, self._sa_fh, self._c2_fh):
            try:
                fh.close()
            except Exception:
                pass

    def __enter__(self) -> MMapByteSuffixArray:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def c1_range(self, byte_val: int) -> tuple[int, int]:
        """O(1) suffix interval for 1-byte reversed prefix ``bytes([byte_val])``."""
        return (int(self.c2_mv[byte_val << 8]), int(self.c2_mv[(byte_val + 1) << 8]))

    def c2_range(self, b0: int, b1: int) -> tuple[int, int]:
        """O(1) suffix interval for 2-byte reversed prefix ``bytes([b0, b1])``."""
        key = (b0 << 8) | b1
        return (int(self.c2_mv[key]), int(self.c2_mv[key + 1]))

    def narrow(self, lo: int, hi: int, off: int, byte_val: int) -> tuple[int, int]:
        """Binary-search sub-interval inside ``[lo, hi)`` where ``rev[sa[r] + off] == byte_val``."""
        rev_mv = self.rev_mv
        sa_mv = self.sa_mv
        l = lo
        r = hi
        while l < r:
            mid = (l + r) >> 1
            if rev_mv[sa_mv[mid] + off] < byte_val:
                l = mid + 1
            else:
                r = mid
        new_lo = l
        if new_lo >= hi or rev_mv[sa_mv[new_lo] + off] != byte_val:
            return (new_lo, new_lo)
        if new_lo + 1 >= hi or rev_mv[sa_mv[new_lo + 1] + off] != byte_val:
            return (new_lo, new_lo + 1)
        l = new_lo + 2
        r = hi
        while l < r:
            mid = (l + r) >> 1
            if rev_mv[sa_mv[mid] + off] <= byte_val:
                l = mid + 1
            else:
                r = mid
        return (new_lo, l)

    def search_reversed(self, rev_pattern: bytes) -> tuple[int, int]:
        """Exact suffix interval ``[lo, hi)`` for reversed pattern ``rev_pattern``."""
        plen = len(rev_pattern)
        if plen == 0:
            return (0, self.n_bytes)
        if plen == 1:
            return self.c1_range(rev_pattern[0])
        lo, hi = self.c2_range(rev_pattern[0], rev_pattern[1])
        for off in range(2, plen):
            if lo >= hi:
                return (lo, lo)
            lo, hi = self.narrow(lo, hi, off, rev_pattern[off])
        return (lo, hi)

    def count_bytes(self, forward_pattern: bytes) -> int:
        """Exact count of occurrences of ``forward_pattern`` in the training corpus."""
        if not forward_pattern:
            return self.n_bytes
        if b"\x00" in forward_pattern:
            return 0
        lo, hi = self.search_reversed(forward_pattern[::-1])
        return hi - lo

    def scan_followers(self, lo: int, hi: int) -> tuple[dict[int, int], int]:
        """Exact next-byte counts ``{next_b: count}`` and valid total for interval ``[lo, hi)``."""
        rev_mv = self.rev_mv
        sa_mv = self.sa_mv
        cnts: dict[int, int] = {}
        valid = 0
        for r in range(lo, hi):
            pos = sa_mv[r]
            if pos > 0:
                nb = rev_mv[pos - 1]
                cnts[nb] = cnts.get(nb, 0) + 1
                valid += 1
        return (cnts, valid)

    def scan_followers_and_kn_cont(
        self, lo: int, hi: int, ctx_len: int
    ) -> tuple[dict[int, int], dict[int, int], int, int]:
        """Single-pass exact follower counts AND exact Kneser-Ney continuation counts ``N_{1+}(* ctx b)``.

        Exploits the fact that inside ``[lo, hi)`` (where ``R[pos : pos + ctx_len]`` is fixed),
        ``left_b = R[pos + ctx_len]`` is monotonically non-decreasing across ``r in [lo, hi)``.
        Returns ``(raw_counts, kn_cont_counts, valid_raw_total, kn_cont_total)``.
        """
        rev_mv = self.rev_mv
        sa_mv = self.sa_mv
        raw_c: dict[int, int] = {}
        kn_c: dict[int, int] = {}
        last_left: dict[int, int] = {}
        raw_tot = 0
        kn_tot = 0
        for r in range(lo, hi):
            pos = sa_mv[r]
            if pos > 0:
                nb = rev_mv[pos - 1]
                lb = rev_mv[pos + ctx_len]  # 0 if start-of-corpus, else 1..255 (sorted!)
                raw_c[nb] = raw_c.get(nb, 0) + 1
                raw_tot += 1
                if last_left.get(nb, -1) != lb:
                    last_left[nb] = lb
                    kn_c[nb] = kn_c.get(nb, 0) + 1
                    kn_tot += 1
        return (raw_c, kn_c, raw_tot, kn_tot)


class MMapTokenSuffixArray:
    """Read-only ``mmap`` reversed Word-Token Suffix Array + read-only SQLite vocab (< 8 MB heap)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self._tok_fh = (self.index_dir / "tok_rev_corpus.bin").open("rb")
        self._sa_fh = (self.index_dir / "tok_rev_sa.bin").open("rb")
        self._c1_fh = (self.index_dir / "tok_c1.bin").open("rb")
        self._uni_fh = (self.index_dir / "tok_unigram.bin").open("rb")

        self._tok_mm = mmap.mmap(self._tok_fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._sa_mm = mmap.mmap(self._sa_fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._c1_mm = mmap.mmap(self._c1_fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._uni_mm = mmap.mmap(self._uni_fh.fileno(), 0, access=mmap.ACCESS_READ)

        self.tok_mv = memoryview(self._tok_mm).cast("I")
        self.sa_mv = memoryview(self._sa_mm).cast("I")
        self.c1_mv = memoryview(self._c1_mm).cast("I")
        self.uni_mv = memoryview(self._uni_mm).cast("I")

        self.n_tokens: int = len(self.sa_mv)
        self.vocab_size: int = len(self.uni_mv)
        self._vocab_conn = sqlite3.connect(
            f"file:{self.index_dir / 'vocab.sqlite'}?mode=ro", uri=True
        )
        self._vocab_conn.execute("PRAGMA mmap_size = 33554432")
        self._vocab_conn.execute("PRAGMA cache_size = -8192")
        self._closed: bool = False

        # Precompute top-64 unigram tokens for O(1) fallback top-k prediction (< 10 KB)
        self.top_unigram_ids: tuple[int, ...] = tuple(
            range(2, min(self.vocab_size, 66))
        )

    @lru_cache(maxsize=16384)
    def token_to_id(self, token: str) -> int:
        row = self._vocab_conn.execute(
            "SELECT id FROM vocab WHERE tok=?", (token.casefold(),)
        ).fetchone()
        return int(row[0]) if row is not None else 1  # 1 == <UNK>

    @lru_cache(maxsize=16384)
    def id_to_token(self, tok_id: int) -> str:
        row = self._vocab_conn.execute(
            "SELECT tok FROM vocab WHERE id=?", (int(tok_id),)
        ).fetchone()
        return str(row[0]) if row is not None else "<UNK>"

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        t2i = self.token_to_id
        return [t2i(t) for t in tokens]

    def c1_range(self, tok_id: int) -> tuple[int, int]:
        if tok_id < 0 or tok_id >= self.vocab_size:
            return (0, 0)
        return (int(self.c1_mv[tok_id]), int(self.c1_mv[tok_id + 1]))

    def narrow(self, lo: int, hi: int, off: int, tok_id: int) -> tuple[int, int]:
        tok_mv = self.tok_mv
        sa_mv = self.sa_mv
        l = lo
        r = hi
        while l < r:
            mid = (l + r) >> 1
            if tok_mv[sa_mv[mid] + off] < tok_id:
                l = mid + 1
            else:
                r = mid
        new_lo = l
        if new_lo >= hi or tok_mv[sa_mv[new_lo] + off] != tok_id:
            return (new_lo, new_lo)
        if new_lo + 1 >= hi or tok_mv[sa_mv[new_lo + 1] + off] != tok_id:
            return (new_lo, new_lo + 1)
        l = new_lo + 2
        r = hi
        while l < r:
            mid = (l + r) >> 1
            if tok_mv[sa_mv[mid] + off] <= tok_id:
                l = mid + 1
            else:
                r = mid
        return (new_lo, l)

    def count_token_ids(self, forward_ids: Sequence[int]) -> int:
        """Exact occurrence count of ``forward_ids`` in the token training stream."""
        m = len(forward_ids)
        if m == 0:
            return self.n_tokens
        rev_ids = list(reversed(forward_ids))
        lo, hi = self.c1_range(rev_ids[0])
        for off in range(1, m):
            if lo >= hi:
                return 0
            lo, hi = self.narrow(lo, hi, off, rev_ids[off])
        return hi - lo

    def count_tokens(self, forward_tokens: Sequence[str]) -> int:
        return self.count_token_ids(self.encode_tokens(forward_tokens))

    def scan_followers(self, lo: int, hi: int) -> tuple[dict[int, int], int]:
        tok_mv = self.tok_mv
        sa_mv = self.sa_mv
        cnts: dict[int, int] = {}
        valid = 0
        for r in range(lo, hi):
            pos = sa_mv[r]
            if pos > 0:
                nt = int(tok_mv[pos - 1])
                cnts[nt] = cnts.get(nt, 0) + 1
                valid += 1
        return (cnts, valid)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.token_to_id.cache_clear()
        self.id_to_token.cache_clear()
        try:
            self._vocab_conn.close()
        except Exception:
            pass
        for mv in (self.tok_mv, self.sa_mv, self.c1_mv, self.uni_mv):
            try:
                mv.release()
            except Exception:
                pass
        for mm in (self._tok_mm, self._sa_mm, self._c1_mm, self._uni_mm):
            try:
                mm.close()
            except Exception:
                pass
        for fh in (self._tok_fh, self._sa_fh, self._c1_fh, self._uni_fh):
            try:
                fh.close()
            except Exception:
                pass

    def __enter__(self) -> MMapTokenSuffixArray:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Pigeonhole Stride Heavy-Context, KN-5 Continuation & Bayesian CTW Builder
# ---------------------------------------------------------------------------


def _find_run_bounds(
    rev_mv: memoryview,
    sa_mv: memoryview,
    n: int,
    anchor: int,
    k: int,
) -> tuple[int, int, bytes]:
    """Find exact contiguous interval ``[lo, hi)`` in ``sa`` sharing ``R[pos : pos + k]`` with ``anchor``."""
    pos0 = sa_mv[anchor]
    key = bytes(rev_mv[pos0 : pos0 + k])

    # Binary search left boundary in [0, anchor]
    lo = 0
    hi = anchor
    while lo < hi:
        mid = (lo + hi) >> 1
        pm = sa_mv[mid]
        if bytes(rev_mv[pm : pm + k]) < key:
            lo = mid + 1
        else:
            hi = mid
    run_lo = lo

    # Binary search right boundary in [anchor + 1, n]
    lo = anchor + 1
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        pm = sa_mv[mid]
        if bytes(rev_mv[pm : pm + k]) <= key:
            lo = mid + 1
        else:
            hi = mid
    return (run_lo, lo, key)


def build_heavy_context_and_ctw_store(
    byte_sa: MMapByteSuffixArray,
    index_dir: Path,
    *,
    heavy_threshold: int = 128,
    ctw_max_depth: int = 6,
) -> dict[str, Any]:
    """Build compact read-only SQLite store for heavy contexts (depths 0..5), KN-5 continuations,
    and exact Willems-Shtarkov-Tjalkens (1995) Bayesian CTW tree posterior weights (depths 0..6).

    Uses Pigeonhole Stride detection over the sorted ``mmap`` Byte Suffix Array so peak RAM stays
    tiny (``< 45 MB``) and build completes in seconds even on 75+ MB corpora!
    """
    t0 = time.perf_counter()
    db_path = index_dir / "heavy_ctx.sqlite"
    if db_path.exists():
        db_path.unlink()

    rev_mv = byte_sa.rev_mv
    sa_mv = byte_sa.sa_mv
    c2_mv = byte_sa.c2_mv
    n = byte_sa.n_bytes

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executescript(
        """
        CREATE TABLE heavy_ctx (
            ctx_rev BLOB PRIMARY KEY,
            raw_tot INTEGER NOT NULL,
            raw_distinct INTEGER NOT NULL,
            raw_blob BLOB NOT NULL,
            kn_tot INTEGER NOT NULL,
            kn_distinct INTEGER NOT NULL,
            kn_blob BLOB NOT NULL
        );
        CREATE TABLE ctw_nodes (
            ctx_rev BLOB PRIMARY KEY,
            depth INTEGER NOT NULL,
            raw_tot INTEGER NOT NULL,
            raw_distinct INTEGER NOT NULL,
            beta REAL NOT NULL,
            log_pe REAL NOT NULL,
            log_pw REAL NOT NULL,
            raw_blob BLOB NOT NULL
        );
        CREATE TABLE store_meta (
            k TEXT PRIMARY KEY,
            v TEXT NOT NULL
        );
        """
    )

    # 1. Depth 0 (empty context): exact raw counts AND exact KN unigram continuation counts from c2_mv!
    raw0 = [0] * 256
    kn0 = [0] * 256
    # Note: c2_mv[(next_b << 8) | prev_b] is exact count of forward bigram (prev_b -> next_b)!
    # Raw count of next_b appearing after SOME byte (pos > 0 in R, i.e. idx >= 1 in T):
    # Actually to match naive PPM-C5 on T[0..N-1], depth-0 counts ALL bytes T[0..N-1] (including T[0])!
    # byte_sa.unigram_counts[b] IS exact count of b in T[0..N-1]!
    raw0 = list(byte_sa.unigram_counts)
    raw0_tot = sum(raw0)
    raw0_u = sum(1 for c in raw0 if c > 0)
    for nb in range(256):
        base = nb << 8
        # Count distinct prev_b in 1..255 with bigram count > 0
        types_l = 0
        for prev_b in range(1, 256):
            if c2_mv[base + prev_b + 1] > c2_mv[base + prev_b]:
                types_l += 1
        # If byte nb appeared at T[0] (start of corpus, R[N-1]==nb, followed by sentinel 0 in R):
        if c2_mv[base + 1] > c2_mv[base]:
            types_l += 1
        kn0[nb] = types_l
    kn0_tot = sum(kn0)
    kn0_u = sum(1 for c in kn0 if c > 0)

    heavy_rows: list[tuple[Any, ...]] = [
        (b"", raw0_tot, raw0_u, encode_byte_counts(raw0), kn0_tot, kn0_u, encode_byte_counts(kn0))
    ]

    # Store CTW depth statistics temporarily in compact per-depth dict for exact bottom-up recursion!
    # Minimum count thresholds for CTW nodes keep total CTW nodes compact (~60K–120K nodes, < 15 MB)!
    ctw_min_cnt = {0: 1, 1: 1, 2: 4, 3: 16, 4: 48, 5: 96, 6: 128}
    ctw_data: list[dict[bytes, tuple[int, int, float, bytes]]] = [{} for _ in range(ctw_max_depth + 1)]
    ctw_data[0][b""] = (raw0_tot, raw0_u, kt_log_evidence(raw0, raw0_tot), encode_byte_counts(raw0))

    # 2. Depth 1: ALL active 1-byte contexts (<= 256) — exact raw counts AND exact KN continuation counts!
    for b0 in range(1, 256):
        lo, hi = byte_sa.c1_range(b0)
        if lo >= hi:
            continue
        ctx_key = bytes([b0])
        # Exact raw follower counts directly from c2_mv in O(256)!
        raw1 = [
            int(c2_mv[((nb << 8) | b0) + 1] - c2_mv[(nb << 8) | b0]) for nb in range(256)
        ]
        raw1_tot = sum(raw1)
        if raw1_tot == 0:
            continue
        raw1_u = sum(1 for c in raw1 if c > 0)
        raw1_blob = encode_byte_counts(raw1)
        ctw_data[1][ctx_key] = (raw1_tot, raw1_u, kt_log_evidence(raw1, raw1_tot), raw1_blob)

        # Exact KN continuation counts N_{1+}(* b0 nb) by counting sorted runs of R[pos + 2] inside c2(nb, b0)!
        kn1 = [0] * 256
        for nb in range(1, 256):
            nlo, nhi = byte_sa.c2_range(nb, b0)
            if nlo >= nhi:
                continue
            # Jump run-by-run over sorted R[sa[r] + 2] in [nlo, nhi) -> O(distinct_left * log(cnt))!
            runs = 0
            cur_r = nlo
            while cur_r < nhi:
                lb = rev_mv[sa_mv[cur_r] + 2]
                runs += 1
                # binary search upper bound of lb in [cur_r, nhi)
                l = cur_r + 1
                r = nhi
                while l < r:
                    mid = (l + r) >> 1
                    if rev_mv[sa_mv[mid] + 2] <= lb:
                        l = mid + 1
                    else:
                        r = mid
                cur_r = l
            kn1[nb] = runs
        kn1_tot = sum(kn1)
        kn1_u = sum(1 for c in kn1 if c > 0)
        heavy_rows.append((ctx_key, raw1_tot, raw1_u, raw1_blob, kn1_tot, kn1_u, encode_byte_counts(kn1)))

    conn.executemany(
        "INSERT INTO heavy_ctx VALUES (?, ?, ?, ?, ?, ?, ?)", heavy_rows
    )
    heavy_rows.clear()

    # 3. Depths k = 2..max(5, ctw_max_depth): Pigeonhole Stride scan!
    # Any run with length > min_len MUST hit at least one anchor at stride = max(1, min_len // 2).
    heavy_counts_by_depth: dict[int, int] = {0: 1, 1: len(ctw_data[1])}

    for k in range(2, max(5, ctw_max_depth) + 1):
        need_heavy = k <= 5
        need_ctw = k <= ctw_max_depth
        min_heavy = heavy_threshold + 1
        min_ctw = ctw_min_cnt.get(k, 1 << 30)
        min_target = min(min_heavy if need_heavy else (1 << 30), min_ctw if need_ctw else (1 << 30))
        # Pigeonhole stride: every run of length >= min_target contains at least 1 multiple of stride!
        # Checking every stride-th element (not requiring 2 consecutive) catches 100% of runs >= stride!
        stride = max(1, min_target // 2)

        batch_heavy: list[tuple[Any, ...]] = []
        n_heavy_k = 0
        r = 0
        while r < n:
            # Quick check: does sa[r] even match sa[r + stride]? If not, only need to check if stride < min_target.
            # Wait: checking anchor = r directly via _find_run_bounds whenever sa[r] and sa[min(n-1, r+1)] share key!
            # Even faster: if r + stride < n and key(r) != key(r + stride), then ANY run containing r has length < 2*stride,
            # EXCEPT it could still start before r and have length >= min_target!
            # Clean exact Pigeonhole check: if r + stride < n and key(r) == key(r + stride), the run definitely has len > stride!
            # Wait: a run of length L >= min_target = 2*stride contains AT LEAST ONE pair (m, m + stride) ONLY if L >= 2*stride!
            # So set stride = max(1, min_target // 2), and check key(r) == key(r + stride) -> catches 100% of runs with L >= 2*stride = min_target!
            # (For odd min_target, use stride = max(1, (min_target - 1) // 2) so 2*stride <= min_target - 1 -> 100% exact!)
            nxt_r = r + stride
            if nxt_r >= n:
                break
            p1 = sa_mv[r]
            p2 = sa_mv[nxt_r]
            if rev_mv[p1 : p1 + k] != rev_mv[p2 : p2 + k]:
                r = nxt_r
                continue

            # Exact run bounds [run_lo, run_hi)
            run_lo, run_hi, key = _find_run_bounds(rev_mv, sa_mv, n, r, k)
            r = run_hi  # Jump cleanly past the entire run!

            run_len = run_hi - run_lo
            if run_len < min_target:
                continue
            if b"\x00" in key:
                continue

            # Scan [run_lo, run_hi) ONCE to compute BOTH exact raw counts AND exact KN continuation counts!
            raw_c = [0] * 256
            need_kn = need_heavy and k <= 3 and run_len >= min_heavy
            if need_kn:
                kn_c = [0] * 256
                last_l = [-1] * 256
                raw_tot = 0
                kn_tot = 0
                for idx in range(run_lo, run_hi):
                    pos = sa_mv[idx]
                    if pos > 0:
                        nb = rev_mv[pos - 1]
                        lb = rev_mv[pos + k]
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
                    pos = sa_mv[idx]
                    if pos > 0:
                        raw_c[rev_mv[pos - 1]] += 1
                        raw_tot += 1
                kn_tot = 0
                kn_u = 0
                kn_blob = b""

            if raw_tot == 0:
                continue
            raw_u = sum(1 for c in raw_c if c > 0)
            raw_blob = encode_byte_counts(raw_c)

            if need_heavy and run_len >= min_heavy:
                batch_heavy.append((key, raw_tot, raw_u, raw_blob, kn_tot, kn_u, kn_blob))
                n_heavy_k += 1
                if len(batch_heavy) >= 4096:
                    conn.executemany(
                        "INSERT INTO heavy_ctx VALUES (?, ?, ?, ?, ?, ?, ?)", batch_heavy
                    )
                    batch_heavy.clear()

            if need_ctw and run_len >= min_ctw:
                ctw_data[k][key] = (raw_tot, raw_u, kt_log_evidence(raw_c, raw_tot), raw_blob)

        if batch_heavy:
            conn.executemany(
                "INSERT INTO heavy_ctx VALUES (?, ?, ?, ?, ?, ?, ?)", batch_heavy
            )
            batch_heavy.clear()
        if need_heavy:
            heavy_counts_by_depth[k] = n_heavy_k

    # 4. Exact Bottom-Up Willems-Shtarkov-Tjalkens (1995) Bayesian CTW Posterior Weight Computation!
    # For each node ctx_rev of depth d (from ctw_max_depth down to 0):
    #   If leaf (d == ctw_max_depth or no children in ctw_data[d+1]):
    #       log_Pw = log_Pe, beta = 1.0
    #   Else:
    #       log_Pchildren = sum_{child in children(ctx_rev)} log_Pw(child)
    #       log_Pw = log(0.5 * exp(log_Pe) + 0.5 * exp(log_Pchildren))
    #       beta = P(stop at node | data) = exp(log(0.5) + log_Pe - log_Pw) in [0.05, 0.95]
    # Note: children of ctx_rev (length d) in reversed order have length d+1 and start with ctx_rev!
    log_half = math.log(0.5)
    child_log_pw_sum: dict[bytes, float] = {}
    ctw_rows_by_depth: dict[int, int] = {}

    for d in range(ctw_max_depth, -1, -1):
        d_map = ctw_data[d]
        next_parent_sums: dict[bytes, float] = {}
        batch_ctw: list[tuple[Any, ...]] = []
        for ctx_rev, (rtot, ru, log_pe, rblob) in d_map.items():
            c_sum = child_log_pw_sum.get(ctx_rev)
            if c_sum is None:
                log_pw = log_pe
                beta = 1.0
            else:
                # Exact Willems CTW mixture log-marginal likelihood
                log_pw = _logaddexp(log_half + log_pe, log_half + c_sum)
                # Posterior weight of KT leaf estimator vs deeper subtree
                diff = (log_half + log_pe) - log_pw
                beta = math.exp(diff) if diff > -50.0 else 0.0
                # Clamp slightly away from 0/1 to retain smooth mixture calibration
                beta = max(0.02, min(0.98, beta))
            if d > 0:
                parent = ctx_rev[:-1]
                next_parent_sums[parent] = next_parent_sums.get(parent, 0.0) + log_pw
            batch_ctw.append((ctx_rev, d, rtot, ru, beta, log_pe, log_pw, rblob))
            if len(batch_ctw) >= 4096:
                conn.executemany(
                    "INSERT INTO ctw_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)", batch_ctw
                )
                batch_ctw.clear()
        if batch_ctw:
            conn.executemany(
                "INSERT INTO ctw_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)", batch_ctw
            )
            batch_ctw.clear()
        ctw_rows_by_depth[d] = len(d_map)
        ctw_data[d].clear()
        child_log_pw_sum = next_parent_sums

    meta_items = [
        ("heavy_threshold", str(heavy_threshold)),
        ("ctw_max_depth", str(ctw_max_depth)),
        ("n_bytes", str(n)),
    ]
    conn.executemany("INSERT INTO store_meta VALUES (?, ?)", meta_items)
    conn.commit()
    conn.close()

    dt = time.perf_counter() - t0
    return {
        "heavy_threshold": heavy_threshold,
        "ctw_max_depth": ctw_max_depth,
        "heavy_counts_by_depth": heavy_counts_by_depth,
        "ctw_nodes_by_depth": ctw_rows_by_depth,
        "total_ctw_nodes": sum(ctw_rows_by_depth.values()),
        "build_seconds": round(dt, 3),
        "heavy_ctx_sqlite_bytes": db_path.stat().st_size,
    }


class HeavyContextStore:
    """Read-only SQLite + bounded-LRU handle for heavy byte contexts and Bayesian CTW nodes (< 10 MB heap)."""

    def __init__(self, index_dir: Path) -> None:
        self.db_path = Path(index_dir) / "heavy_ctx.sqlite"
        self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        self._conn.execute("PRAGMA mmap_size = 67108864")
        self._conn.execute("PRAGMA cache_size = -16384")
        meta = dict(self._conn.execute("SELECT k, v FROM store_meta").fetchall())
        self.heavy_threshold: int = int(meta.get("heavy_threshold", "128"))
        self.ctw_max_depth: int = int(meta.get("ctw_max_depth", "6"))
        # Preload compact raw blobs (NOT decoded dicts!) for depth 0..3 heavy & CTW nodes (< 14 MB heap total!)
        self._hot_raw_blobs: dict[bytes, tuple[int, int, bytes]] = {}
        for ctx_rev, rtot, ru, rblob in self._conn.execute(
            "SELECT ctx_rev, raw_tot, raw_distinct, raw_blob FROM heavy_ctx WHERE length(ctx_rev) <= 3"
        ):
            self._hot_raw_blobs[bytes(ctx_rev)] = (int(rtot), int(ru), bytes(rblob))

        self._hot_ctw_blobs: dict[bytes, tuple[int, int, float, bytes]] = {}
        for ctx_rev, rtot, ru, beta, rblob in self._conn.execute(
            "SELECT ctx_rev, raw_tot, raw_distinct, beta, raw_blob FROM ctw_nodes WHERE depth <= 3"
        ):
            self._hot_ctw_blobs[bytes(ctx_rev)] = (int(rtot), int(ru), float(beta), bytes(rblob))

        self._closed: bool = False

    @lru_cache(maxsize=32768)
    def get_heavy_raw(self, ctx_rev: bytes) -> tuple[dict[int, int], int, int] | None:
        """Return ``(raw_counts, raw_tot, raw_distinct)`` if ``ctx_rev`` is in ``heavy_ctx``."""
        hot = self._hot_raw_blobs.get(ctx_rev)
        if hot is not None:
            return (decode_byte_counts(hot[2]), hot[0], hot[1])
        row = self._conn.execute(
            "SELECT raw_tot, raw_distinct, raw_blob FROM heavy_ctx WHERE ctx_rev=?",
            (ctx_rev,),
        ).fetchone()
        if row is None:
            return None
        return (decode_byte_counts(row[2]), int(row[0]), int(row[1]))

    @lru_cache(maxsize=32768)
    def get_heavy_raw_blob(self, ctx_rev: bytes) -> tuple[int, int, bytes] | None:
        """Return compact ``(raw_tot, raw_distinct, raw_blob)`` without dict allocation."""
        hot = self._hot_raw_blobs.get(ctx_rev)
        if hot is not None:
            return hot
        row = self._conn.execute(
            "SELECT raw_tot, raw_distinct, raw_blob FROM heavy_ctx WHERE ctx_rev=?",
            (ctx_rev,),
        ).fetchone()
        if row is None:
            return None
        return (int(row[0]), int(row[1]), bytes(row[2]))

    @lru_cache(maxsize=16384)
    def get_heavy_kn(self, ctx_rev: bytes) -> tuple[dict[int, int], int, int] | None:
        """Return ``(kn_cont_counts, kn_tot, kn_distinct)`` if ``ctx_rev`` has precomputed KN table."""
        row = self._conn.execute(
            "SELECT kn_tot, kn_distinct, kn_blob FROM heavy_ctx WHERE ctx_rev=?",
            (ctx_rev,),
        ).fetchone()
        if row is None or not row[2]:
            return None
        return (decode_byte_counts(row[2]), int(row[0]), int(row[1]))

    @lru_cache(maxsize=32768)
    def get_ctw_node_blob(self, ctx_rev: bytes) -> tuple[int, int, float, bytes] | None:
        """Return compact ``(raw_tot, raw_distinct, beta, raw_blob)`` for zero-dict CTW point lookups."""
        hot = self._hot_ctw_blobs.get(ctx_rev)
        if hot is not None:
            return hot
        row = self._conn.execute(
            "SELECT raw_tot, raw_distinct, beta, raw_blob FROM ctw_nodes WHERE ctx_rev=?",
            (ctx_rev,),
        ).fetchone()
        if row is None:
            return None
        return (int(row[0]), int(row[1]), float(row[2]), bytes(row[3]))

    @lru_cache(maxsize=32768)
    def get_ctw_node(self, ctx_rev: bytes) -> tuple[dict[int, int], int, int, float] | None:
        """Return ``(raw_counts, raw_tot, raw_distinct, beta)`` for a Bayesian CTW node."""
        blob_row = self.get_ctw_node_blob(ctx_rev)
        if blob_row is None:
            return None
        return (decode_byte_counts(blob_row[3]), blob_row[0], blob_row[1], blob_row[2])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._hot_raw_blobs.clear()
        self._hot_ctw_blobs.clear()
        self.get_heavy_raw.cache_clear()
        self.get_heavy_raw_blob.cache_clear()
        self.get_heavy_kn.cache_clear()
        self.get_ctw_node_blob.cache_clear()
        self.get_ctw_node.cache_clear()
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> HeavyContextStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
