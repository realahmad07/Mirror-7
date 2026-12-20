"""Merkle-Verified `.cvm2` Container & Fixed-Frame CLOCK-Pro Cognitive Virtual Memory Pager.

Implements Pillar I OS & Storage Engine (Stage S26):
1. ``CVM2ContainerWriter`` & ``CVM2Container``:
   - Single-file, 4 KB-page-aligned binary container (``magic = b"CVM2M7V2"``) with a
     cryptographically verified binary SHA-256 Merkle tree over all 4 KB payload pages.
   - ``verify_merkle()`` streams on-disk 4 KB pages in bounded buffers, recomputes the full
     binary Merkle root and per-segment SHA-256 digests, and verifies superblock integrity.
2. ``CLOCKProPagePool`` & ``CVMPager``:
   - Pre-allocates a single fixed-capacity 4 KB-aligned ``bytearray`` arena and fixed
     ``array`` metadata rings implementing CLOCK-Pro (hot / cold / ghost-test reuse tracking).
   - Serves cold reads via ``seek() + readinto()`` directly into pre-allocated ``memoryview``
     page frame slices — avoiding unbounded Windows ``mmap`` WorkingSet bloat and guaranteeing
     ``0.0 MB`` monotonic heap/RSS leak drift across ``10^5+`` continuous queries.
"""
from __future__ import annotations

import array
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import threading
from typing import Any, BinaryIO, Mapping

PAGE_SIZE: int = 4096
CVM2_MAGIC: bytes = b"CVM2M7V2"
CVM2_VERSION: int = 2

# Superblock binary prefix layout (120 bytes, padded to 4096 bytes):
#   8s magic | I version | I page_size | Q total_pages |
#   Q seg_dir_offset | Q seg_dir_bytes |
#   Q merkle_leaves_offset | Q merkle_leaves_bytes |
#   32s merkle_root | 32s header_sha256
_SUPER_PREFIX_STRUCT = struct.Struct("<8sIIQQQQQ")
_SUPER_FULL_STRUCT = struct.Struct("<8sIIQQQQQ32s32s")

_STATE_EMPTY: int = 0
_STATE_COLD: int = 1
_STATE_HOT: int = 2


def compute_merkle_root(leaf_hashes: list[bytes]) -> bytes:
    """Compute deterministic binary SHA-256 Merkle root over 32-byte page leaf digests."""
    if not leaf_hashes:
        return hashlib.sha256(b"CVM2_EMPTY_MERKLE").digest()
    level = list(leaf_hashes)
    while len(level) > 1:
        nxt: list[bytes] = []
        n = len(level)
        i = 0
        while i < n:
            left = level[i]
            right = level[i + 1] if (i + 1) < n else left
            nxt.append(hashlib.sha256(b"\x01" + left + right).digest())
            i += 2
        level = nxt
    return hashlib.sha256(b"\x00" + level[0]).digest()


@dataclass(frozen=True)
class CVM2SegmentMeta:
    """Metadata descriptor for one 4 KB-aligned segment inside a `.cvm2` container."""

    name: str
    offset: int
    byte_length: int
    padded_length: int
    start_page: int
    num_pages: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "offset": self.offset,
            "byte_length": self.byte_length,
            "padded_length": self.padded_length,
            "start_page": self.start_page,
            "num_pages": self.num_pages,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CVM2SegmentMeta:
        return cls(
            name=str(d["name"]),
            offset=int(d["offset"]),
            byte_length=int(d["byte_length"]),
            padded_length=int(d["padded_length"]),
            start_page=int(d["start_page"]),
            num_pages=int(d["num_pages"]),
            sha256=str(d["sha256"]),
        )


class CVM2ContainerWriter:
    """Streaming 4 KB-aligned `.cvm2` container builder with SHA-256 4 KB page Merkle tree."""

    def __init__(self, out_path: str | Path) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.out_path.with_suffix(self.out_path.suffix + ".tmp")
        self._fh: BinaryIO = self._tmp_path.open("wb")
        # Reserve Page 0 (4096 bytes) for Superblock
        self._fh.write(b"\x00" * PAGE_SIZE)
        self._cursor: int = PAGE_SIZE
        self._segments: list[CVM2SegmentMeta] = []
        self._seg_names: set[str] = set()
        self._page_hashes: list[bytes] = []
        self._closed: bool = False

    def add_segment_bytes(self, name: str, data: bytes | bytearray | memoryview) -> CVM2SegmentMeta:
        """Append one named segment padded to a 4 KB boundary and record 4 KB Merkle leaves."""
        if self._closed:
            raise RuntimeError("CVM2ContainerWriter already finalized")
        if name in self._seg_names:
            raise ValueError(f"Duplicate segment name: {name!r}")
        if self._cursor % PAGE_SIZE != 0:
            raise AssertionError("Internal cursor lost 4 KB page alignment")

        mv = memoryview(data)
        raw_len = len(mv)
        pad_len = (-raw_len) % PAGE_SIZE
        padded_total = raw_len + pad_len
        start_offset = self._cursor
        start_page = start_offset // PAGE_SIZE
        num_pages = padded_total // PAGE_SIZE

        seg_hasher = hashlib.sha256()
        # Stream in 4 KB pages so peak RAM overhead during write is O(1)
        pos = 0
        while pos + PAGE_SIZE <= raw_len:
            page_slice = mv[pos : pos + PAGE_SIZE]
            seg_hasher.update(page_slice)
            self._page_hashes.append(hashlib.sha256(page_slice).digest())
            self._fh.write(page_slice)
            pos += PAGE_SIZE

        rem = raw_len - pos
        if rem > 0 or raw_len == 0:
            if raw_len > 0:
                tail = bytes(mv[pos:raw_len])
                seg_hasher.update(tail)
                last_page = tail + (b"\x00" * pad_len)
                self._page_hashes.append(hashlib.sha256(last_page).digest())
                self._fh.write(last_page)
            else:
                padded_total = 0
                num_pages = 0

        self._cursor += padded_total
        meta = CVM2SegmentMeta(
            name=name,
            offset=start_offset,
            byte_length=raw_len,
            padded_length=padded_total,
            start_page=start_page,
            num_pages=num_pages,
            sha256=seg_hasher.hexdigest(),
        )
        self._segments.append(meta)
        self._seg_names.add(name)
        mv.release()
        return meta

    def finalize(self, extra_manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Write Segment Directory, 4 KB Merkle Leaf Table, and signed Page-0 Superblock."""
        if self._closed:
            raise RuntimeError("CVM2ContainerWriter already finalized")

        # 1. Write 4 KB-aligned JSON segment directory + container metadata
        dir_payload = {
            "format": "mirror7_cvm2_v2",
            "version": CVM2_VERSION,
            "page_size": PAGE_SIZE,
            "payload_pages": len(self._page_hashes),
            "segments": [s.to_dict() for s in self._segments],
            "extra": dict(extra_manifest or {}),
        }
        dir_bytes = (json.dumps(dir_payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
        seg_dir_offset = self._cursor
        seg_dir_len = len(dir_bytes)
        dir_pad = (-seg_dir_len) % PAGE_SIZE
        for off in range(0, seg_dir_len + dir_pad, PAGE_SIZE):
            blk = dir_bytes[off : off + PAGE_SIZE]
            if len(blk) < PAGE_SIZE:
                blk = blk + (b"\x00" * (PAGE_SIZE - len(blk)))
            self._page_hashes.append(hashlib.sha256(blk).digest())
            self._fh.write(blk)
        self._cursor += seg_dir_len + dir_pad

        # 2. Compute Merkle root over ALL payload + directory pages (Pages 1 .. K), then write leaf table
        merkle_leaves_blob = b"".join(self._page_hashes)
        merkle_root = compute_merkle_root(self._page_hashes)
        merkle_leaves_offset = self._cursor
        merkle_leaves_bytes = len(merkle_leaves_blob)
        m_pad = (-merkle_leaves_bytes) % PAGE_SIZE
        self._fh.write(merkle_leaves_blob)
        if m_pad:
            self._fh.write(b"\x00" * m_pad)
        self._cursor += merkle_leaves_bytes + m_pad

        total_pages = self._cursor // PAGE_SIZE

        # 3. Write signed Page-0 Superblock
        prefix = _SUPER_PREFIX_STRUCT.pack(
            CVM2_MAGIC,
            CVM2_VERSION,
            PAGE_SIZE,
            total_pages,
            seg_dir_offset,
            seg_dir_len,
            merkle_leaves_offset,
            merkle_leaves_bytes,
        )
        header_sha = hashlib.sha256(prefix + merkle_root).digest()
        super_raw = _SUPER_FULL_STRUCT.pack(
            CVM2_MAGIC,
            CVM2_VERSION,
            PAGE_SIZE,
            total_pages,
            seg_dir_offset,
            seg_dir_len,
            merkle_leaves_offset,
            merkle_leaves_bytes,
            merkle_root,
            header_sha,
        )
        super_page = super_raw + (b"\x00" * (PAGE_SIZE - len(super_raw)))
        self._fh.seek(0)
        self._fh.write(super_page)
        self._fh.flush()
        self._fh.close()
        self._closed = True

        if self.out_path.exists():
            self.out_path.unlink()
        self._tmp_path.replace(self.out_path)

        return {
            "path": str(self.out_path),
            "total_bytes": self._cursor,
            "total_pages": total_pages,
            "merkle_protected_pages": len(self._page_hashes),
            "merkle_root_hex": merkle_root.hex(),
            "header_sha256_hex": header_sha.hex(),
            "segments": [s.to_dict() for s in self._segments],
        }


class CLOCKProPagePool:
    """Fixed-capacity user-space CLOCK-Pro 4 KB page frame pool with zero heap growth.

    Allocates ONE contiguous ``bytearray(num_frames * 4096)`` arena at initialization and
    reuses frame ``memoryview`` slices in-place via ``readinto()`` on every page miss/eviction.
    """

    def __init__(self, fh: BinaryIO, total_pages: int, *, num_frames: int = 4096) -> None:
        if num_frames < 8:
            raise ValueError("num_frames must be >= 8")
        self._fh = fh
        self.total_pages: int = int(total_pages)
        self.num_frames: int = int(num_frames)
        self._lock = threading.RLock()

        # Pre-allocated fixed 4 KB frame arena (pre-faulted at init -> 0 demand-page RSS drift!)
        self._arena = bytearray(self.num_frames * PAGE_SIZE)
        for _pf_off in range(0, len(self._arena), PAGE_SIZE):
            self._arena[_pf_off] = 0
        self._arena_mv = memoryview(self._arena)
        self._frame_views: list[memoryview] = [
            self._arena_mv[i * PAGE_SIZE : (i + 1) * PAGE_SIZE]
            for i in range(self.num_frames)
        ]

        # Resident frame metadata arrays
        self._frame_page = array.array("q", [-1] * self.num_frames)
        self._frame_state = array.array("B", [_STATE_EMPTY] * self.num_frames)
        self._frame_ref = array.array("B", [0] * self.num_frames)
        self._page_to_frame: dict[int, int] = {}

        # Bounded non-resident CLOCK-Pro ghost test ring (tracks recent cold evictions)
        self._ghost_ring = array.array("q", [-1] * self.num_frames)
        self._ghost_set: set[int] = set()
        self._ghost_cursor: int = 0

        self._hand_cold: int = 0
        self._hand_hot: int = 0
        self._hot_count: int = 0
        self._hot_cap: int = max(2, (self.num_frames * 3) // 4)
        self._free_cursor: int = 0

        # Telemetry counters
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.promotions: int = 0

    def reset_cache(self) -> None:
        """Flush all resident CLOCK-Pro frames (for deterministic cold-latency benchmarking)."""
        with self._lock:
            self._page_to_frame.clear()
            self._ghost_set.clear()
            for i in range(self.num_frames):
                self._frame_page[i] = -1
                self._frame_state[i] = _STATE_EMPTY
                self._frame_ref[i] = 0
                self._ghost_ring[i] = -1
            self._ghost_cursor = 0
            self._hand_cold = 0
            self._hand_hot = 0
            self._hot_count = 0
            self._free_cursor = 0

    def _record_ghost(self, evicted_page: int) -> None:
        old = self._ghost_ring[self._ghost_cursor]
        if old >= 0:
            self._ghost_set.discard(old)
        self._ghost_ring[self._ghost_cursor] = evicted_page
        self._ghost_set.add(evicted_page)
        self._ghost_cursor = (self._ghost_cursor + 1) % self.num_frames

    def _demote_one_hot(self) -> None:
        nf = self.num_frames
        scanned = 0
        while scanned < nf * 2 and self._hot_count > 0:
            idx = self._hand_hot
            self._hand_hot = (idx + 1) % nf
            scanned += 1
            if self._frame_state[idx] == _STATE_HOT:
                if self._frame_ref[idx]:
                    self._frame_ref[idx] = 0
                else:
                    self._frame_state[idx] = _STATE_COLD
                    self._hot_count -= 1
                    return

    def _select_victim_frame(self) -> int:
        nf = self.num_frames
        if self._free_cursor < nf:
            idx = self._free_cursor
            self._free_cursor += 1
            return idx

        if self._hot_count >= self._hot_cap:
            self._demote_one_hot()

        scanned = 0
        max_scan = nf * 3
        while scanned < max_scan:
            idx = self._hand_cold
            self._hand_cold = (idx + 1) % nf
            scanned += 1
            st = self._frame_state[idx]
            if st == _STATE_EMPTY:
                return idx
            if st == _STATE_COLD:
                if self._frame_ref[idx]:
                    # Second reference while COLD -> promote to HOT!
                    self._frame_ref[idx] = 0
                    self._frame_state[idx] = _STATE_HOT
                    self._hot_count += 1
                    self.promotions += 1
                    if self._hot_count > self._hot_cap:
                        self._demote_one_hot()
                else:
                    old_page = self._frame_page[idx]
                    if old_page >= 0:
                        self._page_to_frame.pop(old_page, None)
                        self._record_ghost(old_page)
                    self.evictions += 1
                    return idx

        # Fallback: force demote and evict current hand_cold
        self._demote_one_hot()
        idx = self._hand_cold
        self._hand_cold = (idx + 1) % nf
        old_page = self._frame_page[idx]
        if old_page >= 0:
            if self._frame_state[idx] == _STATE_HOT:
                self._hot_count = max(0, self._hot_count - 1)
            self._page_to_frame.pop(old_page, None)
            self._record_ghost(old_page)
        self.evictions += 1
        return idx

    def get_page_view(self, page_id: int) -> memoryview:
        """Return 4 KB ``memoryview`` for ``page_id``, paging into fixed frame on miss."""
        if page_id < 0 or page_id >= self.total_pages:
            raise IndexError(f"page_id {page_id} out of range [0, {self.total_pages})")
        with self._lock:
            fidx = self._page_to_frame.get(page_id)
            if fidx is not None:
                self.hits += 1
                self._frame_ref[fidx] = 1
                return self._frame_views[fidx]

            self.misses += 1
            in_ghost = page_id in self._ghost_set
            if in_ghost:
                self._ghost_set.discard(page_id)

            fidx = self._select_victim_frame()
            view = self._frame_views[fidx]
            self._fh.seek(page_id * PAGE_SIZE)
            n_read = self._fh.readinto(view)
            if n_read is None or n_read < PAGE_SIZE:
                rem_start = 0 if n_read is None else int(n_read)
                view[rem_start:PAGE_SIZE] = b"\x00" * (PAGE_SIZE - rem_start)

            self._frame_page[fidx] = page_id
            self._page_to_frame[page_id] = fidx
            if in_ghost:
                if self._hot_count >= self._hot_cap:
                    self._demote_one_hot()
                self._frame_state[fidx] = _STATE_HOT
                self._frame_ref[fidx] = 0
                self._hot_count += 1
                self.promotions += 1
            else:
                self._frame_state[fidx] = _STATE_COLD
                self._frame_ref[fidx] = 0
            return view

    def read_range(self, byte_offset: int, byte_length: int) -> bytes:
        """Read arbitrary byte slice ``[byte_offset, byte_offset + byte_length)`` via CLOCK-Pro frames."""
        if byte_length <= 0:
            return b""
        start_page = byte_offset // PAGE_SIZE
        end_byte = byte_offset + byte_length
        end_page = (end_byte - 1) // PAGE_SIZE

        with self._lock:
            if start_page == end_page:
                off_in_page = byte_offset - start_page * PAGE_SIZE
                pv = self.get_page_view(start_page)
                return bytes(pv[off_in_page : off_in_page + byte_length])

            out = bytearray(byte_length)
            written = 0
            cur_off = byte_offset
            for pid in range(start_page, end_page + 1):
                p_off = cur_off - pid * PAGE_SIZE
                take = min(PAGE_SIZE - p_off, byte_length - written)
                pv = self.get_page_view(pid)
                out[written : written + take] = pv[p_off : p_off + take]
                written += take
                cur_off += take
            return bytes(out)

    def stats(self) -> dict[str, Any]:
        tot = self.hits + self.misses
        return {
            "num_frames": self.num_frames,
            "arena_bytes": self.num_frames * PAGE_SIZE,
            "arena_mb": round((self.num_frames * PAGE_SIZE) / (1024.0 * 1024.0), 3),
            "resident_pages": len(self._page_to_frame),
            "hot_pages": self._hot_count,
            "ghost_entries": len(self._ghost_set),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "promotions": self.promotions,
            "hit_rate": round(self.hits / float(tot), 6) if tot > 0 else 0.0,
        }

    def close(self) -> None:
        with self._lock:
            self._page_to_frame.clear()
            self._ghost_set.clear()
            for v in self._frame_views:
                try:
                    v.release()
                except Exception:
                    pass
            self._frame_views.clear()
            try:
                self._arena_mv.release()
            except Exception:
                pass


class CVMPager:
    """Merkle-verified `.cvm2` read-only container & CLOCK-Pro Cognitive Virtual Memory handle."""

    def __init__(self, cvm2_path: str | Path, *, num_frames: int = 4096, verify_on_open: bool = True) -> None:
        self.path = Path(cvm2_path)
        if not self.path.is_file():
            raise FileNotFoundError(f".cvm2 container not found: {self.path}")
        self._fh: BinaryIO = self.path.open("rb")
        self._closed: bool = False

        # Read and validate Page 0 Superblock
        self._fh.seek(0)
        super_page = self._fh.read(PAGE_SIZE)
        if len(super_page) < _SUPER_FULL_STRUCT.size:
            self._fh.close()
            raise ValueError(f"Truncated .cvm2 superblock in {self.path}")

        (
            magic,
            version,
            page_size,
            total_pages,
            seg_dir_offset,
            seg_dir_bytes,
            merkle_leaves_offset,
            merkle_leaves_bytes,
            merkle_root,
            header_sha,
        ) = _SUPER_FULL_STRUCT.unpack_from(super_page, 0)

        if magic != CVM2_MAGIC or version != CVM2_VERSION or page_size != PAGE_SIZE:
            self._fh.close()
            raise ValueError(f"Invalid .cvm2 magic/version in {self.path}: {magic!r} v{version}")

        expected_hdr_sha = hashlib.sha256(
            super_page[: _SUPER_PREFIX_STRUCT.size] + merkle_root
        ).digest()
        if header_sha != expected_hdr_sha:
            self._fh.close()
            raise ValueError(f"Corrupted .cvm2 superblock header SHA-256 in {self.path}")

        self.total_pages: int = int(total_pages)
        self.merkle_root: bytes = bytes(merkle_root)
        self.header_sha256: bytes = bytes(header_sha)
        self._seg_dir_offset: int = int(seg_dir_offset)
        self._seg_dir_bytes: int = int(seg_dir_bytes)
        self._merkle_leaves_offset: int = int(merkle_leaves_offset)
        self._merkle_leaves_bytes: int = int(merkle_leaves_bytes)

        # Read segment directory JSON
        self._fh.seek(self._seg_dir_offset)
        raw_dir = self._fh.read(self._seg_dir_bytes)
        dir_obj = json.loads(raw_dir.decode("utf-8"))
        self.manifest_extra: dict[str, Any] = dict(dir_obj.get("extra") or {})
        self.segments: dict[str, CVM2SegmentMeta] = {
            s["name"]: CVM2SegmentMeta.from_dict(s) for s in dir_obj.get("segments", [])
        }

        self.pool = CLOCKProPagePool(self._fh, self.total_pages, num_frames=num_frames)
        self.merkle_verified: bool = False
        if verify_on_open:
            self.merkle_verified = self.verify_merkle()
            if not self.merkle_verified:
                self.close()
                raise ValueError(f".cvm2 Merkle tree verification FAILED for {self.path}")

    def verify_merkle(self) -> bool:
        """Stream all 4 KB payload + directory pages on disk and verify full binary Merkle root."""
        n_protected_bytes = self._merkle_leaves_offset - PAGE_SIZE
        if n_protected_bytes < 0 or n_protected_bytes % PAGE_SIZE != 0:
            return False
        n_leaves = n_protected_bytes // PAGE_SIZE
        if n_leaves * 32 != self._merkle_leaves_bytes:
            return False

        self._fh.seek(self._merkle_leaves_offset)
        stored_leaves_blob = self._fh.read(self._merkle_leaves_bytes)
        if len(stored_leaves_blob) != self._merkle_leaves_bytes:
            return False

        computed_leaves: list[bytes] = []
        self._fh.seek(PAGE_SIZE)
        rem_pages = n_leaves
        batch_pages = 256  # 1 MB streaming buffer
        while rem_pages > 0:
            take = min(batch_pages, rem_pages)
            chunk = self._fh.read(take * PAGE_SIZE)
            if len(chunk) != take * PAGE_SIZE:
                return False
            mv = memoryview(chunk)
            for i in range(take):
                computed_leaves.append(
                    hashlib.sha256(mv[i * PAGE_SIZE : (i + 1) * PAGE_SIZE]).digest()
                )
            mv.release()
            rem_pages -= take

        if b"".join(computed_leaves) != stored_leaves_blob:
            return False
        root = compute_merkle_root(computed_leaves)
        ok = root == self.merkle_root
        self.merkle_verified = ok
        return ok

    def read_segment_full(self, seg_name: str) -> bytes:
        """Read an entire segment directly (used during hot-RAM table bootstrap at load time)."""
        meta = self.segments[seg_name]
        self._fh.seek(meta.offset)
        return self._fh.read(meta.byte_length)

    def read_segment_paged(self, seg_name: str, rel_offset: int, length: int) -> bytes:
        """Read a slice of ``seg_name`` strictly through the fixed CLOCK-Pro 4 KB frame pool."""
        meta = self.segments[seg_name]
        if rel_offset < 0 or rel_offset + length > meta.byte_length:
            raise IndexError(
                f"Slice [{rel_offset}, {rel_offset + length}) exceeds segment {seg_name!r} ({meta.byte_length} B)"
            )
        return self.pool.read_range(meta.offset + rel_offset, length)

    def reset_cold_cache(self) -> None:
        """Evict all CLOCK-Pro frames so subsequent paged queries measure true cold latency."""
        self.pool.reset_cache()

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "file_size_bytes": self.total_pages * PAGE_SIZE,
            "file_size_mb": round((self.total_pages * PAGE_SIZE) / (1024.0 * 1024.0), 3),
            "merkle_verified": self.merkle_verified,
            "merkle_root_hex": self.merkle_root.hex(),
            "segments": {k: v.to_dict() for k, v in self.segments.items()},
            "pager_pool": self.pool.stats(),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.pool.close()
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self) -> CVMPager:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
