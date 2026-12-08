"""Core immutable data contracts, pinned ARC-AGI-1 dataset loader, and offline smoke suite.

Pure Python 3.11+ stdlib only. Zero hardcoded ARC task IDs or task-specific logic.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
import zipfile

Grid = tuple[tuple[int, ...], ...]

ARC_AGI_REPO_URL = "https://github.com/fchollet/ARC-AGI"
ARC_AGI_LICENSE = "Apache-2.0"

ARC_AGI_PINNED_CHECKSUMS: dict[str, str] = {
    "archive_zip_sha256": "41d34778e944fe3a6e8192a6b3777d0c78818839b4fb6db98526f129781b2c58",
    "training_manifest_sha256": "9f8b926460cc4b0e44f9811fdd5a76604e39c5c7e20bef16d0aa0253ab7678f1",
    "evaluation_manifest_sha256": "56b4cda413975206b9ef63feedf8727ab5d39031076b6e3aa548c2ddf9486e9f",
}


def to_grid(raw: Sequence[Sequence[int]]) -> Grid:
    """Convert any nested integer sequence into a canonical immutable Grid."""
    if isinstance(raw, tuple) and raw and isinstance(raw[0], tuple):
        return raw  # type: ignore[return-value]
    return tuple(tuple(row) for row in raw)


def grid_shape(grid: Grid) -> tuple[int, int]:
    """Return (height, width) of a Grid."""
    if not grid:
        return (0, 0)
    return (len(grid), len(grid[0]))


def is_valid_grid(grid: Any) -> bool:
    """Verify ARC grid invariants: non-empty rectangular 1..30 x 1..30 with colors in 0..9."""
    if not isinstance(grid, (tuple, list)) or not grid:
        return False
    h = len(grid)
    if h < 1 or h > 30:
        return False
    first = grid[0]
    if not isinstance(first, (tuple, list)) or not first:
        return False
    w = len(first)
    if w < 1 or w > 30:
        return False
    for row in grid:
        if not isinstance(row, (tuple, list)) or len(row) != w:
            return False
        for c in row:
            if not isinstance(c, int) or isinstance(c, bool) or c < 0 or c > 9:
                return False
    return True


def grid_key(grid: Grid) -> bytes:
    """Compact bijective bytes key for fast O(HW) observational-equivalence hashing."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    buf = bytearray(2 + h * w)
    buf[0] = h
    buf[1] = w
    idx = 2
    for row in grid:
        for c in row:
            buf[idx] = c & 0xFF
            idx += 1
    return bytes(buf)


def pixel_accuracy(pred: Grid, target: Grid) -> float:
    """Fraction of matching pixels; 0.0 if dimensions mismatch."""
    if grid_shape(pred) != grid_shape(target):
        return 0.0
    h, w = grid_shape(target)
    total = h * w
    if total == 0:
        return 1.0
    matches = 0
    for r in range(h):
        pr = pred[r]
        tr = target[r]
        for c in range(w):
            if pr[c] == tr[c]:
                matches += 1
    return matches / total


@dataclass(frozen=True)
class ArcPair:
    input: Grid
    output: Grid | None


@dataclass(frozen=True)
class ArcTask:
    task_id: str
    split: str
    train: tuple[ArcPair, ...]
    test: tuple[ArcPair, ...]


@dataclass(frozen=True)
class DatasetProvenance:
    source_url: str
    license_name: str
    license_verified: bool
    archive_sha256: str
    training_manifest_sha256: str
    evaluation_manifest_sha256: str
    training_count: int
    evaluation_count: int
    checksums_verified: bool


@dataclass(frozen=True)
class TaskPrediction:
    task_id: str
    attempt_1: tuple[Grid | None, ...]
    attempt_2: tuple[Grid | None, ...]
    program_1_repr: str
    program_2_repr: str
    program_1_mdl: int
    program_2_mdl: int
    train_exact_1: bool
    train_exact_2: bool
    pass_at_1: bool
    pass_at_2: bool
    pair_acc_at_1: float
    pair_acc_at_2: float
    evals_used: int
    eclasses_merged: int
    used_macro: bool
    elapsed_ms: float


def compute_split_manifest_sha256(split_dir: Path) -> tuple[int, str]:
    """Deterministic SHA-256 manifest over sorted JSON task files in a split directory."""
    h = hashlib.sha256()
    files = sorted(split_dir.glob("*.json"))
    for path in files:
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\n")
    return len(files), h.hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_split(split_dir: Path, split_name: str) -> list[ArcTask]:
    tasks: list[ArcTask] = []
    for path in sorted(split_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        train_pairs = tuple(
            ArcPair(input=to_grid(p["input"]), output=to_grid(p["output"]))
            for p in raw["train"]
        )
        test_pairs = tuple(
            ArcPair(
                input=to_grid(p["input"]),
                output=to_grid(p["output"]) if "output" in p and p["output"] is not None else None,
            )
            for p in raw["test"]
        )
        tasks.append(
            ArcTask(
                task_id=path.stem,
                split=split_name,
                train=train_pairs,
                test=test_pairs,
            )
        )
    return tasks


def load_arc_agi_dataset(
    cache_dir: Path,
    *,
    verify_checksums: bool = True,
) -> tuple[list[ArcTask], list[ArcTask], DatasetProvenance]:
    """Load real ARC-AGI-1 training (400) & evaluation (400) splits with SHA-256 & Apache-2.0 verification."""
    zip_path = cache_dir / "ARC-AGI-master.zip"
    root = cache_dir / "ARC-AGI-master"

    if not root.is_dir():
        if not zip_path.is_file():
            raise FileNotFoundError(
                f"ARC-AGI-1 archive not found at {zip_path}. Download from {ARC_AGI_REPO_URL} first."
            )
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(cache_dir)

    archive_sha = _sha256_file(zip_path) if zip_path.is_file() else ""
    lic_path = root / "LICENSE"
    lic_ok = False
    if lic_path.is_file():
        lic_txt = lic_path.read_text(encoding="utf-8")
        lic_ok = ("Apache License" in lic_txt) and ("Version 2.0" in lic_txt)

    train_dir = root / "data" / "training"
    eval_dir = root / "data" / "evaluation"
    n_train, train_sha = compute_split_manifest_sha256(train_dir)
    n_eval, eval_sha = compute_split_manifest_sha256(eval_dir)

    checksums_ok = (
        lic_ok
        and n_train == 400
        and n_eval == 400
        and train_sha == ARC_AGI_PINNED_CHECKSUMS["training_manifest_sha256"]
        and eval_sha == ARC_AGI_PINNED_CHECKSUMS["evaluation_manifest_sha256"]
        and (not archive_sha or archive_sha == ARC_AGI_PINNED_CHECKSUMS["archive_zip_sha256"])
    )
    if verify_checksums and not checksums_ok:
        raise ValueError(
            "ARC-AGI-1 dataset integrity check failed: "
            f"lic_ok={lic_ok}, n_train={n_train}, n_eval={n_eval}, "
            f"train_sha={train_sha}, eval_sha={eval_sha}, archive_sha={archive_sha}"
        )

    prov = DatasetProvenance(
        source_url=ARC_AGI_REPO_URL,
        license_name=ARC_AGI_LICENSE,
        license_verified=lic_ok,
        archive_sha256=archive_sha,
        training_manifest_sha256=train_sha,
        evaluation_manifest_sha256=eval_sha,
        training_count=n_train,
        evaluation_count=n_eval,
        checksums_verified=checksums_ok,
    )
    return _load_split(train_dir, "training"), _load_split(eval_dir, "evaluation"), prov


# ---------------------------------------------------------------------------
# Deterministic Synthetic Offline-Smoke ARC Suite (zero external cache needed)
# ---------------------------------------------------------------------------


def _rot90(g: Grid) -> Grid:
    h, w = grid_shape(g)
    return tuple(tuple(g[h - 1 - r][c] for r in range(h)) for c in range(w))


def _flip_h(g: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in g)


def _crop_nz(g: Grid) -> Grid:
    h, w = grid_shape(g)
    pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]
    if not pts:
        return g
    r0 = min(r for r, _ in pts)
    r1 = max(r for r, _ in pts)
    c0 = min(c for _, c in pts)
    c1 = max(c for _, c in pts)
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def _upscale2(g: Grid) -> Grid:
    out: list[tuple[int, ...]] = []
    for row in g:
        r2 = tuple(c for c in row for _ in range(2))
        out.append(r2)
        out.append(r2)
    return tuple(out)


def _recolor(g: Grid, mapping: dict[int, int]) -> Grid:
    return tuple(tuple(mapping.get(c, c) for c in row) for row in g)


def _grav_down(g: Grid) -> Grid:
    h, w = grid_shape(g)
    cols: list[list[int]] = []
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        cols.append([0] * (h - len(nz)) + nz)
    return tuple(tuple(cols[c][r] for c in range(w)) for r in range(h))


def _overlay_h(g: Grid) -> Grid:
    fh = _flip_h(g)
    h, w = grid_shape(g)
    return tuple(
        tuple(g[r][c] if g[r][c] != 0 else fh[r][c] for c in range(w))
        for r in range(h)
    )


def _panel_xor(g: Grid, sep_col: int, out_color: int) -> Grid:
    h = len(g)
    left = [row[:sep_col] for row in g]
    right = [row[sep_col + 1 :] for row in g]
    pw = len(left[0])
    return tuple(
        tuple(
            out_color if ((left[r][c] != 0) ^ (right[r][c] != 0)) else 0
            for c in range(pw)
        )
        for r in range(h)
    )


def build_offline_smoke_dataset() -> tuple[list[ArcTask], list[ArcTask]]:
    """Deterministic synthetic ARC-like suite testing Wake-Sleep transfer & ablations offline."""
    train_tasks: list[ArcTask] = []
    eval_tasks: list[ArcTask] = []

    # Shared compositional family 1: crop_nz -> rot90 -> flip_h (3-step pipeline for Wake-Sleep)
    for idx in range(4):
        c1, c2 = (idx % 4) + 1, ((idx + 1) % 4) + 5
        pairs: list[ArcPair] = []
        for s in range(3):
            g_in = to_grid([
                [0, 0, 0, 0, 0],
                [0, c1, c2 if s % 2 == 0 else 0, 0, 0],
                [0, c1, c1, c2, 0],
                [0, 0, c2, 0, 0],
                [0, 0, 0, 0, 0],
            ])
            g_out = _flip_h(_rot90(_crop_nz(g_in)))
            pairs.append(ArcPair(g_in, g_out))
        task = ArcTask(f"smoke_train_crop_rot_flip_{idx}", "training", tuple(pairs[:2]), tuple(pairs[2:]))
        train_tasks.append(task)

    # Shared compositional family 2: crop_nz -> upscale_2
    for idx in range(3):
        c1, c2 = idx + 2, idx + 4
        pairs = []
        for s in range(3):
            g_in = to_grid([
                [0, 0, 0, 0],
                [0, c1, c2 if s != 1 else c1, 0],
                [0, 0, c1, 0],
                [0, 0, 0, 0],
            ])
            g_out = _upscale2(_crop_nz(g_in))
            pairs.append(ArcPair(g_in, g_out))
        train_tasks.append(ArcTask(f"smoke_train_crop_up2_{idx}", "training", tuple(pairs[:2]), tuple(pairs[2:])))

    # Shared compositional family 3: separator panel XOR + ITL recolor
    for idx in range(3):
        out_c = 6 + idx
        pairs = []
        for s in range(3):
            g_in = to_grid([
                [1 if s != 0 else 0, 1, 0, 5, 1, 0, 1],
                [0, 1, 1, 5, 0, 1, 0],
                [1, 0, 1 if s == 2 else 0, 5, 1, 1, 0],
            ])
            g_out = _panel_xor(g_in, 3, out_c)
            pairs.append(ArcPair(g_in, g_out))
        train_tasks.append(ArcTask(f"smoke_train_panel_xor_{idx}", "training", tuple(pairs[:2]), tuple(pairs[2:])))

    # Shared compositional family 4: gravity_down -> flip_h -> recolor
    for idx in range(2):
        pairs = []
        for s in range(3):
            g_in = to_grid([
                [2, 0, 3 if s == 0 else 0, 0],
                [0, 2, 0, 3],
                [0, 0, 2, 0],
                [0, 0, 0, 0],
            ])
            g_out = _recolor(_flip_h(_grav_down(g_in)), {2: 4, 3: 8})
            pairs.append(ArcPair(g_in, g_out))
        train_tasks.append(ArcTask(f"smoke_train_grav_flip_rec_{idx}", "training", tuple(pairs[:2]), tuple(pairs[2:])))

    # Held-out offline evaluation tasks (unseen shapes/colors testing zero-shot transfer!)
    # 1. crop_nz -> rot90 -> flip_h (3-step, directly accelerated by Wake-Sleep macro!)
    ev1_pairs = [
        ArcPair(
            to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 0, 7, 3, 0, 0],
                [0, 0, 7, 7, 3, 0],
                [0, 0, 0, 7, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]),
            _flip_h(_rot90(_crop_nz(to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 0, 7, 3, 0, 0],
                [0, 0, 7, 7, 3, 0],
                [0, 0, 0, 7, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ])))),
        ),
        ArcPair(
            to_grid([
                [0, 0, 0, 0, 0],
                [0, 7, 0, 3, 0],
                [0, 7, 3, 3, 0],
                [0, 0, 0, 0, 0],
            ]),
            _flip_h(_rot90(_crop_nz(to_grid([
                [0, 0, 0, 0, 0],
                [0, 7, 0, 3, 0],
                [0, 7, 3, 3, 0],
                [0, 0, 0, 0, 0],
            ])))),
        ),
        ArcPair(
            to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 3, 7, 7, 0, 0],
                [0, 0, 3, 7, 0, 0],
                [0, 0, 0, 3, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]),
            _flip_h(_rot90(_crop_nz(to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 3, 7, 7, 0, 0],
                [0, 0, 3, 7, 0, 0],
                [0, 0, 0, 3, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ])))),
        ),
    ]
    eval_tasks.append(ArcTask("smoke_eval_01_crop_rot_flip", "evaluation", tuple(ev1_pairs[:2]), tuple(ev1_pairs[2:])))

    # 2. crop_nz -> upscale_2
    ev2_inputs = [
        to_grid([[0, 0, 0, 0], [0, 8, 2, 0], [0, 2, 0, 0], [0, 0, 0, 0]]),
        to_grid([[0, 0, 0, 0], [0, 2, 8, 0], [0, 8, 8, 0], [0, 0, 0, 0]]),
        to_grid([[0, 0, 0, 0, 0], [0, 8, 0, 2, 0], [0, 2, 8, 2, 0], [0, 0, 0, 0, 0]]),
    ]
    eval_tasks.append(
        ArcTask(
            "smoke_eval_02_crop_up2",
            "evaluation",
            tuple(ArcPair(g, _upscale2(_crop_nz(g))) for g in ev2_inputs[:2]),
            (ArcPair(ev2_inputs[2], _upscale2(_crop_nz(ev2_inputs[2]))),),
        )
    )

    # 3. Panel XOR + ITL recolor
    ev3_inputs = [
        to_grid([[3, 0, 3, 4, 3, 3, 0], [0, 3, 0, 4, 0, 3, 3], [3, 3, 0, 4, 0, 0, 3]]),
        to_grid([[0, 3, 3, 4, 3, 0, 3], [3, 0, 0, 4, 3, 3, 0], [0, 0, 3, 4, 3, 0, 3]]),
        to_grid([[3, 3, 0, 4, 0, 3, 0], [3, 0, 3, 4, 3, 0, 0], [0, 3, 3, 4, 0, 3, 3]]),
    ]
    eval_tasks.append(
        ArcTask(
            "smoke_eval_03_panel_xor",
            "evaluation",
            tuple(ArcPair(g, _panel_xor(g, 3, 9)) for g in ev3_inputs[:2]),
            (ArcPair(ev3_inputs[2], _panel_xor(ev3_inputs[2], 3, 9)),),
        )
    )

    # 4. Symmetry overlay H
    ev4_inputs = [
        to_grid([[1, 0, 0, 0], [0, 2, 0, 0], [3, 0, 0, 0]]),
        to_grid([[0, 4, 0, 0], [5, 0, 0, 0], [0, 0, 6, 0]]),
        to_grid([[7, 0, 0, 0, 0], [0, 8, 0, 0, 0], [0, 0, 9, 0, 0]]),
    ]
    eval_tasks.append(
        ArcTask(
            "smoke_eval_04_mirror_overlay_h",
            "evaluation",
            tuple(ArcPair(g, _overlay_h(g)) for g in ev4_inputs[:2]),
            (ArcPair(ev4_inputs[2], _overlay_h(ev4_inputs[2])),),
        )
    )

    # 5. Gravity down + flip_h + ITL recolor
    ev5_inputs = [
        to_grid([[1, 0, 2, 0], [0, 1, 0, 2], [2, 0, 0, 0], [0, 0, 0, 0]]),
        to_grid([[0, 2, 0, 1], [1, 0, 2, 0], [0, 0, 1, 0], [0, 0, 0, 0]]),
        to_grid([[2, 1, 0, 0], [0, 0, 1, 2], [1, 0, 0, 0], [0, 0, 0, 0]]),
    ]
    eval_tasks.append(
        ArcTask(
            "smoke_eval_05_grav_flip_recolor",
            "evaluation",
            tuple(ArcPair(g, _recolor(_flip_h(_grav_down(g)), {1: 6, 2: 7})) for g in ev5_inputs[:2]),
            (ArcPair(ev5_inputs[2], _recolor(_flip_h(_grav_down(ev5_inputs[2])), {1: 6, 2: 7})),),
        )
    )

    # 6. Enclosed hole fill with ITL constant color
    ev6_pairs = [
        ArcPair(
            to_grid([
                [0, 0, 0, 0, 0],
                [0, 2, 2, 2, 0],
                [0, 2, 0, 2, 0],
                [0, 2, 2, 2, 0],
                [0, 0, 0, 0, 0],
            ]),
            to_grid([
                [0, 0, 0, 0, 0],
                [0, 2, 2, 2, 0],
                [0, 2, 5, 2, 0],
                [0, 2, 2, 2, 0],
                [0, 0, 0, 0, 0],
            ]),
        ),
        ArcPair(
            to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 3, 3, 3, 3, 0],
                [0, 3, 0, 0, 3, 0],
                [0, 3, 3, 3, 3, 0],
                [0, 0, 0, 0, 0, 0],
            ]),
            to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 3, 3, 3, 3, 0],
                [0, 3, 5, 5, 3, 0],
                [0, 3, 3, 3, 3, 0],
                [0, 0, 0, 0, 0, 0],
            ]),
        ),
        ArcPair(
            to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 4, 4, 4, 4, 0],
                [0, 4, 0, 0, 4, 0],
                [0, 4, 0, 0, 4, 0],
                [0, 4, 4, 4, 4, 0],
                [0, 0, 0, 0, 0, 0],
            ]),
            to_grid([
                [0, 0, 0, 0, 0, 0],
                [0, 4, 4, 4, 4, 0],
                [0, 4, 5, 5, 4, 0],
                [0, 4, 5, 5, 4, 0],
                [0, 4, 4, 4, 4, 0],
                [0, 0, 0, 0, 0, 0],
            ]),
        ),
    ]
    eval_tasks.append(ArcTask("smoke_eval_06_fill_holes", "evaluation", tuple(ev6_pairs[:2]), tuple(ev6_pairs[2:])))

    return train_tasks, eval_tasks
