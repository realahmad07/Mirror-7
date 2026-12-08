"""Streaming Low-RAM Compiler for Stage S16 Quotient Eventuality KB (`event_kb_v1.sqlite`).

Compiles license-verified, SHA-256-pinned open commonsense knowledge bases strictly inside
gitignored ``.external_eval_cache/s16_commonsense/``:
  1. ATOMIC-2020 (``CC-BY-4.0``, 1.18M non-None causal/social/physical if-then tuples)
  2. ConceptNet 5.7 English (``CC-BY-SA-4.0``, causal, property, affordance, antonym, synonym)
  3. Open English WordNet 2024 (``CC-BY-4.0``, synonym/antonym/cause edges, reused read-only)

Uses chunked SQLite staging + GROUP BY aggregation so peak Python ``tracemalloc`` stays
well below 256 MB while persisting exact 10,240-bit BSC hypervectors (via Mirror 7's
``QuotientEGraph`` + ``BitSlicedBundle10240``) for event-frame paraphrase retrieval.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import time
import urllib.request
import zipfile
from typing import Any, Iterable

from research.event_commonsense_s16.contracts import (
    DEFAULT_KB_SQLITE_PATH,
    DEFAULT_RAW_DIR,
    DEFAULT_S11_CACHE_DIR,
    DEFAULT_S16_CACHE_DIR,
    PINNED_S16_KBS,
    sha256_file_streaming,
)
from research.event_commonsense_s16.quotient_bsc import (
    QuotientEventCanonicalizer,
    STOPWORDS,
    canonical_stem,
    extract_event_tokens,
    extract_negation_scoped_tokens,
)

_CN_WEIGHT_RE = re.compile(r'"weight"\s*:\s*([0-9]+(?:\.[0-9]+)?)')

# ATOMIC-2020 relation routing:
# (channel_kind, base_weight, role_tag, frame_rel_group)
#   channel_kind:
#     "fwd": head -> tail (head causes/precedes/motivates tail)
#     "bwd": tail -> head (tail causes/precedes/motivates head; stored in fwd_w as tail->head)
#     "hinder": head <-> tail opposition / prevention
#     "prop": head -> tail property/use/location/attribute
_ATOMIC_REL_MAP: dict[str, tuple[str, float, str, str]] = {
    "Causes": ("fwd", 3.2, "p", "fwd_effect"),
    "xEffect": ("fwd", 2.5, "x", "fwd_effect"),
    "oEffect": ("fwd", 2.1, "o", "fwd_effect"),
    "xWant": ("fwd", 1.9, "x", "fwd_want"),
    "oWant": ("fwd", 1.6, "o", "fwd_want"),
    "xReact": ("fwd", 1.9, "x", "fwd_react"),
    "oReact": ("fwd", 1.6, "o", "fwd_react"),
    "isBefore": ("fwd", 2.4, "p", "fwd_effect"),
    "HasSubEvent": ("fwd", 1.5, "p", "fwd_effect"),
    "Desires": ("fwd", 1.4, "x", "fwd_want"),
    "xNeed": ("bwd", 2.3, "x", "bwd_cause"),
    "xIntent": ("bwd", 2.2, "x", "bwd_cause"),
    "isAfter": ("bwd", 2.4, "p", "bwd_cause"),
    "xReason": ("bwd", 3.0, "x", "bwd_cause"),
    "HinderedBy": ("hinder", 2.6, "p", "hinder"),
    "NotDesires": ("hinder", 2.0, "x", "hinder"),
    "xAttr": ("prop", 1.8, "x", "prop"),
    "ObjectUse": ("prop", 2.6, "p", "prop"),
    "CapableOf": ("prop", 2.3, "p", "prop"),
    "HasProperty": ("prop", 2.6, "p", "prop"),
    "AtLocation": ("prop", 1.9, "p", "prop"),
    "MadeUpOf": ("prop", 1.8, "p", "prop"),
    "isFilledBy": ("prop", 1.2, "p", "prop"),
}

# ConceptNet 5.7 English relation routing: (channel_kind, base_weight, min_cn_weight)
_CN_REL_MAP: dict[str, tuple[str, float, float]] = {
    "/r/Causes": ("fwd", 3.0, 1.0),
    "/r/CausesDesire": ("fwd", 2.2, 1.0),
    "/r/Entails": ("fwd", 2.2, 1.0),
    "/r/HasSubevent": ("fwd", 1.8, 1.0),
    "/r/HasFirstSubevent": ("fwd", 1.8, 1.0),
    "/r/HasLastSubevent": ("fwd", 1.8, 1.0),
    "/r/Desires": ("fwd", 1.5, 1.0),
    "/r/HasPrerequisite": ("bwd", 2.6, 1.0),
    "/r/MotivatedByGoal": ("bwd", 2.4, 1.0),
    "/r/Antonym": ("antonym", 2.5, 1.0),
    "/r/DistinctFrom": ("antonym", 1.2, 1.0),
    "/r/NotCapableOf": ("hinder", 2.2, 1.0),
    "/r/NotDesires": ("hinder", 2.0, 1.0),
    "/r/NotHasProperty": ("hinder", 2.2, 1.0),
    "/r/Synonym": ("synonym", 2.0, 1.5),
    "/r/SimilarTo": ("synonym", 1.4, 1.5),
    "/r/UsedFor": ("prop", 2.4, 1.0),
    "/r/CapableOf": ("prop", 2.4, 1.0),
    "/r/HasProperty": ("prop", 2.8, 1.0),
    "/r/AtLocation": ("prop", 2.0, 1.0),
    "/r/IsA": ("prop", 1.8, 1.0),
    "/r/PartOf": ("prop", 1.8, 1.0),
    "/r/HasA": ("prop", 1.8, 1.0),
    "/r/MadeOf": ("prop", 2.0, 1.0),
    "/r/ReceivesAction": ("prop", 2.0, 1.0),
    "/r/LocatedNear": ("prop", 1.5, 1.0),
    "/r/MannerOf": ("prop", 1.5, 1.0),
    "/r/CreatedBy": ("prop", 1.6, 1.0),
    "/r/RelatedTo": ("prop", 0.75, 1.5),
}


def _parse_cn_english_phrase(uri: str) -> str:
    """Extract clean English phrase from a ConceptNet URI like ``/c/en/birthday_party/n``."""
    # uri starts with '/c/en/'
    rest = uri[6:]
    slash = rest.find("/")
    if slash >= 0:
        rest = rest[:slash]
    return rest.replace("_", " ").strip()


def _download_with_range(url: str, dest: Path, expected_size: int | None = None) -> None:
    """Download a pinned KB file with HTTP Range resume support (pure Python stdlib)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if expected_size is not None and expected_size > 20 * 1024 * 1024:
        pos = part.stat().st_size if part.exists() else 0
        step = 16 * 1024 * 1024
        retries = 0
        while pos < expected_size:
            end = min(expected_size - 1, pos + step - 1)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mirror7-S16/1.0", "Range": f"bytes={pos}-{end}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                if not data:
                    raise IOError("Empty chunk during download")
                with part.open("ab") as fh:
                    fh.write(data)
                pos += len(data)
                retries = 0
            except Exception:
                retries += 1
                if retries > 10:
                    raise
                time.sleep(2.0)
        part.replace(dest)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mirror7-S16/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp, part.open("wb") as fh:
            while True:
                b = resp.read(1 << 20)
                if not b:
                    break
                fh.write(b)
        part.replace(dest)


def ensure_verified_raw_kbs(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    allow_download: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify SHA-256 and byte sizes of all pinned open commonsense KBs on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    statuses: dict[str, dict[str, Any]] = {}
    for spec in PINNED_S16_KBS:
        rid = str(spec["resource_id"])
        dest = raw_dir / str(spec["filename"])
        exp_size = int(spec["expected_size_bytes"])
        exp_sha = str(spec["sha256"]).casefold()

        if not dest.is_file() or dest.stat().st_size != exp_size:
            if not allow_download:
                raise FileNotFoundError(
                    f"Verified KB file missing at {dest} and allow_download=False"
                )
            _download_with_range(str(spec["url"]), dest, expected_size=exp_size)

        obs_size = dest.stat().st_size
        obs_sha = sha256_file_streaming(dest).casefold()
        if obs_size != exp_size:
            raise RuntimeError(f"Size mismatch for {rid}: got {obs_size}, expected {exp_size}")
        if exp_sha and obs_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch for {rid}: got {obs_sha}, expected {exp_sha}")

        statuses[rid] = {
            "resource_id": rid,
            "filename": spec["filename"],
            "path": str(dest),
            "size_bytes": obs_size,
            "sha256": obs_sha,
            "sha_verified": True,
            "license": spec["license"],
            "attribution": spec["attribution"],
            "role": spec["role"],
        }
    return statuses


def _flush_edge_buf(
    conn: sqlite3.Connection,
    buf: dict[tuple[str, str], list[float]],
) -> None:
    if not buf:
        return
    conn.executemany(
        "INSERT INTO raw_edges (src, dst, fwd_w, hinder_w, prop_w, role_x_w, role_o_w) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            (src, dst, v[0], v[1], v[2], v[3], v[4])
            for (src, dst), v in buf.items()
        ),
    )
    buf.clear()


def _add_edge(
    buf: dict[tuple[str, str], list[float]],
    src: str,
    dst: str,
    slot: int,
    weight: float,
) -> None:
    if src == dst or not src or not dst:
        return
    key = (src, dst)
    vec = buf.get(key)
    if vec is None:
        vec = [0.0, 0.0, 0.0, 0.0, 0.0]
        buf[key] = vec
    vec[slot] += weight


def build_event_kb_sqlite(
    *,
    sqlite_path: Path = DEFAULT_KB_SQLITE_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    s11_cache_dir: Path = DEFAULT_S11_CACHE_DIR,
    allow_download: bool = True,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Compile ATOMIC-2020 + ConceptNet 5.7 + OEWN 2024 into read-only ``event_kb_v1.sqlite``."""
    t0 = time.perf_counter()
    raw_statuses = ensure_verified_raw_kbs(raw_dir=raw_dir, allow_download=allow_download)

    if sqlite_path.is_file() and not force_rebuild:
        try:
            ro = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
            meta = dict(ro.execute("SELECT k, v FROM meta"))
            ro.close()
            if (
                meta.get("schema_version") == "s16-event-kb-v1"
                and meta.get("atomic_2020_sha256") == raw_statuses["atomic_2020"]["sha256"]
                and meta.get("conceptnet_5_7_sha256") == raw_statuses["conceptnet_5_7"]["sha256"]
            ):
                return {
                    "rebuilt": False,
                    "sqlite_path": str(sqlite_path),
                    "sqlite_size_bytes": sqlite_path.stat().st_size,
                    "meta": meta,
                    "raw_kbs": raw_statuses,
                }
        except Exception:
            pass

    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sqlite_path.with_suffix(".sqlite.building")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-16000")  # 16 MB SQLite page cache cap

    conn.executescript(
        """
        CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE raw_edges (
            src TEXT NOT NULL,
            dst TEXT NOT NULL,
            fwd_w REAL NOT NULL,
            hinder_w REAL NOT NULL,
            prop_w REAL NOT NULL,
            role_x_w REAL NOT NULL,
            role_o_w REAL NOT NULL
        );
        CREATE TABLE synonym_edges (a TEXT NOT NULL, b TEXT NOT NULL, w REAL NOT NULL);
        CREATE TABLE antonym_edges (a TEXT NOT NULL, b TEXT NOT NULL, w REAL NOT NULL);
        CREATE TABLE event_heads (
            head_id INTEGER PRIMARY KEY,
            head_text TEXT NOT NULL,
            head_stems TEXT NOT NULL,
            head_hv BLOB NOT NULL,
            has_neg INTEGER NOT NULL,
            has_person_y INTEGER NOT NULL
        );
        CREATE TABLE event_tails (
            head_id INTEGER NOT NULL,
            rel_group TEXT NOT NULL,
            role TEXT NOT NULL,
            tail_text TEXT NOT NULL,
            tail_stems TEXT NOT NULL,
            has_neg INTEGER NOT NULL
        );
        CREATE TABLE head_postings (
            stem TEXT NOT NULL,
            head_id INTEGER NOT NULL
        );
        CREATE TABLE tail_postings (
            stem TEXT NOT NULL,
            head_id INTEGER NOT NULL,
            rel_group TEXT NOT NULL
        );
        """
    )

    edge_buf: dict[tuple[str, str], list[float]] = {}
    syn_pairs: dict[tuple[str, str], float] = defaultdict(float)
    ant_pairs: dict[tuple[str, str], float] = defaultdict(float)
    cn_causal_frames: list[tuple[str, str, str, float]] = []

    # ------------------------------------------------------------------
    # 1. Read OEWN 2024 synonyms, antonyms, and causes (read-only reuse!)
    # ------------------------------------------------------------------
    oewn_sqlite = s11_cache_dir / "open_corpora" / "oewn2024_lex.sqlite"
    oewn_ant_cnt = 0
    oewn_syn_cnt = 0
    oewn_cause_cnt = 0
    if oewn_sqlite.is_file():
        oconn = sqlite3.connect(f"file:{oewn_sqlite}?mode=ro", uri=True)
        for s1, s2 in oconn.execute("SELECT src_lemma, dst_lemma FROM sense_rels WHERE rel='antonym'"):
            if " " not in s1 and " " not in s2:
                a, b = canonical_stem(s1), canonical_stem(s2)
                if a and b and a != b and len(a) > 2 and len(b) > 2:
                    p = (a, b) if a < b else (b, a)
                    ant_pairs[p] += 3.0
                    _add_edge(edge_buf, a, b, 1, 2.5)
                    _add_edge(edge_buf, b, a, 1, 2.5)
                    oewn_ant_cnt += 1

        ss_to_stems: dict[str, list[str]] = defaultdict(list)
        for ss, lem in oconn.execute("SELECT synset_id, lemma FROM synset_lemmas"):
            if " " not in lem and lem.isalpha():
                st = canonical_stem(lem)
                if st and len(st) > 2 and st not in STOPWORDS:
                    ss_to_stems[ss].append(st)

        for ss, sts in ss_to_stems.items():
            uniq = sorted(set(sts))
            if 2 <= len(uniq) <= 5:
                for i in range(len(uniq)):
                    for j in range(i + 1, len(uniq)):
                        syn_pairs[(uniq[i], uniq[j])] += 2.0
                        oewn_syn_cnt += 1

        for src_ss, dst_ss in oconn.execute(
            "SELECT src, dst FROM synset_rels WHERE rel IN ('causes', 'entails')"
        ):
            s_l = ss_to_stems.get(src_ss, ())[:4]
            d_l = ss_to_stems.get(dst_ss, ())[:4]
            for a in s_l:
                for b in d_l:
                    if a != b:
                        _add_edge(edge_buf, a, b, 0, 2.5)
                        oewn_cause_cnt += 1
        oconn.close()
        del ss_to_stems

    _flush_edge_buf(conn, edge_buf)
    conn.commit()
    print(f"[S16 KB] OEWN done ({time.perf_counter()-t0:.1f}s): ant={oewn_ant_cnt}, syn={oewn_syn_cnt}, cause={oewn_cause_cnt}", flush=True)

    # ------------------------------------------------------------------
    # 2. Stream ConceptNet 5.7 English edges (CC-BY-SA-4.0) via fast binary prefilter
    # ------------------------------------------------------------------
    cn_path = Path(raw_statuses["conceptnet_5_7"]["path"])
    cn_edges_used = 0
    en_marker = b"\t/c/en/"
    with gzip.open(cn_path, "rb") as gz:
        for raw_line in gz:
            if en_marker not in raw_line:
                continue
            line = raw_line.decode("utf-8", errors="ignore")
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            rel = parts[1]
            spec = _CN_REL_MAP.get(rel)
            if spec is None:
                continue
            s_uri, e_uri = parts[2], parts[3]
            if not (s_uri.startswith("/c/en/") and e_uri.startswith("/c/en/")):
                continue

            kind, base_w, min_w = spec
            m_w = _CN_WEIGHT_RE.search(parts[4])
            raw_w = float(m_w.group(1)) if m_w else 1.0
            if raw_w < min_w:
                continue

            h_txt = _parse_cn_english_phrase(s_uri)
            t_txt = _parse_cn_english_phrase(e_uri)
            if not h_txt or not t_txt:
                continue

            h_stems, _ = extract_event_tokens(h_txt)
            t_stems, _ = extract_event_tokens(t_txt)
            if not h_stems or not t_stems:
                continue
            h_u = list(dict.fromkeys(h_stems))[:5]
            t_u = list(dict.fromkeys(t_stems))[:5]
            scale_w = base_w * min(3.0, math.log1p(raw_w) + 0.5)
            norm = max(1.0, float(len(h_u) * len(t_u)) ** 0.5)
            ew = scale_w / norm
            cn_edges_used += 1

            if kind == "synonym":
                if len(h_u) == 1 and len(t_u) == 1 and h_u[0] != t_u[0]:
                    p = (h_u[0], t_u[0]) if h_u[0] < t_u[0] else (t_u[0], h_u[0])
                    syn_pairs[p] += scale_w
            elif kind == "antonym":
                if len(h_u) == 1 and len(t_u) == 1 and h_u[0] != t_u[0]:
                    p = (h_u[0], t_u[0]) if h_u[0] < t_u[0] else (t_u[0], h_u[0])
                    ant_pairs[p] += scale_w
                for a in h_u:
                    for b in t_u:
                        _add_edge(edge_buf, a, b, 1, ew)
                        _add_edge(edge_buf, b, a, 1, ew)
            elif kind == "fwd":
                for a in h_u:
                    for b in t_u:
                        _add_edge(edge_buf, a, b, 0, ew)
                if raw_w >= 1.5 and rel in {"/r/Causes", "/r/CausesDesire", "/r/HasSubevent"} and len(cn_causal_frames) < 25000:
                    cn_causal_frames.append((h_txt, "fwd_effect", t_txt, raw_w))
            elif kind == "bwd":
                for a in t_u:
                    for b in h_u:
                        _add_edge(edge_buf, a, b, 0, ew)
                if raw_w >= 1.5 and len(cn_causal_frames) < 25000:
                    cn_causal_frames.append((h_txt, "bwd_cause", t_txt, raw_w))
            elif kind == "hinder":
                for a in h_u:
                    for b in t_u:
                        _add_edge(edge_buf, a, b, 1, ew)
                        _add_edge(edge_buf, b, a, 1, ew)
            elif kind == "prop":
                for a in h_u:
                    for b in t_u:
                        _add_edge(edge_buf, a, b, 2, ew)

            if len(edge_buf) >= 120_000:
                _flush_edge_buf(conn, edge_buf)

    _flush_edge_buf(conn, edge_buf)
    conn.commit()
    print(f"[S16 KB] ConceptNet 5.7 done ({time.perf_counter()-t0:.1f}s): en_edges={cn_edges_used}, syn={len(syn_pairs)}, ant={len(ant_pairs)}", flush=True)

    # Persist synonym & antonym edges and construct QuotientEGraph canonicalizer!
    conn.executemany(
        "INSERT INTO synonym_edges (a, b, w) VALUES (?, ?, ?)",
        ((a, b, round(w, 3)) for (a, b), w in sorted(syn_pairs.items()) if w >= 1.5),
    )
    conn.executemany(
        "INSERT INTO antonym_edges (a, b, w) VALUES (?, ?, ?)",
        ((a, b, round(w, 3)) for (a, b), w in sorted(ant_pairs.items()) if w >= 1.0),
    )
    conn.commit()

    canonicalizer = QuotientEventCanonicalizer(
        synonym_pairs=((a, b) for (a, b), w in syn_pairs.items() if w >= 2.0),
        max_cluster_size=6,
    )
    print(f"[S16 KB] QuotientEGraph built ({time.perf_counter()-t0:.1f}s): mappings={canonicalizer.num_quotient_mappings}", flush=True)
    del syn_pairs
    del ant_pairs

    # ------------------------------------------------------------------
    # 3. Stream ATOMIC-2020 (CC-BY-4.0) + build 10,240-bit BSC event frames
    # ------------------------------------------------------------------
    atomic_path = Path(raw_statuses["atomic_2020"]["path"])
    atomic_tuples_used = 0

    head_id_map: dict[str, int] = {}
    head_rows: list[tuple[int, str, str, bytes, int, int]] = []
    tail_rows: list[tuple[int, str, str, str, str, int]] = []
    head_post_rows: list[tuple[str, int]] = []
    tail_post_rows: list[tuple[str, int, str]] = []
    next_head_id = 1

    def _register_head(h_text: str, h_stems: list[str], h_neg_set: set[str], h_neg: bool, has_py: bool) -> int:
        nonlocal next_head_id
        hid = head_id_map.get(h_text)
        if hid is not None:
            return hid
        hid = next_head_id
        next_head_id += 1
        head_id_map[h_text] = hid
        hv = canonicalizer.encode_stems_hv(h_stems, neg_stems=h_neg_set, use_quotient=True)
        hv_bytes = canonicalizer.hv_to_bytes(hv)
        stems_str = " ".join(dict.fromkeys(h_stems))
        head_rows.append((hid, h_text[:160], stems_str, hv_bytes, 1 if h_neg else 0, 1 if has_py else 0))

        # Index BOTH direct stems and Quotient E-Graph canonical representative stems!
        post_stems: set[str] = set()
        for s in h_stems[:6]:
            post_stems.add(s)
            rep = canonicalizer.quotient_rep(s)
            if rep != s:
                post_stems.add(rep)
        for s in post_stems:
            head_post_rows.append((s, hid))
        return hid

    with zipfile.ZipFile(atomic_path) as zf:
        for split_name in ("train.tsv", "dev.tsv", "test.tsv"):
            member = f"atomic2020_data-feb2021/{split_name}"
            with zf.open(member) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"):
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) < 3:
                        continue
                    head_raw, rel, tail_raw = parts[0].strip(), parts[1].strip(), parts[2].strip()
                    if not tail_raw or tail_raw.casefold() in {"none", "n/a", "nothing"}:
                        continue
                    spec = _ATOMIC_REL_MAP.get(rel)
                    if spec is None:
                        continue

                    kind, base_w, role_tag, rel_group = spec
                    has_py = "persony" in head_raw.casefold()
                    h_stems, h_neg_set, h_neg = extract_negation_scoped_tokens(head_raw)
                    t_stems, t_neg_set, t_neg = extract_negation_scoped_tokens(tail_raw)
                    if not h_stems or not t_stems:
                        continue

                    h_u = list(dict.fromkeys(h_stems))[:6]
                    t_u = list(dict.fromkeys(t_stems))[:6]
                    norm = max(1.0, float(len(h_u) * len(t_u)) ** 0.5)
                    ew = base_w / norm
                    atomic_tuples_used += 1

                    # Emit directional graph edges (flip negation-bearing tails into hinder when appropriate!)
                    if kind == "fwd":
                        slot = 1 if (t_neg and not h_neg and rel in {"xEffect", "oEffect", "Causes"}) else 0
                        for a in h_u:
                            for b in t_u:
                                _add_edge(edge_buf, a, b, slot, ew)
                    elif kind == "bwd":
                        for a in t_u:
                            for b in h_u:
                                _add_edge(edge_buf, a, b, 0, ew)
                    elif kind == "hinder":
                        for a in h_u:
                            for b in t_u:
                                _add_edge(edge_buf, a, b, 1, ew)
                                _add_edge(edge_buf, b, a, 1, ew)
                    elif kind == "prop":
                        for a in h_u:
                            for b in t_u:
                                _add_edge(edge_buf, a, b, 2, ew)

                    # Emit PersonX (role_x_w) vs PersonY (role_o_w) asymmetric role edges!
                    if role_tag in {"x", "o"}:
                        role_mult = 2.5 if has_py else 1.0
                        r_slot = 3 if role_tag == "x" else 4
                        r_w = (base_w * role_mult) / norm
                        for a in h_u:
                            for b in t_u:
                                _add_edge(edge_buf, a, b, r_slot, r_w)

                    # Persist event frame for causal/social relations (with 10,240-bit BSC head HV!)
                    if rel_group in {"fwd_effect", "fwd_want", "fwd_react", "bwd_cause", "hinder"}:
                        hid = _register_head(head_raw, h_u, h_neg_set, h_neg, has_py)
                        t_str = " ".join(t_u)
                        tail_rows.append((hid, rel_group, role_tag, tail_raw[:160], t_str, 1 if t_neg else 0))
                        # Index key tail stems for reverse lookup (Effect -> Cause!)
                        if rel_group in {"fwd_effect", "fwd_want", "fwd_react"}:
                            for ts in t_u[:4]:
                                tail_post_rows.append((ts, hid, rel_group))

                    if len(edge_buf) >= 120_000:
                        _flush_edge_buf(conn, edge_buf)
                    if len(head_rows) >= 10_000:
                        conn.executemany("INSERT INTO event_heads VALUES (?,?,?,?,?,?)", head_rows)
                        head_rows.clear()
                    if len(tail_rows) >= 50_000:
                        conn.executemany("INSERT INTO event_tails VALUES (?,?,?,?,?,?)", tail_rows)
                        tail_rows.clear()
                    if len(head_post_rows) >= 50_000:
                        conn.executemany("INSERT INTO head_postings VALUES (?,?)", head_post_rows)
                        head_post_rows.clear()
                    if len(tail_post_rows) >= 80_000:
                        conn.executemany("INSERT INTO tail_postings VALUES (?,?,?)", tail_post_rows)
                        tail_post_rows.clear()

    # Also register high-weight ConceptNet causal frames into event_heads / event_tails
    for h_txt, rgrp, t_txt, _rw in cn_causal_frames:
        h_stems, h_neg_set, h_neg = extract_negation_scoped_tokens(h_txt)
        t_stems, _t_neg_set, t_neg = extract_negation_scoped_tokens(t_txt)
        if not h_stems or not t_stems:
            continue
        h_u = list(dict.fromkeys(h_stems))[:5]
        t_u = list(dict.fromkeys(t_stems))[:5]
        hid = _register_head(f"cn:{h_txt}", h_u, h_neg_set, h_neg, False)
        tail_rows.append((hid, rgrp, "p", t_txt[:160], " ".join(t_u), 1 if t_neg else 0))
        if rgrp == "fwd_effect":
            for ts in t_u[:3]:
                tail_post_rows.append((ts, hid, rgrp))
    del cn_causal_frames

    _flush_edge_buf(conn, edge_buf)
    if head_rows:
        conn.executemany("INSERT INTO event_heads VALUES (?,?,?,?,?,?)", head_rows)
        head_rows.clear()
    if tail_rows:
        conn.executemany("INSERT INTO event_tails VALUES (?,?,?,?,?,?)", tail_rows)
        tail_rows.clear()
    if head_post_rows:
        conn.executemany("INSERT INTO head_postings VALUES (?,?)", head_post_rows)
        head_post_rows.clear()
    if tail_post_rows:
        conn.executemany("INSERT INTO tail_postings VALUES (?,?,?)", tail_post_rows)
        tail_post_rows.clear()
    num_unique_heads = len(head_id_map)
    del head_id_map
    conn.commit()
    print(f"[S16 KB] ATOMIC-2020 done ({time.perf_counter()-t0:.1f}s): tuples={atomic_tuples_used}, unique_heads={num_unique_heads}", flush=True)

    # ------------------------------------------------------------------
    # 4. Aggregate raw_edges -> compact dir_edges & exact marginal token_stats
    # ------------------------------------------------------------------
    conn.executescript(
        """
        CREATE TABLE dir_edges AS
        SELECT
            src,
            dst,
            ROUND(SUM(fwd_w), 4) AS fwd_w,
            ROUND(SUM(hinder_w), 4) AS hinder_w,
            ROUND(SUM(prop_w), 4) AS prop_w,
            ROUND(SUM(role_x_w), 4) AS role_x_w,
            ROUND(SUM(role_o_w), 4) AS role_o_w
        FROM raw_edges
        GROUP BY src, dst
        HAVING (SUM(fwd_w) + SUM(hinder_w) + SUM(prop_w) + SUM(role_x_w) + SUM(role_o_w)) >= 0.6;

        DROP TABLE raw_edges;

        CREATE INDEX idx_dir_src ON dir_edges(src);
        CREATE INDEX idx_dir_dst ON dir_edges(dst);
        CREATE INDEX idx_dir_src_dst ON dir_edges(src, dst);

        CREATE TABLE token_stats (
            tok TEXT PRIMARY KEY,
            fwd_src REAL NOT NULL,
            fwd_dst REAL NOT NULL,
            hinder_deg REAL NOT NULL,
            prop_src REAL NOT NULL,
            prop_dst REAL NOT NULL,
            role_x_src REAL NOT NULL,
            role_o_src REAL NOT NULL,
            role_x_dst REAL NOT NULL,
            role_o_dst REAL NOT NULL
        );

        INSERT INTO token_stats
        SELECT
            tok,
            ROUND(SUM(fwd_src), 4),
            ROUND(SUM(fwd_dst), 4),
            ROUND(SUM(hinder_deg), 4),
            ROUND(SUM(prop_src), 4),
            ROUND(SUM(prop_dst), 4),
            ROUND(SUM(role_x_src), 4),
            ROUND(SUM(role_o_src), 4),
            ROUND(SUM(role_x_dst), 4),
            ROUND(SUM(role_o_dst), 4)
        FROM (
            SELECT
                src AS tok,
                SUM(fwd_w) AS fwd_src,
                0.0 AS fwd_dst,
                SUM(hinder_w) AS hinder_deg,
                SUM(prop_w) AS prop_src,
                0.0 AS prop_dst,
                SUM(role_x_w) AS role_x_src,
                SUM(role_o_w) AS role_o_src,
                0.0 AS role_x_dst,
                0.0 AS role_o_dst
            FROM dir_edges
            GROUP BY src
            UNION ALL
            SELECT
                dst AS tok,
                0.0 AS fwd_src,
                SUM(fwd_w) AS fwd_dst,
                SUM(hinder_w) AS hinder_deg,
                0.0 AS prop_src,
                SUM(prop_w) AS prop_dst,
                0.0 AS role_x_src,
                0.0 AS role_o_src,
                SUM(role_x_w) AS role_x_dst,
                SUM(role_o_w) AS role_o_dst
            FROM dir_edges
            GROUP BY dst
        )
        GROUP BY tok;

        CREATE INDEX idx_event_tails_hid ON event_tails(head_id);
        CREATE INDEX idx_head_postings_stem ON head_postings(stem);
        CREATE INDEX idx_tail_postings_stem ON tail_postings(stem);
        CREATE INDEX idx_ant_a ON antonym_edges(a);
        CREATE INDEX idx_ant_b ON antonym_edges(b);
        CREATE INDEX idx_syn_a ON synonym_edges(a);
        """
    )

    totals = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(fwd_w),0), COALESCE(SUM(hinder_w),0), "
        "COALESCE(SUM(prop_w),0), COALESCE(SUM(role_x_w),0), COALESCE(SUM(role_o_w),0) "
        "FROM dir_edges"
    ).fetchone()
    n_tok_stats = conn.execute("SELECT COUNT(*) FROM token_stats").fetchone()[0]
    n_tails = conn.execute("SELECT COUNT(*) FROM event_tails").fetchone()[0]
    n_ant = conn.execute("SELECT COUNT(*) FROM antonym_edges").fetchone()[0]
    n_syn = conn.execute("SELECT COUNT(*) FROM synonym_edges").fetchone()[0]

    meta_kv = {
        "schema_version": "s16-event-kb-v1",
        "atomic_2020_sha256": raw_statuses["atomic_2020"]["sha256"],
        "atomic_2020_license": raw_statuses["atomic_2020"]["license"],
        "conceptnet_5_7_sha256": raw_statuses["conceptnet_5_7"]["sha256"],
        "conceptnet_5_7_license": raw_statuses["conceptnet_5_7"]["license"],
        "atomic_tuples_used": str(atomic_tuples_used),
        "conceptnet_edges_used": str(cn_edges_used),
        "oewn_antonyms": str(oewn_ant_cnt),
        "oewn_synonyms": str(oewn_syn_cnt),
        "oewn_causes": str(oewn_cause_cnt),
        "dir_edges_count": str(totals[0]),
        "total_fwd_w": str(round(float(totals[1]), 4)),
        "total_hinder_w": str(round(float(totals[2]), 4)),
        "total_prop_w": str(round(float(totals[3]), 4)),
        "total_role_x_w": str(round(float(totals[4]), 4)),
        "total_role_o_w": str(round(float(totals[5]), 4)),
        "token_stats_count": str(n_tok_stats),
        "event_heads_count": str(num_unique_heads),
        "event_tails_count": str(n_tails),
        "antonym_edges_count": str(n_ant),
        "synonym_edges_count": str(n_syn),
        "quotient_egraph_mappings": str(canonicalizer.num_quotient_mappings),
        "build_wall_s": str(round(time.perf_counter() - t0, 3)),
    }
    conn.executemany("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", list(meta_kv.items()))
    conn.commit()
    conn.close()

    if sqlite_path.exists():
        sqlite_path.unlink()
    tmp_path.replace(sqlite_path)

    manifest = {
        "schema_version": "s16-event-kb-v1",
        "sqlite_filename": sqlite_path.name,
        "sqlite_size_bytes": sqlite_path.stat().st_size,
        "sqlite_sha256": sha256_file_streaming(sqlite_path),
        "raw_kbs": raw_statuses,
        "meta": meta_kv,
    }
    manifest_path = DEFAULT_S16_CACHE_DIR / "kb_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "rebuilt": True,
        "sqlite_path": str(sqlite_path),
        "sqlite_size_bytes": sqlite_path.stat().st_size,
        "meta": meta_kv,
        "raw_kbs": raw_statuses,
    }

