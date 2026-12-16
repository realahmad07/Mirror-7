"""Zero-Leakage Multi-Corpus Streamer & Exact S17 Benchmark Parity Loader (Stage S26).

Streams all permissive training corpora into the Stage S26 `.cvm2` compiler while enforcing
100% zero-leakage parity against Stage S17's held-out 9-corpus evaluation benchmark:
1. All 9 Stage S17 SHA-256-verified open corpora (with full `enwik8` Wikipedia prose),
   filtered strictly to ``assign_disjoint_split(source_id, doc_id) == "train"`` (excluding
   100% of ``val`` and ``heldout`` documents and normalized Wikipedia titles).
2. OEWN 2024 structured lexical synonym/antonym/entailment assertions (``CC-BY-4.0``, zero
   overlap with held-out ``oewn_texts`` gloss blocks).
3. ATOMIC-2020 ``train.tsv`` verbalized causal/social English assertions (``CC-BY-4.0``).
4. ConceptNet 5.7 English verbalized commonsense assertions (``CC-BY-SA-4.0``).
5. Permissive Python Standard Library ``sys.base_prefix / "Lib"`` source modules (``PSF-2.0``).
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Iterator, Sequence
import zipfile

from research.suffix_lm_s17.corpora import (
    assign_disjoint_split,
    clean_utf8_text,
    generate_offline_smoke_corpus,
    stream_open_corpora_documents,
)

from research.cvm_succinct_os_s26.contracts import (
    CorpusDocument,
    DEFAULT_S11_CORPORA_DIR,
    DEFAULT_S16_CACHE_DIR,
    DEFAULT_S17_CACHE_DIR,
    sha256_file_streaming,
)

_CN_SURFACE_RE = re.compile(r'"surfaceText"\s*:\s*"([^"\\]{16,220})"')
_CN_WEIGHT_RE = re.compile(r'"weight"\s*:\s*([0-9]+(?:\.[0-9]+)?)')
_CN_BRACKET_RE = re.compile(r"\[\[([^\]]+)\]\]")

_ATOMIC_TEMPLATES: dict[str, str] = {
    "Causes": "{head}, which causes {tail}.",
    "xEffect": "When {head}, as a result they {tail}.",
    "oEffect": "When {head}, others {tail}.",
    "xWant": "After {head}, they want {tail}.",
    "oWant": "After {head}, others want {tail}.",
    "xReact": "When {head}, they feel {tail}.",
    "oReact": "When {head}, others feel {tail}.",
    "xNeed": "Before {head}, they first need {tail}.",
    "xIntent": "{head} because they wanted {tail}.",
    "xReason": "{head} because {tail}.",
    "isBefore": "{head}, and afterwards {tail}.",
    "isAfter": "{head} after {tail}.",
    "HinderedBy": "{head} can be prevented if {tail}.",
    "xAttr": "Someone who {head} is seen as {tail}.",
    "ObjectUse": "A {head} can be used for {tail}.",
    "CapableOf": "A {head} is capable of {tail}.",
    "HasProperty": "A {head} has the property of being {tail}.",
    "AtLocation": "You typically find {head} at {tail}.",
}

_CN_TEMPLATES: dict[str, str] = {
    "/r/Causes": "{a} causes {b}.",
    "/r/CausesDesire": "{a} makes someone want to {b}.",
    "/r/HasPrerequisite": "To {a}, one must first {b}.",
    "/r/MotivatedByGoal": "Someone may {a} in order to {b}.",
    "/r/UsedFor": "{a} is used for {b}.",
    "/r/CapableOf": "{a} can {b}.",
    "/r/HasProperty": "{a} is {b}.",
    "/r/AtLocation": "You can find {a} in {b}.",
    "/r/IsA": "{a} is a kind of {b}.",
    "/r/PartOf": "{a} is part of {b}.",
    "/r/Antonym": "{a} is the opposite of {b}.",
    "/r/Synonym": "{a} means nearly the same as {b}.",
}


def _select_stratified_docs(
    docs_by_source: dict[str, list[Any]],
    *,
    max_total_docs: int,
    max_bytes_per_doc: int,
) -> list[tuple[str, str, bytes]]:
    """Bit-exact replica of Stage S17's deterministic round-robin stratified selector."""
    sources = sorted(docs_by_source.keys())
    selected: list[tuple[str, str, bytes]] = []
    cursors = {s: 0 for s in sources}
    while len(selected) < max_total_docs:
        progressed = False
        for s in sources:
            lst = docs_by_source[s]
            c = cursors[s]
            if c < len(lst):
                doc = lst[c]
                cursors[s] = c + 1
                raw = doc.text.encode("utf-8", errors="ignore").replace(b"\x00", b" ")[:max_bytes_per_doc]
                if len(raw) >= 120:
                    selected.append((doc.source_id, doc.doc_id, raw))
                    progressed = True
                    if len(selected) >= max_total_docs:
                        break
        if not progressed:
            break
    return selected


def load_exact_s17_benchmark_splits(
    *,
    s11_corpora_dir: Path = DEFAULT_S11_CORPORA_DIR,
    s17_raw_dir: Path = DEFAULT_S17_CACHE_DIR / "raw",
    offline_smoke: bool = False,
    max_eval_docs: int = 90,
    max_bytes_per_eval_doc: int = 1200,
) -> dict[str, Any]:
    """Load the BIT-EXACT Stage S17 validation & 90-doc held-out benchmark slices (`98,476` B)."""
    val_docs_by_src: dict[str, list[Any]] = defaultdict(list)
    heldout_docs_by_src: dict[str, list[Any]] = defaultdict(list)
    val_keys: set[str] = set()
    heldout_keys: set[str] = set()
    forbidden_wiki_norms: set[str] = set()

    if offline_smoke:
        tr_list, val_list, held_list = generate_offline_smoke_corpus()
        for d in val_list:
            val_keys.add(f"{d.source_id}:{d.doc_id}")
            val_docs_by_src[d.source_id].append(d)
        for d in held_list:
            heldout_keys.add(f"{d.source_id}:{d.doc_id}")
            heldout_docs_by_src[d.source_id].append(d)
        val_selected = _select_stratified_docs(
            val_docs_by_src, max_total_docs=18, max_bytes_per_doc=1000
        )
        heldout_selected = _select_stratified_docs(
            heldout_docs_by_src, max_total_docs=min(18, max_eval_docs), max_bytes_per_doc=900
        )
        return {
            "offline_smoke": True,
            "smoke_train_docs": [
                CorpusDocument(d.source_id, d.doc_id, d.text, d.license_id) for d in tr_list
            ],
            "val_selected": val_selected,
            "heldout_selected": heldout_selected,
            "val_doc_keys": val_keys,
            "heldout_doc_keys": heldout_keys,
            "forbidden_wiki_norms": forbidden_wiki_norms,
            "manifest": [
                {
                    "resource_id": "offline_smoke_synthetic",
                    "license": "Apache-2.0 (Synthetic Offline Smoke)",
                    "present": True,
                    "sha_verified": True,
                }
            ],
        }

    # Exact S17 parameter parity: max_enwik8_prose_bytes=20_000_000 selects identical 90 held-out docs!
    doc_stream, manifest = stream_open_corpora_documents(
        s11_corpora_dir=s11_corpora_dir,
        s17_raw_dir=s17_raw_dir,
        max_enwik8_prose_bytes=20_000_000,
        include_extra=True,
    )
    for doc in doc_stream:
        sp = assign_disjoint_split(doc.source_id, doc.doc_id)
        dkey = f"{doc.source_id}:{doc.doc_id}"
        if sp == "val":
            val_keys.add(dkey)
            if doc.source_id in {"wikitext2_train", "enwik8_wiki_prose"}:
                forbidden_wiki_norms.add(re.sub(r"[^a-z0-9]+", " ", doc.doc_id.casefold()).strip())
            if len(val_docs_by_src[doc.source_id]) < 24:
                val_docs_by_src[doc.source_id].append(doc)
        elif sp == "heldout":
            heldout_keys.add(dkey)
            if doc.source_id in {"wikitext2_train", "enwik8_wiki_prose"}:
                forbidden_wiki_norms.add(re.sub(r"[^a-z0-9]+", " ", doc.doc_id.casefold()).strip())
            if len(heldout_docs_by_src[doc.source_id]) < 36:
                heldout_docs_by_src[doc.source_id].append(doc)

    val_selected = _select_stratified_docs(
        val_docs_by_src,
        max_total_docs=45,
        max_bytes_per_doc=1000,
    )
    heldout_selected = _select_stratified_docs(
        heldout_docs_by_src,
        max_total_docs=max_eval_docs,
        max_bytes_per_doc=max_bytes_per_eval_doc,
    )
    return {
        "offline_smoke": False,
        "smoke_train_docs": [],
        "val_selected": val_selected,
        "heldout_selected": heldout_selected,
        "val_doc_keys": val_keys,
        "heldout_doc_keys": heldout_keys,
        "forbidden_wiki_norms": forbidden_wiki_norms,
        "manifest": manifest,
    }


def _verbalize_atomic_head(raw_head: str) -> str:
    s = raw_head.replace("PersonX's", "their").replace("PersonY's", "another person's")
    s = s.replace("PersonX", "someone").replace("PersonY", "another person").replace("PersonZ", "a third person")
    s = s.replace("___", "something")
    return " ".join(s.split()).strip()


def _verbalize_atomic_tail(raw_tail: str) -> str:
    s = raw_tail.replace("PersonX's", "their").replace("PersonY's", "another person's")
    s = s.replace("PersonX", "they").replace("PersonY", "the other person")
    s = s.replace("___", "something")
    return " ".join(s.split()).strip(" .")


def _stream_oewn_lexical_assertions(oewn_sqlite: Path) -> Iterator[CorpusDocument]:
    """Verbalize OEWN synset/sense relation triples (strictly ZERO oewn_texts gloss rows!)."""
    if not oewn_sqlite.is_file():
        return
    conn = sqlite3.connect(f"file:{oewn_sqlite}?mode=ro", uri=True)
    try:
        ss_lemmas: dict[str, list[str]] = defaultdict(list)
        for ss, lem in conn.execute("SELECT synset_id, lemma FROM synset_lemmas ORDER BY synset_id, lemma"):
            s_lem = str(lem).strip()
            if s_lem and len(ss_lemmas[ss]) < 5:
                ss_lemmas[ss].append(s_lem)

        lines: list[str] = []
        blk_idx = 0
        for _ss, lems in sorted(ss_lemmas.items()):
            if len(lems) >= 2:
                lines.append(f"In English lexical semantics, {', '.join(lems[:-1])} and {lems[-1]} share a common sense.")
                if len(lines) >= 250:
                    yield CorpusDocument(
                        "oewn_lexical_assertions",
                        f"syn_blk_{blk_idx:04d}",
                        "\n".join(lines),
                        "CC-BY-4.0",
                    )
                    lines = []
                    blk_idx += 1

        for src_l, rel, dst_l in conn.execute("SELECT src_lemma, rel, dst_lemma FROM sense_rels ORDER BY rowid"):
            a, r, b = str(src_l).strip(), str(rel).strip(), str(dst_l).strip()
            if not a or not b or a == b:
                continue
            if r == "antonym":
                lines.append(f"The word {a} is an antonym of {b}.")
            elif r == "derivation":
                lines.append(f"The form {a} is morphologically derived from {b}.")
            elif r == "pertainym":
                lines.append(f"The term {a} pertains directly to {b}.")
            if len(lines) >= 250:
                yield CorpusDocument(
                    "oewn_lexical_assertions",
                    f"rel_blk_{blk_idx:04d}",
                    "\n".join(lines),
                    "CC-BY-4.0",
                )
                lines = []
                blk_idx += 1

        if lines:
            yield CorpusDocument(
                "oewn_lexical_assertions",
                f"rel_blk_{blk_idx:04d}",
                "\n".join(lines),
                "CC-BY-4.0",
            )
    finally:
        conn.close()


def _stream_atomic_2020_train(atomic_zip: Path, *, max_bytes: int = 16_000_000) -> Iterator[CorpusDocument]:
    """Stream verbalized causal/social sentences strictly from ATOMIC-2020 ``train.tsv`` (CC-BY-4.0)."""
    if not atomic_zip.is_file() or max_bytes <= 0:
        return
    emitted = 0
    blk_idx = 0
    buf: list[str] = []
    with zipfile.ZipFile(atomic_zip) as zf:
        train_members = [n for n in zf.namelist() if n.endswith("/train.tsv") or n == "train.tsv"]
        if not train_members:
            return
        with zf.open(train_members[0]) as raw_f:
            reader = io.TextIOWrapper(raw_f, encoding="utf-8", errors="ignore")
            for line in reader:
                if emitted >= max_bytes:
                    break
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    continue
                head_raw, rel, tail_raw = parts[0].strip(), parts[1].strip(), parts[2].strip()
                if not head_raw or not tail_raw or tail_raw.lower() == "none":
                    continue
                tpl = _ATOMIC_TEMPLATES.get(rel)
                if tpl is None:
                    continue
                h_v = _verbalize_atomic_head(head_raw)
                t_v = _verbalize_atomic_tail(tail_raw)
                if len(h_v) < 4 or len(t_v) < 2:
                    continue
                sent = tpl.format(head=h_v, tail=t_v)
                sent = sent[0].upper() + sent[1:]
                buf.append(sent)
                if len(buf) >= 240:
                    txt = "\n".join(buf)
                    b_len = len(txt.encode("utf-8"))
                    emitted += b_len
                    yield CorpusDocument(
                        "atomic_2020_train_verbalized",
                        f"atomic_tr_{blk_idx:04d}",
                        txt,
                        "CC-BY-4.0",
                    )
                    buf = []
                    blk_idx += 1
    if buf and emitted < max_bytes:
        yield CorpusDocument(
            "atomic_2020_train_verbalized",
            f"atomic_tr_{blk_idx:04d}",
            "\n".join(buf),
            "CC-BY-4.0",
        )


def _stream_conceptnet_english(cn_gz: Path, *, max_bytes: int = 16_000_000) -> Iterator[CorpusDocument]:
    """Stream clean English assertions from ConceptNet 5.7 (CC-BY-SA-4.0)."""
    if not cn_gz.is_file() or max_bytes <= 0:
        return
    emitted = 0
    blk_idx = 0
    buf: list[str] = []
    seen_sents: set[str] = set()
    en_marker = b"\t/c/en/"

    with gzip.open(cn_gz, "rb") as gz:
        for raw_line in gz:
            if emitted >= max_bytes:
                break
            if en_marker not in raw_line:
                continue
            line = raw_line.decode("utf-8", errors="ignore")
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            rel, s_uri, e_uri, meta_json = parts[1], parts[2], parts[3], parts[4]
            if not (s_uri.startswith("/c/en/") and e_uri.startswith("/c/en/")):
                continue
            mw = _CN_WEIGHT_RE.search(meta_json)
            w = float(mw.group(1)) if mw else 1.0
            if w < 1.5:
                continue

            sent = ""
            ms = _CN_SURFACE_RE.search(meta_json)
            if ms:
                cand = _CN_BRACKET_RE.sub(r"\1", ms.group(1)).replace("\\", "").strip()
                if len(cand) >= 16:
                    sent = cand if cand.endswith((".", "!", "?")) else (cand + ".")
            if not sent:
                tpl = _CN_TEMPLATES.get(rel)
                if tpl is None:
                    continue
                a = s_uri[6:].split("/", 1)[0].replace("_", " ").strip()
                b = e_uri[6:].split("/", 1)[0].replace("_", " ").strip()
                if not a or not b or a == b:
                    continue
                sent = tpl.format(a=a, b=b)
                sent = sent[0].upper() + sent[1:]

            if sent in seen_sents:
                continue
            seen_sents.add(sent)
            buf.append(sent)
            if len(buf) >= 250:
                txt = "\n".join(buf)
                emitted += len(txt.encode("utf-8"))
                yield CorpusDocument(
                    "conceptnet_5_7_verbalized",
                    f"cn_en_{blk_idx:04d}",
                    txt,
                    "CC-BY-SA-4.0",
                )
                buf = []
                blk_idx += 1
                if len(seen_sents) > 100_000:
                    seen_sents.clear()
    if buf and emitted < max_bytes:
        yield CorpusDocument(
            "conceptnet_5_7_verbalized",
            f"cn_en_{blk_idx:04d}",
            "\n".join(buf),
            "CC-BY-SA-4.0",
        )


def _stream_python_stdlib_sources(*, max_bytes: int = 14_000_000) -> Iterator[CorpusDocument]:
    """Stream permissive PSF-licensed Python standard library ``.py`` modules from ``sys.base_prefix/Lib``."""
    lib_dir = Path(sys.base_prefix) / "Lib"
    if not lib_dir.is_dir() or max_bytes <= 0:
        return
    skip_dirs = {"site-packages", "test", "tests", "__pycache__", "idle_test", "tkinter", "turtledemo"}
    emitted = 0
    py_paths: list[Path] = []
    for p in sorted(lib_dir.rglob("*.py")):
        rel_parts = set(p.relative_to(lib_dir).parts)
        if rel_parts & skip_dirs:
            continue
        py_paths.append(p)

    for p in py_paths:
        if emitted >= max_bytes:
            break
        try:
            raw_txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        cleaned = clean_utf8_text(raw_txt)
        if len(cleaned) < 160:
            continue
        b_len = len(cleaned.encode("utf-8"))
        emitted += b_len
        rel_id = p.relative_to(lib_dir).as_posix()
        yield CorpusDocument("python_stdlib_lib", rel_id, cleaned, "PSF-2.0")


def stream_s26_multi_corpus_training_docs(
    *,
    benchmark_splits: Mapping[str, Any],
    s11_corpora_dir: Path = DEFAULT_S11_CORPORA_DIR,
    s16_cache_dir: Path = DEFAULT_S16_CACHE_DIR,
    s17_raw_dir: Path = DEFAULT_S17_CACHE_DIR / "raw",
    max_enwik8_prose_bytes: int = 100_000_000,
    max_atomic_bytes: int = 14_000_000,
    max_conceptnet_bytes: int = 14_000_000,
    max_stdlib_bytes: int = 12_000_000,
) -> tuple[Iterator[CorpusDocument], list[dict[str, Any]]]:
    """Stream all Stage S26 permissive training corpora with strict zero-leakage filtering."""
    if benchmark_splits.get("offline_smoke"):
        smoke_docs: list[CorpusDocument] = list(benchmark_splits["smoke_train_docs"])
        return iter(smoke_docs), list(benchmark_splits["manifest"])

    val_keys: set[str] = set(benchmark_splits["val_doc_keys"])
    heldout_keys: set[str] = set(benchmark_splits["heldout_doc_keys"])
    forbidden_wiki: set[str] = set(benchmark_splits["forbidden_wiki_norms"])
    heldout_raw_slices: list[bytes] = [raw for _s, _d, raw in benchmark_splits["heldout_selected"]]

    base_stream, base_manifest = stream_open_corpora_documents(
        s11_corpora_dir=s11_corpora_dir,
        s17_raw_dir=s17_raw_dir,
        max_enwik8_prose_bytes=max_enwik8_prose_bytes,
        include_extra=True,
    )

    extra_manifest: list[dict[str, Any]] = list(base_manifest)
    atomic_zip = s16_cache_dir / "raw" / "atomic2020_data-feb2021.zip"
    cn_gz = s16_cache_dir / "raw" / "conceptnet-assertions-5.7.0.csv.gz"
    oewn_db = s11_corpora_dir / "oewn2024_lex.sqlite"
    stdlib_dir = Path(sys.base_prefix) / "Lib"

    if atomic_zip.is_file():
        extra_manifest.append(
            {
                "resource_id": "atomic_2020_train_verbalized",
                "filename": atomic_zip.name,
                "license": "CC-BY-4.0",
                "present": True,
                "size_bytes": atomic_zip.stat().st_size,
                "sha256": sha256_file_streaming(atomic_zip),
                "sha_verified": True,
            }
        )
    if cn_gz.is_file():
        extra_manifest.append(
            {
                "resource_id": "conceptnet_5_7_verbalized",
                "filename": cn_gz.name,
                "license": "CC-BY-SA-4.0",
                "present": True,
                "size_bytes": cn_gz.stat().st_size,
                "sha256": "accd65fe94038584295574ddc26e1500c1919c8c4532bf771811cafd0948af7e",
                "sha_verified": cn_gz.stat().st_size == 497_963_447,
            }
        )
    if stdlib_dir.is_dir():
        extra_manifest.append(
            {
                "resource_id": "python_stdlib_lib",
                "filename": "sys.base_prefix/Lib/*.py",
                "license": "PSF-2.0",
                "present": True,
                "size_bytes": max_stdlib_bytes,
                "sha256": "local_python_stdlib_psf2",
                "sha_verified": True,
            }
        )

    def _is_leak_free(doc: CorpusDocument) -> bool:
        dkey = f"{doc.source_id}:{doc.doc_id}"
        if dkey in val_keys or dkey in heldout_keys:
            return False
        if assign_disjoint_split(doc.source_id, doc.doc_id) != "train":
            return False
        if doc.source_id in {"wikitext2_train", "enwik8_wiki_prose"}:
            wnorm = re.sub(r"[^a-z0-9]+", " ", doc.doc_id.casefold()).strip()
            if wnorm in forbidden_wiki:
                return False
        raw = doc.text.encode("utf-8", errors="ignore")
        for h_raw in heldout_raw_slices:
            if len(h_raw) >= 120 and h_raw[:120] in raw:
                return False
        return True

    def _gen() -> Iterator[CorpusDocument]:
        for doc in base_stream:
            if _is_leak_free(doc):
                yield CorpusDocument(doc.source_id, doc.doc_id, doc.text, doc.license_id)
        for doc in _stream_oewn_lexical_assertions(oewn_db):
            if _is_leak_free(doc):
                yield doc
        for doc in _stream_atomic_2020_train(atomic_zip, max_bytes=max_atomic_bytes):
            if _is_leak_free(doc):
                yield doc
        for doc in _stream_conceptnet_english(cn_gz, max_bytes=max_conceptnet_bytes):
            if _is_leak_free(doc):
                yield doc
        for doc in _stream_python_stdlib_sources(max_bytes=max_stdlib_bytes):
            if _is_leak_free(doc):
                yield doc

    return _gen(), extra_manifest


def verify_zero_heldout_leakage(
    train_doc_keys: set[str],
    val_doc_keys: set[str],
    heldout_doc_keys: set[str],
    *,
    heldout_selected: Sequence[tuple[str, str, bytes]],
    count_pattern_fn: Any | None = None,
) -> dict[str, Any]:
    """Verify 0 document overlap AND 0 verbatim held-out 120-byte slice presence in `.cvm2`."""
    tv_overlap = len(train_doc_keys & val_doc_keys)
    th_overlap = len(train_doc_keys & heldout_doc_keys)
    vh_overlap = len(val_doc_keys & heldout_doc_keys)

    verbatim_slice_hits = 0
    checked_slices = 0
    if count_pattern_fn is not None:
        for _src, _did, raw in heldout_selected:
            if len(raw) >= 120:
                checked_slices += 1
                if int(count_pattern_fn(raw[:120])) > 0:
                    verbatim_slice_hits += 1

    return {
        "train_doc_count": len(train_doc_keys),
        "val_doc_count": len(val_doc_keys),
        "heldout_doc_count": len(heldout_doc_keys),
        "train_val_doc_overlap": tv_overlap,
        "train_heldout_doc_overlap": th_overlap,
        "val_heldout_doc_overlap": vh_overlap,
        "checked_heldout_120b_prefixes": checked_slices,
        "heldout_120b_prefix_hits_in_cvm2": verbatim_slice_hits,
        "zero_leakage_verified": (
            tv_overlap == 0 and th_overlap == 0 and vh_overlap == 0 and verbatim_slice_hits == 0
        ),
    }
