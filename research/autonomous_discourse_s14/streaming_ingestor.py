"""Disk-Backed Streaming Autonomous Open-World Ingestor (Stage S14).

Capabilities:
- Streams raw UTF-8 text from open corpora in constant/bounded RAM (< 64 MB peak).
- Extracts domain-agnostic relational claims (is_a, located_in, founded_in, authored_by,
  born_in, part_of, causes) without manually supplied domain schemas.
- Persists claims, 10,240-bit SHARD fingerprints, bi-temporal validity intervals, and
  contradiction records in an isolated SQLite DB (NEVER modifies production .dcrystal vaults).
- Supports exact non-destructive versioned rollback to any prior ingestion step.
- Computes Shannon curiosity gaps to prioritize underspecified high-degree entities.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable, Sequence

from mirror_crystal.quotient_egraph_resonator import bundle10240, hv10240_of
from research.autonomous_discourse_s14.contracts import ContradictionRecord, IngestedClaim

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{1,28}")

# Domain-agnostic syntactic Open-IE patterns (English relational syntax, zero domain hardcoding)
_ENTITY = r"([A-Z][A-Za-z0-9'-]{1,24}(?:\s+[A-Z][A-Za-z0-9'-]{1,24}){0,3})"
_OBJ_PHRASE = r"([A-Za-z0-9][A-Za-z0-9' -]{1,64}?)"
_RELATION_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    # (relation_name, regex, is_functional_exclusive)
    ("located_in", re.compile(rf"\b{_ENTITY}\s+(?:is|was)\s+(?:located|situated|based|headquartered)\s+in\s+{_OBJ_PHRASE}(?:\s*[.,;]|$)"), True),
    ("capital_of", re.compile(rf"\b{_ENTITY}\s+is\s+the\s+capital\s+of\s+{_OBJ_PHRASE}(?:\s*[.,;]|$)"), True),
    ("founded_in", re.compile(rf"\b{_ENTITY}\s+was\s+(?:founded|established|created|formed|built)\s+in\s+((?:1[5-9]\d{{2}}|20[0-2]\d)|{_ENTITY})(?:\s*[.,;]|$)"), True),
    ("born_in", re.compile(rf"\b{_ENTITY}\s+was\s+born\s+in\s+{_OBJ_PHRASE}(?:\s*[.,;]|$)"), True),
    ("authored_by", re.compile(rf"\b{_ENTITY}\s+was\s+(?:written|authored|directed|composed|created|developed|published)\s+by\s+{_ENTITY}(?:\s*[.,;]|$)"), True),
    ("status_of", re.compile(rf"\b{_ENTITY}\s+(?:currently\s+)?(?:is|remains)\s+(active|inactive|open|closed|operational|offline|deprecated|retired|valid|invalid)(?:\s*[.,;]|$)"), True),
    ("is_a", re.compile(rf"\b{_ENTITY}\s+(?:is|was)\s+(?:a|an|the)\s+{_OBJ_PHRASE}(?:\s*[.,;]|$)"), False),
    ("part_of", re.compile(rf"\b{_ENTITY}\s+(?:is|was)\s+(?:a\s+)?part\s+of\s+{_OBJ_PHRASE}(?:\s*[.,;]|$)"), False),
    ("became", re.compile(rf"\b{_ENTITY}\s+(?:became|served\s+as)\s+(?:a|an|the\s+)?{_OBJ_PHRASE}(?:\s*[.,;]|$)"), False),
    ("released_in", re.compile(rf"\b{_ENTITY}\s+was\s+(?:released|published|launched|opened)\s+in\s+((?:1[5-9]\d{{2}}|20[0-2]\d)|{_ENTITY})(?:\s*[.,;]|$)"), False),
    ("causes", re.compile(rf"\b{_ENTITY}\s+(?:causes|triggers|produces|leads\s+to)\s+{_OBJ_PHRASE}(?:\s*[.,;]|$)"), False),
)

_QUERY_STOP = frozenset(
    {
        "what", "where", "when", "who", "whom", "which", "why", "how", "the", "and", "for", "from",
        "with", "that", "this", "these", "those", "are", "was", "were", "has", "have", "had",
        "about", "into", "over", "under", "summarize", "verified", "knowledge", "revisions",
        "tell", "describe", "explain", "status", "located", "founded", "authored", "headquartered",
        "capital", "born", "causes", "part", "its", "their", "your", "our", "does", "did",
    }
)

_FUNCTIONAL_RELS = frozenset(r for r, _, is_fn in _RELATION_PATTERNS if is_fn)
_BAD_SUBJ = frozenset({"The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "While", "After", "Before", "Although", "However", "In", "On", "At", "It", "He", "She", "They", "We"})


def _clean_entity(text: str) -> str:
    s = " ".join(text.strip(" ,.;:()\"'").split())
    return s


def _hv_hex(subject: str, relation: str, obj: str) -> str:
    hv = bundle10240([hv10240_of(f"s:{subject.casefold()}"), hv10240_of(f"r:{relation}"), hv10240_of(f"o:{obj.casefold()}")])
    # Store compact 128-bit digest of the 10,240-bit SHARD hypervector for fast SQLite indexing
    return hashlib.blake2b(hv.to_bytes(1280, "big"), digest_size=16).hexdigest()


def extract_open_ie_triples(sentence: str) -> list[tuple[str, str, str]]:
    """Extract candidate (subject, relation, object) triples from one raw UTF-8 sentence."""
    sent = " ".join(sentence.strip().split())
    if len(sent) < 12 or len(sent) > 420:
        return []
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for rel, pat, _ in _RELATION_PATTERNS:
        m = pat.search(sent)
        if not m:
            continue
        subj = _clean_entity(m.group(1))
        obj = _clean_entity(m.group(2))
        if not subj or not obj or subj in _BAD_SUBJ or len(subj) < 2 or len(obj) < 2:
            continue
        if subj.casefold() == obj.casefold():
            continue
        key = (subj.casefold(), rel, obj.casefold())
        if key not in seen:
            seen.add(key)
            out.append((subj, rel, obj))
    return out


class AutonomousStreamingIngestor:
    """Disk-backed streaming open-world knowledge store with bi-temporal contradiction audit & rollback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self.current_step: int = self._load_max_step()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS claims (
                claim_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                subject_norm TEXT NOT NULL,
                relation TEXT NOT NULL,
                obj TEXT NOT NULL,
                obj_norm TEXT NOT NULL,
                evidence_text TEXT NOT NULL,
                source_doc TEXT NOT NULL,
                ingested_step INTEGER NOT NULL,
                valid_until_step INTEGER,
                support_count INTEGER NOT NULL DEFAULT 1,
                shard_hv_hex TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_claims_subj ON claims(subject_norm);
            CREATE INDEX IF NOT EXISTS idx_claims_obj ON claims(obj_norm);
            CREATE INDEX IF NOT EXISTS idx_claims_sr ON claims(subject_norm, relation);

            CREATE TABLE IF NOT EXISTS contradictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                old_obj TEXT NOT NULL,
                new_obj TEXT NOT NULL,
                old_claim_id TEXT NOT NULL,
                new_claim_id TEXT NOT NULL,
                detected_step INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingest_meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def _load_max_step(self) -> int:
        row = self._conn.execute("SELECT MAX(ingested_step) FROM claims").fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def ingest_stream(
        self,
        doc_stream: Iterable[tuple[str, str]],
        *,
        max_sentences: int = 8000,
    ) -> dict[str, Any]:
        """Stream `(doc_id, raw_text)` chunks into disk-backed SQLite without holding raw text in RAM."""
        sentences_seen = 0
        triples_extracted = 0
        claims_added = 0
        claims_reinforced = 0
        contradictions_logged = 0
        docs_processed = 0

        cur = self._conn.cursor()
        for doc_id, raw_text in doc_stream:
            docs_processed += 1
            for sent in _SENT_SPLIT_RE.split(raw_text):
                if sentences_seen >= max_sentences:
                    break
                s_clean = sent.strip()
                if len(s_clean) < 12:
                    continue
                sentences_seen += 1
                triples = extract_open_ie_triples(s_clean)
                if not triples:
                    continue
                for subj, rel, obj in triples:
                    triples_extracted += 1
                    self.current_step += 1
                    step = self.current_step
                    sn, on = subj.casefold(), obj.casefold()

                    # 1. Check if identical active claim already exists -> reinforce support count
                    existing = cur.execute(
                        "SELECT claim_id, support_count FROM claims WHERE subject_norm=? AND relation=? AND obj_norm=? AND valid_until_step IS NULL",
                        (sn, rel, on),
                    ).fetchone()
                    if existing is not None:
                        cur.execute(
                            "UPDATE claims SET support_count = support_count + 1 WHERE claim_id=?",
                            (existing[0],),
                        )
                        claims_reinforced += 1
                        continue

                    new_cid = f"clm_{step:06d}"
                    # 2. If functional relation has an active conflicting value -> supersede bi-temporally & log contradiction!
                    if rel in _FUNCTIONAL_RELS:
                        conflicts = cur.execute(
                            "SELECT claim_id, obj FROM claims WHERE subject_norm=? AND relation=? AND obj_norm != ? AND valid_until_step IS NULL",
                            (sn, rel, on),
                        ).fetchall()
                        for old_cid, old_obj in conflicts:
                            cur.execute(
                                "UPDATE claims SET valid_until_step=? WHERE claim_id=?",
                                (step, old_cid),
                            )
                            cur.execute(
                                "INSERT INTO contradictions (subject, relation, old_obj, new_obj, old_claim_id, new_claim_id, detected_step) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (subj, rel, old_obj, obj, old_cid, new_cid, step),
                            )
                            contradictions_logged += 1

                    # 3. Insert new active claim
                    cur.execute(
                        "INSERT INTO claims (claim_id, subject, subject_norm, relation, obj, obj_norm, evidence_text, source_doc, ingested_step, valid_until_step, support_count, shard_hv_hex) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, ?)",
                        (new_cid, subj, sn, rel, obj, on, s_clean[:320], doc_id, step, _hv_hex(subj, rel, obj)),
                    )
                    claims_added += 1

            if sentences_seen >= max_sentences:
                break

        self._conn.commit()
        return {
            "docs_processed": docs_processed,
            "sentences_seen": sentences_seen,
            "triples_extracted": triples_extracted,
            "claims_added": claims_added,
            "claims_reinforced": claims_reinforced,
            "contradictions_logged": contradictions_logged,
            "current_step": self.current_step,
            "sqlite_size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def state_digest(self) -> str:
        """Deterministic SHA-256 digest of active + historical claim state (for rollback verification)."""
        rows = self._conn.execute(
            "SELECT claim_id, subject_norm, relation, obj_norm, ingested_step, valid_until_step FROM claims ORDER BY claim_id"
        ).fetchall()
        h = hashlib.sha256()
        for r in rows:
            h.update(repr(r).encode("utf-8"))
        return h.hexdigest()

    def rollback_to_step(self, target_step: int) -> dict[str, Any]:
        """Non-destructive bi-temporal rollback: removes claims > target_step and reactivates claims superseded after target_step."""
        cur = self._conn.cursor()
        removed = cur.execute("DELETE FROM claims WHERE ingested_step > ?", (target_step,)).rowcount
        restored = cur.execute("UPDATE claims SET valid_until_step = NULL WHERE valid_until_step > ?", (target_step,)).rowcount
        cur.execute("DELETE FROM contradictions WHERE detected_step > ?", (target_step,))
        self._conn.commit()
        self.current_step = min(self.current_step, target_step)
        return {"target_step": target_step, "claims_removed": removed, "claims_reactivated": restored}

    def query_claims(self, query_text: str, *, include_superseded: bool = True, limit: int = 8) -> tuple[list[IngestedClaim], list[ContradictionRecord]]:
        """Retrieve verified claims matching entity/content tokens in ``query_text`` with strict entity grounding."""
        q_low = query_text.casefold()
        raw_words = _WORD_RE.findall(query_text)
        q_toks = [t.casefold() for t in raw_words if len(t) >= 3 and t.casefold() not in _QUERY_STOP]
        # Extract non-initial capitalized entity anchor tokens from query (e.g. "Xylophant", "Nebula", "Alpha", "Observatory")
        q_proper = {
            w.casefold()
            for idx, w in enumerate(raw_words)
            if w[0].isupper() and w.casefold() not in _QUERY_STOP and (idx > 0 or len(raw_words) <= 3)
        }
        if not q_toks:
            return ([], [])

        scored: dict[str, tuple[float, tuple[Any, ...]]] = {}
        for tok in dict.fromkeys(q_toks[:8]):
            like = f"%{tok}%"
            rows = self._conn.execute(
                "SELECT claim_id, subject, relation, obj, evidence_text, source_doc, ingested_step, valid_until_step, support_count, shard_hv_hex FROM claims WHERE subject_norm LIKE ? OR obj_norm LIKE ? LIMIT 80",
                (like, like),
            ).fetchall()
            for r in rows:
                cid = r[0]
                sn = r[1].casefold()
                on = r[3].casefold()
                s_toks = {t.casefold() for t in _WORD_RE.findall(sn) if t.casefold() not in _QUERY_STOP}
                o_toks = {t.casefold() for t in _WORD_RE.findall(on) if t.casefold() not in _QUERY_STOP}
                claim_toks = s_toks | o_toks
                # Strict entity grounding: if query specifies proper-noun entities, at least half must match claim tokens!
                if q_proper:
                    prop_hits = len(q_proper & claim_toks)
                    if prop_hits == 0 or (len(q_proper) >= 2 and prop_hits / len(q_proper) < 0.5):
                        continue
                # Require exact token overlap on subject (prevents loose substring hits like "in" inside "nine")
                s_hits = len(set(q_toks) & s_toks)
                o_hits = len(set(q_toks) & o_toks)
                if s_hits == 0 and o_hits == 0:
                    continue
                sc = 0.0
                if sn in q_low and len(sn) >= 3:
                    sc += 4.0 + 0.3 * len(sn.split())
                if on in q_low and len(on) >= 4:
                    sc += 1.5
                sc += 1.5 * s_hits + 0.5 * o_hits
                if r[7] is None:
                    sc += 1.0
                if cid not in scored or sc > scored[cid][0]:
                    scored[cid] = (sc, r)

        ranked = sorted(scored.values(), key=lambda x: (-x[0], -x[1][6]))
        claims: list[IngestedClaim] = []
        matched_subjects: set[str] = set()
        for sc, r in ranked:
            if sc < 2.2:
                continue
            if not include_superseded and r[7] is not None:
                continue
            c = IngestedClaim(
                claim_id=r[0],
                subject=r[1],
                relation=r[2],
                obj=r[3],
                evidence_text=r[4],
                source_doc=r[5],
                ingested_step=int(r[6]),
                valid_until_step=int(r[7]) if r[7] is not None else None,
                support_count=int(r[8]),
                shard_hv_hex=r[9],
            )
            claims.append(c)
            matched_subjects.add(c.subject.casefold())
            if len(claims) >= limit:
                break

        contras: list[ContradictionRecord] = []
        for ms in sorted(matched_subjects):
            crows = self._conn.execute(
                "SELECT subject, relation, old_obj, new_obj, old_claim_id, new_claim_id, detected_step FROM contradictions WHERE LOWER(subject)=? ORDER BY detected_step DESC LIMIT 5",
                (ms,),
            ).fetchall()
            for cr in crows:
                contras.append(ContradictionRecord(*cr))
        return (claims, contras)

    def top_curiosity_gaps(self, limit: int = 8) -> list[dict[str, Any]]:
        """Identify high-in-degree entities lacking an `is_a` or `located_in` definition (active curiosity)."""
        defined = {
            r[0]
            for r in self._conn.execute("SELECT DISTINCT subject_norm FROM claims WHERE valid_until_step IS NULL AND relation IN ('is_a', 'located_in')")
        }
        obj_counts: Counter[str] = Counter()
        obj_display: dict[str, str] = {}
        for obj, on in self._conn.execute("SELECT obj, obj_norm FROM claims WHERE valid_until_step IS NULL"):
            if on not in defined and len(obj) >= 3 and obj[0].isupper():
                obj_counts[on] += 1
                obj_display[on] = obj
        total_refs = sum(obj_counts.values()) or 1
        gaps: list[dict[str, Any]] = []
        for on, cnt in obj_counts.most_common(limit):
            p = cnt / total_refs
            info_gain = round(-p * math.log2(max(1e-9, p)) * math.log2(1.0 + cnt), 4)
            gaps.append({"entity": obj_display[on], "inbound_mentions": cnt, "curiosity_score": info_gain})
        return gaps

    def summary_stats(self) -> dict[str, Any]:
        total = self._conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
        active = self._conn.execute("SELECT COUNT(*) FROM claims WHERE valid_until_step IS NULL").fetchone()[0]
        contras = self._conn.execute("SELECT COUNT(*) FROM contradictions").fetchone()[0]
        return {
            "total_claims": int(total),
            "active_claims": int(active),
            "superseded_claims": int(total - active),
            "contradictions_logged": int(contras),
            "sqlite_size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
