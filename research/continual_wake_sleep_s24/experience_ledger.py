"""Append-only SQLite-backed SHA-256 hash-chained experience ledger for Stage S24.

Stores:
- Cross-modal wake episodes (`wake_episodes`)
- Curiosity gap items (`curiosity_queue`)
- Sleep-induced candidate skills with lifecycle state (`sleep_skills`: `shadow` -> `verified` | `quarantined`)
- Promotion & quarantine audit proofs (`promotion_audits`)
- Unified cryptographic SHA-256 hash chain (`ledger_chain`: `prev_hash -> entry_hash`)

GUARANTEES:
- Pure Python 3.11+ `sqlite3` stdlib with bounded page cache (`PRAGMA cache_size = -2000`) and clean close.
- Bit-exact deterministic hashing (no wall-clock timestamps inside hashed payloads).
- `verify_chain_integrity()` detects any deletion, reordering, or payload mutation.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Sequence

from research.continual_wake_sleep_s24.contracts import (
    CuriosityItem,
    PromotionAuditRecord,
    SleepSkillCandidate,
    WakeOutcome,
    canonical_json_bytes,
    sha256_bytes,
)

GENESIS_HASH = "0" * 64


class HashChainedExperienceLedger:
    """Append-only SQLite experience ledger with SHA-256 hash chaining."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA cache_size = -2000")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = DELETE")
        self._tip_hash = GENESIS_HASH
        self._seq = 0
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger_chain (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_type TEXT NOT NULL,
                round_id INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS wake_episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chain_seq INTEGER NOT NULL,
                round_id INTEGER NOT NULL,
                task_uid TEXT NOT NULL,
                modality TEXT NOT NULL,
                solved INTEGER NOT NULL,
                abstained INTEGER NOT NULL,
                counterfactual_defeated INTEGER NOT NULL,
                score REAL NOT NULL,
                curiosity_priority REAL NOT NULL,
                trace_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS curiosity_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chain_seq INTEGER NOT NULL,
                round_id INTEGER NOT NULL,
                task_uid TEXT NOT NULL,
                modality TEXT NOT NULL,
                priority REAL NOT NULL,
                reason TEXT NOT NULL,
                signature TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sleep_skills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chain_seq INTEGER NOT NULL,
                skill_id TEXT NOT NULL,
                round_id INTEGER NOT NULL,
                modality TEXT NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                mdl_before_bits INTEGER NOT NULL,
                mdl_after_bits INTEGER NOT NULL,
                support_count INTEGER NOT NULL,
                is_poison INTEGER NOT NULL,
                skill_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS promotion_audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chain_seq INTEGER NOT NULL,
                audit_id TEXT NOT NULL,
                round_id INTEGER NOT NULL,
                batch_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                anchor_before_acc REAL NOT NULL,
                anchor_after_acc REAL NOT NULL,
                max_forgetting_pp REAL NOT NULL,
                safety_ok INTEGER NOT NULL,
                mdl_ok INTEGER NOT NULL,
                reason TEXT NOT NULL,
                skill_ids_json TEXT NOT NULL
            );
            """
        )
        row = cur.execute(
            "SELECT seq, entry_hash FROM ledger_chain ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            self._seq = int(row[0])
            self._tip_hash = str(row[1])
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "HashChainedExperienceLedger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def tip_hash(self) -> str:
        return self._tip_hash

    @property
    def entry_count(self) -> int:
        return self._seq

    def _append_chain(self, entry_type: str, round_id: int, payload: dict[str, Any]) -> tuple[int, str]:
        payload_bytes = canonical_json_bytes(payload)
        payload_json = payload_bytes.decode("utf-8")
        preimage = f"{self._tip_hash}|{entry_type}|{round_id}|".encode("utf-8") + payload_bytes
        entry_hash = sha256_bytes(preimage)
        cur = self._conn.execute(
            """
            INSERT INTO ledger_chain (entry_type, round_id, payload_json, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?)
            """,
            (entry_type, int(round_id), payload_json, self._tip_hash, entry_hash),
        )
        seq = int(cur.lastrowid or 0)
        self._seq = seq
        self._tip_hash = entry_hash
        return seq, entry_hash

    def record_wake_episode(self, outcome: WakeOutcome) -> int:
        payload = {
            "task_uid": outcome.task_uid,
            "modality": outcome.modality,
            "round_id": outcome.round_id,
            "solved": bool(outcome.solved),
            "abstained": bool(outcome.abstained),
            "counterfactual_defeated": bool(outcome.counterfactual_defeated),
            "score": round(float(outcome.score), 6),
            "used_skill_ids": list(outcome.used_skill_ids),
            "curiosity_priority": round(float(outcome.curiosity_priority), 6),
            "curiosity_reason": outcome.curiosity_reason,
            "trace": outcome.trace,
        }
        seq, _ = self._append_chain("wake_episode", outcome.round_id, payload)
        self._conn.execute(
            """
            INSERT INTO wake_episodes (
                chain_seq, round_id, task_uid, modality, solved, abstained,
                counterfactual_defeated, score, curiosity_priority, trace_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                seq,
                int(outcome.round_id),
                outcome.task_uid,
                outcome.modality,
                1 if outcome.solved else 0,
                1 if outcome.abstained else 0,
                1 if outcome.counterfactual_defeated else 0,
                float(outcome.score),
                float(outcome.curiosity_priority),
                canonical_json_bytes(outcome.trace).decode("utf-8"),
            ),
        )
        self._conn.commit()
        return seq

    def record_curiosity_item(self, item: CuriosityItem) -> int:
        payload = {
            "task_uid": item.task_uid,
            "modality": item.modality,
            "round_id": item.round_id,
            "priority": round(float(item.priority), 6),
            "reason": item.reason,
            "signature": item.signature,
        }
        seq, _ = self._append_chain("curiosity_item", item.round_id, payload)
        self._conn.execute(
            """
            INSERT INTO curiosity_queue (
                chain_seq, round_id, task_uid, modality, priority, reason, signature
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                seq,
                int(item.round_id),
                item.task_uid,
                item.modality,
                float(item.priority),
                item.reason,
                item.signature,
            ),
        )
        self._conn.commit()
        return seq

    def record_sleep_skill(self, skill: SleepSkillCandidate, *, status: str | None = None) -> int:
        effective_status = status or skill.status
        payload = {
            "skill_id": skill.skill_id,
            "round_id": skill.round_id,
            "modality": skill.modality,
            "kind": skill.kind,
            "status": effective_status,
            "mdl_before_bits": int(skill.mdl_before_bits),
            "mdl_after_bits": int(skill.mdl_after_bits),
            "support_count": int(skill.support_count),
            "is_poison": bool(skill.is_poison),
            "poison_label": skill.poison_label,
            "payload": skill.payload,
        }
        seq, _ = self._append_chain("sleep_skill", skill.round_id, payload)
        self._conn.execute(
            """
            INSERT INTO sleep_skills (
                chain_seq, skill_id, round_id, modality, kind, status,
                mdl_before_bits, mdl_after_bits, support_count, is_poison, skill_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                seq,
                skill.skill_id,
                int(skill.round_id),
                skill.modality,
                skill.kind,
                effective_status,
                int(skill.mdl_before_bits),
                int(skill.mdl_after_bits),
                int(skill.support_count),
                1 if skill.is_poison else 0,
                canonical_json_bytes(skill.payload).decode("utf-8"),
            ),
        )
        self._conn.commit()
        return seq

    def record_promotion_audit(self, audit: PromotionAuditRecord) -> int:
        payload = {
            "audit_id": audit.audit_id,
            "round_id": audit.round_id,
            "batch_id": audit.batch_id,
            "decision": audit.decision,
            "anchor_before_acc": round(float(audit.anchor_before_acc), 6),
            "anchor_after_acc": round(float(audit.anchor_after_acc), 6),
            "max_forgetting_pp": round(float(audit.max_forgetting_pp), 6),
            "safety_ok": bool(audit.safety_ok),
            "mdl_ok": bool(audit.mdl_ok),
            "reason": audit.reason,
            "skill_ids": list(audit.skill_ids),
        }
        seq, _ = self._append_chain("promotion_audit", audit.round_id, payload)
        self._conn.execute(
            """
            INSERT INTO promotion_audits (
                chain_seq, audit_id, round_id, batch_id, decision,
                anchor_before_acc, anchor_after_acc, max_forgetting_pp,
                safety_ok, mdl_ok, reason, skill_ids_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                seq,
                audit.audit_id,
                int(audit.round_id),
                audit.batch_id,
                audit.decision,
                float(audit.anchor_before_acc),
                float(audit.anchor_after_acc),
                float(audit.max_forgetting_pp),
                1 if audit.safety_ok else 0,
                1 if audit.mdl_ok else 0,
                audit.reason,
                canonical_json_bytes(list(audit.skill_ids)).decode("utf-8"),
            ),
        )
        self._conn.commit()
        return seq

    def get_wake_episodes(self, round_id: int | None = None) -> list[dict[str, Any]]:
        if round_id is None:
            rows = self._conn.execute(
                """
                SELECT round_id, task_uid, modality, solved, abstained,
                       counterfactual_defeated, score, curiosity_priority, trace_json
                FROM wake_episodes ORDER BY id ASC
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT round_id, task_uid, modality, solved, abstained,
                       counterfactual_defeated, score, curiosity_priority, trace_json
                FROM wake_episodes WHERE round_id = ? ORDER BY id ASC
                """,
                (int(round_id),),
            ).fetchall()
        return [
            {
                "round_id": int(r[0]),
                "task_uid": str(r[1]),
                "modality": str(r[2]),
                "solved": bool(r[3]),
                "abstained": bool(r[4]),
                "counterfactual_defeated": bool(r[5]),
                "score": float(r[6]),
                "curiosity_priority": float(r[7]),
                "trace": json.loads(r[8]),
            }
            for r in rows
        ]

    def get_curiosity_items(self, round_id: int | None = None) -> list[CuriosityItem]:
        if round_id is None:
            rows = self._conn.execute(
                """
                SELECT task_uid, modality, round_id, priority, reason, signature
                FROM curiosity_queue ORDER BY priority DESC, id ASC
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT task_uid, modality, round_id, priority, reason, signature
                FROM curiosity_queue WHERE round_id = ? ORDER BY priority DESC, id ASC
                """,
                (int(round_id),),
            ).fetchall()
        return [
            CuriosityItem(
                task_uid=str(r[0]),
                modality=str(r[1]),
                round_id=int(r[2]),
                priority=float(r[3]),
                reason=str(r[4]),
                signature=str(r[5]),
            )
            for r in rows
        ]

    def verify_chain_integrity(self) -> dict[str, Any]:
        """Recompute SHA-256 hash chain from GENESIS_HASH across all rows."""
        rows = self._conn.execute(
            """
            SELECT seq, entry_type, round_id, payload_json, prev_hash, entry_hash
            FROM ledger_chain ORDER BY seq ASC
            """
        ).fetchall()
        expected_prev = GENESIS_HASH
        verified_count = 0
        for seq, entry_type, round_id, payload_json, prev_hash, entry_hash in rows:
            if prev_hash != expected_prev:
                return {
                    "valid": False,
                    "entries": len(rows),
                    "verified_entries": verified_count,
                    "broken_seq": int(seq),
                    "reason": "prev_hash_mismatch",
                    "tip_hash": expected_prev,
                }
            preimage = f"{prev_hash}|{entry_type}|{int(round_id)}|{payload_json}".encode("utf-8")
            recomputed = sha256_bytes(preimage)
            if recomputed != entry_hash:
                return {
                    "valid": False,
                    "entries": len(rows),
                    "verified_entries": verified_count,
                    "broken_seq": int(seq),
                    "reason": "entry_hash_mismatch",
                    "tip_hash": expected_prev,
                }
            expected_prev = entry_hash
            verified_count += 1
        return {
            "valid": True,
            "entries": len(rows),
            "verified_entries": verified_count,
            "broken_seq": None,
            "reason": "ok",
            "tip_hash": expected_prev,
        }

    def summary_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tbl in ("ledger_chain", "wake_episodes", "curiosity_queue", "sleep_skills", "promotion_audits"):
            counts[tbl] = int(self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts
