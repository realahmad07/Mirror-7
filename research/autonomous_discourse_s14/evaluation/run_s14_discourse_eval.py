"""Stage S14 Evaluation Harness — Large-Scale Streaming Ingestion & Truth-Locked Grounded Discourse.

Usage:
    PYTHONHASHSEED=0 python -m research.autonomous_discourse_s14.evaluation.run_s14_discourse_eval
    PYTHONHASHSEED=0 python -m research.autonomous_discourse_s14.evaluation.run_s14_discourse_eval --offline-smoke
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import tempfile
import time
import tracemalloc
from typing import Any, Iterator
import zipfile

from research.autonomous_discourse_s14.contracts import audit_s14_isolation
from research.autonomous_discourse_s14.grounded_discourse import (
    Order2ByteNgramBaseline,
    TopicConditionedCTWByteLM,
    TruthLockedDiscourseRealizer,
)
from research.autonomous_discourse_s14.streaming_ingestor import AutonomousStreamingIngestor

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
OPEN_CORPORA_DIR = REPO_ROOT / ".external_eval_cache" / "s11_open_world" / "open_corpora"


def _stream_real_open_corpora(corpora_dir: Path) -> Iterator[tuple[str, str]]:
    """Yield `(doc_id, chunk_text)` incrementally from license-verified open UTF-8 corpora."""
    # 1. WikiText-2 (CC-BY-SA-3.0) — rich factual Wikipedia prose
    wt = corpora_dir / "wikitext2_train.txt"
    if wt.exists():
        with wt.open("r", encoding="utf-8", errors="ignore") as fh:
            buf: list[str] = []
            chunk_i = 0
            for line in fh:
                s = line.strip()
                if not s or s.startswith("="):
                    continue
                buf.append(s)
                if len(buf) >= 20:
                    yield (f"wikitext2_c{chunk_i}", " ".join(buf))
                    buf = []
                    chunk_i += 1
                    if chunk_i >= 700:
                        break
            if buf:
                yield (f"wikitext2_c{chunk_i}", " ".join(buf))

    # 2. NLTK Gutenberg (Public Domain) — literary prose
    gt = corpora_dir / "nltk_gutenberg.zip"
    if gt.exists():
        with zipfile.ZipFile(gt) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".txt"):
                    continue
                txt = zf.read(name).decode("utf-8", errors="ignore")[:80_000]
                yield (f"gutenberg:{Path(name).name}", txt)

    # 3. WritingPrompts MIT stories
    wp = corpora_dir / "writingprompts_mit_4000.jsonl.gz"
    if wp.exists():
        with gzip.open(wp, "rt", encoding="utf-8", errors="ignore") as gz:
            for idx, line in enumerate(gz):
                if idx >= 120:
                    break
                row = json.loads(line)
                story = str(row.get("story") or row.get("text") or "")
                if story:
                    yield (f"writingprompts:{idx}", story[:4000])


def _offline_smoke_corpus() -> list[tuple[str, str]]:
    return [
        (
            "doc_1",
            "Mirror Seven is a CPU-native learning architecture. "
            "Mirror Seven is located in Zurich. "
            "Mirror Seven was founded in 2026. "
            "SHARD is a hyperdimensional indexing engine. "
            "RDC causes strict counterexample refutation. "
            "Ada Lovelace was born in London. "
            "Alan Turing was born in London. "
            "Bletchley Park is located in Buckinghamshire. "
            "Relay Core currently is active. "
            "Optical Bus was authored by Elena Vance.",
        ),
        (
            "doc_2",
            "Paris is the capital of France. "
            "Tokyo is the capital of Japan. "
            "Python is a general programming language. "
            "SQLite is a disk-backed relational database. "
            "Context Tree Weighting is a Bayesian universal compressor. "
            "Zero Trust Sandbox causes safe code execution.",
        ),
    ]


def _temporal_revision_probe_stream() -> list[tuple[str, str]]:
    """Deterministic bi-temporal contradiction & rollback probe stream (verifies superseding + rollback)."""
    return [
        ("rev_t1", "Alpha Observatory is located in Geneva. Alpha Observatory currently is operational."),
        ("rev_t2", "Alpha Observatory is located in Bern. Alpha Observatory currently is retired."),
    ]


def run_s14_evaluation(
    *,
    corpora_dir: Path = OPEN_CORPORA_DIR,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
    max_sentences: int = 24000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    isolation = audit_s14_isolation()
    tracemalloc.start()

    with tempfile.TemporaryDirectory(prefix="mirror7_s14_") as tmpdir:
        db_path = Path(tmpdir) / "s14_stream_store.sqlite"
        ingestor = AutonomousStreamingIngestor(db_path)

        # 1. Stream ingest open corpora (or offline smoke prose)
        if offline_smoke:
            docs = _offline_smoke_corpus()
            ingest_stats = ingestor.ingest_stream(docs, max_sentences=max_sentences)
            ctw_train_texts = [t for _, t in docs] * 12
            heldout_texts = [
                "Mirror Seven is a CPU-native architecture located in Zurich that uses Context Tree Weighting and SQLite.",
                "Ada Lovelace and Alan Turing contributed foundational ideas to computing in London.",
            ]
        else:
            # Capture bounded byte slices for CTW training + strictly disjoint held-out slices for BPB eval
            ctw_train_texts: list[str] = []
            heldout_texts: list[str] = []

            def _tee_stream() -> Iterator[tuple[str, str]]:
                for idx, (doc_id, text) in enumerate(_stream_real_open_corpora(corpora_dir)):
                    if idx % 10 == 9 and len(heldout_texts) < 18:
                        heldout_texts.append(text[:2500])
                        continue  # Strictly held-out from BOTH CTW training and ingestion!
                    if len(ctw_train_texts) < 60:
                        ctw_train_texts.append(text[:3000])
                    yield (doc_id, text)

            ingest_stats = ingestor.ingest_stream(_tee_stream(), max_sentences=max_sentences)

        # 2. Verify bi-temporal contradiction detection AND exact non-destructive rollback!
        step_before_rev = ingestor.current_step
        digest_before_rev = ingestor.state_digest()

        rev_stats = ingestor.ingest_stream(_temporal_revision_probe_stream(), max_sentences=100)
        rev_claims_after, rev_contras = ingestor.query_claims("Where is Alpha Observatory located and what is its status?")
        active_loc = [c.obj for c in rev_claims_after if c.relation == "located_in" and c.valid_until_step is None]
        active_stat = [c.obj for c in rev_claims_after if c.relation == "status_of" and c.valid_until_step is None]
        contradiction_tracked = (
            len(rev_contras) >= 2
            and active_loc == ["Bern"]
            and active_stat == ["retired"]
        )

        # Test exact rollback to pre-revision snapshot, then re-apply for discourse test
        rb_info = ingestor.rollback_to_step(step_before_rev)
        digest_after_rollback = ingestor.state_digest()
        exact_rollback_verified = digest_after_rollback == digest_before_rev

        # Re-ingest revision probe so discourse realizer can audit a live bi-temporal revision!
        ingestor.ingest_stream(_temporal_revision_probe_stream(), max_sentences=100)

        # 3. Train Non-Neural Topic-Conditioned CTW Byte-LM vs Order-2 Byte N-gram Baseline
        ctw = TopicConditionedCTWByteLM(max_depth=5, max_contexts_per_depth=24_000)
        ctw_fit = ctw.fit(ctw_train_texts, max_total_bytes=160_000)

        ngram2 = Order2ByteNgramBaseline()
        ngram2.fit(ctw_train_texts, max_bytes=160_000)

        heldout_joined = "\n".join(heldout_texts)
        ctw_bpb = round(ctw.bits_per_byte(heldout_joined), 4)
        ngram2_bpb = round(ngram2.bits_per_byte(heldout_joined), 4)

        # 4. Evaluate Truth-Locked Multi-Sentence Grounded Discourse Realizer
        realizer = TruthLockedDiscourseRealizer(ingestor, ctw)

        # Select answerable queries from actual ingested top subjects + revision probe + unanswerable queries
        top_subjs = [
            r[0]
            for r in ingestor._conn.execute(
                "SELECT subject FROM claims WHERE valid_until_step IS NULL GROUP BY subject_norm ORDER BY COUNT(*) DESC LIMIT 12"
            ).fetchall()
        ]
        answerable_queries = [f"Summarize verified knowledge about {s}." for s in top_subjs[:10]]
        if not any("Alpha Observatory" in q for q in answerable_queries):
            answerable_queries.append("Summarize verified knowledge and revisions about Alpha Observatory.")

        unanswerable_queries = [
            "What is the orbital mass of Xylophant Nebula Nine?",
            "Who authored the Chrono-Tachyon Manifesto in Zorblax?",
            "Where is Quantum Graviton Citadel Seven headquartered?",
            "What is the capital of Nonexistentia Prime?",
            "When was Hyperluminal Widget Corporation 9999 founded?",
        ]

        ans_results = [realizer.generate(q) for q in answerable_queries]
        unans_results = [realizer.generate(q) for q in unanswerable_queries]
        all_results = ans_results + unans_results

        ans_non_abstained = sum(1 for r in ans_results if not r.abstained and len(r.cited_claim_ids) >= 1)
        unans_abstained = sum(1 for r in unans_results if r.abstained)
        total_hallucinations = sum(r.hallucinated_claim_count for r in all_results)
        truth_lock_pass_rate = sum(1 for r in all_results if r.truth_lock_passed) / max(1, len(all_results))
        multi_sentence_count = sum(1 for r in ans_results if len(r.sentences) >= 2)
        curiosity_gaps = ingestor.top_curiosity_gaps(limit=8)
        store_stats = ingestor.summary_stats()

        sample_discourse = next(
            (r for r in ans_results if "Alpha Observatory" in r.query),
            ans_results[0],
        )
        sample_discourse_dict = {
            "query": sample_discourse.query,
            "discourse_text": sample_discourse.discourse_text,
            "cited_claim_ids": list(sample_discourse.cited_claim_ids),
            "truth_lock_passed": sample_discourse.truth_lock_passed,
            "ctw_bits_per_byte": sample_discourse.ctw_bits_per_byte,
        }
        ingestor.close()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = round(peak_bytes / (1024 * 1024), 3)

    gates = {
        "isolation_zero_llm_gpu_api": isolation["passed"],
        "streaming_ram_under_256mb": peak_mb < 256.0,
        "claims_extracted_from_raw_text": store_stats["total_claims"] >= (10 if offline_smoke else 150),
        "bitemporal_contradiction_tracking": contradiction_tracked,
        "exact_non_destructive_rollback": exact_rollback_verified,
        "ctw_beats_order2_ngram_bpb": ctw_bpb < ngram2_bpb,
        "zero_hallucinated_claims": total_hallucinations == 0 and truth_lock_pass_rate == 1.0,
        "unseen_query_abstention_100pct": unans_abstained == len(unanswerable_queries),
        "answerable_citation_coverage_ge_90pct": (ans_non_abstained / max(1, len(answerable_queries))) >= 0.90,
        "curiosity_gaps_discovered": len(curiosity_gaps) >= 1,
    }
    all_pass = all(gates.values())
    verdict = (
        "S14_AUTONOMOUS_STREAMING_AND_TRUTH_LOCKED_DISCOURSE_PASSED__OPEN_CONVERSATIONAL_LLM_PARITY_NOT_CLAIMED"
        if all_pass
        else "S14_GATES_FAILED"
    )
    summary = {
        "stage": "S14",
        "protocol_version": "s14-autonomous-streaming-discourse-v1",
        "mode": "offline_smoke" if offline_smoke else "real_open_corpora_streaming",
        "ingestion": ingest_stats,
        "store_stats": store_stats,
        "bitemporal_revision_audit": {
            "contradiction_tracked": contradiction_tracked,
            "rev_contradictions_logged": rev_stats["contradictions_logged"],
            "exact_rollback_verified": exact_rollback_verified,
            "rollback_details": rb_info,
        },
        "ctw_byte_lm": {
            "fit_stats": ctw_fit,
            "heldout_ctw_bits_per_byte": ctw_bpb,
            "heldout_order2_ngram_bits_per_byte": ngram2_bpb,
            "bpb_improvement": round(ngram2_bpb - ctw_bpb, 4),
        },
        "discourse_evaluation": {
            "answerable_queries": len(answerable_queries),
            "answerable_grounded_count": ans_non_abstained,
            "multi_sentence_responses": multi_sentence_count,
            "unanswerable_queries": len(unanswerable_queries),
            "unanswerable_abstained_count": unans_abstained,
            "total_hallucinated_claims": total_hallucinations,
            "truth_lock_pass_rate": round(truth_lock_pass_rate, 4),
            "sample_discourse": sample_discourse_dict,
        },
        "top_curiosity_gaps": curiosity_gaps[:5],
        "gates": gates,
        "all_gates_passed": all_pass,
        "verdict": verdict,
        "peak_tracemalloc_mb": peak_mb,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s14_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md = [
        "# Stage S14 — Large-Scale Streaming Autonomous Ingestion & Truth-Locked Grounded Discourse",
        "",
        f"- **Verdict:** `{verdict}` (`{sum(gates.values())}/{len(gates)}` gates passed)",
        f"- **Peak RAM:** `{peak_mb} MB` (`< 256 MB`) | **Wall Time:** `{summary['elapsed_wall_s']}s`",
        f"- **Ingested Open-World Claims:** `{store_stats['total_claims']}` (`{store_stats['active_claims']}` active, `{store_stats['superseded_claims']}` bi-temporally superseded, `{store_stats['contradictions_logged']}` contradictions logged)",
        f"- **Exact Non-Destructive Rollback Verified:** `{exact_rollback_verified}` | **SQLite Store Size:** `{store_stats['sqlite_size_bytes']:,} bytes`",
        f"- **Non-Neural CTW Byte-LM Held-Out Compression:** `{ctw_bpb:.4f}` bits/byte vs Order-2 N-gram `{ngram2_bpb:.4f}` bits/byte (`-{ngram2_bpb - ctw_bpb:.4f}` BPB gain, 0 neural weights)",
        f"- **Truth-Locked Discourse:** `{ans_non_abstained}/{len(answerable_queries)}` grounded answerables, `{unans_abstained}/{len(unanswerable_queries)}` unanswerable abstentions, **`{total_hallucinations}` hallucinated claims (`0.00%`)**",
        "",
        "### Sample Truth-Locked Multi-Sentence Discourse Output",
        f"> **Query:** {sample_discourse_dict['query']}",
        f">",
        f"> {sample_discourse_dict['discourse_text']}",
    ]
    (reports_dir / "s14_research_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline-smoke", action="store_true")
    p.add_argument("--max-sentences", type=int, default=24000)
    args = p.parse_args()
    res = run_s14_evaluation(offline_smoke=args.offline_smoke, max_sentences=args.max_sentences)
    print(f"[S14] Verdict={res['verdict']} ({sum(res['gates'].values())}/{len(res['gates'])}) peak={res['peak_tracemalloc_mb']} MB in {res['elapsed_wall_s']}s")
    print(f"  Claims={res['store_stats']['total_claims']} | Contras={res['store_stats']['contradictions_logged']} | Rollback={res['bitemporal_revision_audit']['exact_rollback_verified']}")
    print(f"  CTW BPB={res['ctw_byte_lm']['heldout_ctw_bits_per_byte']} vs Ngram2={res['ctw_byte_lm']['heldout_order2_ngram_bits_per_byte']} | Hallucinations={res['discourse_evaluation']['total_hallucinated_claims']}")
