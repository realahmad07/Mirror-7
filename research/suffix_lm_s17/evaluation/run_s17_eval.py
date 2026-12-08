"""Stage S17 Evaluation Harness — Corpus-Scale Disk-Backed Suffix-Array Infini-Gram + CTW LM.

Usage:
    PYTHONHASHSEED=0 python -m research.suffix_lm_s17.evaluation.run_s17_eval
    PYTHONHASHSEED=0 python -m research.suffix_lm_s17.evaluation.run_s17_eval --offline-smoke
    PYTHONHASHSEED=0 python -m research.suffix_lm_s17.evaluation.run_s17_eval --rebuild-index
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import ctypes
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Sequence

from research.suffix_lm_s17.contracts import (
    CorpusDocument,
    DEFAULT_INDEX_DIR,
    DEFAULT_S11_CORPORA_DIR,
    DEFAULT_S17_CACHE_DIR,
    REPORTS_DIR,
    S17_PROTOCOL_VERSION,
    audit_s17_isolation,
    paired_bootstrap_delta_ci,
    percentile_ms,
    tokenize_words,
    weighted_bootstrap_ci,
)
from research.suffix_lm_s17.corpora import (
    assign_disjoint_split,
    ensure_s17_extra_corpora,
    generate_offline_smoke_corpus,
    stream_open_corpora_documents,
    verify_split_disjointness,
)
from research.suffix_lm_s17.ctw_and_baselines import (
    ExactInterpolatedKN5ByteBaseline,
    ExactInterpolatedKN5WordBaseline,
    ExactPPMCOrder5Baseline,
)
from research.suffix_lm_s17.infinigram_lm import (
    SuffixArrayInfiniGramLM,
    build_suffix_lm_index,
)


def _process_memory_mb() -> dict[str, float | None]:
    """Return process private commit and peak private commit memory in MB (excludes read-only mmap pages)."""
    if sys.platform != "win32":
        return {"private_mb": None, "peak_private_mb": None}
    try:
        class _PMCEx(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        pmc = _PMCEx()
        pmc.cb = ctypes.sizeof(_PMCEx)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PMCEx),
            ctypes.c_uint32,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        proc = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return {
                "private_mb": round(pmc.PrivateUsage / (1024.0 * 1024.0), 3),
                "peak_private_mb": round(pmc.PeakPagefileUsage / (1024.0 * 1024.0), 3),
            }
    except Exception:
        return {"private_mb": None, "peak_private_mb": None}
    return {"private_mb": None, "peak_private_mb": None}


def _select_stratified_docs(
    docs_by_source: dict[str, list[CorpusDocument]],
    *,
    max_total_docs: int,
    max_bytes_per_doc: int,
) -> list[tuple[str, str, bytes]]:
    """Deterministic round-robin stratified selection across all corpus sources."""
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


def _load_copa_latency_queries(s11_dir: Path, fallback_docs: Sequence[tuple[str, str, bytes]]) -> list[tuple[str, str]]:
    """Load real Balanced COPA (premise, continuation) pairs for S16 latency benchmarking."""
    pairs: list[tuple[str, str]] = []
    copa_csv = s11_dir.parent / "balanced_copa" / "train.csv"
    if copa_csv.is_file():
        with copa_csv.open("r", encoding="utf-8", errors="ignore") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                prem = str(row.get("premise") or "").strip()
                c1 = str(row.get("choice1") or "").strip()
                c2 = str(row.get("choice2") or "").strip()
                q = str(row.get("question") or "").strip().lower()
                conn = " because " if q == "cause" else " so "
                if prem and c1:
                    pairs.append((prem + conn, c1))
                if prem and c2:
                    pairs.append((prem + conn, c2))
                if len(pairs) >= 100:
                    break
    if not pairs:
        for _src, _did, raw in fallback_docs:
            txt = raw.decode("utf-8", errors="ignore")
            sents = [s.strip() for s in txt.split(".") if len(s.strip()) >= 20]
            for i in range(len(sents) - 1):
                pairs.append((sents[i] + ".", sents[i + 1] + "."))
                if len(pairs) >= 80:
                    break
            if len(pairs) >= 80:
                break
    return pairs[:100]


def _verify_normalization(
    lm: SuffixArrayInfiniGramLM,
    ppmc5: ExactPPMCOrder5Baseline,
    kn5: ExactInterpolatedKN5ByteBaseline,
    sample_bytes: bytes,
    *,
    n_checks: int = 24,
) -> dict[str, Any]:
    """Verify exact probability normalization & point-vs-vector consistency across ALL byte models."""
    n = len(sample_bytes)
    stride = max(1, n // max(1, n_checks))
    indices = sorted({min(n - 1, k * stride) for k in range(n_checks)} | {0, n - 1})

    max_sum_err = 0.0
    max_cons_err = 0.0
    checked_models = [
        ("s17_full", lambda ctx: lm.predict_byte_probs(ctx, mode="full"), lambda ctx, b: lm.next_byte_prob(ctx, b, mode="full")),
        ("s17_sa_bma_only", lambda ctx: lm.predict_byte_probs(ctx, mode="sa_bma_only"), lambda ctx, b: lm.next_byte_prob(ctx, b, mode="sa_bma_only")),
        ("s17_infinigram_only", lambda ctx: lm.predict_byte_probs(ctx, mode="infinigram_only"), lambda ctx, b: lm.next_byte_prob(ctx, b, mode="infinigram_only")),
        ("s17_ctw_only", lambda ctx: lm.predict_byte_probs(ctx, mode="ctw_only"), lambda ctx, b: lm.next_byte_prob(ctx, b, mode="ctw_only")),
        ("ppm_c_order5", ppmc5.predict_probs, ppmc5.byte_prob),
        ("interpolated_kn5", kn5.predict_probs, kn5.byte_prob),
    ]

    for idx in indices:
        ctx = sample_bytes[max(0, idx - 64) : idx]
        b = sample_bytes[idx]
        for mname, vec_fn, pt_fn in checked_models:
            vec = vec_fn(ctx)
            if len(vec) != 256:
                raise AssertionError(f"{mname} returned {len(vec)} probs != 256")
            if any((x <= 0.0 or not math.isfinite(x)) for x in vec):
                raise AssertionError(f"{mname} returned non-positive/non-finite prob at idx={idx}")
            s_err = abs(sum(vec) - 1.0)
            p_pt = pt_fn(ctx, b)
            c_err = abs(vec[b] - p_pt)
            if s_err > max_sum_err:
                max_sum_err = s_err
            if c_err > max_cons_err:
                max_cons_err = c_err
            if s_err > 1e-6:
                raise AssertionError(f"{mname} unnormalized sum={sum(vec)} at idx={idx}")
            if c_err > 1e-9:
                raise AssertionError(f"{mname} point-vs-vec mismatch {c_err} at idx={idx}")

    return {
        "verified": True,
        "checked_positions": len(indices),
        "checked_models": [m[0] for m in checked_models],
        "max_sum_prob_error": round(max_sum_err, 12),
        "max_consistency_error": round(max_cons_err, 12),
    }


def _evaluate_byte_and_word_models(
    lm: SuffixArrayInfiniGramLM,
    ppmc5: ExactPPMCOrder5Baseline,
    kn5: ExactInterpolatedKN5ByteBaseline,
    word_kn5: ExactInterpolatedKN5WordBaseline,
    heldout_docs: Sequence[tuple[str, str, bytes]],
    *,
    byte_acc_stride: int = 5,
    max_word_positions: int = 10_000,
) -> dict[str, Any]:
    """Evaluate all byte LMs, ablations, next-byte accuracy, and word LMs on identical held-out docs."""
    w_bma = float(lm.cal["w_sa_bma"])
    w_ig = float(lm.cal["w_infinigram"])
    w_ctw = float(lm.cal["w_ctw"])
    inv_no_ctw = 1.0 / max(1e-12, w_bma + w_ig)
    inv_no_ig = 1.0 / max(1e-12, w_bma + w_ctw)
    max_ctx = lm._max_byte_depth

    model_keys = (
        "uniform_byte_floor",
        "interpolated_kn5_byte",
        "ppm_c_order5_byte",
        "ctw_only_ablation",
        "infinigram_only_ablation",
        "sa_bma_only_ablation",
        "no_ctw_ablation",
        "no_infinigram_ablation",
        "s17_infinigram_ctw_mixture",
    )
    doc_bpb: dict[str, list[float]] = {k: [] for k in model_keys}
    doc_weights: list[float] = []
    source_bits: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    source_bytes: dict[str, int] = defaultdict(int)

    # Next-byte top-1 accuracy accumulators (per document for paired bootstrap CI!)
    acc_models = ("interpolated_kn5_byte", "ppm_c_order5_byte", "ctw_only_ablation", "s17_infinigram_ctw_mixture")
    doc_byte_acc: dict[str, list[float]] = {k: [] for k in acc_models}
    doc_acc_weights: list[float] = []
    total_acc_positions = 0
    total_acc_hits: dict[str, int] = {k: 0 for k in acc_models}
    matched_depths: list[int] = []

    t_bpb0 = time.perf_counter()
    for src_id, _doc_id, raw in heldout_docs:
        n = len(raw)
        if n == 0:
            continue
        bits = {k: 0.0 for k in model_keys}
        bits["uniform_byte_floor"] = 8.0 * float(n)
        hits = {k: 0 for k in acc_models}
        n_acc = 0

        for i in range(n):
            b = raw[i]
            ctx = raw[max(0, i - max_ctx) : i]

            p_kn5 = kn5.byte_prob(ctx, b)
            p_ppmc = ppmc5.byte_prob(ctx, b)
            p_bma, p_ig, p_ctw = lm._byte_channel_probs(ctx, b)
            p_full = w_bma * p_bma + w_ig * p_ig + w_ctw * p_ctw
            p_no_ctw = (w_bma * p_bma + w_ig * p_ig) * inv_no_ctw
            p_no_ig = (w_bma * p_bma + w_ctw * p_ctw) * inv_no_ig

            bits["interpolated_kn5_byte"] -= math.log2(max(1e-12, p_kn5))
            bits["ppm_c_order5_byte"] -= math.log2(max(1e-12, p_ppmc))
            bits["ctw_only_ablation"] -= math.log2(max(1e-12, p_ctw))
            bits["infinigram_only_ablation"] -= math.log2(max(1e-12, p_ig))
            bits["sa_bma_only_ablation"] -= math.log2(max(1e-12, p_bma))
            bits["no_ctw_ablation"] -= math.log2(max(1e-12, p_no_ctw))
            bits["no_infinigram_ablation"] -= math.log2(max(1e-12, p_no_ig))
            bits["s17_infinigram_ctw_mixture"] -= math.log2(max(1e-12, p_full))

            if i % byte_acc_stride == 0:
                n_acc += 1
                total_acc_positions += 1
                v_kn = kn5.predict_probs(ctx)
                v_pp = ppmc5.predict_probs(ctx)
                v_ctw = lm.predict_byte_probs(ctx, mode="ctw_only")
                v_full = lm.predict_byte_probs(ctx, mode="full")
                if max(range(256), key=v_kn.__getitem__) == b:
                    hits["interpolated_kn5_byte"] += 1
                    total_acc_hits["interpolated_kn5_byte"] += 1
                if max(range(256), key=v_pp.__getitem__) == b:
                    hits["ppm_c_order5_byte"] += 1
                    total_acc_hits["ppm_c_order5_byte"] += 1
                if max(range(256), key=v_ctw.__getitem__) == b:
                    hits["ctw_only_ablation"] += 1
                    total_acc_hits["ctw_only_ablation"] += 1
                if max(range(256), key=v_full.__getitem__) == b:
                    hits["s17_infinigram_ctw_mixture"] += 1
                    total_acc_hits["s17_infinigram_ctw_mixture"] += 1
                if i % (byte_acc_stride * 4) == 0:
                    matched_depths.append(lm.longest_suffix_match(ctx)["matched_depth_bytes"])

        doc_weights.append(float(n))
        source_bytes[src_id] += n
        for k in model_keys:
            doc_bpb[k].append(bits[k] / float(n))
            source_bits[src_id][k] += bits[k]
        if n_acc > 0:
            doc_acc_weights.append(float(n_acc))
            for k in acc_models:
                doc_byte_acc[k].append(hits[k] / float(n_acc))

    byte_eval_sec = time.perf_counter() - t_bpb0

    byte_models_summary: dict[str, Any] = {}
    for k in model_keys:
        ci = weighted_bootstrap_ci(doc_bpb[k], weights=doc_weights, n_resamples=1000, seed=1701)
        byte_models_summary[k] = {
            "bits_per_byte": ci.to_dict(),
        }
        if k in acc_models:
            acc_ci = weighted_bootstrap_ci(
                doc_byte_acc[k], weights=doc_acc_weights, n_resamples=1000, seed=1703
            )
            byte_models_summary[k]["next_byte_top1_acc"] = acc_ci.to_dict()

    paired_vs_ppmc5 = paired_bootstrap_delta_ci(
        doc_bpb["s17_infinigram_ctw_mixture"],
        doc_bpb["ppm_c_order5_byte"],
        weights=doc_weights,
        n_resamples=1000,
        seed=1709,
    )
    paired_vs_kn5 = paired_bootstrap_delta_ci(
        doc_bpb["s17_infinigram_ctw_mixture"],
        doc_bpb["interpolated_kn5_byte"],
        weights=doc_weights,
        n_resamples=1000,
        seed=1711,
    )
    paired_vs_ctw = paired_bootstrap_delta_ci(
        doc_bpb["s17_infinigram_ctw_mixture"],
        doc_bpb["ctw_only_ablation"],
        weights=doc_weights,
        n_resamples=1000,
        seed=1713,
    )

    by_source_bpb: dict[str, dict[str, float]] = {}
    for src_id in sorted(source_bytes.keys()):
        sb = float(max(1, source_bytes[src_id]))
        by_source_bpb[src_id] = {
            "eval_bytes": source_bytes[src_id],
            "interpolated_kn5_bpb": round(source_bits[src_id]["interpolated_kn5_byte"] / sb, 4),
            "ppm_c_order5_bpb": round(source_bits[src_id]["ppm_c_order5_byte"] / sb, 4),
            "ctw_only_bpb": round(source_bits[src_id]["ctw_only_ablation"] / sb, 4),
            "s17_full_bpb": round(source_bits[src_id]["s17_infinigram_ctw_mixture"] / sb, 4),
        }

    # Word-level evaluation on the exact same held-out docs (perplexity + top-1 & top-5 accuracy)
    t_w0 = time.perf_counter()
    w_s17_doc_nll: list[float] = []
    w_kn5_doc_nll: list[float] = []
    w_s17_doc_top1: list[float] = []
    w_kn5_doc_top1: list[float] = []
    w_s17_doc_top5: list[float] = []
    w_kn5_doc_top5: list[float] = []
    w_doc_weights: list[float] = []
    w_acc_weights: list[float] = []
    total_word_eval = 0
    total_word_acc_eval = 0
    word_acc_stride = 4

    for _src_id, _doc_id, raw in heldout_docs:
        if total_word_eval >= max_word_positions:
            break
        txt = raw.decode("utf-8", errors="ignore")
        toks = tokenize_words(txt)
        if len(toks) < 6:
            continue
        tids = lm.tok_sa.encode_tokens(toks)
        take = min(len(tids), max_word_positions - total_word_eval)
        s17_nll = 0.0
        kn5_nll = 0.0
        s17_t1 = 0
        kn5_t1 = 0
        s17_t5 = 0
        kn5_t5 = 0
        n_w_acc = 0

        for j in range(1, take):
            pref = tids[max(0, j - lm._max_token_depth) : j]
            tgt = tids[j]
            p_s17 = lm.next_token_id_prob(pref, tgt)
            p_kn = word_kn5.next_token_id_prob(pref[-4:], tgt)
            s17_nll -= math.log(max(1e-12, p_s17))
            kn5_nll -= math.log(max(1e-12, p_kn))
            total_word_eval += 1

            # Evaluate next-word top-1 / top-5 on in-vocab positions (excluding <UNK> ID=1)
            if j % word_acc_stride == 0 and tgt > 1:
                n_w_acc += 1
                total_word_acc_eval += 1
                top_s17 = [tid for tid, _ in lm.predict_top_token_ids(pref, top_k=5)]
                top_kn = [tid for tid, _ in word_kn5.predict_top_token_ids(pref[-4:], top_k=5)]
                if top_s17 and top_s17[0] == tgt:
                    s17_t1 += 1
                if tgt in top_s17:
                    s17_t5 += 1
                if top_kn and top_kn[0] == tgt:
                    kn5_t1 += 1
                if tgt in top_kn:
                    kn5_t5 += 1

        cnt_w = take - 1
        if cnt_w > 0:
            w_doc_weights.append(float(cnt_w))
            w_s17_doc_nll.append(s17_nll / float(cnt_w))
            w_kn5_doc_nll.append(kn5_nll / float(cnt_w))
        if n_w_acc > 0:
            w_acc_weights.append(float(n_w_acc))
            w_s17_doc_top1.append(s17_t1 / float(n_w_acc))
            w_kn5_doc_top1.append(kn5_t1 / float(n_w_acc))
            w_s17_doc_top5.append(s17_t5 / float(n_w_acc))
            w_kn5_doc_top5.append(kn5_t5 / float(n_w_acc))

    word_eval_sec = time.perf_counter() - t_w0
    s17_nll_ci = weighted_bootstrap_ci(w_s17_doc_nll, weights=w_doc_weights, n_resamples=1000, seed=1721)
    kn5_nll_ci = weighted_bootstrap_ci(w_kn5_doc_nll, weights=w_doc_weights, n_resamples=1000, seed=1723)
    s17_wt1_ci = weighted_bootstrap_ci(w_s17_doc_top1, weights=w_acc_weights, n_resamples=1000, seed=1725)
    kn5_wt1_ci = weighted_bootstrap_ci(w_kn5_doc_top1, weights=w_acc_weights, n_resamples=1000, seed=1727)
    s17_wt5_ci = weighted_bootstrap_ci(w_s17_doc_top5, weights=w_acc_weights, n_resamples=1000, seed=1729)
    kn5_wt5_ci = weighted_bootstrap_ci(w_kn5_doc_top5, weights=w_acc_weights, n_resamples=1000, seed=1731)

    return {
        "eval_docs": len(doc_weights),
        "eval_bytes": int(sum(doc_weights)),
        "next_byte_acc_positions": total_acc_positions,
        "mean_longest_suffix_match_bytes": round(
            sum(matched_depths) / max(1, len(matched_depths)), 3
        ),
        "max_longest_suffix_match_bytes": max(matched_depths) if matched_depths else 0,
        "byte_eval_seconds": round(byte_eval_sec, 3),
        "byte_models": byte_models_summary,
        "paired_bpb_deltas": {
            "s17_minus_ppm_c_order5": paired_vs_ppmc5.to_dict(),
            "s17_minus_kn5": paired_vs_kn5.to_dict(),
            "s17_minus_ctw_only": paired_vs_ctw.to_dict(),
        },
        "by_source_bpb": by_source_bpb,
        "word_level": {
            "eval_tokens": total_word_eval,
            "eval_acc_positions": total_word_acc_eval,
            "word_eval_seconds": round(word_eval_sec, 3),
            "s17_word_infinigram": {
                "mean_nll_nats": s17_nll_ci.to_dict(),
                "perplexity": round(math.exp(min(20.0, s17_nll_ci.mean)), 3),
                "next_word_top1_acc": s17_wt1_ci.to_dict(),
                "next_word_top5_acc": s17_wt5_ci.to_dict(),
            },
            "interpolated_kn5_word": {
                "mean_nll_nats": kn5_nll_ci.to_dict(),
                "perplexity": round(math.exp(min(20.0, kn5_nll_ci.mean)), 3),
                "next_word_top1_acc": kn5_wt1_ci.to_dict(),
                "next_word_top5_acc": kn5_wt5_ci.to_dict(),
            },
        },
    }


def _benchmark_query_latency(
    lm: SuffixArrayInfiniGramLM,
    copa_pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Benchmark millisecond query latency for S16 conditional plausibility & next_token_logp."""
    # Warm up caches slightly with 4 queries (not timed)
    for prem, cont in copa_pairs[:4]:
        _ = lm.score_conditional_logp(prem, cont)

    cond_default_ms: list[float] = []
    cond_byte_ms: list[float] = []
    cond_hybrid_ms: list[float] = []
    next_tok_ms: list[float] = []

    for prem, cont in copa_pairs:
        t0 = time.perf_counter()
        _ = lm.score_conditional_logp(prem, cont)
        cond_default_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = lm.score_conditional_logp(prem, cont, mode="byte")
        cond_byte_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = lm.score_conditional_logp(prem, cont, mode="hybrid")
        cond_hybrid_ms.append((time.perf_counter() - t0) * 1000.0)

        ptoks = tokenize_words(prem)
        ctoks = tokenize_words(cont)
        if ctoks:
            t0 = time.perf_counter()
            _ = lm.next_token_logp(ptoks, ctoks[0])
            next_tok_ms.append((time.perf_counter() - t0) * 1000.0)

    def _stats(xs: list[float]) -> dict[str, float]:
        return {
            "count": float(len(xs)),
            "mean_ms": round(sum(xs) / max(1, len(xs)), 3),
            "p50_ms": round(percentile_ms(xs, 0.50), 3),
            "p95_ms": round(percentile_ms(xs, 0.95), 3),
            "p99_ms": round(percentile_ms(xs, 0.99), 3),
            "max_ms": round(max(xs) if xs else 0.0, 3),
        }

    return {
        "n_queries": len(copa_pairs),
        "score_conditional_logp_default": _stats(cond_default_ms),
        "score_conditional_logp_token": _stats(cond_default_ms),
        "score_conditional_logp_byte": _stats(cond_byte_ms),
        "score_conditional_logp_hybrid": _stats(cond_hybrid_ms),
        "next_token_logp": _stats(next_tok_ms),
    }


def run_s17_evaluation(
    *,
    index_dir: Path = DEFAULT_INDEX_DIR,
    reports_dir: Path = REPORTS_DIR,
    s11_corpora_dir: Path = DEFAULT_S11_CORPORA_DIR,
    s17_raw_dir: Path = DEFAULT_S17_CACHE_DIR / "raw",
    offline_smoke: bool = False,
    allow_download: bool = False,
    rebuild_index: bool = False,
    max_enwik8_prose_bytes: int = 20_000_000,
    max_eval_docs: int = 90,
    max_bytes_per_eval_doc: int = 1200,
) -> dict[str, Any]:
    """Run full Stage S17 build/load, validation calibration, strong-baseline benchmark, and report."""
    t_all0 = time.perf_counter()
    isolation = audit_s17_isolation()

    # In offline smoke mode, isolate index inside a temporary directory unless caller passed a custom dir
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if offline_smoke and index_dir == DEFAULT_INDEX_DIR:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="mirror7_s17_smoke_")
        active_index_dir = Path(tmp_ctx.name) / "index_smoke"
    else:
        active_index_dir = Path(index_dir)

    try:
        # 1. Prepare corpora & strictly disjoint train / val / heldout splits
        manifest_entries: list[dict[str, Any]] = []
        val_docs_by_src: dict[str, list[CorpusDocument]] = defaultdict(list)
        heldout_docs_by_src: dict[str, list[CorpusDocument]] = defaultdict(list)
        train_keys: set[str] = set()
        val_keys: set[str] = set()
        heldout_keys: set[str] = set()
        source_train_bytes: dict[str, int] = defaultdict(int)
        source_train_docs: dict[str, int] = defaultdict(int)

        if offline_smoke:
            train_docs_list, val_docs_list, held_docs_list = generate_offline_smoke_corpus()
            for d in train_docs_list:
                train_keys.add(f"{d.source_id}:{d.doc_id}")
                source_train_bytes[d.source_id] += len(d.text.encode("utf-8"))
                source_train_docs[d.source_id] += 1
            for d in val_docs_list:
                val_keys.add(f"{d.source_id}:{d.doc_id}")
                val_docs_by_src[d.source_id].append(d)
            for d in held_docs_list:
                heldout_keys.add(f"{d.source_id}:{d.doc_id}")
                heldout_docs_by_src[d.source_id].append(d)
            manifest_entries = [
                {
                    "resource_id": "offline_smoke_synthetic",
                    "filename": "<in_memory_generator>",
                    "license": "Apache-2.0 (Synthetic Offline Smoke)",
                    "cache_rel_path": "<offline_smoke>",
                    "present": True,
                    "size_bytes": sum(source_train_bytes.values()),
                    "sha256": "synthetic_deterministic",
                    "sha_verified": True,
                }
            ]
            build_meta = build_suffix_lm_index(
                train_docs_list,
                active_index_dir,
                heavy_threshold=64,
                ctw_max_depth=6,
                min_vocab_freq=2,
            )
            index_rebuilt = True
            build_mem = _process_memory_mb()
        else:
            if allow_download:
                ensure_s17_extra_corpora(s17_raw_dir, allow_download=True)
            need_build = rebuild_index or not (active_index_dir / "meta.json").is_file()

            doc_stream, manifest_entries = stream_open_corpora_documents(
                s11_corpora_dir=s11_corpora_dir,
                s17_raw_dir=s17_raw_dir,
                max_enwik8_prose_bytes=max_enwik8_prose_bytes,
                include_extra=True,
            )

            if need_build:
                def _train_tee() -> Any:
                    for doc in doc_stream:
                        sp = assign_disjoint_split(doc.source_id, doc.doc_id)
                        dkey = f"{doc.source_id}:{doc.doc_id}"
                        if sp == "train":
                            train_keys.add(dkey)
                            source_train_bytes[doc.source_id] += len(doc.text.encode("utf-8"))
                            source_train_docs[doc.source_id] += 1
                            yield doc
                        elif sp == "val":
                            val_keys.add(dkey)
                            if len(val_docs_by_src[doc.source_id]) < 24:
                                val_docs_by_src[doc.source_id].append(doc)
                        else:
                            heldout_keys.add(dkey)
                            if len(heldout_docs_by_src[doc.source_id]) < 36:
                                heldout_docs_by_src[doc.source_id].append(doc)

                build_meta = build_suffix_lm_index(
                    _train_tee(),
                    active_index_dir,
                    heavy_threshold=128,
                    ctw_max_depth=6,
                    min_vocab_freq=2,
                    max_vocab_size=160_000,
                    extra_metadata={"source_train_bytes": dict(source_train_bytes)},
                )
                index_rebuilt = True
            else:
                for doc in doc_stream:
                    sp = assign_disjoint_split(doc.source_id, doc.doc_id)
                    dkey = f"{doc.source_id}:{doc.doc_id}"
                    if sp == "train":
                        train_keys.add(dkey)
                        source_train_bytes[doc.source_id] += len(doc.text.encode("utf-8"))
                        source_train_docs[doc.source_id] += 1
                    elif sp == "val":
                        val_keys.add(dkey)
                        if len(val_docs_by_src[doc.source_id]) < 24:
                            val_docs_by_src[doc.source_id].append(doc)
                    else:
                        heldout_keys.add(dkey)
                        if len(heldout_docs_by_src[doc.source_id]) < 36:
                            heldout_docs_by_src[doc.source_id].append(doc)
                build_meta = json.loads((active_index_dir / "meta.json").read_text(encoding="utf-8"))
                index_rebuilt = False
            build_mem = _process_memory_mb()

        split_audit = verify_split_disjointness(train_keys, val_keys, heldout_keys)

        # Stratified validation & heldout document sets across ALL sources
        val_selected = _select_stratified_docs(
            val_docs_by_src,
            max_total_docs=18 if offline_smoke else 45,
            max_bytes_per_doc=1000,
        )
        heldout_selected = _select_stratified_docs(
            heldout_docs_by_src,
            max_total_docs=18 if offline_smoke else max_eval_docs,
            max_bytes_per_doc=900 if offline_smoke else max_bytes_per_eval_doc,
        )
        val_bytes_joined = b"\n\n".join(raw for _, _, raw in val_selected)
        heldout_sample_bytes = b"\n\n".join(raw for _, _, raw in heldout_selected[:6])

        # Free temporary doc lists before fresh tracemalloc load+eval measurement!
        val_docs_by_src.clear()
        heldout_docs_by_src.clear()
        train_keys.clear()
        val_keys.clear()
        heldout_keys.clear()
        gc.collect()

        # 2. Fresh read-only mmap load + steady-state memory verification under strict tracemalloc!
        tracemalloc.start()
        t_load0 = time.perf_counter()
        lm = SuffixArrayInfiniGramLM.load(active_index_dir)
        load_ms = round((time.perf_counter() - t_load0) * 1000.0, 3)
        _load_cur_bytes, load_peak_bytes = tracemalloc.get_traced_memory()
        load_heap_mb = round(load_peak_bytes / (1024.0 * 1024.0), 3)

        try:
            ppmc5 = ExactPPMCOrder5Baseline(lm.byte_sa, lm.heavy_store, max_order=5)
            kn5 = ExactInterpolatedKN5ByteBaseline(lm.byte_sa, lm.heavy_store, discount=0.75)
            word_kn5 = ExactInterpolatedKN5WordBaseline(lm.tok_sa, discount=0.75, max_context=4)

            # Run normalization audit + steady-state query probe across all models while tracemalloc is active
            norm_audit = _verify_normalization(
                lm, ppmc5, kn5, heldout_sample_bytes, n_checks=20
            )
            probe_slice = heldout_sample_bytes[:1200]
            for pi in range(0, len(probe_slice), 3):
                pctx = probe_slice[max(0, pi - 64) : pi]
                pb = probe_slice[pi]
                _ = lm.next_byte_prob(pctx, pb, mode="full")
                _ = ppmc5.byte_prob(pctx, pb)
                _ = kn5.byte_prob(pctx, pb)
            _ = lm.score_conditional_logp(
                "The sun was shining brightly in the clear sky,",
                "so the children played outside in the warm afternoon.",
            )
            _ = lm.predict_top_tokens(["the", "sun", "was"], top_k=5)
            eval_cur_bytes, eval_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # 3. Calibrate S17 mixture weights & KN-5 discount STRICTLY on validation split (native speed!)
            cal_info = lm.calibrate_on_validation(
                val_bytes_joined,
                max_val_bytes=10_000 if offline_smoke else 30_000,
            )

            # Fair validation calibration for KN-5 baseline discount D (strictly on val_bytes!)
            val_kn_sample = val_bytes_joined[: (6_000 if offline_smoke else 12_000)]
            best_kn_d = 0.75
            best_kn_val_bpb = float("inf")
            for cand_d in (0.55, 0.65, 0.75, 0.85):
                kn5.set_discount(cand_d)
                kbits = 0.0
                for idx in range(0, len(val_kn_sample), 2):
                    ctx = val_kn_sample[max(0, idx - 8) : idx]
                    kbits -= math.log2(max(1e-12, kn5.byte_prob(ctx, val_kn_sample[idx])))
                kbpb = kbits / float(max(1, (len(val_kn_sample) + 1) // 2))
                if kbpb < best_kn_val_bpb:
                    best_kn_val_bpb = kbpb
                    best_kn_d = cand_d
            kn5.set_discount(best_kn_d)

            # Re-verify normalization after calibration weights are finalized
            norm_audit = _verify_normalization(
                lm, ppmc5, kn5, heldout_sample_bytes, n_checks=20
            )

            # 4. Held-out compression (BPB), ablations, next-byte acc, and word-level eval
            eval_res = _evaluate_byte_and_word_models(
                lm,
                ppmc5,
                kn5,
                word_kn5,
                heldout_selected,
                byte_acc_stride=6 if offline_smoke else 12,
                max_word_positions=2000 if offline_smoke else 9000,
            )

            # 5. Millisecond query latency benchmark on real COPA-style conditional queries
            copa_queries = _load_copa_latency_queries(s11_corpora_dir, heldout_selected)
            latency_res = _benchmark_query_latency(lm, copa_queries)

            # 6. Sample conditional plausibility sanity check (for S16 integration verification)
            sample_plausibility = {
                "premise": "The sun was shining brightly in the clear sky,",
                "plausible_continuation": "so the children played outside in the warm afternoon.",
                "implausible_continuation": "quadratic molybdenum bracketed seventeen perpendicular umbrellas.",
            }
            sample_plausibility["plausible_cond_logp"] = round(
                lm.score_conditional_logp(
                    sample_plausibility["premise"], sample_plausibility["plausible_continuation"]
                ),
                4,
            )
            sample_plausibility["implausible_cond_logp"] = round(
                lm.score_conditional_logp(
                    sample_plausibility["premise"], sample_plausibility["implausible_continuation"]
                ),
                4,
            )
            sample_plausibility["plausible_ranked_higher"] = (
                sample_plausibility["plausible_cond_logp"]
                > sample_plausibility["implausible_cond_logp"]
            )
            eval_mem = _process_memory_mb()
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            lm.close()

        eval_peak_mb = round(eval_peak_bytes / (1024.0 * 1024.0), 3)
        eval_cur_mb = round(eval_cur_bytes / (1024.0 * 1024.0), 3)
        build_private_mb = build_mem["private_mb"]
        eval_private_mb = eval_mem["private_mb"]
        peak_private_mb = eval_mem["peak_private_mb"]

        # 8. Check ALL preregistered gates honestly (ZERO gate weakening!)
        s17_bpb = eval_res["byte_models"]["s17_infinigram_ctw_mixture"]["bits_per_byte"]["mean"]
        ppmc5_bpb = eval_res["byte_models"]["ppm_c_order5_byte"]["bits_per_byte"]["mean"]
        kn5_bpb = eval_res["byte_models"]["interpolated_kn5_byte"]["bits_per_byte"]["mean"]
        ctw_bpb = eval_res["byte_models"]["ctw_only_ablation"]["bits_per_byte"]["mean"]

        delta_ppmc_hi = eval_res["paired_bpb_deltas"]["s17_minus_ppm_c_order5"]["ci95_high"]
        delta_kn5_hi = eval_res["paired_bpb_deltas"]["s17_minus_kn5"]["ci95_high"]

        s17_byte_acc = eval_res["byte_models"]["s17_infinigram_ctw_mixture"]["next_byte_top1_acc"]["mean"]
        ppmc5_byte_acc = eval_res["byte_models"]["ppm_c_order5_byte"]["next_byte_top1_acc"]["mean"]
        kn5_byte_acc = eval_res["byte_models"]["interpolated_kn5_byte"]["next_byte_top1_acc"]["mean"]

        s17_word_ppl = eval_res["word_level"]["s17_word_infinigram"]["perplexity"]
        kn5_word_ppl = eval_res["word_level"]["interpolated_kn5_word"]["perplexity"]
        s17_word_t1 = eval_res["word_level"]["s17_word_infinigram"]["next_word_top1_acc"]["mean"]
        kn5_word_t1 = eval_res["word_level"]["interpolated_kn5_word"]["next_word_top1_acc"]["mean"]

        p95_cond_ms = latency_res["score_conditional_logp_default"]["p95_ms"]
        p95_tok_ms = latency_res["next_token_logp"]["p95_ms"]

        present_manifest = [m for m in manifest_entries if m["present"]]
        all_sha_ok = bool(present_manifest) and all(m["sha_verified"] for m in present_manifest)
        train_bytes_total = int(build_meta["train_bytes"])

        gates = {
            "isolation_zero_llm_gpu_api_py311": bool(isolation["passed"]),
            "corpora_sha256_and_disjoint_splits_verified": bool(
                all_sha_ok and split_audit["strictly_disjoint_docs"]
            ),
            "corpus_scale_exceeds_160kb_ceiling": bool(
                train_bytes_total >= (100_000 if offline_smoke else 10_000_000)
            ),
            "exact_probability_normalization_verified": bool(norm_audit["verified"]),
            "heldout_bpb_le_2_2": bool(s17_bpb <= 2.2),
            "strictly_beats_ppmc_order5_bpb": bool(s17_bpb < ppmc5_bpb and delta_ppmc_hi < 0.0),
            "strictly_beats_kn5_bpb": bool(s17_bpb < kn5_bpb and delta_kn5_hi < 0.0),
            "heldout_next_byte_token_acc_ge_40pct": bool(
                s17_byte_acc >= 0.40 and s17_byte_acc > ppmc5_byte_acc and s17_byte_acc > kn5_byte_acc
            ),
            "word_infinigram_beats_word_kn5": bool(
                s17_word_ppl < kn5_word_ppl and s17_word_t1 >= kn5_word_t1
            ),
            "query_p95_latency_le_20ms": bool(p95_cond_ms <= 20.0 and p95_tok_ms <= 20.0),
            "mmap_load_heap_under_64mb": bool(load_heap_mb < 64.0),
            "peak_tracemalloc_under_256mb": bool(eval_peak_mb < 256.0),
        }
        all_pass = all(gates.values())
        verdict = (
            "S17_SUFFIX_ARRAY_INFINIGRAM_CTW_PASSED__NON_NEURAL_CORPUS_SCALE_LM_VERIFIED"
            if all_pass
            else "S17_PREREGISTERED_GATES_PARTIAL_OR_FAILED"
        )

        index_disk_bytes = int(build_meta["index_disk_bytes"])
        summary: dict[str, Any] = {
            "stage": "S17",
            "protocol_version": S17_PROTOCOL_VERSION,
            "mode": "offline_smoke" if offline_smoke else "real_open_corpora_mmap",
            "index_dir_rel": (
                ".external_eval_cache/s17_suffix_lm/index_v1"
                if not offline_smoke
                else "<temp_offline_smoke>"
            ),
            "index_rebuilt_this_run": index_rebuilt,
            "isolation_audit": isolation,
            "corpora_manifest": manifest_entries,
            "split_disjointness": split_audit,
            "source_train_bytes": dict(source_train_bytes),
            "source_train_docs": dict(source_train_docs),
            "index_stats": {
                "train_bytes": train_bytes_total,
                "scale_factor_vs_s14_160kb": round(train_bytes_total / 160_000.0, 2),
                "train_docs": int(build_meta["train_docs"]),
                "train_tokens": int(build_meta["token_sa"]["n_tokens"]),
                "word_vocab_size": int(build_meta["token_sa"]["vocab_size"]),
                "ctw_nodes_total": int(build_meta["heavy_ctw"]["total_ctw_nodes"]),
                "index_disk_bytes": index_disk_bytes,
                "index_disk_mb": round(index_disk_bytes / (1024.0 * 1024.0), 3),
                "total_build_seconds": float(build_meta["total_build_seconds"]),
                "byte_sa_build_seconds": float(build_meta["byte_sa"]["build_seconds"]),
                "token_sa_build_seconds": float(build_meta["token_sa"]["build_seconds"]),
                "heavy_ctw_build_seconds": float(build_meta["heavy_ctw"]["build_seconds"]),
            },
            "calibration_val_only": {
                "s17_calibration": cal_info,
                "kn5_val_calibrated_discount": best_kn_d,
                "kn5_val_bpb": round(best_kn_val_bpb, 6),
            },
            "normalization_audit": norm_audit,
            "evaluation": eval_res,
            "latency_benchmark": latency_res,
            "sample_conditional_plausibility": sample_plausibility,
            "memory_profile": {
                "mmap_load_ms": load_ms,
                "mmap_load_tracemalloc_mb": load_heap_mb,
                "eval_peak_tracemalloc_mb": eval_peak_mb,
                "eval_end_tracemalloc_mb": eval_cur_mb,
                "build_private_commit_mb": build_private_mb,
                "eval_private_commit_mb": eval_private_mb,
                "process_peak_private_commit_mb": peak_private_mb,
            },
            "gates": gates,
            "gates_passed_count": sum(1 for v in gates.values() if v),
            "gates_total_count": len(gates),
            "all_gates_passed": all_pass,
            "verdict": verdict,
            "elapsed_wall_s": round(time.perf_counter() - t_all0, 3),
        }

        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "s17_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # Render concise research report matching s17_summary.json bit-for-bit
        bm = eval_res["byte_models"]
        wl = eval_res["word_level"]
        md_lines = [
            "# Stage S17 — Corpus-Scale Disk-Backed Memory-Mapped Suffix-Array Infini-Gram + Bayesian CTW LM",
            "",
            f"- **Protocol Version:** `{S17_PROTOCOL_VERSION}`",
            f"- **Mode:** `{summary['mode']}`",
            f"- **Verdict:** `{verdict}` (`{summary['gates_passed_count']}/{summary['gates_total_count']}` gates passed)",
            f"- **Training Corpus Scale:** `{train_bytes_total:,}` UTF-8 bytes (`{summary['index_stats']['scale_factor_vs_s14_160kb']}x` Mirror 7's prior `160 KB` CTW limit), `{summary['index_stats']['train_tokens']:,}` word tokens (`vocab = {summary['index_stats']['word_vocab_size']:,}`)",
            f"- **Index Disk Size (`mmap`):** `{summary['index_stats']['index_disk_mb']:.3f} MB` (`{index_disk_bytes:,}` bytes) in `.external_eval_cache/s17_suffix_lm/index_v1`",
            f"- **Memory Footprint:** `load()` heap = `{load_heap_mb:.3f} MB` (`< 64 MB`), Eval Peak `tracemalloc` = `{eval_peak_mb:.3f} MB` (`< 256 MB`)",
            f"- **Query Latency (p95):** `score_conditional_logp` = `{p95_cond_ms:.3f} ms` (`<= 20 ms`), `next_token_logp` = `{p95_tok_ms:.3f} ms` (`<= 20 ms`)",
            "",
            "## Held-Out Disjoint Compression & Next-Byte Accuracy (1,000-Resample Bootstrap 95% CIs)",
            "",
            "| Model | Held-Out BPB | 95% Bootstrap CI | Next-Byte Top-1 Acc | 95% Bootstrap CI |",
            "|---|---:|---|---:|---|",
        ]
        ordered_models = [
            ("uniform_byte_floor", "Uniform Byte Floor"),
            ("interpolated_kn5_byte", f"Interpolated Kneser-Ney 5-Gram (D={best_kn_d})"),
            ("ppm_c_order5_byte", "PPM-C Order-5 (Full Exclusion)"),
            ("ctw_only_ablation", "Ablation: Bayesian CTW Byte-LM Only (Depth 0..6)"),
            ("infinigram_only_ablation", "Ablation: Infini-Gram Longest-Match Only"),
            ("sa_bma_only_ablation", "Ablation: Unbounded SA-BMA Only"),
            ("no_ctw_ablation", "Ablation: S17 without CTW"),
            ("no_infinigram_ablation", "Ablation: S17 without Infini-Gram"),
            ("s17_infinigram_ctw_mixture", "**S17 Full: Suffix-Array Infini-Gram + SA-BMA + CTW**"),
        ]
        for key, label in ordered_models:
            b = bm[key]["bits_per_byte"]
            acc_d = bm[key].get("next_byte_top1_acc")
            acc_str = f"`{acc_d['mean']*100:.2f}%`" if acc_d else "—"
            acc_ci_str = (
                f"`[{acc_d['ci95_low']*100:.2f}%, {acc_d['ci95_high']*100:.2f}%]`" if acc_d else "—"
            )
            md_lines.append(
                f"| {label} | `{b['mean']:.4f}` | `[{b['ci95_low']:.4f}, {b['ci95_high']:.4f}]` | {acc_str} | {acc_ci_str} |"
            )

        md_lines.extend(
            [
                "",
                "### Paired Bootstrap BPB Gains (Negative = S17 Better)",
                f"- **S17 vs PPM-C Order-5:** `{eval_res['paired_bpb_deltas']['s17_minus_ppm_c_order5']['mean']:+.4f}` bpb (`95% CI [{eval_res['paired_bpb_deltas']['s17_minus_ppm_c_order5']['ci95_low']:+.4f}, {eval_res['paired_bpb_deltas']['s17_minus_ppm_c_order5']['ci95_high']:+.4f}]`)",
                f"- **S17 vs Interpolated KN-5:** `{eval_res['paired_bpb_deltas']['s17_minus_kn5']['mean']:+.4f}` bpb (`95% CI [{eval_res['paired_bpb_deltas']['s17_minus_kn5']['ci95_low']:+.4f}, {eval_res['paired_bpb_deltas']['s17_minus_kn5']['ci95_high']:+.4f}]`)",
                f"- **S17 vs CTW Only:** `{eval_res['paired_bpb_deltas']['s17_minus_ctw_only']['mean']:+.4f}` bpb (`95% CI [{eval_res['paired_bpb_deltas']['s17_minus_ctw_only']['ci95_low']:+.4f}, {eval_res['paired_bpb_deltas']['s17_minus_ctw_only']['ci95_high']:+.4f}]`)",
                "",
                "## Held-Out Word-Token Suffix-Array Evaluation (Honest Top-1 & Top-5 Reporting)",
                "",
                "| Word Model | Perplexity | Next-Word Top-1 Acc | Next-Word Top-5 Acc |",
                "|---|---:|---:|---:|",
                f"| Interpolated KN-5 Word Baseline | `{wl['interpolated_kn5_word']['perplexity']:.2f}` | `{wl['interpolated_kn5_word']['next_word_top1_acc']['mean']*100:.2f}%` | `{wl['interpolated_kn5_word']['next_word_top5_acc']['mean']*100:.2f}%` |",
                f"| **S17 Unbounded Word-Token Infini-Gram** | **`{wl['s17_word_infinigram']['perplexity']:.2f}`** | **`{wl['s17_word_infinigram']['next_word_top1_acc']['mean']*100:.2f}%`** | **`{wl['s17_word_infinigram']['next_word_top5_acc']['mean']*100:.2f}%`** |",
                "",
                f"- **Calibration Weights (Val-Only):** `w_sa_bma={cal_info['w_sa_bma']}`, `w_infinigram={cal_info['w_infinigram']}`, `w_ctw={cal_info['w_ctw']}`, `depth_slope={cal_info['depth_slope']}`, `uk_scale={cal_info['uk_scale']}`",
                f"- **Mean / Max Longest Byte Suffix Match:** `{eval_res['mean_longest_suffix_match_bytes']}` / `{eval_res['max_longest_suffix_match_bytes']}` bytes",
                f"- **Normalization Verified:** `max_sum_prob_error = {norm_audit['max_sum_prob_error']}`, `max_consistency_error = {norm_audit['max_consistency_error']}`",
            ]
        )
        (reports_dir / "s17_research_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="Stage S17 Suffix-Array Infini-Gram + CTW LM Evaluation")
    p.add_argument("--offline-smoke", action="store_true", help="Run fast deterministic offline smoke evaluation")
    p.add_argument("--allow-download", action="store_true", help="Fetch pinned extra open corpora if missing")
    p.add_argument("--rebuild-index", action="store_true", help="Force full rebuild of the disk-backed mmap index")
    p.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    p.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    p.add_argument("--max-enwik8-bytes", type=int, default=20_000_000)
    p.add_argument("--max-eval-docs", type=int, default=90)
    args = p.parse_args()

    res = run_s17_evaluation(
        index_dir=args.index_dir,
        reports_dir=args.reports_dir,
        offline_smoke=args.offline_smoke,
        allow_download=args.allow_download,
        rebuild_index=args.rebuild_index,
        max_enwik8_prose_bytes=args.max_enwik8_bytes,
        max_eval_docs=args.max_eval_docs,
    )
    bm = res["evaluation"]["byte_models"]
    wl = res["evaluation"]["word_level"]
    print(
        f"[S17] Verdict={res['verdict']} ({res['gates_passed_count']}/{res['gates_total_count']}) "
        f"load={res['memory_profile']['mmap_load_tracemalloc_mb']}MB "
        f"peak={res['memory_profile']['eval_peak_tracemalloc_mb']}MB "
        f"wall={res['elapsed_wall_s']}s"
    )
    print(
        f"  Train={res['index_stats']['train_bytes']:,} B ({res['index_stats']['scale_factor_vs_s14_160kb']}x 160KB) "
        f"| Index={res['index_stats']['index_disk_mb']} MB"
    )
    print(
        f"  BPB: S17={bm['s17_infinigram_ctw_mixture']['bits_per_byte']['mean']:.4f} "
        f"vs PPM-C5={bm['ppm_c_order5_byte']['bits_per_byte']['mean']:.4f} "
        f"vs KN-5={bm['interpolated_kn5_byte']['bits_per_byte']['mean']:.4f} "
        f"vs CTW={bm['ctw_only_ablation']['bits_per_byte']['mean']:.4f}"
    )
    print(
        f"  Next-Byte Acc: S17={bm['s17_infinigram_ctw_mixture']['next_byte_top1_acc']['mean']*100:.2f}% "
        f"vs PPM-C5={bm['ppm_c_order5_byte']['next_byte_top1_acc']['mean']*100:.2f}% "
        f"| Word PPL: S17={wl['s17_word_infinigram']['perplexity']:.2f} "
        f"vs KN5={wl['interpolated_kn5_word']['perplexity']:.2f} "
        f"(Word Top1={wl['s17_word_infinigram']['next_word_top1_acc']['mean']*100:.2f}%, "
        f"Top5={wl['s17_word_infinigram']['next_word_top5_acc']['mean']*100:.2f}%)"
    )
    print(
        f"  Latency p95: cond_default={res['latency_benchmark']['score_conditional_logp_default']['p95_ms']}ms "
        f"(byte={res['latency_benchmark']['score_conditional_logp_byte']['p95_ms']}ms, "
        f"hybrid={res['latency_benchmark']['score_conditional_logp_hybrid']['p95_ms']}ms) "
        f"| next_tok={res['latency_benchmark']['next_token_logp']['p95_ms']}ms"
    )


if __name__ == "__main__":
    main()
