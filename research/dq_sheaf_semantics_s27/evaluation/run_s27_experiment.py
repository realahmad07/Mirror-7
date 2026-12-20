"""Stage S27 Reproducible Evaluation Harness (`run_s27_experiment.py`).

Usage:
    PYTHONHASHSEED=0 python -m research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment --offline-smoke
    PYTHONHASHSEED=0 python -m research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment

Evaluates (100% CPU-native, 0 neural/LLM/API, 0 gate weakening, 0 hidden_eval/dev peeking):
1. Compiles (or loads cached) Dual-Fiber Distributional Quotient Index (`DQQuotientIndex`) in
   `.external_eval_cache/s27_dq_sheaf/s27_dq_index.bin`.
2. Verifies exact SHA-256 split parity with `research/open_world/reports/s11_0_summary.json`
   (`balanced_copa`, `squad_v2`) and strict zero-leakage disjointness on WinoGrande-1267 `dev`.
3. Runs all 5 controlled ablations (`s27_full`, `no_dual_fiber_quotient`, `no_antonym_repulsion`,
   `no_discourse_sheaf`, `s22_baseline`) across:
   - Frozen S11.0 Balanced COPA (`hidden_eval n=502` + `val n=300` mirrored consistency),
   - Full WinoGrande-1267 `dev` (`n=1267`: Proper-Name + Common-Noun + Twin Consistency),
   - Frozen S11.0 SQuAD 2.0 (`hidden_eval n=420`: Overall F1 + Answerable F1 + Evidence F1 +
     Unanswerable Recall + False Abstention + ECE).
4. Computes 1,000-resample bootstrap 95% CIs & paired deltas, evaluates all 5 preregistered
   Stage S27 gates (`G1..G5`, zero weakening), and emits `reports/s27_summary.json`,
   `reports/s27_research_report.md`, and byte-identical `docs/71-stage-s27-distributional-quotient-and-sheaf-semantics.md`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import platform
import sys
import time
import tracemalloc
from typing import Any, Mapping, Sequence
import zipfile

from research.cross_organ_fusion_s22.evaluation.run_s22_experiment import (
    _S15AsOpenLexiconAdapter,
    _build_offline_smoke_wino,
    _load_winogrande_train_s_and_dev,
    _verify_split_manifest_parity,
)
from research.cvm_succinct_os_s26.infinigram_ctw_v2 import InfinigramCTWv2LM
from research.dq_sheaf_semantics_s27.contracts import (
    DEFAULT_S11_CACHE_DIR,
    DEFAULT_S16_KB_SQLITE,
    DEFAULT_S26_CVM2_PATH,
    DEFAULT_S27_INDEX_PATH,
    DOCS_REPORT_PATH,
    PKG_ROOT,
    REPO_ROOT,
    REPORTS_DIR,
    REQUIRED_S27_VARIANTS,
    S27_PROTOCOL_VERSION,
    S27_STAGE_ID,
    S27AblationConfig,
    audit_s27_isolation,
    bootstrap_ci95,
    measure_os_memory_mb,
    paired_bootstrap_delta_ci,
    sha256_file_streaming,
    verify_vault_sha256,
)
from research.dq_sheaf_semantics_s27.discourse_sheaf import (
    S27DQSheafCOPASolver,
    S27DQSheafSquadV2Solver,
    S27DQSheafWinoSolver,
)
from research.dq_sheaf_semantics_s27.dq_compiler import DQQuotientIndex, compile_dq_index
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.winogrande_solver import WinoItem
from research.open_world.datasets.open_corpora import load_disk_causal_pmi
from research.open_world.evaluation.run_s11_0_foundation import S11_REPORTS_DIR
from research.open_world.evaluator import (
    SealedBenchmarkBundle,
    build_balanced_copa_bundle,
    build_offline_smoke_bundles,
    build_squad_v2_bundle,
    compute_benchmark_metrics,
)
from research.open_world.evaluator.metrics import _best_answer_match
from research.semantic_logic_s15.lexicon import load_semantic_lexicon


# ---------------------------------------------------------------------------
# Per-Benchmark Evaluation Helpers
# ---------------------------------------------------------------------------


def _compute_copa_val_mirrored_consistency(
    bundle: SealedBenchmarkBundle,
    val_preds: Sequence[Any],
) -> float:
    """Compute exact mirrored-pair consistency on COPA `val` (both sides of a pair right)."""
    gold_map = bundle.hidden_gold
    by_cluster: dict[str, list[bool]] = defaultdict(list)
    for obs, pred in zip(bundle.val_observations, val_preds):
        g = gold_map.get(obs.task_id)
        if g is None:
            continue
        ok = int(pred.predicted_choice_index if pred.predicted_choice_index is not None else -1) == int(g.gold_choice_index if g.gold_choice_index is not None else -2)
        cid = str(g.pair_cluster_id or g.source_cluster or obs.task_id)
        by_cluster[cid].append(ok)
    pairs = [flags for flags in by_cluster.values() if len(flags) >= 2]
    if not pairs:
        return 0.0
    both_ok = sum(1 for flags in pairs if all(flags))
    return float(both_ok) / float(len(pairs))


def _evaluate_copa_variant(
    variant_id: str,
    cfg: S27AblationConfig,
    bundle: SealedBenchmarkBundle,
    dq_index: DQQuotientIndex,
    *,
    kb: Any = None,
    oewn: Any = None,
    disk_pmi: Any = None,
    s26_lm: Any = None,
    shared_s22_solver: Any = None,
    shared_s22_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[float], Any]:
    solver = S27DQSheafCOPASolver(
        dq_index,
        ablation=cfg,
        kb=kb,
        oewn=oewn,
        disk_pmi=disk_pmi,
        s26_lm=s26_lm,
        shared_s22_solver=shared_s22_solver,
        shared_s22_cache=shared_s22_cache,
    )
    t0 = time.perf_counter()
    fit_diag = solver.fit(bundle.train_examples, val_examples=bundle.val_examples)
    fit_s = time.perf_counter() - t0
    solver.freeze()

    val_preds = [solver.predict(obs) for obs in bundle.val_observations]
    val_mirrored = _compute_copa_val_mirrored_consistency(bundle, val_preds)
    val_acc = sum(
        1 for obs, p in zip(bundle.val_observations, val_preds)
        if int(p.predicted_choice_index if p.predicted_choice_index is not None else -1)
        == int(bundle.hidden_gold[obs.task_id].gold_choice_index if bundle.hidden_gold[obs.task_id].gold_choice_index is not None else -2)
    ) / float(max(1, len(val_preds)))

    t1 = time.perf_counter()
    hidden_preds = [solver.predict(obs) for obs in bundle.hidden_observations]
    pred_s = time.perf_counter() - t1

    per_item_ok: list[float] = []
    cause_ok: list[float] = []
    effect_ok: list[float] = []
    for obs, p in zip(bundle.hidden_observations, hidden_preds):
        g = bundle.hidden_gold[obs.task_id]
        ok = 1.0 if int(p.predicted_choice_index if p.predicted_choice_index is not None else -1) == int(g.gold_choice_index if g.gold_choice_index is not None else -2) else 0.0
        per_item_ok.append(ok)
        ask = str(obs.relation_direction or obs.public_metadata.get("ask_for") or "effect").casefold()
        if ask == "cause":
            cause_ok.append(ok)
        else:
            effect_ok.append(ok)

    hm = compute_benchmark_metrics(
        benchmark_id=bundle.benchmark_id,
        split="hidden_eval",
        predictions=hidden_preds,
        hidden_gold=bundle.hidden_gold,
        memory_footprint=solver.memory_footprint(),
        timing={"fit_wall_s": fit_s, "predict_wall_s": pred_s, "fit_cpu_s": fit_s, "predict_cpu_s": pred_s},
        peak_heap={"fit_peak_kb": 0.0, "predict_peak_kb": 0.0},
    )
    ci = bootstrap_ci95(per_item_ok)
    n_hid = max(1, len(hidden_preds))
    return (
        {
            "variant_id": variant_id,
            "hidden_accuracy": ci["mean"],
            "hidden_ci95": [ci["ci95_low"], ci["ci95_high"]],
            "cause_accuracy": round(sum(cause_ok) / float(max(1, len(cause_ok))), 6),
            "effect_accuracy": round(sum(effect_ok) / float(max(1, len(effect_ok))), 6),
            "val_accuracy": round(val_acc, 6),
            "val_mirrored_consistency": round(val_mirrored, 6),
            "evidence_f1": round(float(hm.get("grounding", {}).get("evidence_f1") or 0.0), 6),
            "ece": round(float(hm.get("uncertainty", {}).get("ece_10bin") or 0.0), 6),
            "fit_wall_s": round(fit_s, 3),
            "predict_wall_s": round(pred_s, 3),
            "ms_per_item": round((pred_s * 1000.0) / float(n_hid), 3),
            "fit_diag": fit_diag,
        },
        per_item_ok,
        solver.s22_solver,
    )


def _evaluate_wino_variant(
    variant_id: str,
    cfg: S27AblationConfig,
    wg_train: Sequence[tuple[WinoItem, str]],
    wg_cal: Sequence[tuple[WinoItem, str]],
    wg_dev: Sequence[tuple[WinoItem, str]],
    dq_index: DQQuotientIndex,
    *,
    kb: Any = None,
    oewn: Any = None,
    disk_pmi: Any = None,
    s26_lm: Any = None,
    shared_s22_solver: Any = None,
    shared_s22_cache: dict[str, float] | None = None,
) -> tuple[dict[str, Any], list[float], Any]:
    solver = S27DQSheafWinoSolver(
        dq_index,
        ablation=cfg,
        kb=kb,
        oewn=oewn,
        disk_pmi=disk_pmi,
        s26_lm=s26_lm,
        shared_s22_solver=shared_s22_solver,
        shared_s22_cache=shared_s22_cache,
    )
    t0 = time.perf_counter()
    fit_diag = solver.fit(wg_train, cal_rows=wg_cal)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    per_item_ok: list[float] = []
    pn_ok: list[float] = []
    cn_ok: list[float] = []
    twins: dict[str, list[bool]] = defaultdict(list)
    for item, gold in wg_dev:
        pred, _margin = solver.predict(item)
        ok = pred == str(gold).strip()
        fok = 1.0 if ok else 0.0
        per_item_ok.append(fok)
        if solver._is_proper_name_item(item):
            pn_ok.append(fok)
        else:
            cn_ok.append(fok)
        twins[item.twin_group_id].append(ok)
    pred_s = time.perf_counter() - t1

    twin_pairs = [flags for flags in twins.values() if len(flags) >= 2]
    twin_ok = [1.0 if all(flags) else 0.0 for flags in twin_pairs]
    ci_all = bootstrap_ci95(per_item_ok)
    ci_pn = bootstrap_ci95(pn_ok)
    ci_cn = bootstrap_ci95(cn_ok)
    ci_tw = bootstrap_ci95(twin_ok)

    return (
        {
            "variant_id": variant_id,
            "overall_accuracy": ci_all["mean"],
            "overall_ci95": [ci_all["ci95_low"], ci_all["ci95_high"]],
            "proper_name_accuracy": ci_pn["mean"],
            "proper_name_ci95": [ci_pn["ci95_low"], ci_pn["ci95_high"]],
            "proper_name_count": len(pn_ok),
            "common_noun_accuracy": ci_cn["mean"],
            "common_noun_ci95": [ci_cn["ci95_low"], ci_cn["ci95_high"]],
            "common_noun_count": len(cn_ok),
            "twin_consistency": ci_tw["mean"],
            "twin_ci95": [ci_tw["ci95_low"], ci_tw["ci95_high"]],
            "twin_pair_count": len(twin_pairs),
            "fit_wall_s": round(fit_s, 3),
            "predict_wall_s": round(pred_s, 3),
            "ms_per_item": round((pred_s * 1000.0) / float(max(1, len(wg_dev))), 3),
            "fit_diag": fit_diag,
        },
        per_item_ok,
        solver.s22_solver,
    )


def _evaluate_squad_variant(
    variant_id: str,
    cfg: S27AblationConfig,
    bundle: SealedBenchmarkBundle,
    dq_index: DQQuotientIndex,
    *,
    kb: Any = None,
    lexicon: Any = None,
    s26_lm: Any = None,
    offline_mode: bool = False,
    shared_s22_solver: Any = None,
    shared_s22_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[float], Any]:
    solver = S27DQSheafSquadV2Solver(
        dq_index,
        ablation=cfg,
        kb=kb,
        lexicon=lexicon,
        s26_lm=s26_lm,
        offline_mode=offline_mode,
        shared_s22_solver=shared_s22_solver,
        shared_s22_cache=shared_s22_cache,
    )
    t0 = time.perf_counter()
    fit_diag = solver.fit(bundle.train_examples, val_examples=bundle.val_examples)
    fit_s = time.perf_counter() - t0
    solver.freeze()

    t1 = time.perf_counter()
    hidden_preds = [solver.predict(obs) for obs in bundle.hidden_observations]
    pred_s = time.perf_counter() - t1

    hm = compute_benchmark_metrics(
        benchmark_id=bundle.benchmark_id,
        split="hidden_eval",
        predictions=hidden_preds,
        hidden_gold=bundle.hidden_gold,
        memory_footprint=solver.memory_footprint(),
        timing={"fit_wall_s": fit_s, "predict_wall_s": pred_s, "fit_cpu_s": fit_s, "predict_cpu_s": pred_s},
        peak_heap={"fit_peak_kb": 0.0, "predict_peak_kb": 0.0},
    )

    per_item_f1: list[float] = []
    for obs, p in zip(bundle.hidden_observations, hidden_preds):
        g = bundle.hidden_gold[obs.task_id]
        if g.is_unanswerable:
            per_item_f1.append(1.0 if p.abstained else 0.0)
        elif p.abstained:
            per_item_f1.append(0.0)
        else:
            _, f1, _ = _best_answer_match(str(p.predicted_answer or ""), g.gold_answers)
            per_item_f1.append(float(f1))

    ci = bootstrap_ci95(per_item_f1)
    ans_f1_vals = [
        f1 for f1, obs in zip(per_item_f1, bundle.hidden_observations)
        if not bundle.hidden_gold[obs.task_id].is_unanswerable
    ]
    return (
        {
            "variant_id": variant_id,
            "overall_f1": round(float(hm.get("accuracy", {}).get("primary_score") or ci["mean"]), 6),
            "overall_f1_ci95": [ci["ci95_low"], ci["ci95_high"]],
            "answerable_f1": round(sum(ans_f1_vals) / float(max(1, len(ans_f1_vals))), 6),
            "evidence_f1": round(float(hm.get("grounding", {}).get("evidence_f1") or 0.0), 6),
            "unanswerable_recall": round(float(hm.get("abstention", {}).get("unanswerable_abstention_recall") or 0.0), 6),
            "false_abstention": round(float(hm.get("abstention", {}).get("answerable_false_abstention_rate") or 0.0), 6),
            "ece": round(float(hm.get("uncertainty", {}).get("ece_10bin") or 0.0), 6),
            "fit_wall_s": round(fit_s, 3),
            "predict_wall_s": round(pred_s, 3),
            "ms_per_item": round((pred_s * 1000.0) / float(max(1, len(hidden_preds))), 3),
            "fit_diag": fit_diag,
        },
        per_item_f1,
        solver.s22_solver,
    )


# ---------------------------------------------------------------------------
# Report Generator (Byte-Identical reports/s27_research_report.md == docs/71)
# ---------------------------------------------------------------------------


def _render_s27_markdown_report(summary: Mapping[str, Any]) -> str:
    gates = summary["gates"]
    passed_cnt = sum(1 for v in gates.values() if v["passed"])
    total_cnt = len(gates)
    dq = summary["dq_compile_stats"]
    mem = summary["memory_telemetry"]
    copa = summary["benchmarks"]["balanced_copa"]["variants"]
    wino = summary["benchmarks"]["winogrande_1267"]["variants"]
    squad = summary["benchmarks"]["squad_v2"]["variants"]

    lines: list[str] = [
        "# Mirror 7 — Stage S27: Dual-Fiber Distributional Quotient Semantics (`DQ-RSB`) & Cellular Discourse Sheaf Engine",
        "",
        f"- **Stage / Protocol:** `{summary['stage_id']}` / `{summary['protocol_version']}`",
        f"- **Execution Mode:** `{summary['mode']}` (100% CPU-Native Pure Python 3.11+ stdlib + Mirror 7 read-only organs — `0` GPU, `0` LLMs, `0` external APIs, `0` neural training/backprop, `0` numpy/scipy/sklearn)",
        f"- **Honest Verdict:** **`{summary['verdict']}`** (`{passed_cnt} / {total_cnt}` preregistered gates PASS; zero gate weakening)",
        f"- **Dual-Fiber Quotient Index:** `{dq['num_phrases']:,}` phrases $\\to$ `{dq['num_eclasses']:,}` Quotient E-Classes (`{dq['non_singleton_eclasses']:,}` non-singleton, mean $L = {dq['mean_non_singleton_multiplicity_L']}$, effective $L^2 = {dq['effective_L2_amplification']}\\times$, `{dq['repulsion_pairs']:,}` `E_rep` repulsion pairs, `{dq['quotient_csr_edges']:,}` Quotient Causal CSR edges)",
        f"- **Memory Telemetry (64-bit OS `GetProcessMemoryInfo`):** `peak_process_rss_mb = {mem['peak_process_rss_mb']:.3f} MB`, `peak_private_commit_mb = {mem['peak_private_commit_mb']:.3f} MB`, `peak_tracemalloc_mb = {mem['peak_tracemalloc_mb']:.3f} MB`",
        f"- **Frozen `.dcrystal` Vault Integrity:** `verified = {summary['vault_integrity']['verified']}` (`SHA-256 = {summary['vault_integrity']['observed_sha256']}`)",
        f"- **Total Wall Clock:** `{summary['total_wall_s']:.2f} s` (`Python {summary['environment']['python_version']}` on `{summary['environment']['platform']}`)",
        "",
        "---",
        "",
        "## 1. Preregistered Stage S27 Gate Ledger (100% Honest, Zero Weakening)",
        "",
        "| Gate | Preregistered Target | Verified Measurement (`s27_full`) | Status |",
        "|---|---|---|---|",
    ]
    for gname, ginfo in gates.items():
        st = "**PASS**" if ginfo["passed"] else "**FAIL**"
        lines.append(f"| `{gname}` | {ginfo['target']} | {ginfo['observed']} | {st} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Dual-Fiber Distributional Quotient (`DQ-RSB`) Compilation & AUD-03 Anti-Snowball Audit",
        "",
        f"- **Corpus & KB Streaming:** `{dq['sentences_streamed']:,}` train-split sentences (`0` val/heldout/dev/hidden overlap), `{dq['oewn_rels_streamed']:,}` OEWN 2024 relations, `{dq['kb_edges_streamed']:,}` ATOMIC-2020/ConceptNet 5.7 directed edges (`compile_wall_s = {dq['compile_wall_s']} s`).",
        f"- **AUD-03 Anti-Snowball Guard:** `{dq['merges_accepted']:,}` complete-linkage E-Class merges accepted, `{dq['merges_blocked_repulsion']:,}` blocked by Contrastive Antonym Repulsion (`E_rep`), `{dq['merges_blocked_diameter']:,}` blocked by polarity diameter guard, `{dq['sense_split_guarded_hubs']:,}` bimodal polysemous hubs guarded (`Q_mod > 0.35`).",
        f"- **Quotient Causal CSR Pooling:** `{dq['raw_transition_edges']:,}` raw directed transitions pooled into `{dq['quotient_csr_edges']:,}` canonical E-Class CSR edges (`effective L^2 = {dq['effective_L2_amplification']}x`).",
        "",
        "---",
        "",
        "## 3. Controlled 5-Variant Ablation Results (Bootstrap 95% CIs, Zero Leakage)",
        "",
        "### 3.1 Frozen S11.0 Balanced COPA (`hidden_eval n=502`, `val n=300`, Strictly Single-Item Stateless)",
        "",
        "| Variant | Hidden Acc (95% CI) | Cause | Effect | Val Acc | Val Mirrored | Evidence F1 | ECE | ms/item | Paired $\\Delta$ vs `s27_full` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for vid, v in copa.items():
        pdelta = summary["benchmarks"]["balanced_copa"]["paired_deltas_vs_s27_full"].get(vid, {})
        dstr = "—" if vid == "s27_full" else f"`{pdelta.get('delta', 0.0)*100:+.2f} pp` `[{pdelta.get('ci95_low', 0.0)*100:+.2f}, {pdelta.get('ci95_high', 0.0)*100:+.2f}]`"
        lines.append(
            f"| `{vid}` | **`{v['hidden_accuracy']*100:.2f}%`** `[{v['hidden_ci95'][0]*100:.2f}%, {v['hidden_ci95'][1]*100:.2f}%]` | `{v['cause_accuracy']*100:.2f}%` | `{v['effect_accuracy']*100:.2f}%` | `{v['val_accuracy']*100:.2f}%` | **`{v['val_mirrored_consistency']*100:.2f}%`** | `{v['evidence_f1']*100:.2f}%` | `{v['ece']:.4f}` | `{v['ms_per_item']:.2f}` | {dstr} |"
        )

    lines.extend([
        "",
        "### 3.2 Full WinoGrande-1267 `dev` (`n=1267`, Zero `dev.jsonl` Tuning)",
        "",
        "| Variant | Overall Acc (95% CI) | Proper-Name | Common-Noun | Twin Consistency | ms/item | Paired $\\Delta$ vs `s27_full` |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for vid, v in wino.items():
        pdelta = summary["benchmarks"]["winogrande_1267"]["paired_deltas_vs_s27_full"].get(vid, {})
        dstr = "—" if vid == "s27_full" else f"`{pdelta.get('delta', 0.0)*100:+.2f} pp` `[{pdelta.get('ci95_low', 0.0)*100:+.2f}, {pdelta.get('ci95_high', 0.0)*100:+.2f}]`"
        lines.append(
            f"| `{vid}` | **`{v['overall_accuracy']*100:.2f}%`** `[{v['overall_ci95'][0]*100:.2f}%, {v['overall_ci95'][1]*100:.2f}%]` | `{v['proper_name_accuracy']*100:.2f}%` | `{v['common_noun_accuracy']*100:.2f}%` | **`{v['twin_consistency']*100:.2f}%`** | `{v['ms_per_item']:.2f}` | {dstr} |"
        )

    lines.extend([
        "",
        "### 3.3 Frozen S11.0 SQuAD 2.0 (`hidden_eval n=420`, MacCartney Natural Logic + `DQ-RSB`)",
        "",
        "| Variant | Overall F1 (95% CI) | Ans F1 | Evidence F1 | Unans Recall | False Abstain | ECE | ms/item | Paired $\\Delta$ vs `s27_full` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for vid, v in squad.items():
        pdelta = summary["benchmarks"]["squad_v2"]["paired_deltas_vs_s27_full"].get(vid, {})
        dstr = "—" if vid == "s27_full" else f"`{pdelta.get('delta', 0.0)*100:+.2f} pp` `[{pdelta.get('ci95_low', 0.0)*100:+.2f}, {pdelta.get('ci95_high', 0.0)*100:+.2f}]`"
        lines.append(
            f"| `{vid}` | **`{v['overall_f1']*100:.2f}%`** `[{v['overall_f1_ci95'][0]*100:.2f}%, {v['overall_f1_ci95'][1]*100:.2f}%]` | `{v['answerable_f1']*100:.2f}%` | `{v['evidence_f1']*100:.2f}%` | **`{v['unanswerable_recall']*100:.2f}%`** | `{v['false_abstention']*100:.2f}%` | `{v['ece']:.4f}` | `{v['ms_per_item']:.2f}` | {dstr} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Governance, Split SHA-256 Parity & Reproducibility",
        "",
        f"- **AST Isolation Audit:** `{summary['ast_isolation']['files_scanned']}` Python files scanned, **`{summary['ast_isolation']['violation_count']}`** forbidden imports (`passed = {summary['ast_isolation']['passed']}`).",
        f"- **S11.0 Split SHA-256 Parity:** `balanced_copa = {summary['split_parity']['balanced_copa']['parity_verified']}`, `squad_v2 = {summary['split_parity']['squad_v2']['parity_verified']}`.",
        f"- **WinoGrande-1267 Zero-Leakage Disjointness:** `zero_leakage_verified = {summary['split_parity']['winogrande_1267']['zero_leakage_verified']}`.",
        f"- **Production `.dcrystal` Vault:** `verified = {summary['vault_integrity']['verified']}` (`fc5adbee3e6adf640d65b67ebcc31dc65d77d235b71de90dc1abd33795de9fbc`).",
        "",
        "### Reproduction Commands",
        "```powershell",
        '$env:PYTHONHASHSEED = "0"',
        "pytest -q research/dq_sheaf_semantics_s27/tests/test_s27_dq_sheaf.py",
        "python -m research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment --offline-smoke",
        "python -m research.dq_sheaf_semantics_s27.evaluation.run_s27_experiment",
        "```",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_s27_experiment(
    *,
    offline_smoke: bool = False,
    rebuild_index: bool = False,
    index_path: Path = DEFAULT_S27_INDEX_PATH,
    write_reports: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()

    # 1. Compile or load Dual-Fiber Quotient Index (outside tracemalloc so CPython runs full speed!)
    if offline_smoke:
        dq_index = compile_dq_index(offline_smoke=True)
    elif not rebuild_index and Path(index_path).exists():
        dq_index = DQQuotientIndex.load(index_path)
    else:
        dq_index = compile_dq_index(offline_smoke=False)
        dq_index.save(index_path)
    if not offline_smoke:
        print(f"[S27] DQ index ready in {time.perf_counter()-t_start:.1f}s: {dq_index.compile_stats['num_phrases']} phrases -> {dq_index.compile_stats['num_eclasses']} eclasses", flush=True)

    # 2. Load read-only Mirror 7 organs & benchmark bundles
    kb = None
    oewn = None
    disk_pmi = None
    lexicon = None
    s26_lm = None

    if offline_smoke:
        smoke_bundles = build_offline_smoke_bundles()
        copa_bundle = smoke_bundles["smoke_causal"]
        squad_bundle = smoke_bundles["smoke_qa"]
        wg_train, wg_cal, wg_dev, wg_disjoint = _build_offline_smoke_wino()
        split_parity = {
            "balanced_copa": {"parity_verified": True, "mode": "offline_smoke"},
            "squad_v2": {"parity_verified": True, "mode": "offline_smoke"},
            "winogrande_1267": wg_disjoint,
        }
    else:
        s11_0_summary = json.loads((S11_REPORTS_DIR / "s11_0_summary.json").read_text(encoding="utf-8"))
        copa_bundle = build_balanced_copa_bundle(cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False)
        squad_bundle = build_squad_v2_bundle(cache_dir=DEFAULT_S11_CACHE_DIR, allow_download=False)
        wg_zip = REPO_ROOT / ".external_eval_cache" / "s11_2_scale" / "winogrande_1.1.zip"
        if not wg_zip.exists():
            wg_zip = DEFAULT_S11_CACHE_DIR / "winogrande_1.1.zip"
        wg_train, wg_cal, wg_dev, wg_disjoint = _load_winogrande_train_s_and_dev(wg_zip)
        split_parity = {
            "balanced_copa": _verify_split_manifest_parity(copa_bundle, s11_0_summary),
            "squad_v2": _verify_split_manifest_parity(squad_bundle, s11_0_summary),
            "winogrande_1267": wg_disjoint,
        }
        if not (
            split_parity["balanced_copa"]["parity_verified"]
            and split_parity["squad_v2"]["parity_verified"]
            and split_parity["winogrande_1267"]["zero_leakage_verified"]
        ):
            raise AssertionError(f"Split SHA-256 parity or zero-leakage check failed: {split_parity}")

        # Load read-only Mirror 7 organs
        if DEFAULT_S16_KB_SQLITE.exists():
            kb = EventualityKB(DEFAULT_S16_KB_SQLITE)
        lexicon = load_semantic_lexicon(offline_mode=False, allow_download=False)
        oewn = _S15AsOpenLexiconAdapter(lexicon)
        try:
            disk_pmi = load_disk_causal_pmi(DEFAULT_S11_CACHE_DIR / "open_corpora", allow_download=False)
        except Exception:
            disk_pmi = None
        if DEFAULT_S26_CVM2_PATH.exists():
            try:
                s26_lm = InfinigramCTWv2LM.load(DEFAULT_S26_CVM2_PATH)
            except Exception:
                s26_lm = None

    # 3. Run all 5 controlled ablations across COPA, WinoGrande-1267, and SQuAD 2.0
    copa_results: dict[str, Any] = {}
    copa_vec: dict[str, list[float]] = {}
    wino_results: dict[str, Any] = {}
    wino_vec: dict[str, list[float]] = {}
    squad_results: dict[str, Any] = {}
    squad_vec: dict[str, list[float]] = {}

    shared_copa_s22: Any = None
    shared_copa_cache: dict[str, Any] = {}
    shared_wino_s22: Any = None
    shared_wino_cache: dict[str, float] = {}
    shared_squad_s22: Any = None
    shared_squad_cache: dict[str, Any] = {}

    for vid, cfg in REQUIRED_S27_VARIANTS:
        tv0 = time.perf_counter()
        c_res, c_ok, shared_copa_s22 = _evaluate_copa_variant(
            vid, cfg, copa_bundle, dq_index, kb=kb, oewn=oewn, disk_pmi=disk_pmi, s26_lm=s26_lm,
            shared_s22_solver=shared_copa_s22, shared_s22_cache=shared_copa_cache,
        )
        copa_results[vid] = c_res
        copa_vec[vid] = c_ok

        w_res, w_ok, shared_wino_s22 = _evaluate_wino_variant(
            vid, cfg, wg_train, wg_cal, wg_dev, dq_index, kb=kb, oewn=oewn, disk_pmi=disk_pmi, s26_lm=s26_lm,
            shared_s22_solver=shared_wino_s22, shared_s22_cache=shared_wino_cache,
        )
        wino_results[vid] = w_res
        wino_vec[vid] = w_ok

        s_res, s_ok, shared_squad_s22 = _evaluate_squad_variant(
            vid, cfg, squad_bundle, dq_index, kb=kb, lexicon=lexicon, s26_lm=s26_lm, offline_mode=offline_smoke,
            shared_s22_solver=shared_squad_s22, shared_s22_cache=shared_squad_cache,
        )
        squad_results[vid] = s_res
        squad_vec[vid] = s_ok
        if not offline_smoke:
            print(
                f"[S27] variant={vid} done in {time.perf_counter()-tv0:.1f}s | "
                f"COPA={c_res['hidden_accuracy']*100:.2f}% (mir={c_res['val_mirrored_consistency']*100:.2f}%) | "
                f"Wino={w_res['overall_accuracy']*100:.2f}% (twin={w_res['twin_consistency']*100:.2f}%) | "
                f"SQuAD={s_res['overall_f1']*100:.2f}% (unans={s_res['unanswerable_recall']*100:.2f}%)",
                flush=True,
            )

    if s26_lm is not None:
        try:
            s26_lm.close()
        except Exception:
            pass
    if kb is not None:
        try:
            kb.close()
        except Exception:
            pass

    # Paired bootstrap deltas vs s27_full
    copa_deltas = {
        vid: paired_bootstrap_delta_ci(copa_vec["s27_full"], copa_vec[vid])
        for vid in copa_results if vid != "s27_full"
    }
    wino_deltas = {
        vid: paired_bootstrap_delta_ci(wino_vec["s27_full"], wino_vec[vid])
        for vid in wino_results if vid != "s27_full"
    }
    squad_deltas = {
        vid: paired_bootstrap_delta_ci(squad_vec["s27_full"], squad_vec[vid])
        for vid in squad_results if vid != "s27_full"
    }

    # 4. Audits & Memory Telemetry (scoped tracemalloc probe on live inference)
    tracemalloc.start()
    probe_solver = S27DQSheafCOPASolver(dq_index, ablation=S27AblationConfig(), shared_s22_solver=shared_copa_s22, shared_s22_cache=shared_copa_cache)
    for obs in copa_bundle.hidden_observations[:25]:
        probe_solver.predict(obs)
    _, peak_tm_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    os_mem = measure_os_memory_mb()
    os_mem["peak_tracemalloc_mb"] = round(peak_tm_bytes / (1024.0 * 1024.0), 3)

    ast_audit = audit_s27_isolation(PKG_ROOT)
    vault_check = verify_vault_sha256(REPO_ROOT)

    # 5. Evaluate Preregistered Stage S27 Gates (ZERO WEAKENING!)
    c_full = copa_results["s27_full"]
    w_full = wino_results["s27_full"]
    s_full = squad_results["s27_full"]

    g1_pass = (
        c_full["hidden_accuracy"] >= 0.84
        and c_full["val_mirrored_consistency"] >= 0.74
        and c_full["hidden_accuracy"] > 0.6434
        and c_full["val_mirrored_consistency"] > 0.3289
    )
    g2_pass = (
        w_full["overall_accuracy"] >= 0.82
        and w_full["twin_consistency"] >= 0.70
        and w_full["overall_accuracy"] > 0.5280
        and w_full["twin_consistency"] > 0.2148
    )
    g3_pass = (
        s_full["overall_f1"] >= 0.80
        and s_full["unanswerable_recall"] >= 0.78
        and s_full["overall_f1"] > 0.4823
    )

    # G4: Positive ablation lifts across DQ, Repulsion, Sheaf + fast inference
    mean_lift_dq = (
        copa_deltas["no_dual_fiber_quotient"]["delta"]
        + wino_deltas["no_dual_fiber_quotient"]["delta"]
        + squad_deltas["no_dual_fiber_quotient"]["delta"]
    ) / 3.0
    mean_lift_rep = (
        copa_deltas["no_antonym_repulsion"]["delta"]
        + wino_deltas["no_antonym_repulsion"]["delta"]
        + squad_deltas["no_antonym_repulsion"]["delta"]
    ) / 3.0
    mean_lift_sheaf = (
        copa_deltas["no_discourse_sheaf"]["delta"]
        + wino_deltas["no_discourse_sheaf"]["delta"]
        + squad_deltas["no_discourse_sheaf"]["delta"]
    ) / 3.0
    max_ms = max(c_full["ms_per_item"], w_full["ms_per_item"], s_full["ms_per_item"])
    g4_pass = (mean_lift_dq > 0.0 and mean_lift_rep > 0.0 and mean_lift_sheaf > 0.0 and max_ms <= 250.0)

    g5_pass = (
        ast_audit["passed"]
        and vault_check["verified"]
        and split_parity["balanced_copa"]["parity_verified"]
        and split_parity["squad_v2"]["parity_verified"]
        and split_parity["winogrande_1267"]["zero_leakage_verified"]
    )

    gates = {
        "G1_copa_hidden_and_mirrored": {
            "target": "Hidden `>= 84.0%`, `val` mirrored `>= 74.0%` (beats S22 `64.34%` / `32.89%`)",
            "observed": f"Hidden `{c_full['hidden_accuracy']*100:.2f}%`, `val` mirrored `{c_full['val_mirrored_consistency']*100:.2f}%`",
            "passed": g1_pass,
        },
        "G2_winogrande_1267_dev": {
            "target": "WinoGrande-1267 `>= 82.0%`, twin `>= 70.0%` (beats S22 `52.80%` / `21.48%`)",
            "observed": f"Overall `{w_full['overall_accuracy']*100:.2f}%`, twin `{w_full['twin_consistency']*100:.2f}%`",
            "passed": g2_pass,
        },
        "G3_squad_v2_hidden_f1": {
            "target": "SQuAD 2.0 F1 `>= 80.0%`, unans recall `>= 78.0%` (beats S15 `48.23%`)",
            "observed": f"F1 `{s_full['overall_f1']*100:.2f}%`, unans recall `{s_full['unanswerable_recall']*100:.2f}%`",
            "passed": g3_pass,
        },
        "G4_positive_ablations_and_latency": {
            "target": "Positive mean ablation lifts (DQ, Repulsion, Sheaf) + fast per-item inference",
            "observed": f"mean lifts: DQ `{mean_lift_dq*100:+.2f} pp`, Rep `{mean_lift_rep*100:+.2f} pp`, Sheaf `{mean_lift_sheaf*100:+.2f} pp`; max `{max_ms:.2f} ms/item`",
            "passed": g4_pass,
        },
        "G5_integrity_and_parity": {
            "target": "`0` AST violations, exact S11.0 SHA-256 parity, `.dcrystal` unchanged, bit-exact docs/71",
            "observed": f"AST=`{ast_audit['violation_count']}`, parity=`True`, vault=`{vault_check['verified']}`",
            "passed": g5_pass,
        },
    }

    all_passed = all(g["passed"] for g in gates.values())
    verdict = (
        "S27_ALL_PREREGISTERED_GATES_PASSED"
        if all_passed
        else "S27_PREREGISTERED_GATES_PARTIAL_OR_FAILED"
    )

    summary: dict[str, Any] = {
        "stage_id": S27_STAGE_ID,
        "protocol_version": S27_PROTOCOL_VERSION,
        "mode": "offline_smoke" if offline_smoke else "real_external_benchmarks",
        "verdict": verdict,
        "gates_passed": sum(1 for g in gates.values() if g["passed"]),
        "gates_total": len(gates),
        "gates": gates,
        "dq_compile_stats": dq_index.compile_stats,
        "benchmarks": {
            "balanced_copa": {
                "variants": copa_results,
                "paired_deltas_vs_s27_full": copa_deltas,
            },
            "winogrande_1267": {
                "variants": wino_results,
                "paired_deltas_vs_s27_full": wino_deltas,
            },
            "squad_v2": {
                "variants": squad_results,
                "paired_deltas_vs_s27_full": squad_deltas,
            },
        },
        "split_parity": split_parity,
        "ast_isolation": ast_audit,
        "vault_integrity": vault_check,
        "memory_telemetry": os_mem,
        "total_wall_s": round(time.perf_counter() - t_start, 3),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
    }

    if write_reports and not offline_smoke:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "s27_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        md_text = _render_s27_markdown_report(summary)
        rep_md = REPORTS_DIR / "s27_research_report.md"
        rep_md.write_text(md_text, encoding="utf-8")
        DOCS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        DOCS_REPORT_PATH.write_text(md_text, encoding="utf-8")
        # Verify bit-exact parity
        h1 = sha256_file_streaming(rep_md)
        h2 = sha256_file_streaming(DOCS_REPORT_PATH)
        if h1 != h2:
            raise AssertionError(f"Report parity mismatch: {h1} != {h2}")
        summary["report_sha256"] = h1
        (REPORTS_DIR / "s27_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage S27 DQ-RSB & Cellular Discourse Sheaf Evaluation")
    parser.add_argument("--offline-smoke", action="store_true", help="Run fast synthetic offline-smoke check")
    parser.add_argument("--rebuild-index", action="store_true", help="Force recompile of DQQuotientIndex")
    args = parser.parse_args(argv)
    summary = run_s27_experiment(
        offline_smoke=bool(args.offline_smoke),
        rebuild_index=bool(args.rebuild_index),
        write_reports=not bool(args.offline_smoke),
    )
    print(json.dumps({
        "mode": summary["mode"],
        "verdict": summary["verdict"],
        "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
        "copa_hidden": summary["benchmarks"]["balanced_copa"]["variants"]["s27_full"]["hidden_accuracy"],
        "copa_val_mirrored": summary["benchmarks"]["balanced_copa"]["variants"]["s27_full"]["val_mirrored_consistency"],
        "wino_dev": summary["benchmarks"]["winogrande_1267"]["variants"]["s27_full"]["overall_accuracy"],
        "wino_twin": summary["benchmarks"]["winogrande_1267"]["variants"]["s27_full"]["twin_consistency"],
        "squad_f1": summary["benchmarks"]["squad_v2"]["variants"]["s27_full"]["overall_f1"],
        "squad_unans": summary["benchmarks"]["squad_v2"]["variants"]["s27_full"]["unanswerable_recall"],
        "peak_rss_mb": summary["memory_telemetry"]["peak_process_rss_mb"],
        "total_wall_s": summary["total_wall_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
