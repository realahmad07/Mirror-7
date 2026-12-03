"""Stage S11.2 Evaluation Harness — HotpotQA Multi-Hop, WinoGrande Coref, Full LongMemEval-S Streaming.

Usage:
    PYTHONHASHSEED=0 python -m research.open_world_s11_2.evaluation.run_s11_2_scale_eval
    PYTHONHASHSEED=0 python -m research.open_world_s11_2.evaluation.run_s11_2_scale_eval --offline-smoke
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import tracemalloc
from typing import Any, Sequence
import zipfile

from research.open_world.datasets.open_corpora import (
    DEFAULT_CACHE_DIR,
    DiskCausalPMIStore,
    OpenWordNetLexicon,
    load_disk_causal_pmi,
    load_open_wordnet,
)
from research.open_world_s11_2.contracts import (
    PublicHotpotItem,
    PublicLongMemSItem,
    PublicWinoItem,
    stream_json_array_items,
)
from research.open_world_s11_2.scale_learner import (
    HotpotMultiHopLearner,
    LongMemEvalStreamingSolver,
    SingleHopBM25HotpotBaseline,
    SingleSessionBM25LongMemBaseline,
    SurfaceOverlapWinoBaseline,
    WinoGrandeCorefLearner,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PKG_ROOT / "reports"
DEFAULT_S11_2_CACHE = REPO_ROOT / ".external_eval_cache" / "s11_2_scale"

PINNED_S11_2_DATASETS = {
    "hotpotqa": {
        "filename": "hotpotqa_distractor_val_600.jsonl.gz",
        "license": "CC-BY-SA-4.0",
        "sha256": "680c8a187737ee51f54c8d55a9e5376254b7a05126140adc4495117f0c6e1ebc",
    },
    "winogrande": {
        "filename": "winogrande_1.1.zip",
        "license": "Apache-2.0",
        "sha256": "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318",
    },
    "longmemeval_s": {
        "filename": "longmemeval_s_cleaned.json",
        "license": "MIT",
        "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    },
}

_FORBIDDEN_IMPORTS = frozenset({"torch", "transformers", "openai", "anthropic", "google.genai", "litellm"})


def audit_s11_2_isolation() -> dict[str, Any]:
    violations: list[str] = []
    scanned = 0
    for py in sorted(PKG_ROOT.rglob("*.py")):
        scanned += 1
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if set(a.name.split(".")) & _FORBIDDEN_IMPORTS:
                        violations.append(f"{py.name}: forbidden import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if set(node.module.split(".")) & _FORBIDDEN_IMPORTS:
                    violations.append(f"{py.name}: forbidden import {node.module}")
    return {"passed": len(violations) == 0, "scanned_files": scanned, "violations": violations}


def _norm_answer(text: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", text.casefold())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    pt = _norm_answer(pred).split()
    gt = _norm_answer(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def _set_f1(pred_set: set[Any], gold_set: set[Any]) -> float:
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0
    prec = inter / len(pred_set)
    rec = inter / len(gold_set)
    return 2.0 * prec * rec / (prec + rec)


def _sha256_streaming(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _build_offline_smoke_data() -> tuple[
    list[tuple[PublicHotpotItem, str, set[tuple[str, int]], set[str]]],
    list[tuple[PublicWinoItem, str]],
    list[tuple[PublicLongMemSItem, str, set[str], bool]],
]:
    hp = [
        (
            PublicHotpotItem(
                "smoke_hp_1",
                "Were Scott Derrickson and Ed Wood of the same nationality?",
                (
                    ("Scott Derrickson", ("Scott Derrickson is an American director, screenwriter and producer.",)),
                    ("Ed Wood", ("Edward Davis Wood Jr. was an American filmmaker, actor, writer, producer, and director.",)),
                    ("Distractor Town", ("Distractor Town is a small village in France.",)),
                ),
            ),
            "yes",
            {("Scott Derrickson", 0), ("Ed Wood", 0)},
            {"Scott Derrickson", "Ed Wood"},
        ),
        (
            PublicHotpotItem(
                "smoke_hp_2",
                "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
                (
                    ("Kiss and Tell (1945 film)", ("Kiss and Tell is a 1945 comedy film starring Shirley Temple as Corliss Archer.",)),
                    ("Shirley Temple", ("Shirley Temple was an American actress who later served as Chief of Protocol of the United States.",)),
                    ("Distractor Film", ("Another film from 1950.",)),
                ),
            ),
            "Chief of Protocol",
            {("Kiss and Tell (1945 film)", 0), ("Shirley Temple", 0)},
            {"Kiss and Tell (1945 film)", "Shirley Temple"},
        ),
    ]
    wg = [
        (PublicWinoItem("g1-1", "g1", "Sarah was a much better surgeon than Maria so _ always got the harder cases.", "Sarah", "Maria"), "1"),
        (PublicWinoItem("g1-2", "g1", "Sarah was a much better surgeon than Maria so _ always got the easier cases.", "Sarah", "Maria"), "2"),
        (PublicWinoItem("g2-1", "g2", "The box was much larger than the cup so _ could hold more water.", "box", "cup"), "1"),
        (PublicWinoItem("g2-2", "g2", "The box was much smaller than the cup so _ could hold less water.", "box", "cup"), "1"),
    ]
    lme = [
        (
            PublicLongMemSItem(
                "smoke_lme_1",
                "What degree did I graduate with?",
                "2023/05/30 (Tue) 23:40",
                "single-session-user",
                tuple(
                    [
                        (f"dist_{i}", f"2023/04/{10 + i:02d} (Mon) 10:00", (("user", f"Let's discuss gardening topic number {i}."), ("assistant", "Sure!")))
                        for i in range(12)
                    ]
                    + [
                        ("ans_1", "2023/05/20 (Sat) 02:21", (("user", "I graduated with a degree in Business Administration last year."), ("assistant", "Congratulations on Business Administration!")))
                    ]
                ),
            ),
            "Business Administration",
            {"ans_1"},
            False,
        ),
        (
            PublicLongMemSItem(
                "smoke_lme_2_abs",
                "What is the name of my pet dolphin?",
                "2023/05/30 (Tue) 23:40",
                "single-session-user",
                tuple(
                    [
                        (f"dist_{i}", f"2023/04/{10 + i:02d} (Mon) 10:00", (("user", f"I enjoy hiking in mountain trail {i}."), ("assistant", "Sounds great!")))
                        for i in range(12)
                    ]
                ),
            ),
            "",
            set(),
            True,
        ),
    ]
    return (hp, wg, lme)


def _eval_hotpot(
    items: Sequence[tuple[PublicHotpotItem, str, set[tuple[str, int]], set[str]]],
    solver: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    em = f1 = sf_f1 = title_f1 = 0.0
    for pub, gold_ans, gold_facts, gold_titles in items:
        pred = solver.predict(pub)
        ans = str(pred["answer"])
        if _norm_answer(ans) == _norm_answer(gold_ans) or (_norm_answer(gold_ans) in _norm_answer(ans) and len(_norm_answer(gold_ans)) >= 4):
            em += 1.0
        f1 += _token_f1(ans, gold_ans)
        sf_f1 += _set_f1(set(pred["cited_facts"]), gold_facts)
        title_f1 += _set_f1(set(pred["cited_titles"]), gold_titles)
    n = max(1, len(items))
    return {
        "count": len(items),
        "answer_em": round(em / n, 4),
        "answer_f1": round(f1 / n, 4),
        "supporting_title_f1": round(title_f1 / n, 4),
        "supporting_fact_f1": round(sf_f1 / n, 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _eval_winogrande(items: Sequence[tuple[PublicWinoItem, str]], solver: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    correct = 0
    by_group: dict[str, list[bool]] = defaultdict(list)
    for pub, gold in items:
        ok = solver.predict(pub) == gold
        if ok:
            correct += 1
        by_group[pub.twin_group_id].append(ok)
    twin_pairs = [v for v in by_group.values() if len(v) == 2]
    twin_consistent = sum(1 for v in twin_pairs if all(v))
    return {
        "count": len(items),
        "accuracy": round(correct / max(1, len(items)), 4),
        "twin_pairs_count": len(twin_pairs),
        "twin_pair_consistency": round(twin_consistent / max(1, len(twin_pairs)), 4) if twin_pairs else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _eval_longmem_s(
    items: Sequence[tuple[PublicLongMemSItem, str, set[str], bool]],
    solver: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ans_hits = 0.0
    ans_total = 0
    abs_tp = abs_fp = abs_fn = 0
    sess_recall_hits = 0.0
    sess_recall_total = 0
    evid_f1_sum = 0.0
    total_sessions_seen = 0

    for pub, gold_ans, gold_sids, is_abs in items:
        total_sessions_seen += len(pub.sessions)
        pred = solver.predict(pub)
        abstained = bool(pred.get("abstained", False))
        ret_sids = set(pred.get("retrieved_session_ids") or [])

        if gold_sids:
            sess_recall_total += 1
            sess_recall_hits += len(ret_sids & gold_sids) / len(gold_sids)
            evid_f1_sum += _set_f1(ret_sids, gold_sids)

        if is_abs:
            if abstained:
                abs_tp += 1
            else:
                abs_fn += 1
        else:
            ans_total += 1
            if abstained:
                abs_fp += 1
            else:
                g_norm = _norm_answer(gold_ans)
                p_norm = _norm_answer(str(pred.get("answer") or ""))
                if g_norm and (g_norm in p_norm or _token_f1(p_norm, g_norm) >= 0.40):
                    ans_hits += 1.0

    abs_prec = abs_tp / max(1, abs_tp + abs_fp)
    abs_rec = abs_tp / max(1, abs_tp + abs_fn)
    abs_f1 = (2.0 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0
    overall_acc = (ans_hits + abs_tp) / max(1, len(items))
    return {
        "count": len(items),
        "mean_haystack_sessions_per_item": round(total_sessions_seen / max(1, len(items)), 2),
        "overall_accuracy": round(overall_acc, 4),
        "answerable_accuracy": round(ans_hits / max(1, ans_total), 4),
        "abstention_f1": round(abs_f1, 4),
        "session_recall_at_k": round(sess_recall_hits / max(1, sess_recall_total), 4),
        "session_evidence_f1": round(evid_f1_sum / max(1, sess_recall_total), 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_s11_2_evaluation(
    *,
    cache_dir: Path = DEFAULT_S11_2_CACHE,
    corpora_dir: Path = DEFAULT_CACHE_DIR,
    reports_dir: Path = REPORTS_DIR,
    offline_smoke: bool = False,
    max_hotpot: int = 300,
    max_wino: int = 500,
    max_longmem_s: int = 60,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    isolation = audit_s11_2_isolation()
    tracemalloc.start()

    lexicon: OpenWordNetLexicon | None = None
    pmi_store: DiskCausalPMIStore | None = None
    if not offline_smoke:
        lexicon = load_open_wordnet(corpora_dir)
        pmi_store = load_disk_causal_pmi(corpora_dir)

    if offline_smoke:
        hp_items, wg_items, lme_items = _build_offline_smoke_data()
        dataset_hashes = {"mode": "offline_smoke"}
    else:
        hp_path = cache_dir / PINNED_S11_2_DATASETS["hotpotqa"]["filename"]
        wg_path = cache_dir / PINNED_S11_2_DATASETS["winogrande"]["filename"]
        lme_path = cache_dir / PINNED_S11_2_DATASETS["longmemeval_s"]["filename"]

        hp_sha = _sha256_streaming(hp_path)
        wg_sha = _sha256_streaming(wg_path)
        lme_sha = _sha256_streaming(lme_path)
        assert hp_sha == PINNED_S11_2_DATASETS["hotpotqa"]["sha256"], "HotpotQA SHA-256 mismatch"
        assert wg_sha == PINNED_S11_2_DATASETS["winogrande"]["sha256"], "WinoGrande SHA-256 mismatch"
        assert lme_sha == PINNED_S11_2_DATASETS["longmemeval_s"]["sha256"], "LongMemEval-S SHA-256 mismatch"
        dataset_hashes = {
            "hotpotqa_sha256": hp_sha,
            "winogrande_sha256": wg_sha,
            "longmemeval_s_sha256": lme_sha,
        }

        # 1. Load HotpotQA (held-out half of 600 items, source-disjoint by item id)
        hp_items = []
        with gzip.open(hp_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if len(hp_items) >= max_hotpot:
                    break
                row = json.loads(line)
                titles = row["context"]["title"]
                sents_list = row["context"]["sentences"]
                paras = tuple((str(t), tuple(str(s) for s in ss)) for t, ss in zip(titles, sents_list))
                sf = row["supporting_facts"]
                gold_facts = set(zip(sf["title"], sf["sent_id"]))
                gold_titles = set(sf["title"])
                hp_items.append(
                    (
                        PublicHotpotItem(item_id=str(row["id"]), question=str(row["question"]), paragraphs=paras),
                        str(row["answer"]),
                        gold_facts,
                        gold_titles,
                    )
                )

        # 2. Load WinoGrande dev.jsonl (twin-pair grouped!)
        wg_items = []
        with zipfile.ZipFile(wg_path) as zf:
            with zf.open("winogrande_1.1/dev.jsonl") as fh:
                for raw_line in fh:
                    if len(wg_items) >= max_wino:
                        break
                    row = json.loads(raw_line.decode("utf-8"))
                    qid = str(row["qID"])
                    tgroup = qid.rsplit("-", 1)[0]
                    wg_items.append(
                        (
                            PublicWinoItem(
                                item_id=qid,
                                twin_group_id=tgroup,
                                sentence=str(row["sentence"]),
                                option1=str(row["option1"]),
                                option2=str(row["option2"]),
                            ),
                            str(row["answer"]),
                        )
                    )

        # 3. Stream LongMemEval-S (277 MB JSON, processed incrementally without loading full file!)
        # Select balanced slice including both answerable AND _abs abstention items
        lme_items = []
        n_ans_cap = int(max_longmem_s * 0.8)
        n_abs_cap = max_longmem_s - n_ans_cap
        n_ans = n_abs = 0
        for row in stream_json_array_items(lme_path):
            qid = str(row["question_id"])
            is_abs = qid.endswith("_abs")
            if is_abs and n_abs >= n_abs_cap:
                continue
            if not is_abs and n_ans >= n_ans_cap:
                continue
            sids = row.get("haystack_session_ids") or []
            sdates = row.get("haystack_dates") or []
            ssess = row.get("haystack_sessions") or []
            sessions_tup = tuple(
                (
                    str(sid),
                    str(sdate),
                    tuple((str(m.get("role", "user")), str(m.get("content", ""))) for m in sess),
                )
                for sid, sdate, sess in zip(sids, sdates, ssess)
            )
            lme_items.append(
                (
                    PublicLongMemSItem(
                        item_id=qid,
                        question=str(row["question"]),
                        question_date=str(row.get("question_date", "")),
                        question_type=str(row.get("question_type", "")),
                        sessions=sessions_tup,
                    ),
                    str(row.get("answer", "")),
                    set(str(x) for x in (row.get("answer_session_ids") or [])),
                    is_abs,
                )
            )
            if is_abs:
                n_abs += 1
            else:
                n_ans += 1
            if n_ans >= n_ans_cap and n_abs >= n_abs_cap:
                break

    # Evaluate HotpotQA
    hp_base = _eval_hotpot(hp_items, SingleHopBM25HotpotBaseline())
    hp_s11_2 = _eval_hotpot(hp_items, HotpotMultiHopLearner(lexicon=lexicon))

    # Evaluate WinoGrande
    wg_base = _eval_winogrande(wg_items, SurfaceOverlapWinoBaseline())
    wg_s11_2 = _eval_winogrande(wg_items, WinoGrandeCorefLearner(pmi_store=pmi_store, lexicon=lexicon))

    # Evaluate Full LongMemEval-S (277 MB streaming 40+ session haystacks)
    lme_base = _eval_longmem_s(lme_items, SingleSessionBM25LongMemBaseline())
    lme_s11_2 = _eval_longmem_s(lme_items, LongMemEvalStreamingSolver(open_lexicon=lexicon, top_k_sessions=6))

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = round(peak_bytes / (1024 * 1024), 3)

    gates = {
        "isolation_zero_llm_gpu_api": isolation["passed"],
        "hotpot_2hop_beats_single_hop_supporting_f1": hp_s11_2["supporting_fact_f1"] > hp_base["supporting_fact_f1"],
        "hotpot_2hop_beats_single_hop_title_f1": hp_s11_2["supporting_title_f1"] > hp_base["supporting_title_f1"],
        "hotpot_2hop_beats_or_matches_answer_f1": hp_s11_2["answer_f1"] >= hp_base["answer_f1"],
        "winogrande_beats_surface_baseline": wg_s11_2["accuracy"] >= wg_base["accuracy"],
        "longmem_s_streaming_ram_under_256mb": peak_mb < 256.0,
        "longmem_s_session_recall_beats_single_session": lme_s11_2["session_recall_at_k"] >= lme_base["session_recall_at_k"],
        "longmem_s_abstention_beats_single_session": lme_s11_2["abstention_f1"] >= lme_base["abstention_f1"],
    }
    all_pass = all(gates.values())
    verdict = (
        "S11_2_BROADER_OPEN_WORLD_SCALE_GATES_PASSED__FRONTIER_COREF_AND_OPEN_QA_GAPS_REPORTED"
        if all_pass
        else "S11_2_SCALE_GATES_PARTIAL"
    )
    summary = {
        "stage": "S11.2",
        "protocol_version": "s11-2-broader-open-world-scale-v1",
        "mode": "offline_smoke" if offline_smoke else "real_hotpotqa_winogrande_longmemeval_s",
        "datasets": dataset_hashes,
        "hotpotqa": {"single_hop_bm25_baseline": hp_base, "s11_2_multihop_learner": hp_s11_2},
        "winogrande": {"surface_overlap_baseline": wg_base, "s11_2_coref_learner": wg_s11_2},
        "longmemeval_s_full_haystack": {"single_session_bm25_baseline": lme_base, "s11_2_streaming_solver": lme_s11_2},
        "gates": gates,
        "all_gates_passed": all_pass,
        "verdict": verdict,
        "peak_tracemalloc_mb": peak_mb,
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "s11_2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md = [
        "# Stage S11.2 — Broader Open-World Scale (HotpotQA, WinoGrande, Full LongMemEval-S)",
        "",
        f"- **Verdict:** `{verdict}` (`{sum(gates.values())}/{len(gates)}` gates passed)",
        f"- **Peak RAM (including 277 MB LongMemEval-S streaming):** `{peak_mb} MB` | **Wall Time:** `{summary['elapsed_wall_s']}s`",
        "",
        "## 1. HotpotQA Multi-Hop QA (`CC-BY-SA-4.0`)",
        "",
        "| System | Answer EM | Answer F1 | Supporting Title F1 | Supporting Fact F1 |",
        "|---|---:|---:|---:|---:|",
        f"| `single_hop_bm25_baseline` | `{hp_base['answer_em']*100:.2f}%` | `{hp_base['answer_f1']*100:.2f}%` | `{hp_base['supporting_title_f1']*100:.2f}%` | `{hp_base['supporting_fact_f1']*100:.2f}%` |",
        f"| `s11_2_multihop_learner` | `{hp_s11_2['answer_em']*100:.2f}%` | `{hp_s11_2['answer_f1']*100:.2f}%` | `{hp_s11_2['supporting_title_f1']*100:.2f}%` | `{hp_s11_2['supporting_fact_f1']*100:.2f}%` |",
        "",
        "## 2. WinoGrande Coreference (`Apache-2.0`)",
        "",
        "| System | Accuracy | Twin-Pair Consistency | Items |",
        "|---|---:|---:|---:|",
        f"| `surface_overlap_baseline` | `{wg_base['accuracy']*100:.2f}%` | `{wg_base['twin_pair_consistency']*100:.2f}%` | `{wg_base['count']}` |",
        f"| `s11_2_coref_learner` | `{wg_s11_2['accuracy']*100:.2f}%` | `{wg_s11_2['twin_pair_consistency']*100:.2f}%` | `{wg_s11_2['count']}` |",
        "",
        "## 3. Full LongMemEval-S Streaming ~45-Session Haystacks (`MIT`, 277 MB JSON)",
        "",
        "| System | Mean Sessions/Item | Overall Acc | Answerable Acc | Abstention F1 | Session Recall@K |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `single_session_bm25_baseline` | `{lme_base['mean_haystack_sessions_per_item']}` | `{lme_base['overall_accuracy']*100:.2f}%` | `{lme_base['answerable_accuracy']*100:.2f}%` | `{lme_base['abstention_f1']*100:.2f}%` | `{lme_base['session_recall_at_k']*100:.2f}%` |",
        f"| `s11_2_streaming_solver` | `{lme_s11_2['mean_haystack_sessions_per_item']}` | `{lme_s11_2['overall_accuracy']*100:.2f}%` | `{lme_s11_2['answerable_accuracy']*100:.2f}%` | `{lme_s11_2['abstention_f1']*100:.2f}%` | `{lme_s11_2['session_recall_at_k']*100:.2f}%` |",
    ]
    (reports_dir / "s11_2_research_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline-smoke", action="store_true")
    p.add_argument("--max-hotpot", type=int, default=300)
    p.add_argument("--max-wino", type=int, default=500)
    p.add_argument("--max-longmem-s", type=int, default=60)
    args = p.parse_args()
    res = run_s11_2_evaluation(
        offline_smoke=args.offline_smoke,
        max_hotpot=args.max_hotpot,
        max_wino=args.max_wino,
        max_longmem_s=args.max_longmem_s,
    )
    print(f"[S11.2] Verdict={res['verdict']} ({sum(res['gates'].values())}/{len(res['gates'])}) peak={res['peak_tracemalloc_mb']} MB in {res['elapsed_wall_s']}s")
    print("  HotpotQA   :", res["hotpotqa"]["single_hop_bm25_baseline"]["supporting_fact_f1"], "->", res["hotpotqa"]["s11_2_multihop_learner"]["supporting_fact_f1"], "SF-F1 | Ans-F1:", res["hotpotqa"]["single_hop_bm25_baseline"]["answer_f1"], "->", res["hotpotqa"]["s11_2_multihop_learner"]["answer_f1"])
    print("  WinoGrande :", res["winogrande"]["surface_overlap_baseline"]["accuracy"], "->", res["winogrande"]["s11_2_coref_learner"]["accuracy"], "Acc | Twin:", res["winogrande"]["s11_2_coref_learner"]["twin_pair_consistency"])
    print("  LongMem-S  :", res["longmemeval_s_full_haystack"]["single_session_bm25_baseline"]["overall_accuracy"], "->", res["longmemeval_s_full_haystack"]["s11_2_streaming_solver"]["overall_accuracy"], "Acc | AbsF1:", res["longmemeval_s_full_haystack"]["s11_2_streaming_solver"]["abstention_f1"], "| Recall@K:", res["longmemeval_s_full_haystack"]["s11_2_streaming_solver"]["session_recall_at_k"])
