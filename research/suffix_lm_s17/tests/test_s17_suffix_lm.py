"""Stage S17 pytest suite — AST isolation, exact suffix arrays, bit-exact baselines, mmap RAM & offline smoke.

All tests run 100% offline with zero external downloads and pure Python 3.11+ stdlib.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import random
import tracemalloc

from research.cpu_learning.grounding.byte_lm import PPMCOrder5ByteLM
from research.suffix_lm_s17 import (
    SuffixArrayInfiniGramLM,
    audit_s17_isolation,
    build_suffix_lm_index,
    tokenize_words,
)
from research.suffix_lm_s17.corpora import (
    assign_disjoint_split,
    generate_offline_smoke_corpus,
    verify_split_disjointness,
)
from research.suffix_lm_s17.ctw_and_baselines import (
    ExactInterpolatedKN5ByteBaseline,
    ExactPPMCOrder5Baseline,
)
from research.suffix_lm_s17.evaluation.run_s17_eval import run_s17_evaluation
from research.suffix_lm_s17.suffix_array import (
    HeavyContextStore,
    MMapByteSuffixArray,
    MMapTokenSuffixArray,
    build_byte_suffix_array,
    build_heavy_context_and_ctw_store,
    build_token_suffix_array,
)


def test_s17_ast_isolation_zero_llm_gpu_api_py311() -> None:
    audit = audit_s17_isolation()
    assert audit["passed"] is True, audit["violations"]
    assert audit["binary_files_in_pkg"] == []
    assert audit["scanned_py_files"] >= 6


def test_disjoint_split_wiki_title_alignment_and_smoke_zero_overlap() -> None:
    # Identical Wikipedia topics across wikitext2 and enwik8 MUST map to the exact same split!
    for title in ("Anarchism", "Valkyria Chronicles III", "Quantum mechanics", "River Thames"):
        assert assign_disjoint_split("wikitext2_train", title) == assign_disjoint_split(
            "enwik8_wiki_prose", title
        )
        assert assign_disjoint_split("wikitext2_train", title.upper()) == assign_disjoint_split(
            "enwik8_wiki_prose", title.lower()
        )

    tr, va, he = generate_offline_smoke_corpus()
    audit = verify_split_disjointness(
        {f"{d.source_id}:{d.doc_id}" for d in tr},
        {f"{d.source_id}:{d.doc_id}" for d in va},
        {f"{d.source_id}:{d.doc_id}" for d in he},
    )
    assert audit["strictly_disjoint_docs"] is True
    assert audit["train_heldout_doc_overlap"] == 0
    assert audit["train_val_doc_overlap"] == 0
    assert audit["val_heldout_doc_overlap"] == 0


def test_byte_and_token_suffix_array_exact_counts_vs_naive(tmp_path: Path) -> None:
    text = (
        "In Zurich, researchers tested élan and memory-mapped suffix arrays → exact counts! "
        "The river basin and the watershed persisted across seasonal snowmelt. "
        "Because the sun was rising, the shadow moved across the grass. "
        "Exact counts ∑(1, 2) = 3 must equal naive counts on repeated phrases like the watershed. "
    ) * 18
    raw = text.encode("utf-8")
    train_file = tmp_path / "train.bin"
    train_file.write_bytes(raw)
    idx_dir = tmp_path / "idx"

    build_byte_suffix_array(train_file, idx_dir, max_leaf_bucket=512)
    build_token_suffix_array(train_file, idx_dir, min_vocab_freq=2, max_leaf_bucket=512)

    rng = random.Random(1701)
    with MMapByteSuffixArray(idx_dir) as bsa:
        assert bsa.n_bytes == len(raw)
        # Check 150 random substrings + multi-byte UTF-8 + boundaries + absent pattern
        edge_pats = [
            raw[:1],
            raw[:12],
            raw[-1:],
            raw[-15:],
            "élan".encode("utf-8"),
            "→".encode("utf-8"),
            "∑(1, 2)".encode("utf-8"),
            b"the watershed",
            b"NON_EXISTENT_PATTERN_999",
        ]
        rand_pats = [
            raw[s : s + rng.randint(1, 24)]
            for s in (rng.randrange(0, len(raw) - 24) for _ in range(150))
        ]
        for pat in edge_pats + rand_pats:
            naive = 0
            pos = 0
            while True:
                hit = raw.find(pat, pos)
                if hit == -1:
                    break
                naive += 1
                pos = hit + 1
            assert bsa.count_bytes(pat) == naive, f"Byte count mismatch for {pat!r}"

    toks = tokenize_words(text)
    with MMapTokenSuffixArray(idx_dir) as tsa:
        assert tsa.n_tokens == len(toks)
        tids = tsa.encode_tokens(toks)
        for _ in range(80):
            s = rng.randrange(0, len(tids) - 6)
            L = rng.randint(1, 5)
            sub = tids[s : s + L]
            naive = sum(1 for i in range(len(tids) - L + 1) if tids[i : i + L] == sub)
            assert tsa.count_token_ids(sub) == naive
        assert tsa.count_tokens(["definitely", "absent", "phrase"]) == 0


def test_ppmc5_and_kn5_bit_exact_vs_reference_in_memory(tmp_path: Path) -> None:
    tr, _va, he = generate_offline_smoke_corpus()
    train_b = ("\n\n".join(d.text for d in tr[:12])).encode("utf-8")
    test_b = ("\n\n".join(d.text for d in he[:2])).encode("utf-8")[:1500]

    # Reference 1: Mirror S7 in-memory dictionary PPM-C Order-5
    ref_ppmc = PPMCOrder5ByteLM(max_order=5)
    ref_ppmc.fit(train_b)
    ref_ppmc.freeze()

    # Reference 2: Independent naive in-memory Interpolated KN-5 (context 0..4)
    raw_tbls = [defaultdict(lambda: defaultdict(int)) for _ in range(5)]
    left_sets = [defaultdict(lambda: defaultdict(set)) for _ in range(4)]
    for i, b in enumerate(train_b):
        raw_tbls[0][b""][b] += 1
        lb0 = train_b[i - 1] if i > 0 else 0
        left_sets[0][b""][b].add(lb0)
        for k in range(1, 5):
            if i >= k:
                ctx = train_b[i - k : i]
                raw_tbls[k][ctx][b] += 1
                if k < 4:
                    lb = train_b[i - k - 1] if i > k else 0
                    left_sets[k][ctx][b].add(lb)

    kn_d = 0.75

    def ref_kn5_prob(ctx: bytes, b: int) -> float:
        c0 = {s: len(ls) for s, ls in left_sets[0][b""].items()}
        t0 = sum(c0.values())
        p = (max(0.0, c0.get(b, 0) - kn_d) + kn_d * len(c0) * (1.0 / 256.0)) / float(t0)
        for k in range(1, min(4, len(ctx)) + 1):
            h = ctx[-k:]
            if k < 4:
                cm = {s: len(ls) for s, ls in left_sets[k].get(h, {}).items()}
            else:
                cm = dict(raw_tbls[4].get(h, {}))
            tot = sum(cm.values())
            if tot > 0:
                p = (max(0.0, cm.get(b, 0) - kn_d) + kn_d * len(cm) * p) / float(tot)
        return p

    tb_path = tmp_path / "train.bin"
    tb_path.write_bytes(train_b)
    idx_dir = tmp_path / "idx"
    build_byte_suffix_array(tb_path, idx_dir)
    with MMapByteSuffixArray(idx_dir) as bsa:
        build_heavy_context_and_ctw_store(bsa, idx_dir, heavy_threshold=32)
        with HeavyContextStore(idx_dir) as hs:
            ppmc5 = ExactPPMCOrder5Baseline(bsa, hs, max_order=5)
            kn5 = ExactInterpolatedKN5ByteBaseline(bsa, hs, discount=kn_d)
            max_ppmc_err = 0.0
            max_kn5_err = 0.0
            for idx in range(0, len(test_b), 20):
                ctx = test_b[max(0, idx - 16) : idx]
                b = test_b[idx]
                max_ppmc_err = max(max_ppmc_err, abs(ref_ppmc.byte_prob(ctx, b) - ppmc5.byte_prob(ctx, b)))
                max_kn5_err = max(max_kn5_err, abs(ref_kn5_prob(ctx, b) - kn5.byte_prob(ctx, b)))
            assert max_ppmc_err < 1e-12, f"PPM-C5 mismatch: {max_ppmc_err}"
            assert max_kn5_err < 1e-12, f"KN-5 mismatch: {max_kn5_err}"


def test_public_api_normalization_chain_rule_and_mmap_heap(tmp_path: Path) -> None:
    tr, va, he = generate_offline_smoke_corpus()
    idx_dir = tmp_path / "idx_api"
    build_suffix_lm_index(tr[:24], idx_dir, heavy_threshold=32)

    tracemalloc.start()
    lm = SuffixArrayInfiniGramLM.load(idx_dir)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    load_mb = peak / (1024.0 * 1024.0)
    assert load_mb < 64.0, f"mmap load heap too large: {load_mb:.3f} MB"

    try:
        # 1. Exact normalization & point-vs-vector consistency across all modes
        sample = he[0].text.encode("utf-8")[:600]
        for idx in (0, 1, 5, 25, 120, 350, 599):
            ctx = sample[max(0, idx - 64) : idx]
            b = sample[idx]
            for mode in ("full", "no_ctw", "no_infinigram", "sa_bma_only", "infinigram_only", "ctw_only"):
                vec = lm.predict_byte_probs(ctx, mode=mode)
                assert len(vec) == 256
                assert all(x > 0.0 and math.isfinite(x) for x in vec)
                assert abs(sum(vec) - 1.0) <= 1e-9, (mode, sum(vec))
                assert abs(vec[b] - lm.next_byte_prob(ctx, b, mode=mode)) <= 1e-12

        # 2. Exact byte chain-rule check: score(A, B + C) == score(A, B) + score(A + B, C)
        a = "During long-term field observations,"
        b_seg = " researchers documented how"
        c_seg = " river basin interacts closely."
        s_bc = lm.score_conditional_logp(a, b_seg + c_seg, mode="byte")
        s_b = lm.score_conditional_logp(a, b_seg, mode="byte")
        s_c = lm.score_conditional_logp(a + b_seg, c_seg, mode="byte")
        assert abs(s_bc - (s_b + s_c)) < 1e-9

        # 3. Plausible in-domain continuation scores strictly higher than gibberish
        good = lm.score_conditional_logp(
            "During long-term field observations,",
            "researchers documented how river basin interacts closely with watershed.",
        )
        bad = lm.score_conditional_logp(
            "During long-term field observations,",
            "zxqjv kplmn wqrst bdfgh ytrwq plmnb vcxza.",
        )
        assert good < 0.0 and bad < 0.0 and good > bad

        # 4. Word-token API & conditional PMI sanity
        lp_good = lm.next_token_logp(["river", "basin", "interacts", "closely"], "with")
        lp_bad = lm.next_token_logp(["river", "basin", "interacts", "closely"], "zxqjv_oov")
        assert lp_good <= 0.0 and lp_bad <= 0.0 and lp_good > lp_bad
        top3 = lm.predict_top_tokens(["river", "basin", "interacts", "closely"], top_k=3)
        assert len(top3) >= 1 and top3[0][0] == "with"
        assert math.isfinite(lm.conditional_pmi("During long-term field observations,", "researchers documented how river basin interacts."))
        assert lm.bits_per_byte(he[0].text[:400]) < 2.2
        lsm = lm.longest_suffix_match("During long-term field observations, researchers documented how")
        assert lsm["matched_depth_bytes"] >= 10 and lsm["matched_count"] >= 1
    finally:
        lm.close()


def test_s17_offline_smoke_end_to_end_beats_ppmc5_and_kn5(tmp_path: Path) -> None:
    summary = run_s17_evaluation(
        reports_dir=tmp_path,
        offline_smoke=True,
        max_eval_docs=12,
        max_bytes_per_eval_doc=600,
    )
    assert summary["all_gates_passed"] is True, summary["gates"]
    bm = summary["evaluation"]["byte_models"]
    s17_bpb = bm["s17_infinigram_ctw_mixture"]["bits_per_byte"]["mean"]
    ppmc5_bpb = bm["ppm_c_order5_byte"]["bits_per_byte"]["mean"]
    kn5_bpb = bm["interpolated_kn5_byte"]["bits_per_byte"]["mean"]
    assert s17_bpb <= 2.2
    assert s17_bpb < ppmc5_bpb
    assert s17_bpb < kn5_bpb
    assert summary["evaluation"]["paired_bpb_deltas"]["s17_minus_ppm_c_order5"]["ci95_high"] < 0.0
    assert summary["evaluation"]["paired_bpb_deltas"]["s17_minus_kn5"]["ci95_high"] < 0.0
    assert bm["s17_infinigram_ctw_mixture"]["next_byte_top1_acc"]["mean"] >= 0.40
    assert summary["latency_benchmark"]["score_conditional_logp_default"]["p95_ms"] <= 20.0
    assert summary["latency_benchmark"]["next_token_logp"]["p95_ms"] <= 20.0
    assert summary["memory_profile"]["mmap_load_tracemalloc_mb"] < 64.0
    assert summary["memory_profile"]["eval_peak_tracemalloc_mb"] < 256.0
    assert (tmp_path / "s17_summary.json").is_file()
    assert (tmp_path / "s17_research_report.md").is_file()
