"""Stage S26 Pytest Suite — `.cvm2` Merkle Pager, Wavelet `sr-index`, Infini-Gram CTW v2 & `H-MIH`.

All tests run 100% offline using pure Python 3.11+ stdlib ONLY.
"""
from __future__ import annotations

import math
from pathlib import Path
import random

from research.cvm_succinct_os_s26 import (
    CVM2ContainerWriter,
    CVMPager,
    HMIHIndex,
    InfinigramCTWv2LM,
    WaveletSRIndex,
    audit_s26_isolation,
    compile_cvm2_container,
    encode_phrase_dual_hv10240,
    hamming_dual10240,
    invert_polarity_fiber,
    pack_dual_fiber_10240,
    permute_fiber_hv,
    verify_dcrystal_integrity,
)
from research.cvm_succinct_os_s26.contracts import D_POL, D_SYN, D_UNIFIED, POL_BLOCKS, SYN_BLOCKS
from research.cvm_succinct_os_s26.evaluation.run_s26_eval import run_s26_evaluation
from research.cvm_succinct_os_s26.hmih_index import hv_pol3072_of, hv_syn7168_of
from research.suffix_lm_s17.corpora import generate_offline_smoke_corpus


def test_s26_ast_isolation_and_vault_integrity() -> None:
    audit = audit_s26_isolation()
    assert audit["passed"] is True, audit["violations"]
    assert audit["binary_files_in_pkg"] == []
    assert audit["scanned_py_files"] >= 8

    vault = verify_dcrystal_integrity()
    assert vault["exists"] is True
    assert vault["verified"] is True


def test_cvm2_merkle_verification_tamper_detection_and_clock_pro_eviction(tmp_path: Path) -> None:
    cvm_path = tmp_path / "merkle_test.cvm2"
    payload_a = bytes((i * 37) & 0xFF for i in range(4096 * 12 + 123))
    payload_b = bytes((i * 101 + 7) & 0xFF for i in range(4096 * 8 + 77))

    writer = CVM2ContainerWriter(cvm_path)
    writer.add_segment_bytes("seg_a", payload_a)
    writer.add_segment_bytes("seg_b", payload_b)
    fin = writer.finalize({"tag": "unit_test"})
    assert fin["merkle_protected_pages"] >= 22

    # Open with small 8-frame CLOCK-Pro pool to force heavy page evictions & ghost promotions
    with CVMPager(cvm_path, num_frames=8, verify_on_open=True) as pager:
        assert pager.merkle_verified is True
        assert pager.read_segment_full("seg_a") == payload_a
        assert pager.read_segment_full("seg_b") == payload_b

        rng = random.Random(26)
        for _ in range(120):
            off = rng.randrange(0, len(payload_a) - 300)
            ln = rng.randint(1, 300)
            assert pager.read_segment_paged("seg_a", off, ln) == payload_a[off : off + ln]
        st = pager.pool.stats()
        assert st["resident_pages"] <= 8
        assert st["evictions"] > 0

    # Flip 1 single bit inside payload on disk -> Merkle verification MUST reject!
    raw = bytearray(cvm_path.read_bytes())
    raw[4096 + 50] ^= 0x01
    tampered_path = tmp_path / "tampered.cvm2"
    tampered_path.write_bytes(bytes(raw))
    try:
        CVMPager(tampered_path, num_frames=8, verify_on_open=True)
        raise AssertionError("Expected ValueError on tampered .cvm2 container")
    except ValueError:
        pass


def test_wavelet_sr_index_exact_count_locate_and_next_byte_dist(tmp_path: Path) -> None:
    text = (
        "In Zurich, engineers verified succinct Wavelet sr-index containers → exact counts! "
        "The river basin and the alluvial floodplain persisted across seasonal snowmelt. "
        "Because the sun was rising over the watershed, the shadow moved across the grass. "
    ) * 45
    raw = text.encode("utf-8")
    cvm_path = tmp_path / "sr_test.cvm2"
    compile_cvm2_container([text], cvm_path, heavy_threshold=16, ctw_max_depth=8)

    with InfinigramCTWv2LM.load(cvm_path, num_frames=32, verify_merkle=True) as lm:
        rng = random.Random(2602)
        for _ in range(100):
            s = rng.randrange(0, len(raw) - 24)
            L = rng.randint(1, 20)
            pat = raw[s : s + L]
            naive = 0
            pos = 0
            while True:
                hit = raw.find(pat, pos)
                if hit == -1:
                    break
                naive += 1
                pos = hit + 1
            assert lm.count_pattern(pat) == naive
            assert lm.count_pattern(pat, cold_paged=True) == naive

        assert lm.count_pattern(b"NON_EXISTENT_S26_MARKER") == 0

        # Exact s=32 subsampled locate verification
        samples = lm.locate_samples("alluvial floodplain", k=12, right_context_bytes=16)
        assert len(samples) == 12
        for item in samples:
            off = item["corpus_byte_offset"]
            assert raw[off : off + len(b"alluvial floodplain")] == b"alluvial floodplain"
            nxt = raw[off + len(b"alluvial floodplain") : off + len(b"alluvial floodplain") + 16]
            assert nxt.decode("utf-8", errors="replace") == item["right_context_preview"]


def test_dual_fiber_algebra_isometry_polarity_and_hmih_recall(tmp_path: Path) -> None:
    # 1. Isometric non-commutative block-permutation group Pi_r invariants
    x = hv_syn7168_of("terminated_employment")
    y = hv_syn7168_of("got_fired")
    d_xy = (x ^ y).bit_count()
    px = permute_fiber_hv(x, "ARG0", n_blocks=SYN_BLOCKS)
    py = permute_fiber_hv(y, "ARG0", n_blocks=SYN_BLOCKS)
    assert (px ^ py).bit_count() == d_xy  # Exact Hamming isometry
    assert permute_fiber_hv(x ^ y, "ARG0", n_blocks=SYN_BLOCKS) == (px ^ py)  # XOR distributivity

    # Non-commutativity: Pi_ARG0(x) ^ Pi_ARG1(y) != Pi_ARG0(y) ^ Pi_ARG1(x)
    fwd = px ^ permute_fiber_hv(y, "ARG1", n_blocks=SYN_BLOCKS)
    rev = py ^ permute_fiber_hv(x, "ARG1", n_blocks=SYN_BLOCKS)
    assert abs((fwd ^ rev).bit_count() - (D_SYN // 2)) < 350

    # Polarity involution preserves H_syn (d_syn == 0) and flips H_pol (d_pol == 3072)
    hv_pos = encode_phrase_dual_hv10240(["got", "hired"], right_context=["celebrated"], negated=False)
    hv_neg = invert_polarity_fiber(hv_pos)
    d_tot, d_syn, d_pol = hamming_dual10240(hv_pos, hv_neg)
    assert d_syn == 0 and d_pol == D_POL and d_tot == D_POL

    # 2. H-MIH 3-stage recall >= 99% at mu = 0.15 + .cvm2 Seg3/Seg4 roundtrip
    rng = random.Random(2605)
    m = 2048
    hvs = [rng.getrandbits(D_UNIFIED) for _ in range(m)]
    hmih = HMIHIndex.build_from_hypervectors(hvs, num_tables=56)

    n_flips = int(round(0.15 * D_UNIFIED))
    hits = 0
    trials = 100
    for _ in range(trials):
        tpid = rng.randrange(m)
        mask = 0
        for bp in rng.sample(range(D_UNIFIED), n_flips):
            mask |= 1 << bp
        qhv = hvs[tpid] ^ mask
        res = hmih.query_knn(qhv, k=1, max_hamming=2250)
        if res and res[0].phrase_id == tpid:
            hits += 1
    assert hits / float(trials) >= 0.99, f"H-MIH recall below 99%: {hits}/{trials}"

    # Verify .cvm2 serialization & CVMPager paged verification parity
    cvm_path = tmp_path / "hmih_only.cvm2"
    s3, s4 = hmih.to_cvm2_segments()
    w = CVM2ContainerWriter(cvm_path)
    w.add_segment_bytes("seg3_hv_store", s3)
    w.add_segment_bytes("seg4_hmih_index", s4)
    w.finalize()
    with CVMPager(cvm_path, num_frames=16, verify_on_open=True) as pager:
        hmih_loaded = HMIHIndex.from_cvm2_pager(pager, preload_hv_store=False)
        tpid = 42
        mask = 0
        for bp in rng.sample(range(D_UNIFIED), 512):
            mask |= 1 << bp
        qhv = hvs[tpid] ^ mask
        res_p = hmih_loaded.query_knn(qhv, k=1, max_hamming=2048, force_paged_verify=True)
        assert res_p and res_p[0].phrase_id == tpid and res_p[0].hamming_total == 512


def test_infinigram_ctw_v2_normalization_chain_rule_and_pmi_api(tmp_path: Path) -> None:
    tr, _va, he = generate_offline_smoke_corpus()
    cvm_path = tmp_path / "lm_api.cvm2"
    compile_cvm2_container(tr[:24], cvm_path, heavy_threshold=24, ctw_max_depth=8)

    with InfinigramCTWv2LM.load(cvm_path, num_frames=64, verify_merkle=True) as lm:
        sample = he[0].text.encode("utf-8")[:500]
        for idx in (0, 1, 8, 42, 180, 499):
            ctx = sample[:idx]
            b = sample[idx]
            for mode in ("s26_full", "no_bwt_kn_diversity", "no_deeper_ctw", "no_word_lex", "no_doc_cache"):
                vec = lm.predict_byte_probs(ctx, mode=mode)
                assert len(vec) == 256
                assert all(x > 0.0 and math.isfinite(x) for x in vec)
                assert abs(sum(vec) - 1.0) <= 1e-9
                assert abs(vec[b] - lm.next_byte_prob(ctx, b, mode=mode)) <= 1e-12

        # Exact byte chain rule: score(B + C | A) == score(B | A) + score(C | A + B)
        a = "During long-term field observations,"
        b_seg = " researchers documented how"
        c_seg = " river basin interacts closely."
        s_bc = lm.score_conditional_logp(b_seg + c_seg, a, mode="byte")
        s_b = lm.score_conditional_logp(b_seg, a, mode="byte")
        s_c = lm.score_conditional_logp(c_seg, a + b_seg, mode="byte")
        assert abs(s_bc - (s_b + s_c)) < 1e-9

        # Conditional plausibility & contrastive PMI for S27/S31
        good = lm.score_conditional_logp(
            "researchers documented how river basin interacts closely with watershed.",
            "During long-term field observations,",
            mode="token",
        )
        bad = lm.score_conditional_logp(
            "zxqjv kplmn wqrst bdfgh ytrwq plmnb vcxza.",
            "During long-term field observations,",
            mode="token",
        )
        assert good < 0.0 and bad < 0.0 and good > bad
        pmi = lm.score_contrastive_pmi(
            "During long-term field observations,",
            "researchers documented how river basin interacts closely.",
        )
        assert math.isfinite(pmi)
        assert lm.score_bpb(he[0].text[:400]) < 1.48


def test_s26_offline_smoke_end_to_end(tmp_path: Path) -> None:
    summary = run_s26_evaluation(
        reports_dir=tmp_path,
        offline_smoke=True,
        max_eval_docs=10,
        max_bytes_per_eval_doc=500,
    )
    assert summary["isolation_audit"]["passed"] is True
    assert summary["vault_integrity"]["verified"] is True
    assert summary["leakage_audit"]["zero_leakage_verified"] is True
    assert summary["normalization_audit"]["verified"] is True
    assert summary["stress_test_g4"]["cvm_merkle_verified"] is True
    assert summary["gates"]["G1_heldout_bpb_target"] is True, summary["gates"]
    assert summary["gates"]["G2_sr_index_query_latency"] is True, summary["gates"]
    assert summary["gates"]["G3_hmih_latency_and_recall"] is True, summary["gates"]
    assert summary["gates"]["G4_zero_monotonic_rss_drift"] is True, summary["gates"]
    assert (tmp_path / "s26_summary.json").is_file()
    assert (tmp_path / "s26_research_report.md").is_file()
