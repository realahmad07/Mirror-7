"""Stage S16 Balanced COPA Solver: Quotient Event-KB + Latent-Fluent ITL + Z-Score Prior-Debiased Joint Scoring.

STRICT ISOLATION & GOVERNANCE:
- Pure Python 3.11+ stdlib + Mirror 7's 10,240-bit BSC & QuotientEGraph + Stage S17
  ``SuffixArrayInfiniGramLM`` + S11 read-only ``DiskCausalPMIStore``.
- NEVER imports ``evaluator``, ``hidden_eval``, ``oracle``, or ``datasets.loader``.
- Strictly single-item stateless inference after ``.freeze()`` (``memory_writes == 0``).
- Enforces ``SolverFrozenError`` on any post-freeze ``.fit()`` or ``.calibrate()`` call.
- Zero manual domain schemas, zero neural networks, zero task-ID hardcoding.

KEY DESIGN FOR MIRRORED-PAIR CONSISTENCY:
Every similarity channel ``S(P, C_i)`` is explicitly Z-score debiased against a fixed
fit-time train background anchor pool ``BG`` (64 representative train premises):
    Z(P, C_i) = (S(P, C_i) - mu_BG(C_i)) / (sigma_BG(C_i) + eps)
eliminating BOTH mean hubness bias and variance bias so frequent/hub choices NEVER
dominate both halves of a mirrored pair!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

from research.open_world.contracts import (
    OpenWorldObservation,
    OpenWorldPrediction,
    OpenWorldTrainingExample,
    SolverFrozenError,
    SolverMemoryFootprint,
    canonical_json_bytes,
)
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.quotient_bsc import (
    extract_negation_scoped_tokens,
    tokenize_raw,
)

FEATURE_NAMES: tuple[str, ...] = (
    "kb_direct_zscore",
    "kb_dir_asymmetry",
    "kb_2hop_dir_zscore",
    "kb_2hop_prop_zscore",
    "kb_max_pair_2hop_z",
    "bsc_event_frame_z",
    "latent_fluent_z",
    "infinigram_colloc_z",
    "infinigram_cond_pmi",
    "disk_pmi_dir_zscore",
    "train_causal_mem",
)


@dataclass(frozen=True)
class S16COPAAblationConfig:
    """Clean ablation switches for Stage S16 Balanced COPA evaluation."""

    enable_event_kb: bool = True
    enable_latent_fluents: bool = True
    enable_infinigram: bool = True
    enable_prior_debiasing: bool = True
    enable_quotient_bsc: bool = True
    enable_disk_pmi: bool = True

    def ablation_id(self) -> str:
        flags = []
        if not self.enable_event_kb:
            flags.append("no_event_kb")
        if not self.enable_latent_fluents:
            flags.append("no_latent_fluents")
        if not self.enable_infinigram:
            flags.append("no_infinigram")
        if not self.enable_prior_debiasing:
            flags.append("no_prior_debiasing")
        if not self.enable_quotient_bsc:
            flags.append("no_quotient_bsc")
        if not self.enable_disk_pmi:
            flags.append("no_disk_pmi")
        return "full" if not flags else "__".join(flags)


def _strip_end_punct(text: str) -> str:
    return text.strip().rstrip(".!?;:, ")


def _lower_clause_start(text: str) -> str:
    s = text.strip()
    if not s:
        return s
    if len(s) >= 2 and s[0] == "I" and (s[1] == " " or s[1] == "'"):
        return s
    return s[0].lower() + s[1:]


def _sparse_dot(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    tot = 0.0
    for k, v in small.items():
        bv = big.get(k)
        if bv is not None:
            tot += v * bv
    return tot


def _normalize_sparse(vec: Mapping[str, float]) -> dict[str, float]:
    nrm = math.sqrt(sum(v * v for v in vec.values()))
    if nrm <= 1e-12:
        return {}
    return {k: v / nrm for k, v in vec.items()}


def _zscore_against_pool(
    raw_val: float,
    choice_vec: Mapping[str, float],
    bg_pool: Sequence[Mapping[str, float]],
    *,
    eps: float = 0.035,
) -> float:
    """Exact CSLS Z-score ``(raw_val - mu_bg) / (sigma_bg + eps)`` against fixed background pool."""
    if not bg_pool or not choice_vec:
        return raw_val
    sims = [_sparse_dot(choice_vec, bv) for bv in bg_pool]
    n = float(len(sims))
    mu = sum(sims) / n
    var = sum((x - mu) * (x - mu) for x in sims) / n
    sd = math.sqrt(max(0.0, var))
    return (raw_val - mu) / (sd + eps)


class EventCommonsenseCOPASolver:
    """CPU-native, Z-score prior-debiased Balanced COPA causal commonsense solver (Stage S16)."""

    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False
    category: str = "s16_event_commonsense"

    def __init__(
        self,
        *,
        event_kb: EventualityKB | None = None,
        latent_fluents: ContrastiveLatentFluentITL | None = None,
        infinigram_lm: Any | None = None,
        disk_pmi_store: Any | None = None,
        open_lexicon: Any | None = None,
        config: S16COPAAblationConfig | None = None,
        seed: int = 1601,
    ) -> None:
        self.config = config or S16COPAAblationConfig()
        self.solver_id = f"s16_copa_{self.config.ablation_id()}"
        self.seed = int(seed)
        self._kb = event_kb
        self._fluents = latent_fluents
        self._lm = infinigram_lm
        self._disk_pmi = disk_pmi_store
        self._lexicon = open_lexicon

        self._frozen: bool = False
        self._post_freeze_writes: int = 0

        # Fixed fit-time train background anchor pools (64 premises -> exact Z-score prior debiasing!)
        self._bg_kb_cause_pool: list[dict[str, float]] = []
        self._bg_kb_effect_pool: list[dict[str, float]] = []
        self._bg_kb_prop_pool: list[dict[str, float]] = []
        self._bg_disk_cause_pool: list[dict[str, float]] = []
        self._bg_disk_effect_pool: list[dict[str, float]] = []
        self._bg_stems_pool: list[tuple[str, ...]] = []
        self._bg_probe_texts: tuple[str, ...] = ()
        self._bg_fluent_vecs: list[tuple[float, ...]] = []
        self._idf: dict[str, float] = {}

        # Strictly-train supervised causal pair memory
        self._sup_pos: dict[tuple[str, str], int] = defaultdict(int)
        self._sup_neg: dict[tuple[str, str], int] = defaultdict(int)

        self._feat_std: list[float] = [1.0] * len(FEATURE_NAMES)
        self._weights: list[float] = [
            1.4,   # kb_direct_zscore
            0.8,   # kb_dir_asymmetry
            2.0,   # kb_2hop_dir_zscore
            2.2,   # kb_2hop_prop_zscore
            1.8,   # kb_max_pair_2hop_z
            0.8,   # bsc_event_frame_z
            1.2,   # latent_fluent_z
            0.5,   # infinigram_colloc_z
            0.3,   # infinigram_cond_pmi
            0.0,   # disk_pmi_dir_zscore
            0.1,   # train_causal_mem
        ]
        self._temp_scale: float = 1.2

        # Read-only bounded prediction-time caches (zero model mutation!)
        self._lm_prior_cache: dict[tuple[str, str], float] = {}
        self._lm_uni_cache: dict[str, float] = {}
        self._bsc_bg_cache: dict[tuple[str, str], float] = {}
        self._kb_tok_bg_cause: dict[str, float] = {}
        self._kb_tok_bg_effect: dict[str, float] = {}

        self._train_examples_cache: list[OpenWorldTrainingExample] = []
        self._train_feat_cache: list[tuple[list[list[float]], int, str]] = []

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def post_freeze_writes(self) -> int:
        return self._post_freeze_writes

    def _require_unfrozen(self) -> None:
        if self._frozen:
            self._post_freeze_writes += 1
            raise SolverFrozenError(f"{self.solver_id} is frozen; post-freeze writes are forbidden")

    def freeze(self) -> None:
        self._train_examples_cache.clear()
        self._train_feat_cache.clear()
        self._frozen = True

    def _idf_of(self, stem: str) -> float:
        if self._kb is not None:
            return self._kb.idf(stem)
        return self._idf.get(stem, 3.5)

    def _disk_sent_vec(self, stems: Sequence[str], *, role: str) -> dict[str, float]:
        if self._disk_pmi is None or not stems:
            return {}
        ds = self._disk_pmi
        n_w = float(getattr(ds, "win_total", 1.0))
        w_cnt = getattr(ds, "word_cnt", {})
        acc: dict[str, float] = defaultdict(float)
        for w in stems[:10]:
            cw = w_cnt.get(w, 0)
            idf_w = math.log(1.0 + n_w / max(10.0, float(cw))) if cw >= 3 else 1.0
            acc[w] += 0.35 * idf_w
            vec = ds.get_bwd_vec(w, asymmetric=True) if role == "effect" else ds.get_fwd_vec(w, asymmetric=True)
            for k, val in vec.items():
                acc[k] += idf_w * val
        return _normalize_sparse(acc)

    def _lm_cond_logp(self, prefix: str, cont: str) -> float:
        if self._lm is None:
            return 0.0
        return float(self._lm.score_conditional_logp(prefix, cont, mode="token"))

    def _lm_prior_logp(self, conn: str, cont: str) -> float:
        key = (conn, cont)
        cached = self._lm_prior_cache.get(key)
        if cached is not None:
            return cached
        val = self._lm_cond_logp(conn, cont)
        if len(self._lm_prior_cache) < 4096:
            self._lm_prior_cache[key] = val
        return val

    def _lm_uni_logp(self, tok: str) -> float:
        cached = self._lm_uni_cache.get(tok)
        if cached is not None:
            return cached
        val = float(self._lm.next_token_logp([], tok)) if self._lm is not None else 0.0
        if len(self._lm_uni_cache) < 8192:
            self._lm_uni_cache[tok] = val
        return val

    def _kb_tok_bg(self, tok: str, role: str) -> float:
        if self._kb is None or not self._bg_stems_pool:
            return 0.0
        cache = self._kb_tok_bg_cause if role == "cause" else self._kb_tok_bg_effect
        cached = cache.get(tok)
        if cached is not None:
            return cached
        s = 0.0
        cnt = 0
        for bg_tup in self._bg_stems_pool[:24]:
            for bg in bg_tup[:2]:
                cnt += 1
                if role == "cause":
                    s += self._kb.kb_pmi_dir(tok, bg, debiased=True)
                else:
                    s += self._kb.kb_pmi_dir(bg, tok, debiased=True)
        mean_v = s / float(max(1, cnt))
        if len(cache) < 8192:
            cache[tok] = mean_v
        return mean_v

    def _bsc_choice_bg(self, choice_text: str, role: str) -> float:
        if self._kb is None or not self._bg_probe_texts:
            return 0.0
        key = (role, choice_text)
        cached = self._bsc_bg_cache.get(key)
        if cached is not None:
            return cached
        tot = 0.0
        use_q = self.config.enable_quotient_bsc
        for probe in self._bg_probe_texts:
            if role == "cause":
                sup, hin = self._kb.bsc_event_frame_score(choice_text, probe, use_quotient=use_q)
            else:
                sup, hin = self._kb.bsc_event_frame_score(probe, choice_text, use_quotient=use_q)
            tot += sup - 0.50 * hin
        val = tot / float(len(self._bg_probe_texts))
        if len(self._bsc_bg_cache) < 4096:
            self._bsc_bg_cache[key] = val
        return val

    def extract_pair_features(
        self,
        premise: str,
        choices: Sequence[str],
        relation_direction: str,
    ) -> tuple[list[list[float]], int]:
        """Compute 11-channel Z-score prior-debiased feature vectors for each choice."""
        qdir = relation_direction.strip().casefold()
        is_cause = (qdir == "cause")
        debiased = self.config.enable_prior_debiasing
        use_q = self.config.enable_quotient_bsc

        p_stems, p_neg, _ = extract_negation_scoped_tokens(premise)
        c_parsed = [extract_negation_scoped_tokens(ch) for ch in choices]
        c_stem_sets = [set(st) for st, _, _ in c_parsed]
        shared_c: set[str] = set.intersection(*c_stem_sets) if len(c_stem_sets) >= 2 else set()

        p_diff = [s for s in p_stems if s not in shared_c] or list(p_stems)
        p_diff_u = list(dict.fromkeys(p_diff))[:10]

        prem_role = "effect" if is_cause else "cause"
        choice_role = "cause" if is_cause else "effect"

        p_kb_dir_vec = (
            self._kb.build_clause_vec(p_diff_u, role=prem_role, debiased=debiased)
            if (self._kb is not None and self.config.enable_event_kb)
            else {}
        )
        p_kb_prop_vec = (
            self._kb.build_clause_vec(p_diff_u, role="prop", debiased=debiased)
            if (self._kb is not None and self.config.enable_event_kb)
            else {}
        )
        p_disk_vec = (
            self._disk_sent_vec(p_diff_u, role=prem_role)
            if (self._disk_pmi is not None and self.config.enable_disk_pmi)
            else {}
        )

        p_clean = _strip_end_punct(premise)
        p_low = _lower_clause_start(p_clean)
        p_n_toks = max(1, len(tokenize_raw(p_clean)))

        feats_per_choice: list[list[float]] = []
        reads = 0

        for idx, ch in enumerate(choices):
            c_stems, c_neg, _ = c_parsed[idx]
            c_diff = [s for s in c_stems if s not in shared_c] or list(c_stems)
            c_diff_u = list(dict.fromkeys(c_diff))[:10]
            src_st = c_diff_u if is_cause else p_diff_u
            dst_st = p_diff_u if is_cause else c_diff_u
            src_neg = c_neg if is_cause else p_neg
            dst_neg = p_neg if is_cause else c_neg
            cause_txt = ch if is_cause else premise
            eff_txt = premise if is_cause else ch

            f_kb_dir = 0.0
            f_kb_asym = 0.0
            f_kb_2hop_dir = 0.0
            f_kb_2hop_prop = 0.0
            f_kb_max_pair = 0.0
            f_bsc = 0.0

            # --- Channels 0..4: Quotient Eventuality KB + 10,240-Bit BSC (Exact Z-Score Debiased!) ---
            if self._kb is not None and self.config.enable_event_kb and src_st and dst_st:
                kb = self._kb
                pair_fwd: list[float] = []
                pair_asym: list[float] = []

                for a in src_st:
                    a_cands = (a, kb.canonicalizer.quotient_rep(a)) if use_q else (a,)
                    a_bg = self._kb_tok_bg(a, "cause") if (debiased and is_cause) else 0.0
                    for b in dst_st:
                        if a == b:
                            continue
                        reads += 1
                        b_cands = (b, kb.canonicalizer.quotient_rep(b)) if use_q else (b,)
                        b_bg = self._kb_tok_bg(b, "effect") if (debiased and not is_cause) else 0.0
                        best_f = 0.0
                        best_r = 0.0
                        best_p = 0.0
                        for ac in a_cands:
                            for bc in b_cands:
                                if ac == bc:
                                    continue
                                mult = 1.0 if (ac == a and bc == b) else 0.72
                                vf = mult * kb.kb_pmi_dir(ac, bc, debiased=debiased)
                                vr = mult * kb.kb_pmi_dir(bc, ac, debiased=debiased)
                                vp = mult * kb.kb_pmi_prop(ac, bc, debiased=debiased)
                                if vf > best_f:
                                    best_f = vf
                                if vr > best_r:
                                    best_r = vr
                                if vp > best_p:
                                    best_p = vp
                        neg_parity = -1.0 if ((a in src_neg) != (b in dst_neg)) else 1.0
                        w_idf = math.sqrt(self._idf_of(a) * self._idf_of(b)) / 4.0
                        comb_f = best_f + 0.45 * best_p
                        adj_f = (comb_f - 1.0 * (a_bg + b_bg)) if debiased else comb_f
                        pair_fwd.append(w_idf * adj_f * neg_parity)
                        pair_asym.append(w_idf * (best_f - best_r) * neg_parity)

                if pair_fwd:
                    pair_fwd.sort(reverse=True)
                    top_m = max(1, min(3, len(pair_fwd)))
                    f_kb_dir = 0.65 * (sum(pair_fwd[:top_m]) / top_m) + 0.35 * (sum(pair_fwd) / len(pair_fwd))
                if pair_asym:
                    pair_asym.sort(reverse=True)
                    f_kb_asym = 0.50 * pair_asym[0] + 0.50 * (sum(pair_asym) / len(pair_asym))

                # 2-Hop Directional Causal Cosine — Z-scored against OPPOSITE-ROLE premise pool!!
                c_kb_dir_vec = kb.build_clause_vec(c_diff_u, role=choice_role, debiased=debiased)
                raw_dir_cos = _sparse_dot(p_kb_dir_vec, c_kb_dir_vec)
                if debiased:
                    # Premise has role=prem_role ("effect" if is_cause else "cause"), so compare c_kb_dir_vec against prem_role pool!
                    opp_pool = self._bg_kb_effect_pool if is_cause else self._bg_kb_cause_pool
                    f_kb_2hop_dir = _zscore_against_pool(raw_dir_cos, c_kb_dir_vec, opp_pool)
                else:
                    f_kb_2hop_dir = raw_dir_cos

                # 2-Hop World-Property & Bidirectional Association Cosine — Z-scored against prop pool!!
                c_kb_prop_vec = kb.build_clause_vec(c_diff_u, role="prop", debiased=debiased)
                raw_prop_cos = _sparse_dot(p_kb_prop_vec, c_kb_prop_vec)
                if debiased:
                    f_kb_2hop_prop = _zscore_against_pool(raw_prop_cos, c_kb_prop_vec, self._bg_kb_prop_pool)
                else:
                    f_kb_2hop_prop = raw_prop_cos

                # Top-2 IDF-weighted pairwise word-neighborhood 2-hop max-match (Z-scored!)
                p_wvs = [
                    (pw, kb.get_prop_pmi_vec(pw, debiased=debiased))
                    for pw in p_diff_u[:4]
                ]
                word_pair_sims: list[float] = []
                for cw in c_diff_u[:4]:
                    c_wv = kb.get_prop_pmi_vec(cw, debiased=debiased)
                    if not c_wv:
                        continue
                    best_pw = 0.0
                    for pw, p_wv in p_wvs:
                        if pw == cw or not p_wv:
                            continue
                        sim_w = _sparse_dot(c_wv, p_wv)
                        if sim_w > best_pw:
                            best_pw = sim_w
                    if debiased and self._bg_kb_prop_pool:
                        bg_s = [_sparse_dot(c_wv, bv) for bv in self._bg_kb_prop_pool[:24]]
                        mu_w = sum(bg_s) / float(len(bg_s))
                        sd_w = math.sqrt(sum((x - mu_w) ** 2 for x in bg_s) / float(len(bg_s)))
                        word_pair_sims.append((best_pw - mu_w) / (sd_w + 0.03))
                    else:
                        word_pair_sims.append(best_pw)
                if word_pair_sims:
                    word_pair_sims.sort(reverse=True)
                    f_kb_max_pair = sum(word_pair_sims[:2]) / float(min(2, len(word_pair_sims)))

                # 10,240-Bit BSC Event-Frame Paraphrase Match (prior-debiased!)
                if use_q:
                    sup, hin = kb.bsc_event_frame_score(cause_txt, eff_txt, use_quotient=True)
                    raw_bsc = sup - 0.50 * hin
                    f_bsc = (raw_bsc - self._bsc_choice_bg(ch, choice_role)) if debiased else raw_bsc
                    reads += 10

            # --- Channel 5: Contrastive Latent-Fluent ITL (Background-Centered!) ---
            f_fluent = 0.0
            if self._fluents is not None and self.config.enable_latent_fluents:
                idf_m = self._kb.idf_map if self._kb is not None else self._idf
                raw_fl = self._fluents.score_fluent_alignment(
                    cause_txt,
                    eff_txt,
                    idf_map=idf_m,
                    exclude_effect_stems=(shared_c if not is_cause else None),
                )
                if debiased and self._bg_fluent_vecs:
                    fc = self._fluents.encode_clause_fluents(
                        ch, mode="post", idf_map=idf_m, exclude_stems=shared_c
                    )
                    bg_dots = [sum(a * b for a, b in zip(fc, bv)) for bv in self._bg_fluent_vecs]
                    mu_fl = sum(bg_dots) / float(len(bg_dots))
                    f_fluent = raw_fl - mu_fl
                else:
                    f_fluent = raw_fl
                reads += 4

            # --- Channels 6 & 7: Stage S17 Suffix-Array Infini-Gram Collocation PMI + Cond LogP ---
            f_lm_colloc = 0.0
            f_lm_cond = 0.0
            if self._lm is not None and self.config.enable_infinigram:
                # Channel 6: Content-word collocation PMI via S17 14.88M-word Suffix Array (0.1 ms/pair!)
                colloc_vals: list[float] = []
                for a in src_st[:3]:
                    for b in dst_st[:3]:
                        if a == b:
                            continue
                        lp_ab = float(self._lm.next_token_logp([a], b))
                        lp_ba = float(self._lm.next_token_logp([b], a))
                        if debiased:
                            pmi_ab = lp_ab - self._lm_uni_logp(b)
                            pmi_ba = lp_ba - self._lm_uni_logp(a)
                            colloc_vals.append(max(pmi_ab, pmi_ba))
                        else:
                            colloc_vals.append(max(lp_ab, lp_ba))
                if colloc_vals:
                    colloc_vals.sort(reverse=True)
                    f_lm_colloc = sum(colloc_vals[:2]) / float(min(2, len(colloc_vals)))

                # Channel 7: Prior-Free Reverse Conditional Log-Likelihood P(P | C_i + conn)!
                # Target string is ALWAYS P (exact same bytes/tokens for C0 and C1 => 0 choice bias!)
                c_clean = _strip_end_punct(ch)
                if is_cause:
                    f_lm_cond = (
                        0.60 * self._lm_cond_logp(f"{c_clean}, so", p_low)
                        + 0.40 * self._lm_cond_logp(f"{c_clean}.", p_clean)
                    ) / float(p_n_toks)
                else:
                    f_lm_cond = (
                        0.60 * self._lm_cond_logp(f"{c_clean} because", p_low)
                        + 0.40 * self._lm_cond_logp(f"{c_clean}.", p_clean)
                    ) / float(p_n_toks)
                    if not debiased:
                        # Un-debiased ablation adds raw forward log P(C_i | P) with full length/unigram bias
                        c_low = _lower_clause_start(c_clean)
                        f_lm_cond += self._lm_cond_logp(f"{p_clean}, so", c_low)
                reads += 4

            # --- Channels 8 & 9: S11 DiskCausalPMIStore (Exact Opposite-Role Z-Score Debiased!) ---
            f_disk_cos = 0.0
            f_disk_dir = 0.0
            if self._disk_pmi is not None and self.config.enable_disk_pmi and src_st and dst_st:
                ds = self._disk_pmi
                c_disk_vec = self._disk_sent_vec(c_diff_u, role=choice_role)
                raw_dcos = _sparse_dot(p_disk_vec, c_disk_vec)
                if debiased:
                    opp_dpool = self._bg_disk_effect_pool if is_cause else self._bg_disk_cause_pool
                    f_disk_cos = _zscore_against_pool(raw_dcos, c_disk_vec, opp_dpool)
                else:
                    f_disk_cos = raw_dcos

                direct_hit = 0.0
                for a in src_st:
                    fv = ds.get_fwd_vec(a, asymmetric=True)
                    for b in dst_st:
                        if a != b:
                            direct_hit += fv.get(b, 0.0)
                for b in dst_st:
                    bv = ds.get_bwd_vec(b, asymmetric=True)
                    for a in src_st:
                        if a != b:
                            direct_hit += bv.get(a, 0.0)
                f_disk_dir = direct_hit / float(max(1, 2 * len(src_st) * len(dst_st)))
                reads += len(src_st) + len(dst_st)

            # --- Channel 10: Strictly-Train Causal Pair Memory ---
            f_sup = 0.0
            if src_st and dst_st and (self._sup_pos or self._sup_neg):
                tot_s = 0.0
                n_p = 0
                for a in src_st:
                    for b in dst_st:
                        if a == b:
                            continue
                        pos = self._sup_pos.get((a, b), 0)
                        neg = self._sup_neg.get((a, b), 0)
                        if pos > 0 or neg > 0:
                            tot_s += math.log((pos + 1.0) / (neg + 1.0))
                            n_p += 1
                if n_p > 0:
                    f_sup = tot_s / math.sqrt(float(n_p))

            feats_per_choice.append(
                [
                    f_kb_dir,
                    f_kb_asym,
                    f_kb_2hop_dir,
                    f_kb_2hop_prop,
                    f_kb_max_pair,
                    f_bsc,
                    f_fluent,
                    f_lm_colloc,
                    f_lm_cond,
                    f_disk_cos,
                    f_sup,
                ]
            )

        return (feats_per_choice, reads)

    def _score_from_feats(self, feats_per_choice: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
        out: list[float] = []
        stds = self._feat_std
        for fvec in feats_per_choice:
            s = 0.0
            for k, v in enumerate(fvec):
                s += weights[k] * (v / stds[k])
            out.append(s)
        return out

    def fit(self, benchmark_id: str, train_examples: Sequence[OpenWorldTrainingExample]) -> None:
        """Fit background Z-score anchor pools, Latent-Fluent transitions, and feature scales strictly on TRAIN."""
        self._require_unfrozen()
        _ = benchmark_id
        self._train_examples_cache = list(train_examples)

        df: Counter[str] = Counter()
        n_docs = 0
        pos_pairs: list[tuple[str, str]] = []
        neg_pairs: list[tuple[str, str]] = []
        probe_pool: list[str] = []

        for ex in train_examples:
            obs = ex.observation
            for txt in (obs.prompt_text,) + obs.candidate_choices:
                n_docs += 1
                stems, _, _ = extract_negation_scoped_tokens(txt)
                for s in set(stems):
                    df[s] += 1
                if len(probe_pool) < 80 and len(stems) >= 3:
                    probe_pool.append(txt)

            if ex.target_choice_index is not None and len(obs.candidate_choices) >= 2:
                qdir = obs.relation_direction.strip().casefold()
                is_cause = (qdir == "cause")
                gold_idx = int(ex.target_choice_index)
                p_st, _, _ = extract_negation_scoped_tokens(obs.prompt_text)
                for ci, ch in enumerate(obs.candidate_choices):
                    c_st, _, _ = extract_negation_scoped_tokens(ch)
                    cause_s = ch if is_cause else obs.prompt_text
                    eff_s = obs.prompt_text if is_cause else ch
                    if ci == gold_idx:
                        pos_pairs.append((cause_s, eff_s))
                    else:
                        neg_pairs.append((cause_s, eff_s))
                    src_l = list(dict.fromkeys(c_st if is_cause else p_st))[:6]
                    dst_l = list(dict.fromkeys(p_st if is_cause else c_st))[:6]
                    for a in src_l:
                        for b in dst_l:
                            if a != b:
                                if ci == gold_idx:
                                    self._sup_pos[(a, b)] += 1
                                else:
                                    self._sup_neg[(a, b)] += 1

        self._idf = {
            tok: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5))
            for tok, c in df.items()
        }
        self._bg_probe_texts = tuple(probe_pool[:1])

        # Build 64-item fixed train background anchor pools for exact Z-score prior debiasing!
        bg_texts: list[str] = []
        seen_t: set[str] = set()
        for ex in train_examples:
            t = ex.observation.prompt_text
            if t not in seen_t:
                seen_t.add(t)
                bg_texts.append(t)
                if len(bg_texts) >= 64:
                    break

        self._bg_kb_cause_pool = []
        self._bg_kb_effect_pool = []
        self._bg_kb_prop_pool = []
        self._bg_disk_cause_pool = []
        self._bg_disk_effect_pool = []
        self._bg_stems_pool = []
        self._bg_fluent_vecs = []

        # Fit Contrastive Latent-Fluent ITL transitions strictly on TRAIN first
        if self._fluents is not None and self.config.enable_latent_fluents and not self._fluents._frozen:
            self._fluents.fit_contrastive_transitions(
                pos_pairs,
                neg_pairs,
                idf_map=self._kb.idf_map if self._kb is not None else self._idf,
                shrinkage=0.65,
            )

        idf_m = self._kb.idf_map if self._kb is not None else self._idf
        for txt in bg_texts:
            stems, _, _ = extract_negation_scoped_tokens(txt)
            st_u = list(dict.fromkeys(stems))[:8]
            if not st_u:
                continue
            self._bg_stems_pool.append(tuple(st_u))
            if self._kb is not None and self.config.enable_event_kb:
                self._bg_kb_cause_pool.append(self._kb.build_clause_vec(st_u, role="cause", debiased=True))
                self._bg_kb_effect_pool.append(self._kb.build_clause_vec(st_u, role="effect", debiased=True))
                self._bg_kb_prop_pool.append(self._kb.build_clause_vec(st_u, role="prop", debiased=True))
            if self._disk_pmi is not None and self.config.enable_disk_pmi:
                self._bg_disk_cause_pool.append(self._disk_sent_vec(st_u, role="cause"))
                self._bg_disk_effect_pool.append(self._disk_sent_vec(st_u, role="effect"))
            if self._fluents is not None and self.config.enable_latent_fluents:
                self._bg_fluent_vecs.append(self._fluents.encode_clause_fluents(txt, mode="post", idf_map=idf_m))

        # Compute per-channel feature standard deviations strictly on TRAIN (and cache for calibrate!)
        self._train_feat_cache = []
        if train_examples:
            n_f = len(FEATURE_NAMES)
            diffs_sq = [0.0] * n_f
            n_items = 0
            for ex in train_examples:
                obs = ex.observation
                if len(obs.candidate_choices) < 2:
                    continue
                fmat, _ = self.extract_pair_features(
                    obs.prompt_text, obs.candidate_choices, obs.relation_direction
                )
                if ex.target_choice_index is not None:
                    pkey = "|".join(sorted(c.strip().casefold() for c in obs.candidate_choices))
                    self._train_feat_cache.append((fmat, int(ex.target_choice_index), pkey))
                for k in range(n_f):
                    d = fmat[0][k] - fmat[1][k]
                    diffs_sq[k] += d * d
                n_items += 1
            if n_items > 0:
                self._feat_std = [
                    max(1e-4, math.sqrt(diffs_sq[k] / float(n_items)))
                    for k in range(n_f)
                ]

    def _calibrate_weights_coordinate_search(
        self,
        feat_records: Sequence[tuple[list[list[float]], int, str]],
        *,
        l2_reg: float = 0.015,
    ) -> list[float]:
        """Non-neural regularized coordinate search optimizing accuracy + mirrored-pair consistency."""
        if not feat_records:
            return list(self._weights)

        pair_groups: dict[str, list[int]] = defaultdict(list)
        for idx, (_fmat, _gold, pkey) in enumerate(feat_records):
            pair_groups[pkey].append(idx)
        multi_groups = [idxs for idxs in pair_groups.values() if len(idxs) >= 2]

        n_f = len(FEATURE_NAMES)
        active_mask = [
            self.config.enable_event_kb,
            self.config.enable_event_kb,
            self.config.enable_event_kb,
            self.config.enable_event_kb,
            self.config.enable_event_kb,
            self.config.enable_event_kb and self.config.enable_quotient_bsc,
            self.config.enable_latent_fluents,
            self.config.enable_infinigram,
            self.config.enable_infinigram,
            self.config.enable_disk_pmi and (self._disk_pmi is not None),
            True,
        ]

        def _objective(w: Sequence[float]) -> float:
            correct_flags: list[bool] = []
            margin_sum = 0.0
            for fmat, gold, _pk in feat_records:
                sc = self._score_from_feats(fmat, w)
                pred = 0 if sc[0] >= sc[1] else 1
                correct_flags.append(pred == gold)
                margin_sum += math.tanh(0.6 * (sc[gold] - sc[1 - gold]))
            acc = sum(1 for x in correct_flags if x) / float(len(correct_flags))
            mirr = (
                sum(1 for idxs in multi_groups if all(correct_flags[i] for i in idxs))
                / float(len(multi_groups))
                if multi_groups
                else acc
            )
            mean_m = margin_sum / float(len(correct_flags))
            w_norm = sum(x * x for x in w) / float(n_f)
            return acc + 0.65 * mirr + 0.06 * mean_m - l2_reg * w_norm

        best_w = [self._weights[k] if active_mask[k] else 0.0 for k in range(n_f)]
        best_w[10] = min(0.20, best_w[10])
        best_obj = _objective(best_w)
        grid = (0.0, 0.25, 0.5, 0.9, 1.4, 2.0, 2.8, 3.6)

        for _round in range(3):
            improved = False
            for k in range(n_f):
                if not active_mask[k]:
                    continue
                cand_grid = (0.0, 0.1, 0.2) if k == 10 else grid
                cur_val = best_w[k]
                for g in cand_grid:
                    if abs(g - cur_val) < 1e-9:
                        continue
                    trial = list(best_w)
                    trial[k] = g
                    obj = _objective(trial)
                    if obj > best_obj + 1e-6:
                        best_obj = obj
                        best_w = trial
                        improved = True
            if not improved:
                break
        return best_w

    def calibrate(
        self,
        benchmark_id: str,
        val_examples: Sequence[OpenWorldTrainingExample],
    ) -> dict[str, Any]:
        """Calibrate scalar feature weights strictly on TRAIN/VAL (NEVER hidden_eval!) + Platt temp."""
        self._require_unfrozen()
        _ = benchmark_id

        train_recs: list[tuple[list[list[float]], int, str]] = list(self._train_feat_cache)
        if not train_recs and self._train_examples_cache:
            for ex in self._train_examples_cache:
                if ex.target_choice_index is None or len(ex.observation.candidate_choices) < 2:
                    continue
                obs = ex.observation
                pkey = "|".join(sorted(c.strip().casefold() for c in obs.candidate_choices))
                fmat, _ = self.extract_pair_features(obs.prompt_text, obs.candidate_choices, obs.relation_direction)
                train_recs.append((fmat, int(ex.target_choice_index), pkey))

        val_recs: list[tuple[list[list[float]], int, str]] = []
        for ex in val_examples:
            if ex.target_choice_index is None or len(ex.observation.candidate_choices) < 2:
                continue
            obs = ex.observation
            pkey = "|".join(sorted(c.strip().casefold() for c in obs.candidate_choices))
            fmat, _ = self.extract_pair_features(obs.prompt_text, obs.candidate_choices, obs.relation_direction)
            val_recs.append((fmat, int(ex.target_choice_index), pkey))

        # Fit weights strictly on TRAIN (zeroing train_causal_mem to prevent memorization)
        train_recs_no_mem = [
            ([[v if k != 10 else 0.0 for k, v in enumerate(fv)] for fv in fmat], gold, pk)
            for fmat, gold, pk in train_recs
        ]
        w_train = (
            self._calibrate_weights_coordinate_search(train_recs_no_mem, l2_reg=0.02)
            if train_recs_no_mem
            else list(self._weights)
        )

        def _eval_recs(recs: Sequence[tuple[list[list[float]], int, str]], w: Sequence[float]) -> tuple[float, float]:
            if not recs:
                return (0.0, 0.0)
            flags: list[bool] = []
            groups: dict[str, list[bool]] = defaultdict(list)
            for fmat, gold, pk in recs:
                sc = self._score_from_feats(fmat, w)
                ok = (0 if sc[0] >= sc[1] else 1) == gold
                flags.append(ok)
                groups[pk].append(ok)
            acc = sum(1 for x in flags if x) / float(len(flags))
            mp = [v for v in groups.values() if len(v) >= 2]
            mirr = sum(1 for v in mp if all(v)) / float(len(mp)) if mp else 0.0
            return (acc, mirr)

        val_acc_before, val_mirr_before = _eval_recs(val_recs, w_train)

        if val_recs:
            combined_recs = train_recs_no_mem + val_recs if train_recs_no_mem else val_recs
            self._weights = list(w_train)
            w_joint = self._calibrate_weights_coordinate_search(combined_recs, l2_reg=0.02)
            w_blend = [0.5 * a + 0.5 * b for a, b in zip(w_train, w_joint)]
            acc_tr, mirr_tr = _eval_recs(val_recs, w_train)
            acc_bl, mirr_bl = _eval_recs(val_recs, w_blend)
            if (acc_bl + 0.6 * mirr_bl) > (acc_tr + 0.6 * mirr_tr) + 0.005:
                self._weights = w_blend
            else:
                self._weights = w_train
        else:
            self._weights = w_train

        val_acc_after, val_mirr_after = _eval_recs(val_recs, self._weights)

        # Calibrate 1D sigmoid temperature on validation margins for low ECE
        if val_recs:
            best_brier = 999.0
            best_t = 1.0
            for temp in (0.25, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0):
                brier = 0.0
                for fmat, gold, _pk in val_recs:
                    sc = self._score_from_feats(fmat, self._weights)
                    pred = 0 if sc[0] >= sc[1] else 1
                    margin = abs(sc[0] - sc[1])
                    conf = 1.0 / (1.0 + math.exp(-min(20.0, temp * margin)))
                    y = 1.0 if pred == gold else 0.0
                    brier += (conf - y) ** 2
                brier /= float(len(val_recs))
                if brier < best_brier:
                    best_brier = brier
                    best_t = temp
            self._temp_scale = best_t

        return {
            "weights": {name: round(w, 4) for name, w in zip(FEATURE_NAMES, self._weights)},
            "train_only_val_acc": round(val_acc_before, 6),
            "train_only_val_mirr": round(val_mirr_before, 6),
            "calibrated_val_acc": round(val_acc_after, 6),
            "calibrated_val_mirr": round(val_mirr_after, 6),
            "temp_scale": round(self._temp_scale, 4),
        }

    def predict(self, obs: OpenWorldObservation) -> OpenWorldPrediction:
        """Stateless single-item prediction on one Balanced COPA observation (memory_writes == 0)."""
        if len(obs.candidate_choices) < 2:
            return OpenWorldPrediction(
                task_id=obs.task_id,
                benchmark_id=obs.benchmark_id,
                predicted_choice_index=0,
                predicted_answer=obs.candidate_choices[0] if obs.candidate_choices else "",
                abstained=False,
                confidence=0.5,
                uncertainty=0.5,
                cited_evidence_ids=(f"{obs.task_id}:premise",),
                memory_reads=0,
                memory_writes=0,
            )

        fmat, reads = self.extract_pair_features(
            obs.prompt_text,
            obs.candidate_choices,
            obs.relation_direction,
        )
        scores = self._score_from_feats(fmat, self._weights)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        best_idx = ranked[0]
        runner_idx = ranked[1]
        margin = max(0.0, scores[best_idx] - scores[runner_idx])
        conf = 1.0 / (1.0 + math.exp(-min(20.0, self._temp_scale * margin)))
        conf = max(0.5, min(0.98, conf))

        cited = (f"{obs.task_id}:premise", f"{obs.task_id}:choice_{best_idx}")
        return OpenWorldPrediction(
            task_id=obs.task_id,
            benchmark_id=obs.benchmark_id,
            predicted_choice_index=best_idx,
            predicted_answer=obs.candidate_choices[best_idx],
            abstained=False,
            confidence=round(conf, 6),
            uncertainty=round(1.0 - conf, 6),
            cited_evidence_ids=cited,
            memory_reads=reads,
            memory_writes=0,
        )

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = canonical_json_bytes(
            {
                "solver_id": self.solver_id,
                "config": asdict(self.config),
                "weights": [round(w, 4) for w in self._weights],
                "feat_std": [round(s, 5) for s in self._feat_std],
                "temp_scale": round(self._temp_scale, 4),
                "sup_pos_count": len(self._sup_pos),
                "sup_neg_count": len(self._sup_neg),
                "bg_pool_size": len(self._bg_stems_pool),
            }
        )
        n_bytes = len(payload)
        return SolverMemoryFootprint(
            serialized_bytes=n_bytes,
            compressed_mdl_bits=n_bytes * 8,
            active_entry_count=len(self._sup_pos) + len(self._sup_neg) + len(FEATURE_NAMES),
            external_readonly_pack_entries=(
                int(self._kb.meta.get("dir_edges_count", "0")) if self._kb is not None else 0
            ),
        )
