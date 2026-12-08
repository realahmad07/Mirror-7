"""Stage S16 WinoGrande Solver: Emami-Style Local Knowledge Hunting + Role Binding + Latent Fluents.

Resolves ALL 1,267 WinoGrande dev items (both proper-name two-participant clauses AND
common-noun physical/affordance clauses) using strictly CPU-native non-neural methods:
1. Grammatical Role & Clause Decomposition (comparative/contrastive ``+1/-1`` polarity split,
   ``PersonX`` vs ``PersonY`` agent-patient split, spatial/transfer ``from..to`` / ``fit..into``,
   and local entity context windows).
2. Emami-Style Local Knowledge Hunting via Stage S17 ``SuffixArrayInfiniGramLM``:
   prior-free ``log P(right_ctx | left_ctx + option_i)`` (identical target continuation!)
   plus debiased ``log P(option_i | left_ctx) - log P(option_i)``.
3. Quotient Eventuality KB (ATOMIC-2020 + ConceptNet 5.7):
   - Property/Affordance/Use PMI + 2-hop CSLS-debiased cosine for common nouns.
   - Explicit ``PersonX`` (``xEffect/xWant/xReact/xNeed/xIntent/xAttr``) vs ``PersonY``
     (``oEffect/oWant/oReact``) role asymmetry + 10,240-bit BSC role-frame retrieval!
4. Contrastive Latent-Fluent ITL polarity alignment with negation & connective sign flipping.
5. Non-neural smoothed role-predicate log-odds table trained strictly on WinoGrande
   ``train_xl.jsonl`` (zero overlap with ``dev.jsonl``; cleanly toggleable for zero-shot ablation!).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
import re
from typing import Any, Mapping, Sequence

from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.quotient_bsc import (
    STOPWORDS,
    canonical_stem,
    extract_negation_scoped_tokens,
    tokenize_raw,
)

WINO_FEATURE_NAMES: tuple[str, ...] = (
    "lm_emami_subst_pmi",
    "kb_prop_affordance",
    "kb_2hop_csls",
    "kb_person_xy_role",
    "bsc_role_frame",
    "latent_fluent_polarity",
    "comparative_kb_compat",
    "disk_pmi_csls",
    "oewn_lex_compat",
    "train_role_logodds",
)

# Purely grammatical English discourse connectives & structural markers
_CONTRAST_CONNS: frozenset[str] = frozenset(
    {
        "but", "although", "though", "however", "yet", "whereas", "while",
        "despite", "unlike", "instead", "nevertheless", "nonetheless", "even",
    }
)
_CAUSAL_CONNS: frozenset[str] = frozenset(
    {"because", "since", "so", "therefore", "thus", "hence", "as", "for", "that", "when", "after"}
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:because|since|so|therefore|thus|although|though|however|but|whereas|while|yet|despite|when|after|before|until|unless|if)\b|[;,]",
    re.IGNORECASE,
)
_CONTRAST_SPLIT_RE = re.compile(
    r"\b(?:unlike|but not|instead of|rather than|as opposed to|compared to|not like|whereas|while)\b",
    re.IGNORECASE,
)
_COMP_DOWN_WORDS: frozenset[str] = frozenset(
    {"less", "fewer", "worse", "smaller", "shorter", "slower", "lighter", "colder", "weaker", "lower", "narrower", "thinner", "emptier", "dirtier", "poorer", "darker", "quieter", "sadder", "cheaper", "duller"}
)
_COMP_UP_WORDS: frozenset[str] = frozenset(
    {"more", "better", "bigger", "larger", "taller", "longer", "faster", "heavier", "hotter", "warmer", "stronger", "higher", "wider", "thicker", "fuller", "cleaner", "richer", "brighter", "louder", "happier", "safer", "deeper", "harder", "easier", "older", "younger", "earlier", "later", "newer", "sharper", "softer", "closer", "farther", "further"}
)
_NEG_COMPARATIVE_RE = re.compile(r"\b(?:not|never|n't)\s+(?:as|so|more|less|better|worse|bigger|smaller|taller|shorter|longer|faster|slower|heavier|lighter)\b", re.IGNORECASE)
_TRANSFER_ADD_VERBS: frozenset[str] = frozenset({"add", "pour", "move", "transfer", "put", "dump", "empty", "scoop", "fill", "give", "pass", "send", "hand", "lend", "pay"})
_TRANSFER_DOWN_WORDS: frozenset[str] = frozenset({"down", "drop", "fall", "slide", "jump", "descend", "top", "above", "over"})
_FIT_VERBS: frozenset[str] = frozenset({"fit", "put", "place", "stuff", "pack", "squeeze", "slide", "insert", "shove", "carry", "hold", "store"})


@dataclass(frozen=True)
class WinoItem:
    """Public WinoGrande item (strictly zero gold answer field)."""

    item_id: str
    twin_group_id: str
    sentence: str
    option1: str
    option2: str


@dataclass(frozen=True)
class S16WinoAblationConfig:
    """Clean ablation switches for Stage S16 WinoGrande evaluation."""

    enable_event_kb: bool = True
    enable_latent_fluents: bool = True
    enable_infinigram: bool = True
    enable_prior_debiasing: bool = True
    enable_role_binding: bool = True
    enable_train_role_stats: bool = True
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
        if not self.enable_role_binding:
            flags.append("no_role_binding")
        if not self.enable_train_role_stats:
            flags.append("kb_zero_shot")
        if not self.enable_disk_pmi:
            flags.append("no_disk_pmi")
        return "full" if not flags else "__".join(flags)


@dataclass(frozen=True)
class ParsedWinoStructure:
    """Grammatical decomposition of one WinoGrande sentence around ``_``."""

    before_blank: str
    after_blank: str
    antecedent_clause: str
    blank_clause: str
    left_of_blank_in_clause: str
    conn_word: str
    conn_sign: float  # +1 causal/continuative, -1 contrastive
    pos1: int
    pos2: int
    first_opt: int  # 1 or 2
    is_proper_pair: bool
    role_kind: str  # "comparative" | "contrast_split" | "from_to" | "fit_container" | "agent_patient"
    aff_opt: int  # +1 polarity option (1 or 2) for comparative/contrast_split, else first_opt
    ctx1: str
    ctx2: str
    ant_pred_text: str


def _find_option_pos(sentence: str, option: str) -> int:
    low_s = sentence.casefold()
    low_o = option.casefold().strip()
    if not low_o:
        return -1
    m = re.search(rf"\b{re.escape(low_o)}\b", low_s)
    if m:
        return m.start()
    return low_s.find(low_o)


def parse_wino_structure(item: WinoItem) -> ParsedWinoStructure:
    """Decompose a WinoGrande sentence into clauses, connective polarity, and entity roles."""
    sent = item.sentence
    parts = sent.split("_", 1)
    before = parts[0] if len(parts) >= 1 else ""
    after = parts[1] if len(parts) == 2 else ""

    pos1 = _find_option_pos(sent, item.option1)
    pos2 = _find_option_pos(sent, item.option2)
    first_opt = 1 if (pos1 >= 0 and (pos2 < 0 or pos1 <= pos2)) else 2

    o1_s = item.option1.strip()
    o2_s = item.option2.strip()
    is_proper = bool(o1_s and o2_s and o1_s[0].isupper() and o2_s[0].isupper())

    # Locate the clause boundary joining the antecedent clause and the blank clause
    split_matches = list(_CLAUSE_SPLIT_RE.finditer(before))
    if split_matches:
        last_m = split_matches[-1]
        # Make sure antecedent clause still covers at least one option
        chosen_m = last_m
        for cand_m in reversed(split_matches):
            if cand_m.start() >= min(max(0, pos1), max(0, pos2)) + 3:
                chosen_m = cand_m
                break
        ant_clause = before[: chosen_m.start()].strip(" ,;")
        conn_word = chosen_m.group(0).strip(" ,;").casefold()
        left_in_clause = before[chosen_m.end() :].strip()
    else:
        ant_clause = before.strip()
        conn_word = ""
        left_in_clause = ""

    blank_clause = (left_in_clause + " " + after.strip()).strip()

    # Check contrastive connective across boundary + tail of antecedent
    conn_tokens = set(tokenize_raw(conn_word))
    if not conn_tokens and before:
        tail_toks = tokenize_raw(before)[-4:]
        conn_tokens = set(tail_toks) & (_CONTRAST_CONNS | _CAUSAL_CONNS)
    conn_sign = -1.0 if (conn_tokens & _CONTRAST_CONNS) else 1.0
    # Special case: "even though"
    if "even though" in before[-30:].casefold():
        conn_sign = -1.0

    # Local context windows around option1 vs option2 in antecedent clause
    ant_low = ant_clause.casefold()
    a_p1 = _find_option_pos(ant_clause, item.option1)
    a_p2 = _find_option_pos(ant_clause, item.option2)

    def _local_ctx(p_self: int, opt_s: str, p_other: int, other_s: str) -> str:
        if p_self < 0:
            return opt_s
        lo = max(0, p_self - 48)
        hi = min(len(ant_clause), p_self + len(opt_s) + 48)
        if 0 <= p_other < p_self:
            lo = max(lo, p_other + len(other_s))
        elif p_other > p_self:
            hi = min(hi, p_other)
        return ant_clause[lo:hi].strip()

    ctx1 = _local_ctx(a_p1, item.option1, a_p2, item.option2)
    ctx2 = _local_ctx(a_p2, item.option2, a_p1, item.option1)

    # Remove option strings from antecedent clause to isolate predicate text!
    ant_pred = ant_clause
    for opt_s in (item.option1, item.option2):
        if opt_s:
            ant_pred = re.sub(rf"\b{re.escape(opt_s)}\b", " ", ant_pred, flags=re.IGNORECASE)
    ant_pred = " ".join(ant_pred.split())

    # Detect explicit role pattern between option1 and option2 inside antecedent_clause
    role_kind = "agent_patient"
    aff_opt = first_opt

    if a_p1 >= 0 and a_p2 >= 0 and a_p1 != a_p2:
        lo_p, hi_p = (a_p1, a_p2) if a_p1 < a_p2 else (a_p2, a_p1)
        lo_opt = 1 if a_p1 < a_p2 else 2
        hi_opt = 2 if lo_opt == 1 else 1
        between = ant_clause[lo_p:hi_p].casefold()
        ant_toks = tokenize_raw(ant_clause)

        # 1. Explicit contrast split ("X ... unlike/but not/instead of/rather than Y")
        cm = _CONTRAST_SPLIT_RE.search(ant_clause)
        if cm is not None and lo_p < cm.start() < hi_p:
            role_kind = "contrast_split"
            aff_opt = lo_opt
        elif " than " in between:
            # 2. Comparative ("X ... more/better/longer/... than Y")
            role_kind = "comparative"
            aff_opt = lo_opt
            # "not as X as" or "less ... than" reverses which entity has MORE of the predicate!
            if _NEG_COMPARATIVE_RE.search(ant_clause) or (" less " in between) or (" fewer " in between):
                aff_opt = hi_opt
        elif re.search(r"\bnot\s+as\b.+\bas\b", ant_low):
            role_kind = "comparative"
            aff_opt = hi_opt
        elif re.search(r"\bfrom\b", ant_low[: lo_p + 20]) and re.search(r"\bto\b|\binto\b", between):
            # 3. Spatial/Transfer ("from X to Y")
            role_kind = "from_to"
            aff_opt = lo_opt  # lo_opt is SOURCE, hi_opt is DEST
        elif any(canonical_stem(t) in _FIT_VERBS for t in ant_toks) and re.search(r"\b(?:in|into|inside|through)\b", between):
            # 4. Container/Fit ("fit/put ITEM into CONTAINER")
            role_kind = "fit_container"
            aff_opt = lo_opt  # lo_opt is ITEM, hi_opt is CONTAINER

    return ParsedWinoStructure(
        before_blank=before,
        after_blank=after,
        antecedent_clause=ant_clause,
        blank_clause=blank_clause,
        left_of_blank_in_clause=left_in_clause,
        conn_word=conn_word,
        conn_sign=conn_sign,
        pos1=pos1,
        pos2=pos2,
        first_opt=first_opt,
        is_proper_pair=is_proper,
        role_kind=role_kind,
        aff_opt=aff_opt,
        ctx1=ctx1,
        ctx2=ctx2,
        ant_pred_text=ant_pred,
    )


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


class EventCommonsenseWinoSolver:
    """CPU-native Emami-style Local Knowledge Hunting + Role-Bound WinoGrande Solver (Stage S16)."""

    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False

    def __init__(
        self,
        *,
        event_kb: EventualityKB | None = None,
        latent_fluents: ContrastiveLatentFluentITL | None = None,
        infinigram_lm: Any | None = None,
        disk_pmi_store: Any | None = None,
        open_lexicon: Any | None = None,
        config: S16WinoAblationConfig | None = None,
    ) -> None:
        self.config = config or S16WinoAblationConfig()
        self.solver_id = f"s16_wino_{self.config.ablation_id()}"
        self._kb = event_kb
        self._fluents = latent_fluents
        self._lm = infinigram_lm
        self._disk_pmi = disk_pmi_store
        self._lexicon = open_lexicon
        self._frozen: bool = False

        # Background centroids computed strictly on train items for CSLS debiasing
        self._bg_kb_vec: dict[str, float] = {}
        self._bg_disk_vec: dict[str, float] = {}
        self._bg_ant_kb_mean: float = 0.06
        self._lm_prior_cache: dict[str, float] = {}

        # Non-neural smoothed role-predicate log-odds learned strictly on WinoGrande train!
        # Packed uint32 int: (c0 << 16) | c1 to save >80 MB RAM vs list[int]!
        self._role_pair_counts: dict[tuple[str, str, str], int] = {}
        self._opt_blank_counts: dict[tuple[str, str], int] = {}
        self._role_prior_counts: dict[tuple[str, int, int], list[int]] = {}

        self._feat_std: list[float] = [1.0] * len(WINO_FEATURE_NAMES)
        self._weights: list[float] = [
            1.4,   # lm_emami_subst_pmi
            1.3,   # kb_prop_affordance
            1.0,   # kb_2hop_csls
            1.0,   # kb_person_xy_role
            0.7,   # bsc_role_frame
            1.3,   # latent_fluent_polarity
            0.9,   # comparative_kb_compat
            0.9,   # disk_pmi_csls
            0.6,   # oewn_lex_compat
            1.4,   # train_role_logodds
        ]

    def freeze(self) -> None:
        self._frozen = True

    def _disk_vec(self, stems: Sequence[str], *, role: str) -> dict[str, float]:
        if self._disk_pmi is None or not stems:
            return {}
        ds = self._disk_pmi
        n_w = float(getattr(ds, "win_total", 1.0))
        w_cnt = getattr(ds, "word_cnt", {})
        acc: dict[str, float] = defaultdict(float)
        for w in stems[:8]:
            cw = w_cnt.get(w, 0)
            idf_w = math.log(1.0 + n_w / max(10.0, float(cw))) if cw >= 3 else 1.0
            acc[w] += 0.35 * idf_w
            vec = ds.get_bwd_vec(w, asymmetric=True) if role == "effect" else ds.get_fwd_vec(w, asymmetric=True)
            for k, val in vec.items():
                acc[k] += idf_w * val
        return _normalize_sparse(acc)

    def _lm_opt_prior(self, opt: str) -> float:
        cached = self._lm_prior_cache.get(opt)
        if cached is not None:
            return cached
        val = float(self._lm.score_conditional_logp("", opt, mode="token")) if self._lm is not None else 0.0
        if len(self._lm_prior_cache) < 8192:
            self._lm_prior_cache[opt] = val
        return val

    def extract_diff_features(self, item: WinoItem) -> list[float]:
        """Compute signed feature vector ``delta_f = f(option1) - f(option2)`` (positive favors option1)."""
        st = parse_wino_structure(item)
        debiased = self.config.enable_prior_debiasing
        use_roles = self.config.enable_role_binding

        o1_stems, _, _ = extract_negation_scoped_tokens(item.option1)
        o2_stems, _, _ = extract_negation_scoped_tokens(item.option2)
        ctx1_stems, ctx1_neg, _ = extract_negation_scoped_tokens(st.ctx1)
        ctx2_stems, ctx2_neg, _ = extract_negation_scoped_tokens(st.ctx2)
        blank_stems, blank_neg, blank_has_neg = extract_negation_scoped_tokens(st.blank_clause)
        ant_stems, ant_neg, ant_has_neg = extract_negation_scoped_tokens(st.ant_pred_text)

        o1_u = list(dict.fromkeys(o1_stems))[:4]
        o2_u = list(dict.fromkeys(o2_stems))[:4]
        b_u = list(dict.fromkeys(blank_stems))[:8]
        a_u = list(dict.fromkeys(ant_stems))[:8]

        # Sign mapping: +1 if aff_opt == 1 else -1 (maps +1 polarity to option1 vs option2!)
        aff_sign = 1.0 if st.aff_opt == 1 else -1.0
        first_sign = 1.0 if st.first_opt == 1 else -1.0

        # ------------------------------------------------------------------
        # 1. Emami-Style Local Knowledge Hunting via S17 Infini-Gram LM
        # ------------------------------------------------------------------
        f_lm = 0.0
        if self._lm is not None and self.config.enable_infinigram:
            left_toks = tokenize_raw(st.before_blank)[-5:]
            right_toks = tokenize_raw(st.after_blank)[:8]
            left_str = " ".join(left_toks)
            right_str = " ".join(right_toks)

            if not st.is_proper_pair:
                # Common noun substitution directly into `_`!
                # Term A: log P(right_ctx | left_ctx + opt_i) — IDENTICAL target right_ctx => 100% prior-free!
                if right_str:
                    p1_r = float(self._lm.score_conditional_logp(f"{left_str} {item.option1}".strip(), right_str, mode="token"))
                    p2_r = float(self._lm.score_conditional_logp(f"{left_str} {item.option2}".strip(), right_str, mode="token"))
                    f_lm += (p1_r - p2_r) / max(1.0, float(len(right_toks)))
                # Term B: log P(opt_i | left_ctx) - log P(opt_i) (when prior-debiased!)
                if left_str:
                    l1 = float(self._lm.score_conditional_logp(left_str, item.option1, mode="token"))
                    l2 = float(self._lm.score_conditional_logp(left_str, item.option2, mode="token"))
                    if debiased:
                        l1 -= self._lm_opt_prior(item.option1)
                        l2 -= self._lm_opt_prior(item.option2)
                    f_lm += 0.55 * (l1 - l2)
            elif use_roles and st.role_kind in {"comparative", "contrast_split"} and st.ant_pred_text and right_str:
                # Proper-name comparative/contrastive: score causal LM compatibility(ant_pred -> blank_clause)!
                ant_c = st.ant_pred_text.strip()
                blk_c = st.blank_clause.strip()
                n_bt = max(1.0, float(len(tokenize_raw(blk_c))))
                lp_cond = float(self._lm.score_conditional_logp(f"{ant_c}, so", blk_c, mode="token"))
                lp_prior = float(self._lm.score_conditional_logp(", so", blk_c, mode="token"))
                pmi_c = (lp_cond - lp_prior) / n_bt
                # Center around neutral PMI=0.05 so high compatibility favors aff_opt and negative favors opp_opt
                f_lm = aff_sign * st.conn_sign * math.tanh(0.6 * (pmi_c - 0.05))

        # ------------------------------------------------------------------
        # 2 & 3. Quotient Eventuality KB Property/Affordance + 2-Hop CSLS
        # ------------------------------------------------------------------
        f_kb_prop = 0.0
        f_kb_2hop = 0.0
        f_kb_role = 0.0
        f_bsc_role = 0.0
        f_comp_kb = 0.0

        if self._kb is not None and self.config.enable_event_kb and b_u:
            kb = self._kb

            # Property/Affordance + Direct Causal PMI (mainly for common nouns & local contexts)
            def _opt_kb_score(opt_u: Sequence[str], ctx_u: Sequence[str]) -> float:
                sc_o = 0.0
                if opt_u and not st.is_proper_pair:
                    n_p = 0
                    for o in opt_u:
                        for b in b_u:
                            if o == b:
                                continue
                            n_p += 1
                            val = (
                                1.2 * kb.kb_pmi_prop(o, b, debiased=debiased)
                                + 0.8 * kb.kb_pmi_dir(o, b, debiased=debiased)
                                + 0.5 * kb.kb_pmi_dir(b, o, debiased=debiased)
                                - 0.9 * kb.kb_pmi_hinder(o, b, debiased=debiased)
                            )
                            if b in blank_neg:
                                val = -0.65 * val
                            sc_o += val
                    sc_o /= max(1, n_p)
                sc_c = 0.0
                if ctx_u:
                    n_c = 0
                    for c in ctx_u[:5]:
                        if c in opt_u:
                            continue
                        for b in b_u:
                            if c == b:
                                continue
                            n_c += 1
                            v = 0.6 * kb.kb_pmi_dir(c, b, debiased=debiased) + 0.4 * kb.kb_pmi_prop(c, b, debiased=debiased)
                            v -= 0.7 * kb.kb_pmi_hinder(c, b, debiased=debiased)
                            if (c in ctx1_neg) != (b in blank_neg):
                                v = -0.5 * v
                            sc_c += v
                    sc_c /= max(1, n_c)
                return sc_o + 0.45 * sc_c * st.conn_sign

            f_kb_prop = _opt_kb_score(o1_u, ctx1_stems) - _opt_kb_score(o2_u, ctx2_stems)

            # 2-Hop KB CSLS cosine between option+local_ctx and blank_stems
            vb = kb.build_clause_vec(b_u, role="effect", debiased=debiased)
            if not st.is_proper_pair and o1_u and o2_u:
                v1 = kb.build_clause_vec(o1_u, role="cause", debiased=debiased)
                v2 = kb.build_clause_vec(o2_u, role="cause", debiased=debiased)
                c1 = _sparse_dot(v1, vb) - (0.85 * _sparse_dot(v1, self._bg_kb_vec) if debiased else 0.0)
                c2 = _sparse_dot(v2, vb) - (0.85 * _sparse_dot(v2, self._bg_kb_vec) if debiased else 0.0)
                f_kb_2hop = c1 - c2
            elif ctx1_stems and ctx2_stems:
                v1 = kb.build_clause_vec(ctx1_stems[:6], role="cause", debiased=debiased)
                v2 = kb.build_clause_vec(ctx2_stems[:6], role="cause", debiased=debiased)
                c1 = _sparse_dot(v1, vb) - (0.85 * _sparse_dot(v1, self._bg_kb_vec) if debiased else 0.0)
                c2 = _sparse_dot(v2, vb) - (0.85 * _sparse_dot(v2, self._bg_kb_vec) if debiased else 0.0)
                f_kb_2hop = (c1 - c2) * st.conn_sign

            # ATOMIC-2020 PersonX vs PersonY Role Asymmetry (for two-participant clauses!)
            if use_roles and a_u:
                rx_tot = 0.0
                ro_tot = 0.0
                n_r = 0
                for a in a_u[:6]:
                    for b in b_u[:6]:
                        if a == b:
                            continue
                        sx, so = kb.kb_role_asymmetry(a, b)
                        if sx > 0.0 or so > 0.0:
                            rx_tot += sx
                            ro_tot += so
                            n_r += 1
                if n_r > 0:
                    # Positive (rx - ro) favors first_opt (PersonX / grammatical subject)!
                    f_kb_role = first_sign * ((rx_tot - ro_tot) / math.sqrt(float(n_r)))

                # 10,240-bit BSC Event-Frame PersonX vs PersonY retrieval
                if st.is_proper_pair and st.ant_pred_text:
                    bx, bo = kb.bsc_role_frame_score(st.ant_pred_text, st.blank_clause, use_quotient=True)
                    f_bsc_role = first_sign * (bx - bo)

            # Comparative / Contrastive KB Compatibility (CSLS-centered around background mean!)
            if use_roles and st.role_kind in {"comparative", "contrast_split"} and a_u:
                va = kb.build_clause_vec(a_u, role="cause", debiased=debiased)
                raw_compat = _sparse_dot(va, vb)
                # Center relative to expected background similarity of antecedent clause!
                base_bg = _sparse_dot(va, self._bg_kb_vec) if (debiased and self._bg_kb_vec) else self._bg_ant_kb_mean
                # Also add direct causal/hinder balance between antecedent predicate and blank predicate
                dir_bal = 0.0
                for a in a_u[:5]:
                    for b in b_u[:5]:
                        if a != b:
                            dir_bal += kb.kb_pmi_dir(a, b, debiased=debiased) - 1.2 * kb.kb_pmi_hinder(a, b, debiased=debiased)
                dir_bal /= max(1, len(a_u[:5]) * len(b_u[:5]))
                centered = (raw_compat - 0.95 * base_bg) + 0.25 * (dir_bal - 0.15)
                f_comp_kb = aff_sign * st.conn_sign * centered

        # ------------------------------------------------------------------
        # 4. Contrastive Latent-Fluent ITL Polarity Matching (+ Spatial/Transfer Physics!)
        # ------------------------------------------------------------------
        f_fluent = 0.0
        if self._fluents is not None and self.config.enable_latent_fluents:
            idf_m = self._kb.idf_map if self._kb is not None else None
            if use_roles and st.role_kind in {"comparative", "contrast_split"}:
                # Direct fluent polarity alignment between antecedent predicate & blank clause!
                pol = self._fluents.score_clause_polarity_match(
                    st.ant_pred_text, st.blank_clause, idf_map=idf_m
                )
                # Also check explicit comparative direction (e.g. "bigger/better/longer than") vs blank polarity!
                ant_raw = set(tokenize_raw(st.antecedent_clause))
                blk_raw = set(tokenize_raw(st.blank_clause))
                comp_hint = 0.0
                if (ant_raw & _COMP_UP_WORDS) and not (ant_raw & _COMP_DOWN_WORDS):
                    # High pole is aff_opt; check if blank carries high vs low comparative/fluent pole!
                    if blk_raw & _COMP_UP_WORDS:
                        comp_hint = 0.55 * (-1.0 if blank_has_neg else 1.0)
                    elif blk_raw & _COMP_DOWN_WORDS:
                        comp_hint = -0.55 * (-1.0 if blank_has_neg else 1.0)
                elif (ant_raw & _COMP_DOWN_WORDS) and not (ant_raw & _COMP_UP_WORDS):
                    if blk_raw & _COMP_DOWN_WORDS:
                        comp_hint = 0.55 * (-1.0 if blank_has_neg else 1.0)
                    elif blk_raw & _COMP_UP_WORDS:
                        comp_hint = -0.55 * (-1.0 if blank_has_neg else 1.0)
                f_fluent = aff_sign * st.conn_sign * (pol + comp_hint)
            elif use_roles and st.role_kind == "from_to":
                # Qualitative physical transfer: from SOURCE (aff_opt) to DEST (other)!
                ant_st_set = set(a_u) | set(tokenize_raw(st.antecedent_clause))
                blk_raw = set(tokenize_raw(st.blank_clause))
                if ant_st_set & _TRANSFER_DOWN_WORDS:
                    # "down from top of SRC to DST": SRC is higher/taller, DST is lower/shorter!
                    pol = self._fluents.score_clause_polarity_match("tall high top up", st.blank_clause, idf_map=idf_m)
                    f_fluent = aff_sign * st.conn_sign * pol
                elif ant_st_set & _TRANSFER_ADD_VERBS:
                    # "added/poured from SRC to DST": DST is heavier/fuller/more, SRC is lighter/emptier!
                    pol = self._fluents.score_clause_polarity_match("heavy full more big", st.blank_clause, idf_map=idf_m)
                    f_fluent = -aff_sign * st.conn_sign * pol
            elif use_roles and st.role_kind == "fit_container":
                # "didn't fit ITEM into CONTAINER": ITEM is too big/large, CONTAINER is too small/narrow!
                fit_pol = self._fluents.score_clause_polarity_match("big large wide tall thick", st.blank_clause, idf_map=idf_m)
                fit_sign = 1.0 if ant_has_neg else -1.0
                f_fluent = aff_sign * fit_sign * st.conn_sign * fit_pol
            else:
                # General clause: compare fluent polarity of local contexts (or options) against blank clause!
                p1 = self._fluents.score_clause_polarity_match(
                    f"{item.option1} {st.ctx1}", st.blank_clause, idf_map=idf_m
                )
                p2 = self._fluents.score_clause_polarity_match(
                    f"{item.option2} {st.ctx2}", st.blank_clause, idf_map=idf_m
                )
                f_fluent = (p1 - p2) * st.conn_sign

        # ------------------------------------------------------------------
        # 5. S11 DiskCausalPMIStore (CSLS-Debiased)
        # ------------------------------------------------------------------
        f_disk = 0.0
        if self._disk_pmi is not None and self.config.enable_disk_pmi and b_u:
            vb_d = self._disk_vec(b_u, role="effect")
            if not st.is_proper_pair and o1_u and o2_u:
                v1_d = self._disk_vec(o1_u, role="cause")
                v2_d = self._disk_vec(o2_u, role="cause")
                d1 = _sparse_dot(v1_d, vb_d) - (0.85 * _sparse_dot(v1_d, self._bg_disk_vec) if debiased else 0.0)
                d2 = _sparse_dot(v2_d, vb_d) - (0.85 * _sparse_dot(v2_d, self._bg_disk_vec) if debiased else 0.0)
                f_disk = d1 - d2
            elif use_roles and st.role_kind in {"comparative", "contrast_split"} and a_u:
                va_d = self._disk_vec(a_u, role="cause")
                raw_d = _sparse_dot(va_d, vb_d)
                bg_d = _sparse_dot(va_d, self._bg_disk_vec) if (debiased and self._bg_disk_vec) else 0.05
                f_disk = aff_sign * st.conn_sign * (raw_d - 0.90 * bg_d)
            elif ctx1_stems and ctx2_stems:
                v1_d = self._disk_vec(ctx1_stems[:6], role="cause")
                v2_d = self._disk_vec(ctx2_stems[:6], role="cause")
                d1 = _sparse_dot(v1_d, vb_d) - (0.85 * _sparse_dot(v1_d, self._bg_disk_vec) if debiased else 0.0)
                d2 = _sparse_dot(v2_d, vb_d) - (0.85 * _sparse_dot(v2_d, self._bg_disk_vec) if debiased else 0.0)
                f_disk = (d1 - d2) * st.conn_sign

        # ------------------------------------------------------------------
        # 6. OEWN 2024 Hypernym / Synonym / Antonym Compatibility
        # ------------------------------------------------------------------
        f_oewn = 0.0
        if self._lexicon is not None and b_u:
            b_set = set(b_u)
            if not st.is_proper_pair and o1_u and o2_u:
                b_exp = set(b_set)
                for bt in b_u[:6]:
                    b_exp.update(self._lexicon.synonyms_and_derivations(bt))
                h1: set[str] = set()
                for t in o1_u:
                    h1.update(self._lexicon.hypernym_lemmas(t, max_hops=2))
                    h1.update(self._lexicon.synonyms_and_derivations(t))
                h2: set[str] = set()
                for t in o2_u:
                    h2.update(self._lexicon.hypernym_lemmas(t, max_hops=2))
                    h2.update(self._lexicon.synonyms_and_derivations(t))
                # Normalize by hypernym set size to prevent broad hubs from winning both twins!
                s1 = len(h1 & b_exp) / math.sqrt(float(max(4, len(h1)))) if debiased else float(len(h1 & b_exp))
                s2 = len(h2 & b_exp) / math.sqrt(float(max(4, len(h2)))) if debiased else float(len(h2 & b_exp))
                f_oewn = s1 - s2
            else:
                # Antonym / synonym polarity between local contexts & blank clause
                def _lex_ctx(c_st: Sequence[str], c_ng: set[str]) -> float:
                    val = 0.0
                    for ct in c_st[:6]:
                        ants = self._lexicon.antonyms(ct)
                        syns = self._lexicon.synonyms_and_derivations(ct) | {ct}
                        for bt in b_u[:6]:
                            np = -1.0 if ((ct in c_ng) != (bt in blank_neg)) else 1.0
                            if bt in syns:
                                val += 0.5 * np
                            if bt in ants:
                                val -= 0.8 * np
                    return val

                f_oewn = (_lex_ctx(ctx1_stems, ctx1_neg) - _lex_ctx(ctx2_stems, ctx2_neg)) * st.conn_sign

        # ------------------------------------------------------------------
        # 7. Non-Neural Smoothed Role-Predicate Log-Odds (Strictly from train_xl!)
        # ------------------------------------------------------------------
        f_train_role = 0.0
        if self.config.enable_train_role_stats and (self._role_pair_counts or self._opt_blank_counts):
            r_tag = st.role_kind if use_roles else "any"
            # (a) Role-conditioned (antecedent_stem, blank_stem) -> log-odds of first_opt vs second_opt
            tot_lo = 0.0
            n_hits = 0
            for a in a_u[:6]:
                for b in b_u[:6]:
                    packed = self._role_pair_counts.get((r_tag, a, b))
                    if packed is not None:
                        c_f, c_s = (packed >> 16), (packed & 0xFFFF)
                        tot = c_f + c_s
                        if tot >= 4:
                            lo = math.log((c_f + 1.5) / (c_s + 1.5)) * (tot / (tot + 3.0))
                            tot_lo += lo
                            n_hits += 1
            if n_hits > 0:
                f_train_role += first_sign * (tot_lo / math.sqrt(float(n_hits)))

            # (b) Common-noun (option_stem, blank_stem) -> log-odds (debiased across opt1 vs opt2!)
            if not st.is_proper_pair:
                s_o1 = 0.0
                s_o2 = 0.0
                for o in o1_u:
                    for b in b_u:
                        packed = self._opt_blank_counts.get((o, b))
                        if packed is not None:
                            c0, c1 = (packed >> 16), (packed & 0xFFFF)
                            if (c0 + c1) >= 3:
                                s_o1 += math.log((c0 + 1.2) / (c1 + 1.2))
                for o in o2_u:
                    for b in b_u:
                        packed = self._opt_blank_counts.get((o, b))
                        if packed is not None:
                            c0, c1 = (packed >> 16), (packed & 0xFFFF)
                            if (c0 + c1) >= 3:
                                s_o2 += math.log((c0 + 1.2) / (c1 + 1.2))
                f_train_role += 0.85 * (s_o1 - s_o2)

            # (c) Structural role/polarity prior
            pr = self._role_prior_counts.get((r_tag, 1 if st.conn_sign > 0 else -1, 1 if blank_has_neg else 0))
            if pr is not None and (pr[0] + pr[1]) >= 10:
                f_train_role += 0.25 * first_sign * math.log((pr[0] + 5.0) / (pr[1] + 5.0))

        return [
            f_lm,
            f_kb_prop,
            f_kb_2hop,
            f_kb_role,
            f_bsc_role,
            f_fluent,
            f_comp_kb,
            f_disk,
            f_oewn,
            f_train_role,
        ]

    def fit_and_calibrate(
        self,
        train_items: Sequence[tuple[WinoItem, str]],
        cal_items: Sequence[tuple[WinoItem, str]],
    ) -> dict[str, Any]:
        """Fit background centroids, non-neural role-predicate log-odds, and scalar weights strictly on TRAIN/CAL."""
        if self._frozen:
            raise RuntimeError("EventCommonsenseWinoSolver is frozen")

        # 1. Build background CSLS centroids from a 300-item slice of train_items
        kb_acc: dict[str, float] = defaultdict(float)
        disk_acc: dict[str, float] = defaultdict(float)
        n_bg = 0
        for item, _gold in train_items[:300]:
            st = parse_wino_structure(item)
            b_st, _, _ = extract_negation_scoped_tokens(st.blank_clause)
            b_u = list(dict.fromkeys(b_st))[:8]
            if not b_u:
                continue
            n_bg += 1
            if self._kb is not None and self.config.enable_event_kb:
                vb = self._kb.build_clause_vec(b_u, role="effect", debiased=True)
                for k, v in vb.items():
                    kb_acc[k] += v
            if self._disk_pmi is not None and self.config.enable_disk_pmi:
                vb = self._disk_vec(b_u, role="effect")
                for k, v in vb.items():
                    disk_acc[k] += v
        if n_bg > 0:
            self._bg_kb_vec = {k: v / n_bg for k, v in kb_acc.items() if abs(v / n_bg) >= 1e-4}
            self._bg_disk_vec = {k: v / n_bg for k, v in disk_acc.items() if abs(v / n_bg) >= 1e-4}

        # 2. Fit strictly-train non-neural role-predicate & option-blank log-odds tables (packed uint32 for <15 MB peak!)
        rp: dict[tuple[str, str, str], int] = {}
        ob: dict[tuple[str, str], int] = {}
        pr: dict[tuple[str, int, int], list[int]] = {}
        use_roles = self.config.enable_role_binding

        if self.config.enable_train_role_stats and train_items:
            for idx_it, (item, gold) in enumerate(train_items):
                st = parse_wino_structure(item)
                gold_is_1 = (str(gold) == "1")
                gold_is_first = (gold_is_1 and st.first_opt == 1) or ((not gold_is_1) and st.first_opt == 2)
                slot = 0 if gold_is_first else 1
                inc = (1 << 16) if slot == 0 else 1

                a_st, _, _ = extract_negation_scoped_tokens(st.ant_pred_text)
                b_st, _, b_neg = extract_negation_scoped_tokens(st.blank_clause)
                a_u = list(dict.fromkeys(a_st))[:5]
                b_u = list(dict.fromkeys(b_st))[:5]
                r_tag = st.role_kind if use_roles else "any"

                pk = (r_tag, 1 if st.conn_sign > 0 else -1, 1 if b_neg else 0)
                pv = pr.get(pk)
                if pv is None:
                    pv = [0, 0]
                    pr[pk] = pv
                pv[slot] += 1

                for a in a_u:
                    for b in b_u:
                        k = (r_tag, a, b)
                        rp[k] = rp.get(k, 0) + inc

                if not st.is_proper_pair:
                    o1_u = list(dict.fromkeys(extract_negation_scoped_tokens(item.option1)[0]))[:3]
                    o2_u = list(dict.fromkeys(extract_negation_scoped_tokens(item.option2)[0]))[:3]
                    inc1 = (1 << 16) if gold_is_1 else 1
                    inc2 = 1 if gold_is_1 else (1 << 16)
                    for o in o1_u:
                        for b in b_u:
                            ob[(o, b)] = ob.get((o, b), 0) + inc1
                    for o in o2_u:
                        for b in b_u:
                            ob[(o, b)] = ob.get((o, b), 0) + inc2

                # Prune singletons periodically so dict peak never exceeds ~15 MB
                if idx_it > 0 and idx_it % 12000 == 0:
                    rp = {k: v for k, v in rp.items() if ((v >> 16) + (v & 0xFFFF)) >= 2}
                    ob = {k: v for k, v in ob.items() if ((v >> 16) + (v & 0xFFFF)) >= 2}

            self._role_pair_counts = {
                k: v for k, v in rp.items() if ((v >> 16) + (v & 0xFFFF)) >= 4
            }
            self._opt_blank_counts = {
                k: v for k, v in ob.items() if ((v >> 16) + (v & 0xFFFF)) >= 3
            }
            self._role_prior_counts = pr
            del rp, ob

        # 3. Calibrate the 10 scalar channel weights strictly on cal_items (carved out of train — NEVER dev!)
        cal_recs: list[tuple[list[float], str, str]] = []
        n_f = len(WINO_FEATURE_NAMES)
        sq_sum = [0.0] * n_f
        for item, gold in cal_items:
            fv = self.extract_diff_features(item)
            cal_recs.append((fv, str(gold), item.twin_group_id))
            for k in range(n_f):
                sq_sum[k] += fv[k] * fv[k]

        if cal_recs:
            self._feat_std = [
                max(1e-4, math.sqrt(sq_sum[k] / float(len(cal_recs))))
                for k in range(n_f)
            ]

            active = [
                self.config.enable_infinigram,
                self.config.enable_event_kb,
                self.config.enable_event_kb,
                self.config.enable_event_kb and self.config.enable_role_binding,
                self.config.enable_event_kb and self.config.enable_role_binding,
                self.config.enable_latent_fluents,
                self.config.enable_event_kb and self.config.enable_role_binding,
                self.config.enable_disk_pmi,
                self._lexicon is not None,
                self.config.enable_train_role_stats,
            ]

            groups: dict[str, list[int]] = defaultdict(list)
            for idx, (_fv, _g, tg) in enumerate(cal_recs):
                groups[tg].append(idx)
            twins = [idxs for idxs in groups.values() if len(idxs) == 2]

            def _obj(w: Sequence[float]) -> float:
                oks: list[bool] = []
                msum = 0.0
                for fv, g, _tg in cal_recs:
                    s = sum(w[k] * (fv[k] / self._feat_std[k]) for k in range(n_f))
                    pred = "1" if s >= 0.0 else "2"
                    oks.append(pred == g)
                    sgn = 1.0 if g == "1" else -1.0
                    msum += math.tanh(0.5 * sgn * s)
                acc = sum(1 for x in oks if x) / float(len(oks))
                tw = (
                    sum(1 for idxs in twins if all(oks[i] for i in idxs)) / float(len(twins))
                    if twins
                    else acc
                )
                reg = 0.015 * sum(x * x for x in w) / float(n_f)
                return acc + 0.35 * tw + 0.06 * (msum / float(len(oks))) - reg

            best_w = [self._weights[k] if active[k] else 0.0 for k in range(n_f)]
            best_o = _obj(best_w)
            grid = (0.0, 0.25, 0.5, 0.9, 1.4, 2.0, 2.8)
            for _r in range(3):
                imp = False
                for k in range(n_f):
                    if not active[k]:
                        continue
                    for g in grid:
                        if abs(g - best_w[k]) < 1e-9:
                            continue
                        trial = list(best_w)
                        trial[k] = g
                        o = _obj(trial)
                        if o > best_o + 1e-6:
                            best_o = o
                            best_w = trial
                            imp = True
                if not imp:
                    break
            self._weights = best_w

        return {
            "weights": {name: round(w, 4) for name, w in zip(WINO_FEATURE_NAMES, self._weights)},
            "role_pair_table_entries": len(self._role_pair_counts),
            "opt_blank_table_entries": len(self._opt_blank_counts),
            "cal_items": len(cal_recs),
        }

    def predict(self, item: WinoItem) -> str:
        """Predict ``'1'`` or ``'2'`` for one WinoGrande item (strictly stateless)."""
        fv = self.extract_diff_features(item)
        score = sum(
            self._weights[k] * (fv[k] / self._feat_std[k])
            for k in range(len(WINO_FEATURE_NAMES))
        )
        return "1" if score >= 0.0 else "2"
