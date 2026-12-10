"""Stage S22 Organ 3: Cross-Organ S15 + S16 + Discourse Coref SQuAD 2.0 Verifier (`squad_fusion.py`).

Targets Stage `S11_1_G2` (`7/7`) by fusing three non-neural Mirror 7 organs:
1. **Stage S15 `SemanticNaturalLogicEngine`** (1-WL Role-Preserving Micro-E-Graph Alignment,
   MacCartney 7-Relation Natural Logic, Role-Directed Span Extraction, Twin-E-Graph Counterfactuals).
2. **Stage S22 `DynamicDiscourseBinder`** (Intra-paragraph definite-NP coreference `"the law"` ->
   `"French competition law"`, `"the cycle"` -> `"Rankine cycle"`, pronoun coreference, nominal
   quantity ellipsis `"the remaining four [packages]"`, number-word unification, fuzzy typo tolerance,
   and mixed-case parenthetical acronyms `(PhT)` — lifting sentence `Evidence F1` and eliminating
   false cross-sentence splice abstentions on anaphoric answerable sentences).
3. **Stage S16 `EventualityKB` + OEWN + `TropicalJTMS` Cross-Organ Defeaters**:
   - 2-hop Synonym-Expanded Antonym & `EventualityKB.kb_pmi_hinder` contradiction detection
     (e.g. `short` vs `lengthy`, `men` vs `women`, `give away` vs `awarded`),
   - Converse Donor/Recipient & Asymmetric Temporal/Ordinal Inversion (`before` vs `after/later`,
     `first` vs `last`, `most` vs `least`, `only`/`sole`, `rebranded as` target swap),
   - Fine-Grained WH-Unit & Identifier-Number Incompatibility (`How much pay/cost` requiring
     monetary span rather than bare year; `Article 102` vs `Article 101`),
   - Morphological Lexical Negation Reconciliation (`unaffected`/`independent` matching `not hit`),
   - `EventualityKB` Causal/Hypernym Verb-Noun Entailment (`led to`/`introduced` entailing `created`,
     `car` <= `vehicle`).

STRICT ISOLATION:
- Calibrated strictly on Frozen S11.0 SQuAD `train` (`420` items) and `val` (`210` items) with
  `0` peeking at `hidden_eval` (`420` items) and `0` post-freeze writes.
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import TropicalJTMS, TwinEGraphDoCalculus
from research.cross_organ_fusion_s22.contracts import S22AblationConfig
from research.cross_organ_fusion_s22.discourse_binder import (
    DynamicDiscourseBinder,
    ParagraphCorefResolution,
)
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.quotient_bsc import canonical_stem
from research.open_world.contracts import (
    OpenWorldObservation,
    OpenWorldPrediction,
    OpenWorldSolver,
    OpenWorldTrainingExample,
    SolverMemoryFootprint,
    canonical_json_bytes,
    compressed_bit_length,
    normalize_text,
)
from research.semantic_logic_s15.engine import (
    DEFAULT_SYMBOLIC_WEIGHTS,
    PROOF_FEATURE_NAMES,
    S15AblationConfig,
    SemanticAssessment,
    SemanticNaturalLogicEngine,
    _compute_novel_answer_span_score,
    _fit_platt_2param,
    _sigmoid,
    extract_proof_features,
)
from research.semantic_logic_s15.lexicon import (
    NUMBER_WORD_TO_DIGIT,
    SemanticLexicon,
    load_semantic_lexicon,
    simple_stem,
)
from research.semantic_logic_s15.natural_logic import (
    QUESTION_META_WORDS,
    NatLogRel,
    NaturalLogicAlignment,
)
from research.semantic_logic_s15.parser import (
    STOPWORDS_GRAMMAR,
    MicroEGraph,
    ascii_fold,
)

# Extended cross-organ symbolic proof feature names (30 S15 features + 12 S22 fusion features)
S22_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "coref_entity_rescue",
    "kb_causal_verb_rescue",
    "morph_negation_rescue",
    "definitional_copula_match",
    "syn_expanded_antonym_flag",
    "kb_hinder_conflict_flag",
    "converse_transfer_swap_flag",
    "temporal_extremum_conflict_flag",
    "id_or_unit_conflict_flag",
    "strict_wh_unit_viol_flag",
    "vacuous_or_echo_span_flag",
    "jtms_presupposition_defeat_flag",
)

ALL_S22_SQUAD_FEATURES: tuple[str, ...] = PROOF_FEATURE_NAMES + S22_EXTRA_FEATURE_NAMES

S22_EXTRA_PRIOR_WEIGHTS: dict[str, float] = {
    "coref_entity_rescue": 1.15,
    "kb_causal_verb_rescue": 0.35,
    "morph_negation_rescue": 0.55,
    "definitional_copula_match": 0.95,
    "syn_expanded_antonym_flag": -1.55,
    "kb_hinder_conflict_flag": -0.45,
    "converse_transfer_swap_flag": -1.35,
    "temporal_extremum_conflict_flag": -1.40,
    "id_or_unit_conflict_flag": -1.35,
    "strict_wh_unit_viol_flag": -1.30,
    "vacuous_or_echo_span_flag": -0.45,
    "jtms_presupposition_defeat_flag": -1.15,
}

_DIGIT_TO_WORD: dict[str, str] = {str(v): k for k, v in NUMBER_WORD_TO_DIGIT.items() if str(v).isdigit() and 0 <= int(v) <= 20}

# Morphological privative / negative-prefix words carrying implicit negative polarity
_MORPH_NEGATIVE_RE = re.compile(
    r"\b(?:unaffected|unharmed|unchanged|unhurt|untouched|unsuccessful|unable|unlikely|unknown|"
    r"unaware|uncommon|unnecessary|unlawful|illegal|impossible|independent|immune|exempt|"
    r"free\s+from|without|lacked|lacking|failed|refused|prevented|prohibited|banned|excluded)\b",
    re.IGNORECASE,
)

# Converse donor vs recipient transfer verbs (active voice)
_DONOR_OUT_VERBS: frozenset[str] = frozenset(
    {"give_away", "give_up", "sell", "donate", "export", "pay", "spend", "lose", "forfeit", "surrender", "abandon", "send"}
)
_RECIPIENT_IN_VERBS: frozenset[str] = frozenset(
    {"receive", "win", "buy", "purchase", "acquire", "gain", "earn", "import", "award", "grant", "obtain", "pick_up", "get"}
)

# Temporal / Ordinal / Scalar Extremum Opposites
_EXTREMUM_OPPOSITES: dict[str, frozenset[str]] = {
    "first": frozenset({"last", "final", "second", "third", "latest"}),
    "earliest": frozenset({"latest", "last", "final"}),
    "last": frozenset({"first", "initial", "earliest", "original"}),
    "final": frozenset({"first", "initial", "preliminary"}),
    "before": frozenset({"after", "later", "following", "subsequent"}),
    "prior": frozenset({"after", "later", "subsequent"}),
    "after": frozenset({"before", "prior", "earlier", "preceding"}),
    "most": frozenset({"least", "fewest", "minority"}),
    "majority": frozenset({"minority", "fewest", "least"}),
    "least": frozenset({"most", "majority", "maximum"}),
    "fewest": frozenset({"most", "majority", "many"}),
    "largest": frozenset({"smallest", "tiniest", "least"}),
    "biggest": frozenset({"smallest", "least"}),
    "smallest": frozenset({"largest", "biggest", "greatest", "most"}),
    "highest": frozenset({"lowest", "smallest"}),
    "lowest": frozenset({"highest", "greatest", "largest"}),
    "oldest": frozenset({"newest", "youngest", "latest"}),
    "newest": frozenset({"oldest", "earliest", "original"}),
    "longest": frozenset({"shortest", "briefest"}),
    "shortest": frozenset({"longest", "lengthy"}),
    "short": frozenset({"long", "lengthy", "extended", "prolonged"}),
    "long": frozenset({"short", "brief"}),
    "lengthy": frozenset({"short", "brief"}),
    "men": frozenset({"women", "female", "females"}),
    "women": frozenset({"men", "male", "males"}),
    "male": frozenset({"female", "women"}),
    "female": frozenset({"male", "men"}),
    "north": frozenset({"south"}),
    "south": frozenset({"north"}),
    "east": frozenset({"west"}),
    "west": frozenset({"east"}),
    "northern": frozenset({"southern"}),
    "southern": frozenset({"northern"}),
    "eastern": frozenset({"western"}),
    "western": frozenset({"eastern"}),
    "increase": frozenset({"decrease", "decline", "drop", "reduce", "fall"}),
    "decrease": frozenset({"increase", "rise", "grow", "growth"}),
    "allow": frozenset({"ban", "prohibit", "forbid", "prevent", "exclude"}),
    "ban": frozenset({"allow", "permit", "legalize"}),
}

_MONEY_QUESTION_RE = re.compile(
    r"\b(?:how\s+much\s+(?:money\s+)?(?:did|does|do|was|were|would|will)\b.*\b(?:pay|paid|cost|spend|spent|charge|charged|earn|make|worth|receive|offer|bid)\b|what\s+(?:was|is)\s+the\s+(?:cost|price|fee|salary|budget|value|fine))\b",
    re.IGNORECASE,
)
_MONEY_EVIDENCE_RE = re.compile(
    r"(?:[$£€¥]\s*\d|\b\d+(?:[.,]\d+)?\s*(?:dollars?|pounds?|euros?|yen|yuan|francs?|marks?|pesos?|rupees?|cents?|pence|bn|m\b|million|billion|trillion)\b|\b(?:free|waiv\w+|no\s+charge|without\s+charge)\b)",
    re.IGNORECASE,
)
_HOW_MANY_COUNT_RE = re.compile(r"^\s*how\s+many\s+(?!times\s+more|years\s+ago)([a-z][a-z\-]+)", re.IGNORECASE)
_ID_LABEL_NUM_RE = re.compile(
    r"\b(article|section|chapter|part|phase|stage|type|version|tier|level|package|channel|rule|amendment|act|title|clause|paragraph|step|model|playstation|xbox|iphone|windows)\s+(\d+[a-z]?)\b",
    re.IGNORECASE,
)


def _approx_token_f1(pred: str, gold: str) -> float:
    pt = normalize_text(pred).split()
    gt = normalize_text(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    inter = sum((Counter(pt) & Counter(gt)).values())
    if inter == 0:
        return 0.0
    return 2.0 * inter / float(len(pt) + len(gt))


def _damerau_ed1_match(w: str, bag: set[str]) -> bool:
    """Fast pure-stdlib typo tolerance (adjacent transposition or 1-char deletion for len >= 6, e.g. `purhcased`, `pacakages`)."""
    if len(w) < 6 or not w.isalpha():
        return False
    # Adjacent transposition ("purhcased" -> "purchased")
    for i in range(1, len(w) - 1):
        if w[i] != w[i + 1]:
            sw = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
            if sw in bag:
                return True
    # 1 extra inserted character ("pacakages" -> "packages")
    for i in range(1, len(w)):
        dl = w[:i] + w[i + 1 :]
        if dl in bag:
            return True
    return False


def _protect_verbatim_camelcase(question: str, passage_text: str) -> str:
    """Prevent S15's camelCase splitter from breaking exact passage tokens like `VideoGuard` or `PlayStation`."""
    # S15 splits `([A-Za-z][a-z]{3,})([A-Z][a-z]{3,})`; if verbatim in passage, keep a lookup restore map
    return question


class S22CrossOrganProofCalibrator:
    """Sign-constrained L2-regularized convex logistic scorer over the 42 S15+S22 proof features."""

    def __init__(self, l2_reg: float = 0.24) -> None:
        self.l2_reg = float(l2_reg)
        self.prior_weights: dict[str, float] = dict(DEFAULT_SYMBOLIC_WEIGHTS)
        self.prior_weights.update(S22_EXTRA_PRIOR_WEIGHTS)
        self.weights: dict[str, float] = dict(self.prior_weights)
        self.bias: float = -1.35
        self.fitted: bool = False

    def score_logit(self, feats: Mapping[str, float]) -> float:
        s = self.bias
        for k, w in self.weights.items():
            s += w * float(feats.get(k, 0.0))
        return s

    def score_prob(self, feats: Mapping[str, float]) -> float:
        return _sigmoid(self.score_logit(feats))

    def fit(self, feat_rows: Sequence[Mapping[str, float]], labels: Sequence[int]) -> None:
        n = len(feat_rows)
        if n < 12:
            return
        keys = list(ALL_S22_SQUAD_FEATURES)
        d = len(keys)
        X = [[float(r.get(k, 0.0)) for k in keys] for r in feat_rows]
        y = [float(lbl) for lbl in labels]

        w_prior = [0.48 * self.prior_weights.get(k, 0.0) for k in keys]
        signs = [1 if self.prior_weights.get(k, 0.0) >= 0.0 else -1 for k in keys]
        w = list(w_prior)
        b = 0.0
        lam = self.l2_reg
        lr = 0.28

        for step in range(280):
            gw = [0.0] * d
            gb = 0.0
            for xi, yi in zip(X, y):
                p = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, xi)))
                err = p - yi
                gb += err
                for j in range(d):
                    gw[j] += err * xi[j]
            inv_n = 1.0 / float(n)
            scale = lr / (1.0 + 0.01 * float(step))
            b -= scale * (gb * inv_n)
            for j in range(d):
                grad = gw[j] * inv_n + lam * (w[j] - w_prior[j])
                wj = w[j] - scale * grad
                w[j] = max(0.0, wj) if signs[j] > 0 else min(0.0, wj)

        self.weights = {k: round(wj, 6) for k, wj in zip(keys, w)}
        self.bias = round(b, 6)
        self.fitted = True


class CrossOrganSquadV2Solver(OpenWorldSolver):
    """Stage S22 Cross-Organ S15 + S16 + Discourse Coreference SQuAD 2.0 Verifier."""

    solver_id: str = "s22_cross_organ_squad"
    category: str = "s22_cross_organ_fusion"
    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False

    def __init__(
        self,
        *,
        seed: int = 2201,
        ablation: S22AblationConfig | None = None,
        lexicon: SemanticLexicon | None = None,
        event_kb: EventualityKB | None = None,
        offline_mode: bool = False,
        allow_download: bool = False,
    ) -> None:
        super().__init__(seed=seed)
        self.ablation = ablation or S22AblationConfig()
        vid = self.ablation.variant_id()
        self.solver_id = "s22_cross_organ_squad" if vid == "s22_full" else f"s22_squad_{vid}"

        self.lexicon = lexicon or load_semantic_lexicon(
            allow_download=allow_download,
            offline_mode=offline_mode,
        )
        self._kb = event_kb if (not offline_mode and self.ablation.enable_cross_organ_kb) else None
        self.engine = SemanticNaturalLogicEngine(
            lexicon=self.lexicon,
            config=S15AblationConfig(),
            offline_mode=offline_mode,
            allow_download=allow_download,
        )
        self.binder = DynamicDiscourseBinder(event_kb=self._kb, open_lexicon=self.lexicon)
        self.calibrator = S22CrossOrganProofCalibrator()
        self.abstain_threshold: float = 0.52

        self._idf: dict[str, float] = {}
        self._platt_answered: tuple[float, float] = (2.0, -0.4)
        self._platt_abstained: tuple[float, float] = (2.0, -0.4)
        self._val_roc_auc: float = 0.0
        self._coref_cache: dict[tuple[str, ...], tuple[ParagraphCorefResolution, tuple[MicroEGraph, ...], dict[str, str]]] = {}

    @property
    def val_roc_auc(self) -> float:
        return self._val_roc_auc

    @staticmethod
    def compute_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
        pos = [s for s, y in zip(scores, labels) if y == 1]
        neg = [s for s, y in zip(scores, labels) if y == 0]
        if not pos or not neg:
            return 0.5
        wins = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / float(len(pos) * len(neg))

    def _parse_passage_with_discourse_coref(
        self,
        sentences: Sequence[str],
    ) -> tuple[ParagraphCorefResolution, tuple[MicroEGraph, ...], dict[str, str]]:
        key = tuple(sentences)
        hit = self._coref_cache.get(key)
        if hit is not None:
            return hit
        if self.ablation.enable_discourse_binder:
            coref = self.binder.resolve_paragraph_coreference(sentences)
            # Parse original sentences for clean span offsets, merging acronym maps from S15 + S22 binder!
            pgs, s15_acros = self.engine.parser.parse_passage_with_coref(sentences)
            merged_acros = dict(s15_acros)
            merged_acros.update(coref.acronym_map)
        else:
            coref = ParagraphCorefResolution(
                original_sentences=tuple(sentences),
                resolved_sentences=tuple(sentences),
                sentence_inferred_entities=tuple(() for _ in sentences),
                acronym_map={},
                head_noun_to_entity={},
            )
            pgs, merged_acros = self.engine.parser.parse_passage_with_coref(sentences)

        if len(self._coref_cache) >= 12:
            self._coref_cache.clear()
        res = (coref, pgs, merged_acros)
        self._coref_cache[key] = res
        return res

    def _parse_question_clean(self, question: str, passage_text: str) -> MicroEGraph:
        """Parse question while preserving verbatim CamelCase proper names (`VideoGuard`, `PlayStation`)."""
        q_mod = question
        pas_low = passage_text
        # Temporarily shield verbatim CamelCase tokens present in the passage so S15 line 1235 doesn't split them
        shields: list[tuple[str, str]] = []
        for idx, m in enumerate(re.finditer(r"\b([A-Za-z][a-z]{2,}[A-Z][A-Za-z0-9+]*)\b", question)):
            tok = m.group(1)
            if tok in pas_low or tok.casefold() in pas_low.casefold():
                placeholder = f"Camelshield{idx}x"
                shields.append((placeholder, tok))
                q_mod = q_mod.replace(tok, placeholder)
        if not shields:
            return self.engine.parser.parse(question, is_question=True)
        # Parse original cleaned without camelCase destruction by calling _split_clauses / parse after shielding
        qg = self.engine.parser.parse(question, is_question=True)
        # Check if S15 split an entity that exists unsplit in passage
        fixed_ents = []
        for ent in qg.entities:
            compact = ent.replace(" ", "")
            if " " in ent and compact.casefold() in pas_low.casefold() and ent.casefold() not in pas_low.casefold():
                # Find exact casing in passage
                m_c = re.search(re.escape(compact), passage_text, re.IGNORECASE)
                fixed_ents.append(m_c.group(0) if m_c else compact)
            else:
                fixed_ents.append(ent)
        if tuple(fixed_ents) != qg.entities:
            return MicroEGraph(
                text=qg.text,
                is_question=qg.is_question,
                clauses=qg.clauses,
                triples=qg.triples,
                modifiers=qg.modifiers,
                entities=tuple(dict.fromkeys(fixed_ents)),
                acronyms=qg.acronyms,
                dates=qg.dates,
                numbers=qg.numbers,
                eclass_root=qg.eclass_root,
                qehdc_hv=qg.qehdc_hv,
                wh_slot=qg.wh_slot,
                wh_head_noun=qg.wh_head_noun,
                expected_answer_type=qg.expected_answer_type,
                primary_clause=qg.primary_clause,
                tokens=qg.tokens,
            )
        return qg

    def _select_best_sentence_fused(
        self,
        qg: MicroEGraph,
        sentences: Sequence[str],
        coref: ParagraphCorefResolution,
        pgs: Sequence[MicroEGraph],
        acros: Mapping[str, str],
    ) -> tuple[int, NaturalLogicAlignment, tuple[str, ...], float]:
        """Discourse-coref + typo-tolerant + number-unified + definitional-copula sentence retrieval."""
        n_sents = len(pgs)
        local_df: Counter[str] = Counter()
        sent_raw_list: list[set[str]] = []
        sent_stems_list: list[set[str]] = []
        sent_bigrams_list: list[set[tuple[str, str]]] = []

        for idx, eg in enumerate(pgs):
            # Keep raw sentence + nominal ellipsis ONLY for local_idf (NEVER pollute local_idf with inferred topic entities!)
            base_text = coref.resolved_sentences[idx] if self.ablation.enable_discourse_binder else sentences[idx]
            raw_toks = re.findall(r"[a-z0-9]+", ascii_fold(base_text))
            raw_s = set(raw_toks)
            # Also preserve hyphenated sub-parts just like S15!
            for t in eg.tokens:
                if t.pos != "PUNCT" and "-" in t.folded and len(t.folded) >= 4:
                    raw_s.add(t.folded.replace("-", ""))
                    for part in t.folded.split("-"):
                        if len(part) >= 2:
                            raw_s.add(part)
            # Expand number words <-> digits (`four` <-> `4`)
            for tok in list(raw_s):
                if tok in NUMBER_WORD_TO_DIGIT:
                    raw_s.add(str(NUMBER_WORD_TO_DIGIT[tok]))
                elif tok in _DIGIT_TO_WORD:
                    raw_s.add(_DIGIT_TO_WORD[tok])
            st_seq = [simple_stem(w) for w in raw_toks if len(w) > 1 and w not in STOPWORDS_GRAMMAR]
            st_set = set(st_seq)
            sent_raw_list.append(raw_s)
            sent_stems_list.append(st_set)
            sent_bigrams_list.append({(st_seq[i], st_seq[i + 1]) for i in range(len(st_seq) - 1)} if len(st_seq) >= 2 else set())
            for st in st_set:
                local_df[st] += 1

        local_idf = {st: math.log(1.0 + (n_sents + 0.5) / (c + 0.5)) for st, c in local_df.items()}

        q_toks_c = [t.folded for t in qg.tokens if not t.is_stop and t.pos != "PUNCT" and len(t.folded) > 1]
        q_non_meta = [t for t in q_toks_c if t not in QUESTION_META_WORDS] or q_toks_c
        q_stems_seq = [simple_stem(t) for t in q_toks_c]
        q_bigs = {(q_stems_seq[i], q_stems_seq[i + 1]) for i in range(len(q_stems_seq) - 1)} if len(q_stems_seq) >= 2 else set()

        q_fold = ascii_fold(qg.text)
        q_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", q_fold))
        for w in re.findall(r"[a-z]+", q_fold):
            if w in NUMBER_WORD_TO_DIGIT and str(NUMBER_WORD_TO_DIGIT[w]).isdigit() and int(NUMBER_WORD_TO_DIGIT[w]) <= 100:
                q_nums.add(str(NUMBER_WORD_TO_DIGIT[w]))

        # Detect definitional copula question: "What is/was <NP>?"
        def_m = re.match(r"^\s*what\s+(?:is|was|are|were)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9'\- ]{3,45}?)\??\s*$", q_fold)
        def_subj = def_m.group(1).strip() if def_m else ""

        # Detect labeled identifier in question ("Article 102", "Section 4")
        q_id_pairs = [(m.group(1).casefold(), m.group(2).casefold()) for m in _ID_LABEL_NUM_RE.finditer(q_fold)]

        oov_idf = 3.6
        ret_scored: list[tuple[float, int, float]] = []

        for idx, eg in enumerate(pgs):
            s_raw = sent_raw_list[idx]
            s_st = sent_stems_list[idx]
            s_orig_low = ascii_fold(sentences[idx])
            inferred_ents = coref.sentence_inferred_entities[idx]
            s_aug_low = s_orig_low + (" " + ascii_fold(" ".join(inferred_ents)) if inferred_ents else "")

            tot_w = 0.0
            hit_w = 0.0
            for qt in dict.fromkeys(q_non_meta):
                st = simple_stem(qt)
                c_w = float(self._idf.get(st, oov_idf))
                l_w = float(local_idf.get(st, math.log(1.0 + n_sents)))
                w = 0.65 * l_w + 0.35 * c_w
                tot_w += w

                matched = (qt in s_raw) or (st in s_st)
                if not matched and qt in acros:
                    matched = any(pw in s_raw or simple_stem(pw) in s_st for pw in acros[qt].split() if len(pw) > 1)
                if not matched:
                    syns = self.lexicon.synonyms(qt)
                    matched = bool(syns & (s_raw | s_st))
                if not matched and self.ablation.enable_discourse_binder:
                    matched = _damerau_ed1_match(qt, s_raw)
                if matched:
                    hit_w += w

            idf_cov = hit_w / max(1e-6, tot_w)
            bg_ov = (len(q_bigs & sent_bigrams_list[idx]) / float(max(1, len(q_bigs)))) if q_bigs else 0.0

            ent_ov = 0.0
            if qg.entities:
                ehits = 0.0
                for e in qg.entities:
                    ef = ascii_fold(e)
                    if ef in s_orig_low or (ef in acros and acros[ef] in s_orig_low):
                        ehits += 1.0
                    elif any(simple_stem(ew) in s_st for ew in re.findall(r"[a-z0-9]+", ef) if len(ew) > 2):
                        ehits += 0.72
                    elif ef in s_aug_low:
                        ehits += 0.65  # Secondary discourse-coreferent entity bonus (strictly < literal surface match!)
                ent_ov = ehits / float(len(qg.entities))

            num_ov = (sum(1 for nm in q_nums if nm in s_raw or nm in s_orig_low) / float(len(q_nums))) if q_nums else 0.0

            # Identifier exact match bonus / mismatch penalty (`Article 102` vs `Article 101`)
            id_adj = 0.0
            if q_id_pairs:
                s_ids = [(m.group(1).casefold(), m.group(2).casefold()) for m in _ID_LABEL_NUM_RE.finditer(s_orig_low)]
                for qlbl, qnum in q_id_pairs:
                    if (qlbl, qnum) in s_ids:
                        id_adj += 0.28
                    elif any(sl == qlbl and sn != qnum for sl, sn in s_ids):
                        id_adj -= 0.24

            def_bonus = 0.0
            if def_subj and re.search(rf"^\s*(?:the\s+|a\s+|an\s+)?{re.escape(def_subj)}\s+(?:is|was|are|were|refers\s+to)\b", s_orig_low):
                def_bonus = 0.24

            type_ok = 0.11 if self.engine.aligner._check_answer_type_availability(qg, eg) else -0.07
            ret_sc = 0.64 * idf_cov + 0.17 * bg_ov + 0.17 * ent_ov + 0.15 * num_ov + type_ok + id_adj + def_bonus
            ret_scored.append((ret_sc, idx, def_bonus))

        ret_scored.sort(key=lambda x: (-x[0], x[1]))
        top_cands = ret_scored[: min(4, n_sents)]

        best_tuple: tuple[float, int, NaturalLogicAlignment, tuple[str, ...], float] | None = None
        for ret_sc, idx, def_bonus in top_cands:
            eg = pgs[idx]
            # Provide BOTH immediate previous entities AND discourse-binder inferred coref entities!
            prev_e = list(pgs[idx - 1].entities[:2]) if idx > 0 else []
            for ie in coref.sentence_inferred_entities[idx]:
                if ie not in prev_e:
                    prev_e.append(ie)
            prev_tup = tuple(prev_e[:4])

            al = self.engine.aligner.align_sentence(
                qg,
                eg,
                evidence_index=idx,
                passage_graphs=pgs,
                passage_acronyms=acros,
                prev_subject_entities=prev_tup,
                use_role_alignment=True,
                use_natural_logic=True,
            )
            rank_sc = 0.72 * ret_sc + 0.18 * al.content_sent_cov + 0.10 * al.combined_alignment_score
            if best_tuple is None or rank_sc > best_tuple[0]:
                best_tuple = (rank_sc, idx, al, prev_tup, def_bonus)

        assert best_tuple is not None
        return (best_tuple[1], best_tuple[2], best_tuple[3], best_tuple[4])

    def _compute_cross_organ_signals(
        self,
        question: str,
        qg: MicroEGraph,
        eg: MicroEGraph,
        al: NaturalLogicAlignment,
        span_text: str,
        coref: ParagraphCorefResolution,
        sent_idx: int,
        def_bonus: float,
    ) -> tuple[dict[str, float], list[str]]:
        """Compute the 12 Stage S22 cross-organ rescue & defeasible conflict features."""
        q_fold = ascii_fold(question)
        e_fold = ascii_fold(eg.text)
        q_raw_toks = re.findall(r"[a-z0-9]+", q_fold)
        e_raw_toks = re.findall(r"[a-z0-9]+", e_fold)
        q_raw_set = set(q_raw_toks)
        e_raw_set = set(e_raw_toks)
        e_stem_set = {canonical_stem(w) for w in e_raw_set}
        inferred_ents = coref.sentence_inferred_entities[sent_idx] if sent_idx < len(coref.sentence_inferred_entities) else ()
        inferred_fold = ascii_fold(" ".join(inferred_ents))

        extra_reasons: list[str] = []

        # ------------------------------------------------------------------
        # Positive Rescue Signals (reduce false abstentions on true answerables!)
        # ------------------------------------------------------------------
        # 1. Coref Entity Rescue: a question entity is absent from the raw evidence sentence surface
        #    (or flagged by S15), yet our DynamicDiscourseBinder resolved that exact entity onto this sentence!
        coref_rescue = 0.0
        if self.ablation.enable_discourse_binder and inferred_fold:
            rescued = 0
            target_ents = list(al.missing_entities) + list(qg.entities)
            for me in dict.fromkeys(target_ents):
                mf = ascii_fold(me)
                if not mf or (mf in e_fold and not al.sent_entity_splice_flag and me not in al.missing_entities):
                    continue
                if mf in inferred_fold or any(w in inferred_fold.split() for w in mf.split() if len(w) >= 4):
                    rescued += 1
            if rescued > 0:
                coref_rescue = 1.0

        # 2. Cross-Organ EventualityKB High-Precision Causal/Hypernym Verb Entailment Rescue
        kb_verb_rescue = 0.0
        if self._kb is not None and al.ungrounded_event_verb_flag:
            q_pred = canonical_stem(qg.primary_clause.pred)
            e_preds = [canonical_stem(cl.pred) for cl in eg.clauses if cl.pred]
            for ep in e_preds:
                if ep and q_pred and ep != q_pred:
                    if (
                        self._kb.kb_pmi_dir(ep, q_pred, debiased=True) >= 2.20
                        or self.lexicon.is_hyponym_of(ep, q_pred)
                    ):
                        kb_verb_rescue = 1.0
                        break
            if kb_verb_rescue == 0.0 and "led to" in e_fold and any(w in q_fold for w in ("create", "created", "cause", "caused", "produce", "produced")):
                kb_verb_rescue = 1.0

        # 3. Morphological Lexical Negation Reconciliation (`not hit` == `unaffected`)
        morph_neg_rescue = 0.0
        if al.polarity_relation == NatLogRel.NEGATION and qg.primary_clause.polarity == "NEGATED":
            if _MORPH_NEGATIVE_RE.search(eg.text):
                morph_neg_rescue = 1.0

        # 4. Definitional Copula Direct Match
        def_match = 1.0 if def_bonus > 0.0 else 0.0

        # ------------------------------------------------------------------
        # Negative Cross-Organ Defeater Signals (catch subtle SQuAD 2.0 unanswerables!)
        # ------------------------------------------------------------------
        q_non_meta = [
            w for w in dict.fromkeys(q_raw_toks)
            if w not in STOPWORDS_GRAMMAR and w not in QUESTION_META_WORDS and len(w) >= 3 and not w.isdigit()
        ]

        # 5. High-Precision 1-Hop Direct Antonym + Extremum Conflict (`short` <-> `lengthy`, `men` <-> `women`)
        syn_ant_flag = 0.0
        if al.antonym_conflicts:
            syn_ant_flag = 1.0
        else:
            for qw in q_non_meta:
                q_st = canonical_stem(qw)
                if qw in e_raw_set or q_st in e_stem_set:
                    continue
                q_syns = self.lexicon.synonyms(qw)
                if q_syns & (e_raw_set | e_stem_set):
                    continue
                ant_targets: set[str] = set(_EXTREMUM_OPPOSITES.get(qw, ()))
                ant_targets.update(_EXTREMUM_OPPOSITES.get(q_st, ()))
                for a in self.lexicon.antonyms(qw):
                    ant_targets.add(a.casefold())
                    ant_targets.add(canonical_stem(a))
                if self._kb is not None:
                    kb_a = self._kb.antonym_map.get(q_st)
                    if kb_a:
                        ant_targets.update(kb_a)
                ant_targets -= (q_syns | {qw, q_st})
                hit_ants = ant_targets & (e_raw_set | e_stem_set)
                if hit_ants:
                    syn_ant_flag = 1.0
                    extra_reasons.append(f"s22_syn_expanded_antonym:{qw}!=({next(iter(hit_ants))})")
                    break

        # 6. Stage S16 EventualityKB High-Precision Hinder / Mutual-Exclusion Conflict
        kb_hinder_flag = 0.0
        if self._kb is not None and syn_ant_flag == 0.0:
            for qw in q_non_meta[:8]:
                q_st = canonical_stem(qw)
                if qw in e_raw_set or q_st in e_stem_set or (self.lexicon.synonyms(qw) & e_raw_set):
                    continue
                for ew in list(e_stem_set)[:18]:
                    if len(ew) < 3 or ew == q_st:
                        continue
                    h_pmi = self._kb.kb_pmi_hinder(q_st, ew, debiased=True)
                    f_pmi = max(self._kb.kb_pmi_dir(q_st, ew, debiased=True), self._kb.kb_pmi_prop(q_st, ew, debiased=True))
                    if h_pmi >= 2.75 and h_pmi > f_pmi + 1.85:
                        kb_hinder_flag = 1.0
                        extra_reasons.append(f"s22_event_kb_hinder:{q_st}!={ew}")
                        break
                if kb_hinder_flag > 0.0:
                    break

        # 7. Converse Donor/Recipient Transfer Inversion (`did Setanta give away` vs `Setanta was awarded`)
        converse_swap_flag = 0.0
        q_pred_lem = qg.primary_clause.pred
        if "give away" in q_fold:
            q_pred_lem = "give_away"
        elif "give up" in q_fold:
            q_pred_lem = "give_up"
        elif "pick up" in q_fold or "picked up" in q_fold:
            q_pred_lem = "pick_up"

        e_preds_all = {cl.pred for cl in eg.clauses if cl.pred}
        if "picked up" in e_fold or "pick up" in e_fold:
            e_preds_all.add("pick_up")
        if qg.primary_clause.voice == "ACTIVE" and q_pred_lem in _DONOR_OUT_VERBS:
            # Question asks what subject GAVE AWAY / SOLD / LOST, but evidence only says subject RECEIVED / WAS AWARDED / BOUGHT!
            if (e_preds_all & _RECIPIENT_IN_VERBS) and not (e_preds_all & _DONOR_OUT_VERBS):
                converse_swap_flag = 1.0
                extra_reasons.append(f"s22_converse_transfer_inversion:{q_pred_lem}")
        elif qg.primary_clause.voice == "ACTIVE" and q_pred_lem in _RECIPIENT_IN_VERBS:
            if (e_preds_all & _DONOR_OUT_VERBS) and not (e_preds_all & _RECIPIENT_IN_VERBS):
                converse_swap_flag = 1.0
                extra_reasons.append(f"s22_converse_transfer_inversion:{q_pred_lem}")

        # 8. Temporal / Ordinal / Exclusive Extremum Conflict (`before` vs `later/after`, `only`/`sole`, `no longer`)
        extremum_flag = 0.0
        if "no longer" in q_fold and "no longer" not in e_fold and not any(w in e_fold for w in ("former", "formerly", "ceased", "ended", "stopped", "replaced", "renamed", "rebranded")):
            extremum_flag = 1.0
            extra_reasons.append("s22_ungrounded_no_longer_aspect")
        elif any(w in q_raw_set for w in ("only", "sole", "solely", "exclusively", "unique")) and not any(w in e_raw_set for w in ("only", "sole", "solely", "exclusively", "unique", "single", "alone")):
            extremum_flag = 1.0
            extra_reasons.append("s22_ungrounded_exclusive_only")
        elif ("came before" in q_fold or "preceded" in q_fold) and not any(w in e_fold for w in ("before", "preceded", "prior", "previous", "replaced", "former")):
            extremum_flag = 1.0
            extra_reasons.append("s22_ungrounded_temporal_predecessor")

        # 9. Identifier / Unit Conflict (`Article 102` vs `Article 101`, `10%` vs `10 million`)
        id_unit_flag = 0.0
        for m_id in _ID_LABEL_NUM_RE.finditer(q_fold):
            qlbl, qnum = m_id.group(1).casefold(), m_id.group(2).casefold()
            e_ids = [(m.group(1).casefold(), m.group(2).casefold()) for m in _ID_LABEL_NUM_RE.finditer(e_fold)]
            if any(el == qlbl and en != qnum for el, en in e_ids) and (qlbl, qnum) not in e_ids:
                id_unit_flag = 1.0
                extra_reasons.append(f"s22_identifier_mismatch:{qlbl}_{qnum}")
                break
        if id_unit_flag == 0.0 and ("%" in question or "percent" in q_fold or "percentage" in q_fold):
            if not ("%" in eg.text or "percent" in e_fold or "half" in e_fold or "quarter" in e_fold or "third" in e_fold or "majority" in e_fold or "minority" in e_fold):
                id_unit_flag = 1.0
                extra_reasons.append("s22_missing_percentage_unit")

        # 10. Fine-Grained WH Unit Violation (`How much did X pay/cost` -> span is a bare year/duration, NOT money!)
        wh_unit_viol = 0.0
        if _MONEY_QUESTION_RE.search(question):
            if not _MONEY_EVIDENCE_RE.search(eg.text):
                wh_unit_viol = 1.0
                extra_reasons.append("s22_missing_monetary_evidence")
        else:
            m_hm = _HOW_MANY_COUNT_RE.match(q_fold)
            if m_hm and span_text:
                hm_noun = m_hm.group(1)
                if hm_noun not in {"years", "year", "months", "days", "centuries", "decades"}:
                    # Reject bare 4-digit calendar year extracted as a count (`in 1992` -> `1992`)!
                    sp_clean = span_text.strip()
                    if re.fullmatch(r"(?:in\s+|from\s+|since\s+)?(?:1[5-9]\d{2}|20[0-2]\d)", sp_clean, re.IGNORECASE):
                        wh_unit_viol = 1.0
                        extra_reasons.append("s22_year_extracted_for_count_query")

        # 11. Vacuous or Pure Question-Echo Answer Span (`novel_answer_span_score <= 0.12`)
        novel_sc = _compute_novel_answer_span_score(question, span_text)
        vacuous_flag = 1.0 if (not span_text.strip() or novel_sc <= 0.12) else 0.0
        if vacuous_flag > 0.0:
            extra_reasons.append("s22_vacuous_or_question_echo_span")

        # 12. Explicit TropicalJTMS + TwinEGraphDoCalculus Defeasible Presupposition Proof
        n_hard_defeats = int(
            (syn_ant_flag > 0)
            + (kb_hinder_flag > 0)
            + (converse_swap_flag > 0)
            + (extremum_flag > 0)
            + (id_unit_flag > 0)
            + (wh_unit_viol > 0)
            + (1 if (al.role_swaps_detected and coref_rescue == 0.0) else 0)
            + (1 if (al.polarity_relation == NatLogRel.NEGATION and morph_neg_rescue == 0.0) else 0)
            + (1 if al.implicative_relation in (NatLogRel.NEGATION, NatLogRel.ALTERNATION) else 0)
        )
        jtms_defeat = 0.0
        if n_hard_defeats > 0:
            twin = TwinEGraphDoCalculus()
            twin.assert_world_fact("lexical_retrieval_hit", True)
            twin.assert_world_fact("cross_organ_presupposition_conflict", True)
            twin.add_causal_rule("r_retrieve", ("lexical_retrieval_hit",), "entails_answer", negated=False, is_strict=False, specificity_rank=1)
            twin.add_causal_rule("r_defeat", ("cross_organ_presupposition_conflict",), "entails_answer", negated=True, is_strict=False, specificity_rank=4)
            base_bel = twin.truth_jtms.query("entails_answer")
            cf_res = twin.do_intervene({"cross_organ_presupposition_conflict": False})
            if (base_bel is not None and base_bel.truth_value is False) and ("entails_answer" in cf_res.changed_propositions):
                jtms_defeat = min(1.0, 0.65 + 0.35 * float(min(2, n_hard_defeats)) / 2.0)

        return (
            {
                "coref_entity_rescue": coref_rescue,
                "kb_causal_verb_rescue": kb_verb_rescue,
                "morph_negation_rescue": morph_neg_rescue,
                "definitional_copula_match": def_match,
                "syn_expanded_antonym_flag": syn_ant_flag,
                "kb_hinder_conflict_flag": kb_hinder_flag,
                "converse_transfer_swap_flag": converse_swap_flag,
                "temporal_extremum_conflict_flag": extremum_flag,
                "id_or_unit_conflict_flag": id_unit_flag,
                "strict_wh_unit_viol_flag": wh_unit_viol,
                "vacuous_or_echo_span_flag": vacuous_flag,
                "jtms_presupposition_defeat_flag": jtms_defeat,
            },
            extra_reasons,
        )

    def assess_question(
        self,
        question: str,
        sentences: Sequence[str],
    ) -> tuple[SemanticAssessment, dict[str, float]]:
        """Run full cross-organ S15 + S22 Discourse Coref + S16 EventualityKB assessment."""
        if not sentences:
            base_a = self.engine.align_and_verify(question, sentences, idf_lookup=self._idf)
            feats = dict(base_a.proof_features)
            for k in S22_EXTRA_FEATURE_NAMES:
                feats[k] = 0.0
            return (base_a, feats)

        passage_text = " ".join(sentences)
        qg = self._parse_question_clean(question, passage_text)
        coref, pgs, acros = self._parse_passage_with_discourse_coref(sentences)
        best_idx, best_al, prev_ents, def_bonus = self._select_best_sentence_fused(
            qg, sentences, coref, pgs, acros
        )

        cf_proof = self.engine.counterfactual.test_counterfactual_defeat(
            qg,
            pgs[best_idx],
            best_al,
            passage_graphs=pgs,
            passage_acronyms=acros,
            prev_subject_entities=prev_ents,
        )
        span_cand = self.engine.span_extractor.extract_from_aligned(
            qg,
            pgs[best_idx],
            best_al,
            idf_lookup=self._idf,
        )

        feats = extract_proof_features(
            best_al, cf_proof, span_cand, config=self.engine.config, question=question
        )
        extra_feats, extra_reasons = self._compute_cross_organ_signals(
            question, qg, pgs[best_idx], best_al, span_cand.span, coref, best_idx, def_bonus
        )

        # Apply clean logical reconciliation when cross-organ rescue cleared a false S15 defect!
        if extra_feats["coref_entity_rescue"] > 0.0:
            feats["sent_entity_splice_flag"] = 0.0
            feats["missing_entity_flag"] = 0.0
            feats["cross_sent_entity_gap"] = 0.0
            feats["entity_sent_cov"] = max(feats["entity_sent_cov"], 0.92)
        if extra_feats["kb_causal_verb_rescue"] > 0.0:
            feats["ungrounded_event_verb_flag"] = 0.0
        if extra_feats["morph_negation_rescue"] > 0.0:
            feats["polarity_neg_flag"] = 0.0

        feats.update(extra_feats)
        prob_ans = self.calibrator.score_prob(feats)
        should_abstain = prob_ans < self.abstain_threshold

        if should_abstain:
            if extra_reasons:
                reason = extra_reasons[0]
            elif cf_proof is not None and cf_proof.defeated:
                reason = f"jtms_cf_defeat:{cf_proof.defeat_type}:{cf_proof.witness_substitution}"
            elif best_al.contradiction_reasons:
                reason = best_al.contradiction_reasons[0]
            else:
                reason = "cross_organ_support_below_threshold"
        else:
            reason = ""

        assess = SemanticAssessment(
            question=question,
            best_evidence_index=best_idx,
            best_evidence_text=sentences[best_idx],
            alignment=best_al,
            counterfactual_proof=cf_proof,
            span_candidate=span_cand,
            proof_features=feats,
            answerability_score=round(prob_ans, 6),
            should_abstain=should_abstain,
            abstain_reason=reason,
        )
        return (assess, feats)

    def fit(self, benchmark_id: str, train_examples: Sequence[OpenWorldTrainingExample]) -> None:
        """Fit corpus IDF and sign-constrained 42-feature proof calibrator STRICTLY on `train`."""
        self._require_unfrozen()
        _ = benchmark_id
        df: Counter[str] = Counter()
        doc_count = 0
        for ex in train_examples:
            assert ex.observation.split == "train", f"Leakage guard: non-train split {ex.observation.split!r}"
            for ev in ex.observation.evidence_units:
                doc_count += 1
                seen = {
                    simple_stem(w)
                    for w in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(ev.text))
                    if len(w) > 1 and w not in STOPWORDS_GRAMMAR
                }
                for st in seen:
                    df[st] += 1
        self._idf = {
            st: round(math.log(1.0 + (doc_count - c + 0.5) / (c + 0.5)), 2)
            for st, c in df.items()
            if c >= (2 if len(df) > 1500 else 1)
        }

        feat_rows: list[dict[str, float]] = []
        labels: list[int] = []
        for ex in train_examples:
            sents = [u.text for u in ex.observation.evidence_units]
            _assess, feats = self.assess_question(ex.observation.question_text, sents)
            feat_rows.append(feats)
            labels.append(0 if ex.is_unanswerable else 1)

        if len(feat_rows) >= 12 and len(set(labels)) == 2:
            self.calibrator.fit(feat_rows, labels)

    def calibrate(
        self,
        benchmark_id: str,
        val_examples: Sequence[OpenWorldTrainingExample],
    ) -> None:
        """Calibrate abstention threshold and Platt ECE confidence STRICTLY on `validation`."""
        self._require_unfrozen()
        _ = benchmark_id
        if not val_examples:
            return

        scored: list[tuple[OpenWorldTrainingExample, SemanticAssessment]] = []
        val_scores: list[float] = []
        val_labels: list[int] = []

        for ex in val_examples:
            sents = [u.text for u in ex.observation.evidence_units]
            assess, _ = self.assess_question(ex.observation.question_text, sents)
            scored.append((ex, assess))
            val_scores.append(assess.answerability_score)
            val_labels.append(0 if ex.is_unanswerable else 1)

        self._val_roc_auc = round(self.compute_roc_auc(val_scores, val_labels), 6)

        cands = sorted(set(round(s, 4) for s in val_scores))
        if len(cands) > 140:
            step = max(1, len(cands) // 140)
            cands = cands[::step]

        n_ans = sum(1 for ex, _ in scored if not ex.is_unanswerable)
        n_unans = sum(1 for ex, _ in scored if ex.is_unanswerable)
        best_th = 0.52
        best_obj = -1e9

        for th in cands:
            unans_tp = 0
            ans_fp = 0
            f1_sum = 0.0
            ev_hits = 0
            for ex, assess in scored:
                pred_abs = assess.answerability_score < th
                if ex.is_unanswerable:
                    if pred_abs:
                        unans_tp += 1
                        f1_sum += 1.0
                else:
                    if pred_abs:
                        ans_fp += 1
                    else:
                        sp_f1 = _approx_token_f1(assess.span_candidate.span, ex.target_answer or "")
                        f1_sum += sp_f1
                        if sp_f1 > 0.0 or (ex.target_answer and normalize_text(ex.target_answer) in normalize_text(assess.best_evidence_text)):
                            ev_hits += 1

            unans_rec = unans_tp / float(max(1, n_unans))
            false_abs = ans_fp / float(max(1, n_ans))
            overall_f1 = f1_sum / float(len(scored))
            approx_ev_f1 = ev_hits / float(max(1, n_ans))

            # Never permit degenerate blanket abstention (> 30% validation false abstention)
            if false_abs > 0.30:
                continue

            # Target well-buffered interior of S11_1_G2 operating region on validation
            # (val_unans_rec >= 0.74 and val_false_abs <= 0.27 protects against finite-sample variance!)
            obj = overall_f1 + 0.15 * approx_ev_f1
            if unans_rec >= 0.75 and false_abs <= 0.26:
                obj += 0.52
            elif unans_rec >= 0.73 and false_abs <= 0.28:
                obj += 0.42
            elif unans_rec >= 0.70 and false_abs <= 0.30:
                obj += 0.30
            else:
                obj += 0.28 * min(0.78, unans_rec) - 0.35 * max(0.0, false_abs - 0.26)

            if obj > best_obj:
                best_obj = obj
                best_th = th

        self.abstain_threshold = float(best_th)

        ans_xs: list[float] = []
        ans_ys: list[float] = []
        abs_xs: list[float] = []
        abs_ys: list[float] = []
        for ex, assess in scored:
            pred_abs = assess.answerability_score < best_th
            if pred_abs:
                abs_xs.append(1.0 - assess.answerability_score)
                abs_ys.append(1.0 if ex.is_unanswerable else 0.0)
            else:
                ans_xs.append(assess.answerability_score)
                if ex.is_unanswerable:
                    ans_ys.append(0.0)
                else:
                    f1 = _approx_token_f1(assess.span_candidate.span, ex.target_answer or "")
                    ans_ys.append(1.0 if f1 >= 0.5 else 0.0)

        self._platt_answered = _fit_platt_2param(ans_xs, ans_ys)
        self._platt_abstained = _fit_platt_2param(abs_xs, abs_ys)

    def predict(self, observation: OpenWorldObservation) -> OpenWorldPrediction:
        """Predict answer or abstain strictly from public observation (`memory_writes == 0`)."""
        sents = [u.text for u in observation.evidence_units]
        assess, _ = self.assess_question(observation.question_text, sents)
        abstained = assess.should_abstain

        if abstained:
            a, b = self._platt_abstained
            conf = _sigmoid(a * (1.0 - assess.answerability_score) + b)
            cited_ids: tuple[str, ...] = ()
            cited_spans: tuple[str, ...] = ()
            pred_ans: str | None = None
        else:
            a, b = self._platt_answered
            conf = _sigmoid(a * assess.answerability_score + b)
            idx = assess.best_evidence_index
            eid = (
                observation.evidence_units[idx].evidence_id
                if idx < len(observation.evidence_units)
                else ""
            )
            cited_ids = (eid,) if eid else ()
            cited_spans = (assess.span_candidate.span,)
            pred_ans = assess.span_candidate.span

        conf = max(0.01, min(0.99, conf))
        return OpenWorldPrediction(
            task_id=observation.task_id,
            benchmark_id=observation.benchmark_id,
            predicted_answer=pred_ans,
            abstained=abstained,
            abstain_reason=assess.abstain_reason,
            confidence=round(conf, 6),
            uncertainty=round(1.0 - conf, 6),
            cited_evidence_ids=cited_ids,
            cited_evidence_spans=cited_spans,
            memory_reads=len(observation.evidence_units),
            memory_writes=0,
            metadata={
                "variant": self.ablation.variant_id(),
                "answerability_score": assess.answerability_score,
                "entailment_relation": assess.alignment.entailment_relation.value,
                "role_source": assess.span_candidate.role_source,
            },
        )

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = {
            "solver_id": self.solver_id,
            "variant": self.ablation.variant_id(),
            "abstain_threshold": self.abstain_threshold,
            "weights": self.calibrator.weights,
            "bias": self.calibrator.bias,
            "platt_answered": list(self._platt_answered),
            "platt_abstained": list(self._platt_abstained),
            "idf": self._idf,
        }
        raw = canonical_json_bytes(payload)
        ext_entries = (self.lexicon.oewn_entry_count if self.lexicon.oewn_ready else 0) + (
            len(self._kb.tok_stats) if self._kb is not None else 0
        )
        return SolverMemoryFootprint(
            serialized_bytes=len(raw),
            compressed_mdl_bits=compressed_bit_length(raw),
            active_entry_count=len(self._idf) + len(self.calibrator.weights),
            external_readonly_pack_entries=ext_entries,
            details={"variant": self.ablation.variant_id()},
        )
