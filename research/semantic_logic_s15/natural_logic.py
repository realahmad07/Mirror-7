"""Stage S15 1-WL Role-Preserving Graph Alignment + MacCartney Natural-Logic Entailment Verifier.

Implements:
1. Exact MacCartney & Manning (2009) 7-Relation Natural-Logic Algebra
   (≡ EQUIV, ⊑ FORWARD, ⊒ REVERSE, ^ NEGATION, | ALTERNATION, ⌣ COVER, # INDEPENDENCE)
   with monotonicity projection (↑ upward, ↓ downward, ↕ non-monotone) and the exact
   7x7 relational join composition table.
2. Mirror 7's K-Hop 1-WL Relational Role Mapper (``WeisfeilerLemanAnalogicalMapper``)
   applied to role-labeled Micro-E-Graph triples + QE-HDC similarity.
3. Role-preserving alignment across predicates, arg0/arg1, directional PPs (pp_from/pp_to/pp_of/
   pp_location/pp_time), modifier-head edges, superlatives, quantifiers, polarity/implicatives,
   calendar dates, numbers, and taxonomic containment (e.g., ``Sicily`` vs ``city in Sicily``,
   ``Warsaw`` vs ``Warsaw Palace``).

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ stdlib + ``mirror_crystal.quotient_egraph_resonator`` ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import (
    WeisfeilerLemanAnalogicalMapper,
    sim_q16_10240,
)
from research.semantic_logic_s15.lexicon import (
    NUMBER_WORD_TO_DIGIT,
    SemanticLexicon,
    simple_stem,
)
from research.semantic_logic_s15.parser import (
    AUX_VERBS,
    DETERMINERS,
    MONTH_MAP,
    PREPOSITIONS,
    STOPWORDS_GRAMMAR,
    SUPERLATIVE_WORDS,
    WH_WORDS,
    ClauseFrame,
    MicroEGraph,
    ModifierEdge,
    ParsedDate,
    ascii_fold,
)


# ---------------------------------------------------------------------------
# 1. Exact MacCartney (2009) 7-Relation Natural-Logic Algebra
# ---------------------------------------------------------------------------


class NatLogRel(str, Enum):
    """MacCartney & Manning (2009) seven basic natural-logic relations."""

    EQUIV = "≡"        # x == y (bidirectional entailment)
    FORWARD = "⊑"      # x entails y (x is strictly more specific than y)
    REVERSE = "⊒"      # y entails x (x is strictly more general than y)
    NEGATION = "^"     # exhaustive contradiction (x and y are exact complements)
    ALTERNATION = "|"  # mutual exclusion, non-exhaustive (antonyms, co-hyponyms)
    COVER = "⌣"        # exhaustive, non-exclusive
    INDEPENDENCE = "#" # logically independent / ungrounded


class Monotonicity(str, Enum):
    UPWARD = "↑"
    DOWNWARD = "↓"
    NON_MONOTONE = "↕"


def project_monotonicity(rel: NatLogRel, mono: Monotonicity) -> NatLogRel:
    """MacCartney monotonicity projection function ρ(rel, mono)."""
    if mono == Monotonicity.UPWARD:
        return rel
    if mono == Monotonicity.DOWNWARD:
        if rel == NatLogRel.FORWARD:
            return NatLogRel.REVERSE
        if rel == NatLogRel.REVERSE:
            return NatLogRel.FORWARD
        if rel == NatLogRel.ALTERNATION:
            return NatLogRel.COVER
        if rel == NatLogRel.COVER:
            return NatLogRel.ALTERNATION
        return rel  # EQUIV, NEGATION, INDEPENDENCE invariant under downward projection
    # Non-monotone (exact cardinalities, 'only', 'exactly')
    if rel in (NatLogRel.EQUIV, NatLogRel.NEGATION):
        return rel
    return NatLogRel.INDEPENDENCE


# Exact MacCartney & Manning (2009) Table 1: 7x7 Relational Join Table (r1 ⋈ r2)
_JOIN_TABLE: dict[tuple[NatLogRel, NatLogRel], NatLogRel] = {
    # EQUIV row
    (NatLogRel.EQUIV, NatLogRel.EQUIV): NatLogRel.EQUIV,
    (NatLogRel.EQUIV, NatLogRel.FORWARD): NatLogRel.FORWARD,
    (NatLogRel.EQUIV, NatLogRel.REVERSE): NatLogRel.REVERSE,
    (NatLogRel.EQUIV, NatLogRel.NEGATION): NatLogRel.NEGATION,
    (NatLogRel.EQUIV, NatLogRel.ALTERNATION): NatLogRel.ALTERNATION,
    (NatLogRel.EQUIV, NatLogRel.COVER): NatLogRel.COVER,
    (NatLogRel.EQUIV, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
    # FORWARD row
    (NatLogRel.FORWARD, NatLogRel.EQUIV): NatLogRel.FORWARD,
    (NatLogRel.FORWARD, NatLogRel.FORWARD): NatLogRel.FORWARD,
    (NatLogRel.FORWARD, NatLogRel.REVERSE): NatLogRel.INDEPENDENCE,
    (NatLogRel.FORWARD, NatLogRel.NEGATION): NatLogRel.ALTERNATION,
    (NatLogRel.FORWARD, NatLogRel.ALTERNATION): NatLogRel.ALTERNATION,
    (NatLogRel.FORWARD, NatLogRel.COVER): NatLogRel.INDEPENDENCE,
    (NatLogRel.FORWARD, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
    # REVERSE row
    (NatLogRel.REVERSE, NatLogRel.EQUIV): NatLogRel.REVERSE,
    (NatLogRel.REVERSE, NatLogRel.FORWARD): NatLogRel.INDEPENDENCE,
    (NatLogRel.REVERSE, NatLogRel.REVERSE): NatLogRel.REVERSE,
    (NatLogRel.REVERSE, NatLogRel.NEGATION): NatLogRel.COVER,
    (NatLogRel.REVERSE, NatLogRel.ALTERNATION): NatLogRel.INDEPENDENCE,
    (NatLogRel.REVERSE, NatLogRel.COVER): NatLogRel.COVER,
    (NatLogRel.REVERSE, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
    # NEGATION row
    (NatLogRel.NEGATION, NatLogRel.EQUIV): NatLogRel.NEGATION,
    (NatLogRel.NEGATION, NatLogRel.FORWARD): NatLogRel.COVER,
    (NatLogRel.NEGATION, NatLogRel.REVERSE): NatLogRel.ALTERNATION,
    (NatLogRel.NEGATION, NatLogRel.NEGATION): NatLogRel.EQUIV,
    (NatLogRel.NEGATION, NatLogRel.ALTERNATION): NatLogRel.REVERSE,
    (NatLogRel.NEGATION, NatLogRel.COVER): NatLogRel.FORWARD,
    (NatLogRel.NEGATION, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
    # ALTERNATION row
    (NatLogRel.ALTERNATION, NatLogRel.EQUIV): NatLogRel.ALTERNATION,
    (NatLogRel.ALTERNATION, NatLogRel.FORWARD): NatLogRel.INDEPENDENCE,
    (NatLogRel.ALTERNATION, NatLogRel.REVERSE): NatLogRel.ALTERNATION,
    (NatLogRel.ALTERNATION, NatLogRel.NEGATION): NatLogRel.FORWARD,
    (NatLogRel.ALTERNATION, NatLogRel.ALTERNATION): NatLogRel.INDEPENDENCE,
    (NatLogRel.ALTERNATION, NatLogRel.COVER): NatLogRel.FORWARD,
    (NatLogRel.ALTERNATION, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
    # COVER row
    (NatLogRel.COVER, NatLogRel.EQUIV): NatLogRel.COVER,
    (NatLogRel.COVER, NatLogRel.FORWARD): NatLogRel.COVER,
    (NatLogRel.COVER, NatLogRel.REVERSE): NatLogRel.INDEPENDENCE,
    (NatLogRel.COVER, NatLogRel.NEGATION): NatLogRel.REVERSE,
    (NatLogRel.COVER, NatLogRel.ALTERNATION): NatLogRel.REVERSE,
    (NatLogRel.COVER, NatLogRel.COVER): NatLogRel.INDEPENDENCE,
    (NatLogRel.COVER, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
    # INDEPENDENCE row
    (NatLogRel.INDEPENDENCE, NatLogRel.EQUIV): NatLogRel.INDEPENDENCE,
    (NatLogRel.INDEPENDENCE, NatLogRel.FORWARD): NatLogRel.INDEPENDENCE,
    (NatLogRel.INDEPENDENCE, NatLogRel.REVERSE): NatLogRel.INDEPENDENCE,
    (NatLogRel.INDEPENDENCE, NatLogRel.NEGATION): NatLogRel.INDEPENDENCE,
    (NatLogRel.INDEPENDENCE, NatLogRel.ALTERNATION): NatLogRel.INDEPENDENCE,
    (NatLogRel.INDEPENDENCE, NatLogRel.COVER): NatLogRel.INDEPENDENCE,
    (NatLogRel.INDEPENDENCE, NatLogRel.INDEPENDENCE): NatLogRel.INDEPENDENCE,
}


def join_relations(r1: NatLogRel, r2: NatLogRel) -> NatLogRel:
    """Compose two MacCartney natural-logic relations via the exact 7x7 join table."""
    return _JOIN_TABLE[(r1, r2)]


def compose_relation_chain(rels: Sequence[NatLogRel]) -> NatLogRel:
    """Fold a sequence of MacCartney relations left-to-right."""
    if not rels:
        return NatLogRel.EQUIV
    acc = rels[0]
    for r in rels[1:]:
        acc = join_relations(acc, r)
    return acc


def quantifier_relation(premise_q: str, hyp_q: str) -> NatLogRel:
    """Natural-logic entailment between quantifiers (``all ⊑ most ⊑ some``, ``no ^ some``)."""
    pq = premise_q.upper()
    hq = hyp_q.upper()
    if pq == hq or hq == "NONE":
        return NatLogRel.EQUIV
    if pq == "NONE":
        if hq in ("SOME", "EXACT_NUM"):
            return NatLogRel.EQUIV
        if hq in ("ALL", "ONLY", "MOST"):
            return NatLogRel.REVERSE  # Unquantified premise does not entail universal/exclusive claim
        if hq == "NO":
            return NatLogRel.NEGATION
        return NatLogRel.INDEPENDENCE
    order = {"ALL": 4, "ONLY": 4, "MOST": 3, "SOME": 2, "FEW": 1}
    if pq == "NO" and hq in order:
        return NatLogRel.NEGATION if hq == "SOME" else NatLogRel.ALTERNATION
    if hq == "NO" and pq in order:
        return NatLogRel.NEGATION if pq == "SOME" else NatLogRel.ALTERNATION
    if pq == "ONLY" and hq == "ALL":
        return NatLogRel.INDEPENDENCE
    if hq == "ONLY" and pq != "ONLY":
        return NatLogRel.REVERSE  # "some/all" does NOT entail "only"
    if pq in order and hq in order:
        if order[pq] > order[hq]:
            return NatLogRel.FORWARD  # e.g., ALL ⊑ SOME
        if order[pq] < order[hq]:
            return NatLogRel.REVERSE  # e.g., SOME ⊒ ALL (does NOT entail!)
    return NatLogRel.INDEPENDENCE


# Question meta words that express the WH query rather than a factual constraint
QUESTION_META_WORDS: frozenset[str] = frozenset(
    {
        "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
        "name", "kind", "type", "sort", "form", "many", "much", "long", "far",
        "often", "old", "year", "years", "date", "month", "months", "day", "days",
        "week", "weeks", "time", "times", "number", "percentage", "percent",
        "term", "word", "phrase", "title", "called", "named", "known", "mean",
        "means", "describe", "describes", "described", "refer", "refers", "referred",
        "happen", "happened", "occur", "occurred", "take", "took", "place",
        "example", "examples", "thing", "things", "way", "ways", "reason", "reasons",
        "amount", "total", "portion", "part", "country", "city", "person", "people",
        "company", "group", "organization", "organisation", "action", "event", "area",
        "region", "place", "location", "status", "brand", "product", "system",
        "service", "platform", "device", "body", "element", "elements", "source",
        "sources", "factor", "factors", "feature", "features", "result", "effect",
        "cause", "purpose", "goal", "role", "position", "process", "method",
        "do", "does", "did", "be", "is", "are", "was", "were", "have", "has", "had",
        "can", "could", "would", "should", "will", "might", "may", "become", "became",
        "get", "got", "make", "made", "use", "used", "using", "give", "given",
    }
)

_ANAPHORA_SUBJECT_WORDS: frozenset[str] = frozenset(
    {"it", "its", "he", "his", "she", "her", "they", "their", "this", "that", "these", "those"}
)


_CENTURY_WORD_TO_NUM: dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "twenty-first": 21,
}

_HIGH_SPECIFICITY_EVENT_VERBS: frozenset[str] = frozenset(
    {
        "born", "die", "marry", "divorce", "found", "establish", "invent",
        "discover", "create", "build", "construct", "destroy", "demolish", "kill",
        "murder", "assassinate", "win", "lose", "elect", "appoint", "resign",
        "conquer", "capture", "invade", "publish", "release", "patent",
        "rename", "rebrand", "retire", "graduate", "immigrate", "emigrate",
        "ban", "outlaw", "legalize", "abolish", "repeal", "enact",
    }
)

_STRICT_SUPERLATIVE_RESTRICTORS: frozenset[str] = frozenset(
    {
        "fewest", "least", "smallest", "largest", "biggest", "oldest", "newest",
        "longest", "shortest", "highest", "lowest", "fastest", "slowest",
        "earliest", "latest", "closest", "farthest", "furthest", "best", "worst",
        "only", "sole", "solely", "exclusively", "unique", "original",
        "predecessor", "successor",
    }
)

_FACTUAL_ASSERTION_WORDS: frozenset[str] = frozenset(
    {"actually", "really", "proven", "proved", "confirmed", "definitively", "certainly"}
)

_EPISTEMIC_HEDGE_WORDS: frozenset[str] = frozenset(
    {
        "theory", "theorized", "theorised", "suggested", "alleged", "allegedly",
        "claimed", "believed", "hypothesized", "unproved", "unproven", "uncertain",
        "unclear", "speculated", "rumored", "rumoured", "reputed", "supposed",
        "supposedly", "hypothesis", "conjecture", "conjectured",
    }
)


def _parse_century_num(cent_str: str) -> int | None:
    if not cent_str:
        return None
    low = cent_str.casefold().replace("century", "").strip()
    m = re.match(r"^(\d{1,2})(?:st|nd|rd|th)?$", low)
    if m:
        return int(m.group(1))
    return _CENTURY_WORD_TO_NUM.get(low)


def _parse_year_range(year_str: str) -> tuple[int, int] | None:
    if not year_str:
        return None
    clean = year_str.replace("\u2013", "-").replace("\u2014", "-").strip()
    m_rng = re.fullmatch(r"(\d{4})-(\d{2,4})", clean)
    if m_rng:
        y1 = int(m_rng.group(1))
        y2_s = m_rng.group(2)
        y2 = int(y2_s) if len(y2_s) == 4 else int(m_rng.group(1)[:2] + y2_s)
        return (min(y1, y2), max(y1, y2))
    m_single = re.fullmatch(r"(\d{4})", clean)
    if m_single:
        y = int(m_single.group(1))
        return (y, y)
    return None


def _date_entails(ed: ParsedDate, qd: ParsedDate) -> bool:
    """Return True iff premise date ``ed`` entails hypothesis date ``qd`` (including year ⊑ century & year ∈ range)."""
    # Century check: premise year 1672 entails hypothesis '17th century' ((1672-1)//100 + 1 == 17)
    if qd.century:
        qc = _parse_century_num(qd.century)
        ec = _parse_century_num(ed.century)
        if ec is not None and qc is not None:
            if ec != qc:
                return False
        elif qc is not None and ed.year:
            yr = _parse_year_range(ed.year)
            if yr is None:
                return False
            c1 = (yr[0] - 1) // 100 + 1
            c2 = (yr[1] - 1) // 100 + 1
            if not (c1 <= qc <= c2):
                return False
        else:
            return False

    # Year check: exact year match OR hypothesis year contained inside premise year range (e.g. 1348 in 1346-1353)
    if qd.year:
        if not ed.year:
            return False
        if qd.year != ed.year and qd.year not in ed.year:
            qr = _parse_year_range(qd.year)
            er = _parse_year_range(ed.year)
            if qr is None or er is None or not (er[0] <= qr[0] and qr[1] <= er[1]):
                return False

    if qd.month and qd.month != ed.month:
        return False
    if qd.day and qd.day != ed.day:
        return False
    return True


def _content_words(phrase: str) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(phrase)):
        w = raw[:-2] if raw.endswith("'s") else raw
        if len(w) > 1 and w not in STOPWORDS_GRAMMAR and w not in WH_WORDS:
            out.append(w)
    return out


@dataclass(frozen=True)
class RoleMatchDetail:
    role: str
    q_filler: str
    e_filler: str
    relation: NatLogRel
    score: float
    note: str = ""


_GENERIC_DEGREE_MODS: frozenset[str] = frozenset(
    {
        "widespread", "large", "small", "major", "minor", "new", "old", "other",
        "many", "several", "various", "certain", "general", "particular", "specific",
        "great", "good", "main", "common", "different", "similar", "current", "former",
        "known", "famous", "public", "private", "local", "national", "recent", "early",
        "late", "modern", "ancient", "primary", "secondary", "high", "low", "long",
        "short", "big", "little", "few", "much", "more", "most", "some", "any", "such",
        "deadly", "severe", "serious", "significant", "important", "basic", "simple",
    }
)

_CONCRETE_COMPOUND_HEADS: frozenset[str] = frozenset(
    {
        "palace", "castle", "tower", "building", "bridge", "university", "college",
        "school", "preschool", "hospital", "museum", "church", "cathedral", "station",
        "airport", "port", "mall", "park", "street", "road", "highway", "valley",
        "plateau", "mountain", "river", "lake", "island", "city", "town", "village",
        "district", "massacre", "battle", "war", "treaty", "act", "law", "revolution",
        "election", "award", "prize", "medal", "certificate", "diploma", "fee", "tax",
        "clone", "protocol", "input", "question", "output", "highway", "sidewalk",
        "union", "republic", "kingdom", "court", "parliament", "congress", "senate",
        "legislature", "board", "agency", "company", "corporation", "bank", "network",
        "channel", "newspaper", "magazine", "journal", "book", "film", "movie", "song",
        "album", "virus", "bacterium", "bacteria", "disease", "plague", "epidemic",
    }
)

_CHECKED_NUMBER_WORDS: frozenset[str] = frozenset(
    {
        "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty",
        "seventy", "eighty", "ninety",
    }
)


@dataclass(frozen=True)
class NaturalLogicAlignment:
    """Complete 1-WL Role-Preserving & MacCartney Natural-Logic alignment report for (Q, E)."""

    evidence_index: int
    evidence_text: str
    aligned_clause_id: str
    entailment_relation: NatLogRel
    entails: bool
    contradicted: bool
    wl_structural_sim: float
    qehdc_sim: float
    predicate_relation: NatLogRel
    predicate_score: float
    role_alignment_score: float
    modifier_attachment_score: float
    polarity_relation: NatLogRel
    implicative_relation: NatLogRel
    quantifier_relation: NatLogRel
    date_number_relation: NatLogRel
    entity_sent_cov: float
    entity_pass_cov: float
    content_sent_cov: float
    content_pass_cov: float
    ungrounded_content_frac: float
    ungrounded_in_passage_frac: float
    cross_sentence_content_gap: float
    cross_sentence_entity_gap: float
    exact_lexical_overlap: float
    high_overlap_mismatch_signal: float
    answer_type_satisfied: bool
    role_details: tuple[RoleMatchDetail, ...]
    role_swaps_detected: tuple[str, ...]
    antonym_conflicts: tuple[tuple[str, str], ...]
    modifier_mismatches: tuple[str, ...]
    taxonomic_violations: tuple[str, ...]
    date_mismatches: tuple[str, ...]
    missing_entities: tuple[str, ...]
    missing_numbers: tuple[str, ...]
    ungrounded_content_words: tuple[str, ...]
    contradiction_reasons: tuple[str, ...]
    combined_alignment_score: float
    # Auxiliary signals for counterfactual defeat & downstream callers
    competing_slot_substitutions: tuple[tuple[str, str, str], ...] = ()  # (role, q_val, e_val)
    clause_split_gap: float = 0.0
    spliced_other_sent_frac: float = 0.0
    sent_entity_splice_flag: bool = False
    hard_modifier_conflict_count: int = 0
    ungrounded_superlative_flag: bool = False
    ungrounded_event_verb_flag: bool = False
    modality_mismatch_flag: bool = False


class NaturalLogicAligner:
    """1-WL Role-Preserving Micro-E-Graph Aligner & MacCartney Natural-Logic Verifier."""

    def __init__(self, lexicon: SemanticLexicon) -> None:
        self.lexicon = lexicon
        self._wl = WeisfeilerLemanAnalogicalMapper(hops=2)

    def _expand_acronyms_in_phrase(self, phrase: str, acronyms: Mapping[str, str]) -> str:
        low = ascii_fold(phrase)
        if not acronyms:
            return low
        toks = low.split()
        expanded: list[str] = []
        for t in toks:
            tc = t.strip(".,;:?!()\"'")
            if tc in acronyms:
                expanded.append(acronyms[tc])
            else:
                expanded.append(t)
        return " ".join(expanded)

    def _token_matches_bag(
        self,
        tok: str,
        bag_raw: set[str],
        bag_lemmas: set[str],
        bag_stems: set[str],
        *,
        use_synonyms: bool = True,
        allow_fuzzy: bool = True,
    ) -> tuple[bool, NatLogRel]:
        """Check whether ``tok`` is matched/entailed by a bag of evidence tokens."""
        tf = ascii_fold(tok).strip()
        if tf.endswith("'s"):
            tf = tf[:-2]
        if not tf:
            return True, NatLogRel.EQUIV
        t_num = NUMBER_WORD_TO_DIGIT.get(tf, tf)
        tl = self.lexicon.lemmatize(tf)
        ts = simple_stem(tf)

        if tf in bag_raw or t_num in bag_raw or tl in bag_lemmas or (len(ts) >= 3 and ts in bag_stems):
            return True, NatLogRel.EQUIV

        if use_synonyms:
            syns = self.lexicon.synonyms(tf)
            if syns & (bag_raw | bag_lemmas | bag_stems):
                return True, NatLogRel.EQUIV
            # STRICT POS-scoped, shallow (max 2-hop) noun taxonomic hyponymy ONLY (NEVER cross-POS verb bleed like 'ordinary'->'bear' or 'war'->'fight'!)
            if self.lexicon.oewn_ready and len(tl) >= 4:
                n_ss = self.lexicon.synsets(tl, pos="n")
                v_ss = self.lexicon.synsets(tl, pos="v")
                if n_ss and not v_ss and len(n_ss) <= 3:
                    for cand in bag_lemmas:
                        if len(cand) >= 4 and self.lexicon.is_hyponym_of(cand, tl, pos="n", max_hops=2):
                            return True, NatLogRel.FORWARD

        if allow_fuzzy and len(tf) >= 4 and tf.isalpha():
            for cand in bag_raw:
                if len(cand) >= 4 and cand[0] == tf[0] and self.lexicon.are_equivalent(tf, cand, allow_fuzzy=True):
                    return True, NatLogRel.EQUIV

        return False, NatLogRel.INDEPENDENCE

    def compare_phrases(
        self,
        premise_phrase: str,
        hyp_phrase: str,
        *,
        acronyms: Mapping[str, str] | None = None,
        use_natural_logic: bool = True,
    ) -> tuple[NatLogRel, float]:
        """Compare a premise role filler against a hypothesis role filler in MacCartney Natural Logic.

        Returns ``(NatLogRel(premise -> hyp), similarity_score in [0, 1])``.
        """
        acros = acronyms or {}
        p_exp = self._expand_acronyms_in_phrase(premise_phrase, acros)
        h_exp = self._expand_acronyms_in_phrase(hyp_phrase, acros)
        p_toks = _content_words(p_exp)
        h_toks = _content_words(h_exp)
        if not h_toks:
            return NatLogRel.EQUIV, 1.0
        if not p_toks:
            return NatLogRel.INDEPENDENCE, 0.0

        p_raw = set(p_toks) | {NUMBER_WORD_TO_DIGIT.get(t, t) for t in p_toks}
        p_lemmas = {self.lexicon.lemmatize(t) for t in p_toks}
        p_stems = {simple_stem(t) for t in p_toks}

        # Check taxonomic containment: e.g., premise = "Sicily", hyp = "city in Sicily"
        # or premise = "Warsaw", hyp = "Warsaw Palace"
        h_head = h_toks[-1]
        p_head = p_toks[-1]

        # Direct antonym or co-hyponym on head nouns/modifiers
        if use_natural_logic:
            if self.lexicon.are_antonyms(p_head, h_head):
                return NatLogRel.ALTERNATION, 0.0
            for ht in h_toks:
                if ht in QUESTION_META_WORDS:
                    continue
                hit, _ = self._token_matches_bag(ht, p_raw, p_lemmas, p_stems, use_synonyms=True, allow_fuzzy=True)
                if not hit:
                    for pt in p_toks:
                        if self.lexicon.are_antonyms(pt, ht):
                            return NatLogRel.ALTERNATION, 0.0

        hits = 0
        rels: list[NatLogRel] = []
        missing_h: list[str] = []
        for ht in h_toks:
            ok, rel = self._token_matches_bag(
                ht, p_raw, p_lemmas, p_stems, use_synonyms=use_natural_logic, allow_fuzzy=True
            )
            if ok:
                hits += 1
                rels.append(rel)
            else:
                missing_h.append(ht)

        cov = hits / len(h_toks)
        if cov == 1.0:
            # Check if premise is strictly more specific (FORWARD) or equivalent (EQUIV)
            if any(r == NatLogRel.FORWARD for r in rels):
                return NatLogRel.FORWARD, 0.95
            return NatLogRel.EQUIV, 1.0

        # Taxonomic over-specification check:
        # e.g., premise = "Sicily" vs hyp = "city in Sicily" (or "Warsaw" vs "Warsaw Palace"):
        # `Sicily` matches, but head/qualifier `city` or `Palace` is missing and NOT entailed by `Sicily`!
        if use_natural_logic and hits > 0 and missing_h:
            # Check if any missing token is a co-hyponym of a premise token (e.g. "American Union" vs "European Union", "planet Mars" vs "planet Earth")
            for mh in missing_h:
                for pt in p_toks:
                    if pt in h_toks:
                        continue
                    if self.lexicon.are_cohyponyms(pt, mh):
                        return NatLogRel.ALTERNATION, max(0.0, cov * 0.25)
            # Check if hyp adds an ungrounded head/location qualifier over the matched super-entity ("Warsaw Palace" vs "Warsaw", "city in Sicily" vs "Sicily")
            if (h_head in missing_h) or ("in" in h_exp.split() and missing_h[0] in {"city", "town", "village", "district", "region", "palace", "castle", "university", "airport", "river", "port"}):
                return NatLogRel.REVERSE, cov * 0.45

        if cov == 0.0 and use_natural_logic:
            # Complete disjoint fillers in the same role -> check hypernym/co-hyponym
            if self.lexicon.is_hyponym_of(p_head, h_head):
                return NatLogRel.FORWARD, 0.85
            if self.lexicon.is_hyponym_of(h_head, p_head):
                return NatLogRel.REVERSE, 0.25
            if self.lexicon.are_cohyponyms(p_head, h_head):
                return NatLogRel.ALTERNATION, 0.0
            # Distinct proper-name entities occupying the exact same exclusive slot (e.g. Aristotle vs Galileo, Vilnius vs Warsaw)
            p_has_cap = any(w and w[0].isupper() for w in premise_phrase.split())
            h_has_cap = any(w and w[0].isupper() for w in hyp_phrase.split())
            if p_has_cap and h_has_cap:
                return NatLogRel.ALTERNATION, 0.0

        return (NatLogRel.INDEPENDENCE if cov < 0.5 else NatLogRel.REVERSE), cov

    def _compare_predicates(
        self,
        e_cl: ClauseFrame,
        q_cl: ClauseFrame,
        e_raw: set[str],
        e_lemmas: set[str],
        e_stems: set[str],
        *,
        use_natural_logic: bool = True,
    ) -> tuple[NatLogRel, float]:
        qp = q_cl.pred
        ep = e_cl.pred
        if qp in ("be", "exists", "do", "have", "happen", "occur", "take_place") or not qp:
            return NatLogRel.EQUIV, 0.90

        # Handle phrasal verbs like "give_up", "give_away" explicitly!
        if "_" in qp:
            q_space = qp.replace("_", " ")
            if q_space in ascii_fold(e_cl.text) or qp == ep:
                return NatLogRel.EQUIV, 1.0
            # Antonym check on phrasal verb ("give_up" vs "retain"/"keep"/"pay for", "give_away" vs "award"/"receive")
            if qp in ("give_up", "give_away"):
                if any(w in e_lemmas or w in e_raw for w in ("retain", "keep", "award", "receive", "obtain", "acquire", "win", "buy", "pay", "hold")):
                    return NatLogRel.ALTERNATION, 0.0
                return NatLogRel.INDEPENDENCE, 0.15

        if ep == qp:
            return NatLogRel.EQUIV, 1.0
        if use_natural_logic and self.lexicon.are_antonyms(ep, qp):
            return NatLogRel.ALTERNATION, 0.0
        if use_natural_logic and self.lexicon.verb_entails(ep, qp):
            return NatLogRel.FORWARD if ep != qp else NatLogRel.EQUIV, 0.92

        # Check if Q's predicate appears anywhere in E (e.g. secondary verb, participle, or nominalization!)
        ok, rel = self._token_matches_bag(qp, e_raw, e_lemmas, e_stems, use_synonyms=use_natural_logic, allow_fuzzy=True)
        if ok:
            return rel, 0.85

        # Check if an antonym of Q's predicate appears anywhere in E's verbs/lemmas!
        if use_natural_logic:
            q_ants = self.lexicon.antonyms(qp)
            if q_ants & (e_raw | e_lemmas | e_stems):
                return NatLogRel.ALTERNATION, 0.0

        return NatLogRel.INDEPENDENCE, 0.15

    def _check_dates_and_numbers(
        self,
        q_graph: MicroEGraph,
        e_graph: MicroEGraph,
        passage_raw: set[str],
        passage_dates: Sequence[ParsedDate],
    ) -> tuple[NatLogRel, tuple[str, ...], tuple[str, ...], list[tuple[str, str, str]]]:
        """Exact calendar date (day/month/year) and numeric literal verification."""
        date_mismatches: list[str] = []
        missing_nums: list[str] = []
        competing_subs: list[tuple[str, str, str]] = []
        rel = NatLogRel.EQUIV

        e_raw = {t.folded for t in e_graph.tokens}
        e_norm_nums = {NUMBER_WORD_TO_DIGIT.get(t.folded, t.folded) for t in e_graph.tokens}
        p_norm_nums = {NUMBER_WORD_TO_DIGIT.get(t, t) for t in passage_raw}

        # 1. Structured calendar date checks (including century-contains-year `1672 ⊑ 17th century` & year ranges!)
        for qd in q_graph.dates:
            matched_exact = False
            best_conflict = ""
            best_e_surf = ""
            for ed in e_graph.dates:
                if _date_entails(ed, qd):
                    matched_exact = True
                    break
                # Detect partial match with explicit competing month/day/year/century!
                if qd.month and ed.month and qd.month != ed.month and (qd.year == ed.year or qd.day == ed.day or not qd.year):
                    best_conflict = f"date_month_mismatch:{qd.surface}!={ed.surface}"
                    best_e_surf = ed.surface
                elif qd.day and ed.day and qd.day != ed.day and qd.month == ed.month:
                    best_conflict = f"date_day_mismatch:{qd.surface}!={ed.surface}"
                    best_e_surf = ed.surface
                elif qd.year and ed.year and qd.year != ed.year and not best_conflict:
                    best_conflict = f"date_year_mismatch:{qd.year}!={ed.year}"
                    best_e_surf = ed.surface
                elif qd.century and ed.century and _parse_century_num(qd.century) != _parse_century_num(ed.century) and not best_conflict:
                    best_conflict = f"date_century_mismatch:{qd.surface}!={ed.surface}"
                    best_e_surf = ed.surface

            if not matched_exact:
                # Also check decade containment in raw text (e.g. Q: "1970s" vs E: "1974")
                in_pass = any(_date_entails(pd, qd) for pd in passage_dates)
                if best_conflict:
                    date_mismatches.append(best_conflict)
                    rel = NatLogRel.ALTERNATION
                    competing_subs.append(("pp_time", qd.surface, best_e_surf))
                elif not in_pass:
                    date_mismatches.append(f"ungrounded_date:{qd.surface}")
                    rel = NatLogRel.ALTERNATION if e_graph.dates else NatLogRel.INDEPENDENCE
                    if e_graph.dates:
                        competing_subs.append(("pp_time", qd.surface, e_graph.dates[0].surface))
                else:
                    # Present in another sentence, not in aligned sentence
                    date_mismatches.append(f"cross_sentence_date:{qd.surface}")
                    if rel == NatLogRel.EQUIV:
                        rel = NatLogRel.INDEPENDENCE

        # 2. Numeric literals (including negative signed numbers `-1 != 1`, digit <-> word equivalence, and explicit number words like "three churches"!)
        q_bare_nums = re.findall(r"(?<!\w)-?\d+(?:[.,]\d+)?\b", ascii_fold(q_graph.text))
        e_text_fold = ascii_fold(e_graph.text)
        for num in dict.fromkeys(q_bare_nums):
            # Already handled if part of a verified date
            if any(num in (qd.year, qd.day) for qd in q_graph.dates) and not date_mismatches:
                continue
            n_clean = num.replace(",", "")
            if num.startswith("-"):
                # Negative number MUST match with its minus sign (never match '-1' against '1'!)
                if re.search(r"(?<!\w)" + re.escape(num) + r"\b", e_text_fold):
                    continue
                missing_nums.append(num)
                rel = NatLogRel.ALTERNATION if e_graph.numbers else NatLogRel.INDEPENDENCE
                if e_graph.numbers:
                    competing_subs.append(("quantity", num, e_graph.numbers[0]))
                continue
            if num in e_raw or n_clean in e_norm_nums or re.search(r"(?<!-)\b" + re.escape(num) + r"\b", e_text_fold):
                continue
            if num in passage_raw or n_clean in p_norm_nums:
                missing_nums.append(num)
                if rel == NatLogRel.EQUIV:
                    rel = NatLogRel.INDEPENDENCE
            else:
                missing_nums.append(num)
                rel = NatLogRel.ALTERNATION if e_graph.numbers else NatLogRel.INDEPENDENCE
                if e_graph.numbers:
                    competing_subs.append(("quantity", num, e_graph.numbers[0]))

        # Also check explicit cardinal number words ("two", "three", "four", ...) in Q!
        for tok in q_graph.tokens:
            if tok.lower in _CHECKED_NUMBER_WORDS:
                dig = NUMBER_WORD_TO_DIGIT[tok.lower]
                if tok.lower in e_raw or dig in e_raw or dig in e_norm_nums:
                    continue
                missing_nums.append(tok.lower)
                if rel == NatLogRel.EQUIV:
                    rel = NatLogRel.INDEPENDENCE

        return rel, tuple(date_mismatches), tuple(missing_nums), competing_subs

    def _check_modifiers(
        self,
        q_graph: MicroEGraph,
        e_graph: MicroEGraph,
        acronyms: Mapping[str, str],
        *,
        passage_raw: set[str] | None = None,
        use_natural_logic: bool = True,
    ) -> tuple[float, tuple[str, ...], list[tuple[str, str, str]], int]:
        """Verify every critical (modifier, head) edge in Q against E's modifier edges & local proximity."""
        q_mods = [
            m
            for m in q_graph.modifiers
            if m.modifier not in QUESTION_META_WORDS
            and m.head not in QUESTION_META_WORDS
            and m.modifier not in STOPWORDS_GRAMMAR
            and m.head not in STOPWORDS_GRAMMAR
        ]
        if not q_mods:
            return 1.0, (), [], 0

        p_raw = passage_raw or set()
        e_tokens_folded = [t.folded for t in e_graph.tokens if t.pos != "PUNCT"]
        e_lemmas_seq = [t.lemma for t in e_graph.tokens if t.pos != "PUNCT"]
        e_raw = set(e_tokens_folded)
        e_lemmas = set(e_lemmas_seq)
        e_stems = {simple_stem(t) for t in e_tokens_folded}
        q_ent_words = {w for ent in q_graph.entities for w in _content_words(ent)}

        # Index E's modifiers by head lemma (and synonym/stem)
        e_mods_by_head: dict[str, list[ModifierEdge]] = {}
        for em in e_graph.modifiers:
            e_mods_by_head.setdefault(em.head, []).append(em)
            e_mods_by_head.setdefault(simple_stem(em.head), []).append(em)

        matched_count = 0.0
        mismatches: list[str] = []
        competing_subs: list[tuple[str, str, str]] = []
        hard_conflicts = 0

        for qm in q_mods:
            m_tok = qm.modifier
            h_tok = qm.head
            is_wh_head = bool(
                q_graph.wh_head_noun
                and (h_tok == q_graph.wh_head_noun.casefold() or simple_stem(h_tok) == simple_stem(q_graph.wh_head_noun))
            )
            m_exp = acronyms.get(m_tok, m_tok)
            h_exp = acronyms.get(h_tok, h_tok)

            m_ok, _ = self._token_matches_bag(m_tok, e_raw, e_lemmas, e_stems, use_synonyms=use_natural_logic)
            if not m_ok and m_exp != m_tok:
                m_ok = any(
                    self._token_matches_bag(w, e_raw, e_lemmas, e_stems, use_synonyms=use_natural_logic)[0]
                    for w in _content_words(m_exp)
                )
            h_ok, _ = self._token_matches_bag(h_tok, e_raw, e_lemmas, e_stems, use_synonyms=use_natural_logic)
            if not h_ok and h_exp != h_tok:
                h_ok = any(
                    self._token_matches_bag(w, e_raw, e_lemmas, e_stems, use_synonyms=use_natural_logic)[0]
                    for w in _content_words(h_exp)
                )

            # Case 1: Both modifier and head exist in E -> verify they are ACTUALLY attached AND NOT contradicted by an antonym on the exact same head!
            if m_ok and h_ok:
                cands_e = e_mods_by_head.get(h_tok) or e_mods_by_head.get(simple_stem(h_tok)) or []
                ant_on_same_head = ""
                for ce in cands_e:
                    if use_natural_logic and self.lexicon.are_antonyms(ce.modifier, m_tok):
                        ant_on_same_head = ce.modifier
                        break
                if ant_on_same_head and not any(self.lexicon.are_equivalent(ce.modifier, m_tok) for ce in cands_e):
                    mismatches.append(f"antonym_on_same_head:{m_tok}!={ant_on_same_head}(head={h_tok})")
                    competing_subs.append((f"mod:{qm.kind}:{h_tok}", m_tok, ant_on_same_head))
                    hard_conflicts += 1
                    continue

                direct_edge = False
                for em in e_graph.modifiers:
                    m_eq = self.lexicon.are_equivalent(em.modifier, m_tok) or (em.modifier in _content_words(m_exp))
                    h_eq = self.lexicon.are_equivalent(em.head, h_tok) or (em.head in _content_words(h_exp))
                    rev_eq = self.lexicon.are_equivalent(em.modifier, h_tok) and self.lexicon.are_equivalent(em.head, m_tok)
                    if (m_eq and h_eq) or rev_eq:
                        direct_edge = True
                        break
                if direct_edge:
                    matched_count += 1.0
                    continue

                m_syns = self.lexicon.synonyms(m_tok) if use_natural_logic else {m_tok}
                h_syns = self.lexicon.synonyms(h_tok) if use_natural_logic else {h_tok}
                m_pos = [
                    idx
                    for idx, (tf, tl) in enumerate(zip(e_tokens_folded, e_lemmas_seq))
                    if tf in m_syns or tl in m_syns or self.lexicon.are_equivalent(tf, m_tok)
                ]
                h_pos = [
                    idx
                    for idx, (tf, tl) in enumerate(zip(e_tokens_folded, e_lemmas_seq))
                    if tf in h_syns or tl in h_syns or self.lexicon.are_equivalent(tf, h_tok)
                ]
                if not m_pos or not h_pos:
                    matched_count += 0.75
                    continue
                min_dist = min(abs(a - b) for a in m_pos for b in h_pos)
                if min_dist <= 5:
                    matched_count += 0.90
                else:
                    matched_count += 0.15
                    # Possessive ("du Pont's gunpowder") naturally spans across a subject->verb->object appositive;
                    # don't falsely call possessive edges detached!
                    if not is_wh_head and qm.kind != "possessive":
                        mismatches.append(f"detached_modifier:{m_tok}->{h_tok}(dist={min_dist})")
                        hard_conflicts += 1
                        cands_e = e_mods_by_head.get(h_tok) or e_mods_by_head.get(simple_stem(h_tok)) or []
                        for ce in cands_e:
                            if not self.lexicon.are_equivalent(ce.modifier, m_tok) and ce.modifier not in QUESTION_META_WORDS:
                                competing_subs.append((f"mod:{qm.kind}:{h_tok}", m_tok, ce.modifier))
                                break
                continue

            # Case 2: Head exists in E, but Q's modifier is MISSING in E -> check competing modifier on head in E!
            if h_ok and not m_ok:
                cands_e = e_mods_by_head.get(h_tok) or e_mods_by_head.get(simple_stem(h_tok)) or []
                competing = ""
                for ce in cands_e:
                    if ce.modifier in QUESTION_META_WORDS or self.lexicon.are_equivalent(ce.modifier, m_tok):
                        continue
                    # Skip hyphen-part containment (e.g., "mid" vs "mid-18th", "18th" vs "mid-18th")!
                    if m_tok in ce.modifier.split("-") or ce.modifier in m_tok.split("-"):
                        continue
                    competing = ce.modifier
                    break
                if competing:
                    is_hard_opp = use_natural_logic and (
                        self.lexicon.are_antonyms(competing, m_tok) or self.lexicon.are_cohyponyms(competing, m_tok)
                    )
                    m_is_spliced = (m_tok in p_raw) and (m_tok not in _GENERIC_DEGREE_MODS)
                    m_is_proper_or_num = (m_tok in q_ent_words) or qm.kind in ("superlative", "year_event", "num_noun", "possessive")
                    comp_is_generic = competing in _GENERIC_DEGREE_MODS
                    if is_hard_opp:
                        mismatches.append(f"antonym_or_cohyp_modifier:{m_tok}!={competing}(head={h_tok})")
                        competing_subs.append((f"mod:{qm.kind}:{h_tok}", m_tok, competing))
                        hard_conflicts += 1
                    elif (not is_wh_head) and (not comp_is_generic) and (m_is_spliced or m_is_proper_or_num):
                        mismatches.append(f"substituted_modifier:{m_tok}->{competing}(head={h_tok})")
                        competing_subs.append((f"mod:{qm.kind}:{h_tok}", m_tok, competing))
                        hard_conflicts += 1
                elif qm.kind in ("superlative", "year_event", "possessive") and not is_wh_head:
                    mismatches.append(f"ungrounded_{qm.kind}:{m_tok}->{h_tok}")
                    hard_conflicts += 1
                continue

            # Case 3: Modifier exists in E, but head is MISSING (ONLY for concrete physical/facility/event heads or cross-sentence spliced nouns, NEVER WH-heads or abstract noun paraphrases!)
            if m_ok and not h_ok and not is_wh_head:
                h_is_concrete = (h_tok in _CONCRETE_COMPOUND_HEADS) or (self.lexicon.lemmatize(h_tok) in _CONCRETE_COMPOUND_HEADS)
                h_is_spliced = h_tok in p_raw
                if h_is_concrete or h_is_spliced:
                    mismatches.append(f"ungrounded_compound_head:{m_tok}->{h_tok}")
                    hard_conflicts += 1
                    for em in e_graph.modifiers:
                        if self.lexicon.are_equivalent(em.modifier, m_tok) and not self.lexicon.are_equivalent(em.head, h_tok):
                            competing_subs.append((f"head:{m_tok}", h_tok, em.head))
                            break
                continue

            # Case 4: Neither modifier nor head in E
            if qm.kind in ("superlative", "year_event", "possessive") and not is_wh_head:
                mismatches.append(f"missing_mod_pair:{m_tok}->{h_tok}")
                hard_conflicts += 1

        score = matched_count / len(q_mods)
        return score, tuple(dict.fromkeys(mismatches)), competing_subs, hard_conflicts

    def _check_answer_type_availability(self, q_graph: MicroEGraph, e_graph: MicroEGraph) -> bool:
        """Check whether E contains a plausible NOVEL filler matching Q's expected WH answer type & OEWN taxonomy."""
        exp = q_graph.expected_answer_type
        wh_head = q_graph.wh_head_noun.casefold()
        q_low = ascii_fold(q_graph.text)
        q_toks = set(re.findall(r"[a-z0-9][a-z0-9'-]*", q_low))
        q_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", q_low))
        e_low = ascii_fold(e_graph.text)

        if exp == "YEAR":
            for d in e_graph.dates:
                if d.year and d.year not in q_nums:
                    return True
            if re.search(r"\b(?:century|decade)\b", e_graph.text, re.I):
                return True
            return False
        if exp == "DATE_TIME":
            for d in e_graph.dates:
                if ascii_fold(d.surface) not in q_low:
                    return True
            if re.search(r"\b(?:century|decade|era|period|spring|summer|autumn|winter|during|after|before|when|while)\b", e_graph.text, re.I):
                return True
            return False
        if exp == "PERCENTAGE":
            for m in re.finditer(r"(?:\d+(?:[.,]\d+)?\s*(?:%|percent|per\s+cent)|\b(?:half|quarter|third|majority|minority|fraction|one-\w+|two-\w+|three-\w+)\b)", e_graph.text, re.I):
                if ascii_fold(m.group(0)) not in q_low:
                    return True
            return False
        if exp == "NUMERIC":
            # Special strict semantic-unit checks for "How far" (distance) and "How long" (duration/length)!
            if wh_head == "distance":
                if re.search(r"(?:\b(?:mile|miles|mi|km|kilometer|kilometre|kilometers|kilometres|meter|metre|meters|metres|foot|feet|ft|yard|yards|inch|inches|block|blocks|league|leagues|away|distant|distance|far|near|adjacent)\b|\d+\s*['\"])", e_low):
                    return True
                return False
            if wh_head == "duration":
                if re.search(r"\b(?:year|years|month|months|day|days|week|weeks|hour|hours|minute|minutes|second|seconds|century|centuries|decade|decades|until|since|between|during|for\s+\d+|lasted|quarter|half|era|period|lifetime|forever|mile|miles|km|meter|meters|foot|feet|inch|inches|long)\b", e_low):
                    return True
                return False
            for n_surf in e_graph.numbers:
                n_bare = re.findall(r"\d+(?:[.,]\d+)?", n_surf)
                if n_bare and not re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", n_bare[0]) and n_bare[0] not in q_nums:
                    return True
            for tok in e_graph.tokens:
                if tok.lower in NUMBER_WORD_TO_DIGIT and tok.lower not in q_low and NUMBER_WORD_TO_DIGIT[tok.lower] not in q_nums:
                    return True
            if re.search(r"\b(?:hundreds|thousands|millions|billions|dozens|several|many|few|couple|numerous|half|quarter|majority)\b", e_graph.text, re.I):
                return True
            return False

        # Strict direction / side check ("What direction..." / "Which side...")
        if wh_head in ("direction", "side"):
            _DIRS = {
                "north", "south", "east", "west", "northwest", "northeast",
                "southwest", "southeast", "northern", "southern", "eastern", "western",
                "left", "right", "top", "bottom", "front", "back", "upper", "lower",
                "inner", "outer", "up", "down", "downward", "upward", "clockwise",
            }
            if not any(t.lower in _DIRS and t.lower not in q_toks for t in e_graph.tokens):
                return False

        # OEWN taxonomic answer-slot checks for specific closed geographical/color/alias WH heads!
        if wh_head == "color":
            _COLORS = {"red", "blue", "green", "yellow", "black", "white", "brown", "grey", "gray", "orange", "purple", "pink", "gold", "golden", "silver", "violet", "indigo", "crimson", "scarlet", "dark", "light", "pale", "bloody", "clear"}
            return any(t.lower in _COLORS and t.lower not in q_toks for t in e_graph.tokens)

        if wh_head in ("country", "nation") and self.lexicon.oewn_ready:
            for ent in e_graph.entities:
                ef = ascii_fold(ent)
                if ef in q_low:
                    continue
                if self.lexicon.is_hyponym_of(ef, "country", pos="n", max_hops=3) or self.lexicon.is_hyponym_of(ef, "nation", pos="n", max_hops=3) or re.search(r"\b(?:kingdom|empire|republic|states|union|britain|england|france|germany|spain|italy|china|japan|russia|india|poland|ukraine|georgia|usa|uk)\b", ef):
                    return True
            return False

        if wh_head in ("city", "town") and re.search(r"\b(?:city|town)\s+in\s+[A-Z]", q_graph.text) and self.lexicon.oewn_ready:
            for ent in e_graph.entities:
                ef = ascii_fold(ent)
                if ef in q_low:
                    continue
                if self.lexicon.is_hyponym_of(ef, "city", pos="n", max_hops=3) or self.lexicon.is_hyponym_of(ef, "town", pos="n", max_hops=3):
                    return True
                if not (
                    self.lexicon.is_hyponym_of(ef, "continent", pos="n", max_hops=3)
                    or self.lexicon.is_hyponym_of(ef, "island", pos="n", max_hops=3)
                    or self.lexicon.is_hyponym_of(ef, "country", pos="n", max_hops=3)
                    or "PERSON" in self.lexicon.semantic_categories(ef)
                ):
                    return True
            return False

        return True

    def align_sentence(
        self,
        q_graph: MicroEGraph,
        e_graph: MicroEGraph,
        *,
        evidence_index: int = 0,
        passage_graphs: Sequence[MicroEGraph] = (),
        passage_acronyms: Mapping[str, str] | None = None,
        prev_subject_entities: Sequence[str] = (),
        use_role_alignment: bool = True,
        use_natural_logic: bool = True,
    ) -> NaturalLogicAlignment:
        """Align question Micro-E-Graph against one candidate evidence sentence Micro-E-Graph."""
        acros: dict[str, str] = dict(passage_acronyms or {})
        acros.update(e_graph.acronyms)
        acros.update(q_graph.acronyms)

        # Build evidence & passage token bags (splitting hyphenated compounds like "second-largest" & "re-branded"!)
        e_raw: set[str] = set()
        e_lemmas: set[str] = set()
        e_stems: set[str] = set()
        for t in e_graph.tokens:
            if t.pos == "PUNCT":
                continue
            e_raw.add(t.folded)
            if t.folded.endswith("'s"):
                base_p = t.folded[:-2]
                if base_p:
                    e_raw.add(base_p)
                    e_lemmas.add(self.lexicon.lemmatize(base_p))
                    e_stems.add(simple_stem(base_p))
            e_lemmas.add(t.lemma)
            e_stems.add(simple_stem(t.folded))
            if "-" in t.folded and len(t.folded) >= 4:
                e_raw.add(t.folded.replace("-", ""))
                e_lemmas.add(self.lexicon.lemmatize(t.folded.replace("-", "")))
                for part in t.folded.split("-"):
                    if len(part) >= 2:
                        e_raw.add(part)
                        e_lemmas.add(self.lexicon.lemmatize(part))
                        e_stems.add(simple_stem(part))

        # Lightweight anaphora support: if sentence starts with pronoun (It/He/She/They/This), allow previous subject entities
        starts_anaphoric = bool(
            e_graph.tokens
            and e_graph.tokens[0].lower in _ANAPHORA_SUBJECT_WORDS
        )
        e_raw_coref = set(e_raw)
        e_lemmas_coref = set(e_lemmas)
        e_stems_coref = set(e_stems)
        if starts_anaphoric and prev_subject_entities:
            for pe in prev_subject_entities:
                for w in _content_words(pe):
                    e_raw_coref.add(w)
                    e_lemmas_coref.add(self.lexicon.lemmatize(w))
                    e_stems_coref.add(simple_stem(w))

        passage_raw: set[str] = set(e_raw_coref)
        passage_lemmas: set[str] = set(e_lemmas_coref)
        passage_stems: set[str] = set(e_stems_coref)
        passage_dates: list[ParsedDate] = list(e_graph.dates)
        for pg in passage_graphs:
            for t in pg.tokens:
                if t.pos != "PUNCT":
                    passage_raw.add(t.folded)
                    if t.folded.endswith("'s"):
                        base_p = t.folded[:-2]
                        if base_p:
                            passage_raw.add(base_p)
                            passage_lemmas.add(self.lexicon.lemmatize(base_p))
                            passage_stems.add(simple_stem(base_p))
                    passage_lemmas.add(t.lemma)
                    passage_stems.add(simple_stem(t.folded))
                    if "-" in t.folded and len(t.folded) >= 4:
                        passage_raw.add(t.folded.replace("-", ""))
                        for part in t.folded.split("-"):
                            if len(part) >= 2:
                                passage_raw.add(part)
                                passage_lemmas.add(self.lexicon.lemmatize(part))
                                passage_stems.add(simple_stem(part))
            passage_dates.extend(pg.dates)

        # 1. 1-WL Structural Role Alignment (Mirror 7's WeisfeilerLemanAnalogicalMapper)
        # Skip expensive 10,240-bit WL bundle only if zero lexical/entity overlap with E
        q_raw_quick = {t.folded for t in q_graph.tokens if not t.is_stop and t.pos != "PUNCT"}
        has_any_overlap = bool(q_raw_quick & e_raw_coref) or bool({simple_stem(w) for w in q_raw_quick} & e_stems_coref)
        if use_role_alignment and has_any_overlap and q_graph.triples and e_graph.triples:
            wl_res = self._wl.align_and_transfer(
                "question", q_graph.triples, "evidence", e_graph.triples
            )
            wl_sim = max(0.0, min(1.0, wl_res.structural_match_q16 / 65536.0))
        else:
            wl_sim = 0.5 if not use_role_alignment else 0.15
        qehdc_sim = max(0.0, (sim_q16_10240(q_graph.qehdc_hv, e_graph.qehdc_hv) / 65536.0 + 1.0) * 0.5)

        q_cl = q_graph.primary_clause
        # Pick best-aligning clause inside e_graph
        best_e_cl = e_graph.primary_clause
        best_cl_overlap = -1.0
        q_lemmas_set = {l for l in q_cl.content_lemmas if l not in QUESTION_META_WORDS}
        for ecl in e_graph.clauses:
            ec_set = set(ecl.content_lemmas)
            ov = len(q_lemmas_set & ec_set) / max(1, len(q_lemmas_set))
            pred_hit = 0.25 if (ecl.pred == q_cl.pred or self.lexicon.verb_entails(ecl.pred, q_cl.pred)) else 0.0
            if ov + pred_hit > best_cl_overlap:
                best_cl_overlap = ov + pred_hit
                best_e_cl = ecl

        # 2. Predicate Natural-Logic Comparison
        pred_rel, pred_score = self._compare_predicates(
            best_e_cl, q_cl, e_raw, e_lemmas, e_stems, use_natural_logic=use_natural_logic
        )

        # 3. Role-Preserving Argument & PP Alignment + Role-Swap Detection
        role_details: list[RoleMatchDetail] = []
        role_swaps: list[str] = []
        competing_subs: list[tuple[str, str, str]] = []
        taxonomic_violations: list[str] = []

        # High-specificity factual event predicate substitution ONLY
        # (e.g. "When was X born?" vs "X wrote...", "When was Y established?" vs "Y arrived...",
        # NEVER firing on generic paraphrased verbs like expect/demonstrate/implicate/change!)
        if (
            use_natural_logic
            and pred_rel == NatLogRel.INDEPENDENCE
            and q_cl.pred in _HIGH_SPECIFICITY_EVENT_VERBS
            and best_e_cl.pred not in ("be", "exists", "do", "have", "")
            and q_cl.pred_surface
            and best_e_cl.pred_surface
            and not self._token_matches_bag(q_cl.pred, passage_raw, passage_lemmas, passage_stems, use_synonyms=True)[0]
        ):
            competing_subs.append(("predicate_event", q_cl.pred_surface, best_e_cl.pred_surface))

        if use_role_alignment:
            # Build unioned PP roles across all clauses of E
            e_pp_all: dict[str, list[str]] = {}
            for ecl in e_graph.clauses:
                for rk, rvals in ecl.pp_roles.items():
                    e_pp_all.setdefault(rk, []).extend(rvals)

            # Check arg0 (subject/agent) if Q's arg0 is concrete (not ?answer)
            if q_cl.arg0 and q_cl.arg0 != "?answer" and _content_words(q_cl.arg0):
                # Best arg0 match across E clauses (including coref subject if anaphoric!)
                best_a0_rel = NatLogRel.INDEPENDENCE
                best_a0_sc = -1.0
                best_a0_e = best_e_cl.arg0
                cand_a0s = [ecl.arg0 for ecl in e_graph.clauses if ecl.arg0]
                if starts_anaphoric and prev_subject_entities:
                    cand_a0s.extend(prev_subject_entities)
                for ea0 in cand_a0s or [""]:
                    r, sc = self.compare_phrases(ea0, q_cl.arg0, acronyms=acros, use_natural_logic=use_natural_logic)
                    if sc > best_a0_sc:
                        best_a0_sc = sc
                        best_a0_rel = r
                        best_a0_e = ea0
                # Check if Q's concrete proper-entity arg0 actually appears in a NON-subject role of E
                # (e.g. "Why did Vilnius become capital?" while E has arg0="Warsaw" and pp_of="Kraków and Vilnius"!)
                # NEVER fire on anaphoric pronouns ("It is...") or WH-head nouns ("How many customers...")!
                q_a0_is_wh = bool(
                    q_graph.wh_head_noun and q_graph.wh_head_noun.casefold() in ascii_fold(q_cl.arg0).split()
                )
                e_a0_first = ascii_fold(best_e_cl.arg0).split()[0] if best_e_cl.arg0.strip() else ""
                e_a0_is_pron = e_a0_first in _ANAPHORA_SUBJECT_WORDS
                q_a0_has_proper = any(w and w[0].isupper() for w in q_cl.arg0.split())
                e_a0_has_proper = any(w and w[0].isupper() for w in best_e_cl.arg0.split())
                if (
                    best_a0_sc < 0.45
                    and best_a0_e
                    and (not q_a0_is_wh)
                    and (not e_a0_is_pron)
                    and (not starts_anaphoric)
                    and q_a0_has_proper
                    and e_a0_has_proper
                    and len(q_cl.arg0.split()) <= 5
                    and len(best_e_cl.arg0.split()) <= 5
                ):
                    q_a0_words = [w for w in _content_words(q_cl.arg0) if w not in QUESTION_META_WORDS]
                    in_e_elsewhere = bool(q_a0_words) and all(
                        self._token_matches_bag(w, e_raw, e_lemmas, e_stems, use_synonyms=False, allow_fuzzy=True)[0]
                        for w in q_a0_words[:2]
                    )
                    if in_e_elsewhere:
                        e_a0_words = _content_words(best_e_cl.arg0)
                        if e_a0_words and not (set(q_a0_words) & set(e_a0_words)):
                            role_swaps.append(f"arg0_role_swap:Q({q_cl.arg0})!=E({best_e_cl.arg0})")
                            best_a0_rel = NatLogRel.ALTERNATION
                            competing_subs.append(("arg0", q_cl.arg0, best_e_cl.arg0))
                    elif best_a0_rel == NatLogRel.ALTERNATION:
                        competing_subs.append(("arg0", q_cl.arg0, best_a0_e))
                role_details.append(RoleMatchDetail("arg0", q_cl.arg0, best_a0_e, best_a0_rel, max(0.0, best_a0_sc)))

            # CRITICAL: Asymmetric Transformation / Naming Role-Swap Check!
            # e.g., Q: "What was Pick TV later rebranded as?" / "What was Virgin Media rebranded as?"
            # E: "...later re-branded as 'Pick TV' in 2011." / "...NTL's services re-branded as Virgin Media."
            # Here Q asks for `pp_as = ?answer` with patient X, while in E, X ALREADY occupies `pp_as`!
            q_low_full = ascii_fold(q_graph.text)
            e_low_full = ascii_fold(e_graph.text)
            if re.search(r"\b(?:re-?brand|rename|known|called|brand|change|convert|transform|turn)\w*\b.*\b(?:as|into|to)\s*\??\s*$", q_low_full):
                e_as_phrases = e_pp_all.get("pp_as", []) + e_pp_all.get("pp_to", [])
                for q_ent in q_graph.entities:
                    qf = ascii_fold(q_ent)
                    for e_as in e_as_phrases:
                        ef = ascii_fold(e_as)
                        if qf and (qf in ef or ef in qf):
                            role_swaps.append(f"asymmetric_target_role_swap:Q_patient({q_ent})==E_target_as({e_as})")
                            competing_subs.append(("pp_as_swap", q_ent, best_e_cl.arg1 or best_e_cl.arg0 or "source"))
                            break
                    if not role_swaps and qf:
                        # Also catch passive participle naming: "Renamed the Fulton Mall, the area..."
                        if re.search(r"\b(?:re-?named|re-?branded|called|titled|dubbed|known\s+as)\s+(?:the\s+)?['\"“]?" + re.escape(qf), e_low_full):
                            role_swaps.append(f"asymmetric_target_role_swap:Q_patient({q_ent})==E_named_target({q_ent})")
                            competing_subs.append(("pp_as_swap", q_ent, best_e_cl.arg0 or "area"))
                    if role_swaps:
                        break

            # Check arg1 (object/complement) if concrete
            if q_cl.arg1 and q_cl.arg1 != "?answer" and _content_words(q_cl.arg1):
                best_a1_rel = NatLogRel.INDEPENDENCE
                best_a1_sc = -1.0
                best_a1_e = best_e_cl.arg1
                cand_a1s = [ecl.arg1 for ecl in e_graph.clauses if ecl.arg1] + [e_graph.text]
                for ea1 in cand_a1s[:4]:
                    r, sc = self.compare_phrases(ea1, q_cl.arg1, acronyms=acros, use_natural_logic=use_natural_logic)
                    if sc > best_a1_sc:
                        best_a1_sc = sc
                        best_a1_rel = r
                        best_a1_e = ea1
                if best_a1_rel == NatLogRel.ALTERNATION and best_e_cl.arg1:
                    competing_subs.append(("arg1", q_cl.arg1, best_e_cl.arg1))
                # Object-vs-PP role swap: e.g. Q: "What captured the Vosges Mountains?" (arg1=Vosges Mountains)
                # E: "the Rhine had captured streams down to the Vosges Mountains" (arg1=streams, pp_to=Vosges Mountains!)
                # ONLY fire when E's aligned clause shares the exact same main verb lemma!
                if (
                    pred_rel in (NatLogRel.EQUIV, NatLogRel.FORWARD)
                    and q_cl.pred not in ("be", "exists", "do", "have")
                    and (best_e_cl.pred == q_cl.pred or self.lexicon.are_equivalent(best_e_cl.pred, q_cl.pred, allow_fuzzy=False))
                    and best_e_cl.arg1
                    and any(w and w[0].isupper() for w in q_cl.arg1.split())
                ):
                    q_a1_ents = [e for e in q_graph.entities if ascii_fold(e) in ascii_fold(q_cl.arg1)]
                    e_a1_fold = ascii_fold(best_e_cl.arg1)
                    e_pp_txt = ascii_fold(" ".join(v for vals in e_pp_all.values() for v in vals))
                    for qe in q_a1_ents:
                        qef = ascii_fold(qe)
                        if qef not in e_a1_fold and qef in e_pp_txt and _content_words(best_e_cl.arg1):
                            role_swaps.append(f"arg1_pp_role_swap:Q_arg1({qe})!=E_arg1({best_e_cl.arg1})")
                            competing_subs.append(("arg1", qe, best_e_cl.arg1))
                            best_a1_rel = NatLogRel.ALTERNATION
                            break
                role_details.append(RoleMatchDetail("arg1", q_cl.arg1, best_a1_e, best_a1_rel, max(0.0, best_a1_sc)))

            # CRITICAL: Directional PP Role Swap Check (from X to Y vs from Y to X!)
            q_froms = [v for v in q_cl.pp_roles.get("pp_from", ()) if v != "?answer"]
            q_tos = [v for v in q_cl.pp_roles.get("pp_to", ()) if v != "?answer"]
            e_froms = e_pp_all.get("pp_from", [])
            e_tos = e_pp_all.get("pp_to", [])
            if q_froms and q_tos and e_froms and e_tos:
                _, direct_f = self.compare_phrases(e_froms[0], q_froms[0], acronyms=acros, use_natural_logic=use_natural_logic)
                _, direct_t = self.compare_phrases(e_tos[0], q_tos[0], acronyms=acros, use_natural_logic=use_natural_logic)
                _, swapped_f = self.compare_phrases(e_tos[0], q_froms[0], acronyms=acros, use_natural_logic=use_natural_logic)
                _, swapped_t = self.compare_phrases(e_froms[0], q_tos[0], acronyms=acros, use_natural_logic=use_natural_logic)
                if (swapped_f + swapped_t) > (direct_f + direct_t) + 0.45:
                    role_swaps.append(f"directional_from_to_swap:Q({q_froms[0]}->{q_tos[0]})!=E({e_froms[0]}->{e_tos[0]})")
                    role_details.append(RoleMatchDetail("pp_from_to", f"{q_froms[0]}->{q_tos[0]}", f"{e_froms[0]}->{e_tos[0]}", NatLogRel.ALTERNATION, 0.0, "swapped"))
                    competing_subs.append(("pp_from_to", f"{q_froms[0]}->{q_tos[0]}", f"{e_froms[0]}->{e_tos[0]}"))

            # Check typed PP roles (pp_from, pp_to, pp_of, pp_location, pp_as, pp_against)
            for rk in ("pp_from", "pp_to", "pp_of", "pp_location", "pp_as", "pp_against"):
                q_vals = [v for v in q_cl.pp_roles.get(rk, ()) if v != "?answer" and _content_words(v)]
                if not q_vals:
                    continue
                e_vals = e_pp_all.get(rk, [])
                for qv in q_vals[:2]:
                    # Skip WH meta PP like "of the what" or "in what country"
                    if any(w in qv.casefold().split() for w in ("what", "which", "who", "whom")):
                        continue
                    best_r = NatLogRel.INDEPENDENCE
                    best_sc = -1.0
                    best_ev = ""
                    for ev in e_vals:
                        r, sc = self.compare_phrases(ev, qv, acronyms=acros, use_natural_logic=use_natural_logic)
                        if sc > best_sc:
                            best_sc = sc
                            best_r = r
                            best_ev = ev
                    if best_sc < 0.0:
                        # No same-type PP in E; compare against whole sentence
                        best_r, best_sc = self.compare_phrases(e_graph.text, qv, acronyms=acros, use_natural_logic=use_natural_logic)
                    if best_r == NatLogRel.ALTERNATION and best_ev:
                        competing_subs.append((rk, qv, best_ev))
                    role_details.append(RoleMatchDetail(rk, qv, best_ev, best_r, max(0.0, best_sc)))

            role_score = (
                sum(rd.score for rd in role_details) / len(role_details)
                if role_details
                else 0.70
            )
            if role_swaps:
                role_score = max(0.0, role_score - 0.50)
        else:
            role_score = 0.70

        # 4. Modifier-Head Attachment Verification
        if use_role_alignment:
            mod_score, mod_mismatches, mod_subs, hard_mod_conflicts = self._check_modifiers(
                q_graph, e_graph, acros, passage_raw=passage_raw, use_natural_logic=use_natural_logic
            )
            competing_subs.extend(mod_subs)
        else:
            mod_score, mod_mismatches, hard_mod_conflicts = 0.80, (), 0

        # 5. Clause-Scoped Polarity, Implicative, Temporal-Prep & Quantifier Natural Logic
        pol_rel = NatLogRel.EQUIV
        imp_rel = NatLogRel.EQUIV
        quant_rel = NatLogRel.EQUIV
        e_low_clean = re.sub(r"\bnot\s+only\b", "both", ascii_fold(e_graph.text))
        q_non_meta = [t for t in q_cl.content_lemmas if t not in QUESTION_META_WORDS]

        # Helper: does a negation marker in E's ALIGNED CLAUSE actually scope over focal question words?
        # Scoping strictly inside `best_e_cl.text` prevents a negation in a discourse opener
        # ("However, this is not really the case, since function problems CAN be recast...") from
        # falsely cancelling a negated question!
        best_cl_low_clean = re.sub(r"\bnot\s+only\b", "both", ascii_fold(best_e_cl.text))
        _neg_pat = r"\b(?:not|n't|never|without|no\s+longer|neither|nor|cannot|none|no\s+[a-z]{3,})\b"
        def _e_negates_focal() -> bool:
            # First check the aligned clause itself; fall back to full sentence ONLY if single-clause
            scope_txt = best_cl_low_clean if len(e_graph.clauses) >= 2 else e_low_clean
            if not re.search(_neg_pat, scope_txt):
                return False
            for m_neg in re.finditer(_neg_pat, scope_txt):
                win = scope_txt[max(0, m_neg.start() - 25) : m_neg.end() + 75]
                win_lems = {self.lexicon.lemmatize(w) for w in _content_words(win)}
                win_stems = {simple_stem(w) for w in _content_words(win)}
                hits_n = sum(
                    1
                    for qt in q_non_meta
                    if qt in win_lems or simple_stem(qt) in win_stems
                )
                if hits_n >= 2 or (len(q_non_meta) <= 2 and hits_n >= 1):
                    return True
            return False

        e_scoped_neg = _e_negates_focal()

        if use_natural_logic:
            if q_cl.polarity == "NEGATED" and not e_scoped_neg:
                # Check MacCartney double-negation / downward-antonym equivalence first!
                # e.g., "not as correct" == "less correct" (Q has "not", E has "less"/"fewer"/"only"/"unable"/"fail")
                has_equiv_neg_ant = bool(
                    re.search(r"\b(?:not\s+as|not\s+so|less\s+than)\b", ascii_fold(q_graph.text))
                    and re.search(r"\b(?:less|fewer|lower|smaller|shorter|weaker|worse|minor|unable|lack|fail)\b", e_low_clean)
                )
                if not has_equiv_neg_ant:
                    pol_rel = NatLogRel.NEGATION
            elif q_cl.polarity == "AFFIRMED" and e_scoped_neg:
                # Check MacCartney double-negation equivalence: Q has NEG_IMPLICATIVE ("prohibits")
                # while E has NEGATED + antonym ("does not permit") -> ^ ⋈ | = EQUIV!!
                has_double_neg_equiv = False
                if q_cl.implicative == "NEG_IMPLICATIVE":
                    q_imp_toks = [t.lemma for t in q_graph.tokens if t.lemma in ("prohibit", "forbid", "prevent", "avoid", "fail", "refuse", "deny", "lack", "stop", "cease", "exclude")]
                    for qt in q_imp_toks:
                        if self.lexicon.antonyms(qt) & (e_raw | e_lemmas | e_stems):
                            has_double_neg_equiv = True
                            break
                if not has_double_neg_equiv:
                    pol_rel = NatLogRel.NEGATION

            # Negative implicatives & aspect ("no longer" vs "still", "avoid", "fail", "give up", "give away")
            e_imps = {c.implicative for c in e_graph.clauses}
            if q_cl.implicative == "NEG_ASPECT":
                if "POS_ASPECT" in e_imps or ("NEG_ASPECT" not in e_imps and not e_scoped_neg):
                    imp_rel = NatLogRel.NEGATION
            elif q_cl.implicative == "NEG_IMPLICATIVE":
                # Skip penalty if MacCartney double-negation equivalence cancelled it (prohibit == not permit)!
                double_neg_ok = bool(
                    e_scoped_neg
                    and any(
                        self.lexicon.antonyms(t.lemma) & (e_raw | e_lemmas | e_stems)
                        for t in q_graph.tokens
                        if t.lemma in ("prohibit", "forbid", "prevent", "avoid", "fail", "refuse", "deny", "lack", "stop", "cease", "exclude")
                    )
                )
                if not double_neg_ok:
                    q_neg_words = [t.lemma for t in q_graph.tokens if t.lemma in ("fail", "avoid", "refuse", "prevent", "stop", "cease", "decline", "forbid", "prohibit", "deny", "lack", "exclude", "forfeit", "abandon", "unable", "impossible")]
                    has_phrasal_neg = bool(re.search(r"\b(?:give\s+up|gave\s+up|given\s+up|give\s+away|gave\s+away|given\s+away)\b", q_graph.text, re.I))
                    if q_cl.pred in ("give_up", "give_away") or has_phrasal_neg:
                        if not re.search(r"\b(?:give\s+up|gave\s+up|given\s+up|give\s+away|gave\s+away|given\s+away|relinquish|forfeit)\b", e_graph.text, re.I):
                            imp_rel = NatLogRel.ALTERNATION
                    elif q_neg_words:
                        if not any(self._token_matches_bag(w, e_raw, e_lemmas, e_stems, use_synonyms=True)[0] for w in q_neg_words):
                            imp_rel = NatLogRel.NEGATION

            # Temporal preposition contradiction ("during X" vs "after (the end of) X" / "before X" vs "after X")
            q_low_t = ascii_fold(q_graph.text)
            for m_tp in re.finditer(r"\b(during|before|after)\s+(?:the\s+)?([a-z0-9][a-z0-9'-]*(?:\s+[a-z0-9][a-z0-9'-]*){0,2})", q_low_t):
                q_prep, q_np = m_tp.group(1), m_tp.group(2).strip()
                q_np_words = [w for w in _content_words(q_np) if len(w) >= 3]
                if not q_np_words:
                    continue
                opp_preps = {"during": ("after", "before"), "before": ("after",), "after": ("before",)}[q_prep]
                for op in opp_preps:
                    if re.search(rf"\b{op}\s+(?:the\s+)?(?:end\s+of\s+|start\s+of\s+|beginning\s+of\s+)?(?:the\s+)?\w*{re.escape(q_np_words[-1][:4])}", e_low_clean):
                        if not re.search(rf"\b{q_prep}\s+(?:the\s+)?\w*{re.escape(q_np_words[-1][:4])}", e_low_clean):
                            competing_subs.append(("pp_time", q_prep, op))
                            date_mismatches_extra = f"temporal_prep_mismatch:{q_prep}!={op}({q_np})"
                            break
                else:
                    date_mismatches_extra = ""
                if date_mismatches_extra:
                    break
            else:
                date_mismatches_extra = ""

            # Quantifier monotonicity ("all"/"always"/"only"/"exclusively"/"most" vs "some"/"few"/unquantified!)
            quant_rel = quantifier_relation(best_e_cl.quantifier, q_cl.quantifier)
            q_low_set = {t.lower for t in q_graph.tokens}
            # Direct existential-vs-universal clash: Q asks "all/every/most" while E explicitly restricts to "some/few/several/part"!
            if (q_low_set & {"all", "every", "always"}) and (e_raw & {"some", "few", "several", "part", "partially"}) and not (e_raw & {"all", "every", "always"}):
                quant_rel = NatLogRel.REVERSE
                competing_subs.append(("quantifier", "all", "some"))
            elif (q_low_set & {"most", "majority"}) and (e_raw & {"some", "few"}) and not (e_raw & {"most", "majority"}):
                quant_rel = NatLogRel.REVERSE
                competing_subs.append(("quantifier", "most", "some"))
            elif quant_rel == NatLogRel.REVERSE:
                strict_quants = {"only", "sole", "solely", "exclusively", "always", "every", "never"}
                if (q_low_set & strict_quants) and not (e_raw & strict_quants):
                    quant_rel = NatLogRel.REVERSE
                else:
                    quant_rel = NatLogRel.EQUIV
        else:
            date_mismatches_extra = ""

        # 6. Antonym & Superlative Contradiction Scan (OEWN direct + satellite + VerbNet)
        antonym_conflicts: list[tuple[str, str]] = []
        if use_natural_logic:
            is_choice_or = bool(re.search(r"\b(?:first|last|earlier|later|before|after)\b.*\bor\b", q_graph.text, re.I))
            # MacCartney double-negation cancellation: if E has scoped negation AND Q has negative implicative
            # (e.g. "prohibits" == "does not permit"), do NOT flag (prohibits, permit) as an antonym conflict!
            skip_double_neg_ants = bool(e_scoped_neg and q_cl.implicative == "NEG_IMPLICATIVE")
            # Build POS-aware evidence bags so a VERB in Q never antonym-collides with an unrelated ADJ/NOUN in E!
            e_verb_bags = {t.folded for t in e_graph.tokens if t.pos in ("VERB", "ADJ")} | {t.lemma for t in e_graph.tokens if t.pos in ("VERB", "ADJ")}
            for tok in q_graph.tokens:
                if tok.is_stop or tok.pos == "PUNCT" or tok.lower in QUESTION_META_WORDS:
                    continue
                if is_choice_or and tok.lower in ("first", "last", "earlier", "later", "before", "after"):
                    continue
                if skip_double_neg_ants and tok.lemma in ("prohibit", "forbid", "prevent", "avoid", "fail", "refuse", "deny", "lack", "stop", "cease", "exclude"):
                    continue
                hit_e, _ = self._token_matches_bag(tok.folded, e_raw_coref, e_lemmas_coref, e_stems_coref, use_synonyms=True, allow_fuzzy=True)
                if hit_e:
                    continue
                ants = self.lexicon.antonyms(tok.folded)
                if not ants:
                    continue
                if tok.pos == "VERB":
                    matched_ant = ants & e_verb_bags
                else:
                    matched_ant = (ants & e_raw) or (ants & e_lemmas)
                if matched_ant:
                    opp = sorted(matched_ant)[0]
                    if opp not in {t.folded for t in q_graph.tokens} and opp not in {t.lemma for t in q_graph.tokens}:
                        antonym_conflicts.append((tok.lower, opp))
                        competing_subs.append(("antonym", tok.lower, opp))

            # Superlative grounding check ("smallest", "largest", "first", "only", "unique", "short")
            for sup in q_cl.superlatives:
                if sup in ("first", "last") and is_choice_or:
                    continue
                if sup in ("main", "major", "total"):
                    continue
                hit_s, _ = self._token_matches_bag(sup, e_raw, e_lemmas, e_stems, use_synonyms=True, allow_fuzzy=True)
                if not hit_s:
                    # Check if E has an antonym or competing superlative!
                    sup_ants = self.lexicon.antonyms(sup)
                    if sup_ants & (e_raw | e_lemmas | e_stems):
                        opp = sorted(sup_ants & (e_raw | e_lemmas | e_stems))[0]
                        if (sup, opp) not in antonym_conflicts:
                            antonym_conflicts.append((sup, opp))
                            competing_subs.append(("superlative_antonym", sup, opp))

        # 6b. High-Precision Ungrounded Superlative/Restrictor, High-Specificity Event Verb, & Epistemic Modality Checks!
        ungrounded_sup_flag = False
        ungrounded_sup_words: list[str] = []
        ungrounded_event_verb_flag = False
        ungrounded_event_verbs: list[str] = []
        modality_mismatch_flag = False

        if use_natural_logic:
            is_choice_or_q = bool(re.search(r"\b(?:first|last|earlier|later|before|after)\b.*\bor\b", q_graph.text, re.I))
            for tok in q_graph.tokens:
                if tok.pos == "PUNCT":
                    continue
                tl_c = tok.lower
                tlem = tok.lemma
                # Strict ungrounded superlative / restrictor ("fewest", "original", "only", "predecessor", etc.)
                if (tl_c in _STRICT_SUPERLATIVE_RESTRICTORS or tlem in _STRICT_SUPERLATIVE_RESTRICTORS) and not is_choice_or_q:
                    hit_sup, _ = self._token_matches_bag(tl_c, e_raw, e_lemmas, e_stems, use_synonyms=True, allow_fuzzy=True)
                    if not hit_sup:
                        ungrounded_sup_flag = True
                        ungrounded_sup_words.append(tl_c)
                # High-specificity factual life/creation/destruction event verbs ANYWHERE in Q (catches passive "was X born?", "Who created ARPANET?")
                if (tl_c in _HIGH_SPECIFICITY_EVENT_VERBS or tlem in _HIGH_SPECIFICITY_EVENT_VERBS) and tok.pos in ("VERB", "ADJ", "NOUN"):
                    ev_lem = tl_c if tl_c in _HIGH_SPECIFICITY_EVENT_VERBS else tlem
                    hit_ev, _ = self._token_matches_bag(ev_lem, e_raw, e_lemmas, e_stems, use_synonyms=True, allow_fuzzy=True)
                    if not hit_ev:
                        ungrounded_event_verb_flag = True
                        ungrounded_event_verbs.append(tl_c)
                        if best_e_cl.pred_surface and best_e_cl.pred not in ("be", "exists", "do", "have", ""):
                            competing_subs.append(("predicate_event", tok.text, best_e_cl.pred_surface))

            # Epistemic Modality Mismatch ("What ACTUALLY caused..." vs "...accepted THEORY / suggested / alleged")
            q_low_toks = {t.lower for t in q_graph.tokens}
            if (q_low_toks & _FACTUAL_ASSERTION_WORDS) and (e_raw & _EPISTEMIC_HEDGE_WORDS) and not (e_raw & _FACTUAL_ASSERTION_WORDS):
                modality_mismatch_flag = True

        # 7. Calendar Date & Number Verification
        date_num_rel, date_mismatches, missing_nums, dn_subs = self._check_dates_and_numbers(
            q_graph, e_graph, passage_raw, passage_dates
        )
        if date_mismatches_extra:
            date_mismatches = date_mismatches + (date_mismatches_extra,)
            date_num_rel = NatLogRel.ALTERNATION
        competing_subs.extend(dn_subs)

        # 8. Proper Entity, Math-Symbol & Cross-Sentence Splice Grounding (with topic & anaphora protection!)
        # Build paragraph-topic word set (entities from sentence 0 + words recurring across >= 3 sentences)
        # so legitimate background location/topic entities (e.g. "in Australia") aren't falsely flagged as splices!
        topic_words: set[str] = set()
        if passage_graphs:
            for ent0 in passage_graphs[0].entities:
                for tw in _content_words(ent0):
                    topic_words.add(tw)
                    topic_words.update(self.lexicon.synonyms(tw))
            if len(passage_graphs) >= 3:
                sent_doc_freq: dict[str, int] = {}
                for pg in passage_graphs:
                    p_seen = {t.lemma for t in pg.tokens if not t.is_stop and t.pos != "PUNCT" and len(t.folded) > 2}
                    for w in p_seen:
                        sent_doc_freq[w] = sent_doc_freq.get(w, 0) + 1
                for w, c in sent_doc_freq.items():
                    if c >= 3:
                        topic_words.add(w)
                        topic_words.add(simple_stem(w))

        missing_entities: list[str] = []
        sent_spliced_entities: list[str] = []
        sent_entity_splice_flag = False
        ent_sent_hits = 0.0
        ent_pass_hits = 0.0
        q_ent_folds = {ascii_fold(e) for e in q_graph.entities}
        e_novel_ents = [ee for ee in e_graph.entities if ascii_fold(ee) not in q_ent_folds and ascii_fold(ee) not in ascii_fold(q_graph.text)]

        if q_graph.entities:
            for ent in q_graph.entities:
                ef = ascii_fold(ent)
                e_expanded = acros.get(ef, ef)
                if ef in ascii_fold(e_graph.text) or (e_expanded != ef and e_expanded in ascii_fold(e_graph.text)):
                    ent_sent_hits += 1.0
                    ent_pass_hits += 1.0
                    continue
                e_words = _content_words(e_expanded)
                if not e_words:
                    ent_sent_hits += 1.0
                    ent_pass_hits += 1.0
                    continue
                sent_word_hits = [
                    self._token_matches_bag(w, e_raw_coref, e_lemmas_coref, e_stems_coref, use_synonyms=use_natural_logic, allow_fuzzy=True)[0]
                    for w in e_words
                ]
                pass_word_hits = [
                    sent_word_hits[i]
                    or self._token_matches_bag(w, passage_raw, passage_lemmas, passage_stems, use_synonyms=use_natural_logic, allow_fuzzy=True)[0]
                    for i, w in enumerate(e_words)
                ]
                s_frac = sum(sent_word_hits) / len(e_words)
                p_frac = sum(pass_word_hits) / len(e_words)
                # Taxonomic compound check: if multi-word entity like "Warsaw Palace" has head "Palace" missing from ENTIRE passage!
                if len(e_words) >= 2 and not pass_word_hits[-1] and e_words[-1] not in QUESTION_META_WORDS:
                    taxonomic_violations.append(f"ungrounded_entity_head:{ent}(missing={e_words[-1]})")
                    missing_entities.append(ent)
                    ent_sent_hits += 0.25 * s_frac
                    ent_pass_hits += 0.25 * p_frac
                elif len(e_words) >= 2 and not pass_word_hits[0] and e_words[0] not in QUESTION_META_WORDS:
                    taxonomic_violations.append(f"ungrounded_entity_modifier:{ent}(missing={e_words[0]})")
                    missing_entities.append(ent)
                    ent_sent_hits += 0.25 * s_frac
                    ent_pass_hits += 0.25 * p_frac
                elif p_frac < 0.75:
                    missing_entities.append(ent)
                    ent_sent_hits += s_frac * 0.5
                    ent_pass_hits += p_frac * 0.5
                else:
                    ent_sent_hits += s_frac
                    ent_pass_hits += p_frac
                    # CO-HYPONYM ENTITY SUBSTITUTION OVERRIDE (even for topic entities like "France" vs "Prussia"!):
                    # If Q's entity is absent from E AND E explicitly mentions a mutually exclusive co-hyponym!
                    cohyp_comp = ""
                    if s_frac == 0.0 and use_natural_logic:
                        for ee in e_novel_ents:
                            if self.lexicon.are_cohyponyms(ascii_fold(ee), ef):
                                cohyp_comp = ee
                                break
                    if cohyp_comp:
                        sent_spliced_entities.append(ent)
                        sent_entity_splice_flag = True
                        competing_subs.append(("entity_splice", ent, cohyp_comp))
                    else:
                        # CROSS-SENTENCE ENTITY SPLICE CHECK:
                        # Entity exists in ANOTHER sentence of the passage (p_frac >= 0.75), yet is ABSENT from E!
                        # Protect partial-name coreference (e.g. "Lewis S. Eaton" -> "Eaton" present in E!)
                        is_partial_name_coref = len(e_words) >= 2 and any(sent_word_hits)
                        is_topic_ent = all((w in topic_words or self.lexicon.lemmatize(w) in topic_words) for w in e_words)
                        if s_frac == 0.0 and (not is_partial_name_coref) and (not is_topic_ent) and (not starts_anaphoric):
                            sent_spliced_entities.append(ent)
                            sent_entity_splice_flag = True
                            if e_novel_ents:
                                ent_is_caps = ent.isupper() and len(ent) >= 3
                                ent_has_dig = any(ch.isdigit() for ch in ent)
                                e_comp = sorted(
                                    e_novel_ents,
                                    key=lambda ee: (
                                        1 if (ent_is_caps and ee.isupper() and len(ee) >= 3) else 0,
                                        1 if (ent_has_dig and any(ch.isdigit() for ch in ee)) else 0,
                                        -abs(len(ee.split()) - len(ent.split())),
                                    ),
                                    reverse=True,
                                )[0]
                                competing_subs.append(("entity_splice", ent, e_comp))
            ent_sent_cov = ent_sent_hits / len(q_graph.entities)
            ent_pass_cov = ent_pass_hits / len(q_graph.entities)
        else:
            ent_sent_cov = 1.0
            ent_pass_cov = 1.0

        # Standalone single-letter math/CS symbol variable check (e.g., "Completing p ..." vs "completing Q ..."),
        # ignoring abbreviations followed by a period (like "y. pestis" or "Lewis S. Eaton")!
        q_syms = [
            t.text
            for idx_t, t in enumerate(q_graph.tokens)
            if len(t.text) == 1
            and t.text.isalpha()
            and t.lower not in ("a", "i", "s")
            and (idx_t == 0 or q_graph.tokens[idx_t - 1].text not in ("'", "’", "."))
            and (idx_t + 1 >= len(q_graph.tokens) or q_graph.tokens[idx_t + 1].text != ".")
        ]
        if q_syms:
            best_cl_single_syms = {m.group(1).casefold() for m in re.finditer(r"(?<![A-Za-z0-9'-])([A-Za-z])(?![A-Za-z0-9'-])", best_e_cl.text)}
            e_all_single_syms = [m.group(1) for m in re.finditer(r"(?<![A-Za-z0-9'-])([A-Za-z])(?![A-Za-z0-9'-])", e_graph.text) if m.group(1).casefold() not in ("a", "i", "s")]
            for qs in dict.fromkeys(q_syms):
                if qs.casefold() not in best_cl_single_syms:
                    sent_entity_splice_flag = True
                    sent_spliced_entities.append(qs)
                    comp_sym = next((es for es in e_all_single_syms if es.casefold() != qs.casefold()), "")
                    if comp_sym:
                        competing_subs.append(("entity_splice", qs, comp_sym))

        # Critical non-meta content word grounding (separates sentence-level vs cross-sentence spliced vs passage-ungrounded!)
        q_content = [
            t
            for t in q_graph.tokens
            if not t.is_stop
            and t.pos != "PUNCT"
            and t.lower not in QUESTION_META_WORDS
            and len(t.folded) > 1
        ]
        ungrounded_sent: list[str] = []
        ungrounded_pass: list[str] = []
        spliced_other_sent: list[str] = []
        uniq_q: list[str] = []
        if q_content:
            seen_q: set[str] = set()
            for t in q_content:
                tf_c = t.folded[:-2] if t.folded.endswith("'s") else t.folded
                if tf_c and tf_c not in seen_q:
                    seen_q.add(tf_c)
                    uniq_q.append(tf_c)
            s_hits = 0
            p_hits = 0
            for tok in uniq_q:
                exp_t = acros.get(tok, tok)
                ok_s, _ = self._token_matches_bag(tok, e_raw_coref, e_lemmas_coref, e_stems_coref, use_synonyms=use_natural_logic, allow_fuzzy=True)
                if not ok_s and exp_t != tok:
                    ok_s = any(
                        self._token_matches_bag(w, e_raw_coref, e_lemmas_coref, e_stems_coref, use_synonyms=use_natural_logic)[0]
                        for w in _content_words(exp_t)
                    )
                if ok_s:
                    s_hits += 1
                    p_hits += 1
                else:
                    ungrounded_sent.append(tok)
                    ok_p, _ = self._token_matches_bag(tok, passage_raw, passage_lemmas, passage_stems, use_synonyms=use_natural_logic, allow_fuzzy=True)
                    if not ok_p and exp_t != tok:
                        ok_p = any(
                            self._token_matches_bag(w, passage_raw, passage_lemmas, passage_stems, use_synonyms=use_natural_logic)[0]
                            for w in _content_words(exp_t)
                        )
                    if ok_p:
                        p_hits += 1
                        # Token is ABSENT from E yet PRESENT in another sentence of the passage!
                        if tok not in topic_words and self.lexicon.lemmatize(tok) not in topic_words and simple_stem(tok) not in topic_words:
                            spliced_other_sent.append(tok)
                    else:
                        ungrounded_pass.append(tok)
                        if use_natural_logic and tok not in MONTH_MAP:
                            for et in e_raw:
                                if et not in seen_q and self.lexicon.are_cohyponyms(et, tok):
                                    competing_subs.append(("cohyponym", tok, et))
                                    break
            content_sent_cov = s_hits / len(uniq_q)
            content_pass_cov = p_hits / len(uniq_q)
            ungrounded_sent_frac = len(ungrounded_sent) / len(uniq_q)
            ungrounded_pass_frac = len(ungrounded_pass) / len(uniq_q)
            spliced_other_sent_frac = len(spliced_other_sent) / len(uniq_q)
        else:
            content_sent_cov = 0.7
            content_pass_cov = 0.7
            ungrounded_sent_frac = 0.0
            ungrounded_pass_frac = 0.0
            spliced_other_sent_frac = 0.0

        # Clause-split gap: detects adversarial splicing across two separate clauses / parentheticals of E!
        clause_split_gap = 0.0
        if uniq_q and len(e_graph.clauses) >= 2:
            best_single_cl_cov = 0.0
            for cl_i, ecl in enumerate(e_graph.clauses):
                cl_raw = set(_content_words(ecl.text))
                cl_lems = {self.lexicon.lemmatize(w) for w in cl_raw}
                cl_stems = {simple_stem(w) for w in cl_raw}
                if cl_i == 0 and starts_anaphoric and prev_subject_entities:
                    for pe in prev_subject_entities:
                        for w in _content_words(pe):
                            cl_raw.add(w)
                            cl_lems.add(self.lexicon.lemmatize(w))
                            cl_stems.add(simple_stem(w))
                cl_hits = sum(
                    1
                    for tok in uniq_q
                    if self._token_matches_bag(tok, cl_raw, cl_lems, cl_stems, use_synonyms=use_natural_logic, allow_fuzzy=True)[0]
                )
                cl_cov = cl_hits / len(uniq_q)
                if cl_cov > best_single_cl_cov:
                    best_single_cl_cov = cl_cov
            clause_split_gap = max(0.0, content_sent_cov - best_single_cl_cov)

        cross_sent_content_gap = max(0.0, content_pass_cov - content_sent_cov)
        cross_sent_ent_gap = max(0.0, ent_pass_cov - ent_sent_cov)

        # Answer-type availability check
        ans_type_ok = self._check_answer_type_availability(q_graph, e_graph)

        # 9. High-Overlap Surgical-Mismatch Signal ("Adversarial Copy-Edit Signature"):
        exact_q_words = [t.folded for t in q_graph.tokens if not t.is_stop and t.pos != "PUNCT" and len(t.folded) > 1]
        exact_overlap = (
            sum(1 for w in exact_q_words if w in e_raw) / max(1, len(exact_q_words))
            if exact_q_words
            else 0.0
        )
        n_surgical_defects = (
            len(role_swaps)
            + len(antonym_conflicts)
            + hard_mod_conflicts
            + len(taxonomic_violations)
            + len(date_mismatches)
            + (1 if pol_rel == NatLogRel.NEGATION else 0)
            + (1 if imp_rel in (NatLogRel.NEGATION, NatLogRel.ALTERNATION) else 0)
            + (1 if missing_entities else 0)
            + (1 if sent_entity_splice_flag else 0)
            + (1 if spliced_other_sent else 0)
            + (1 if clause_split_gap >= 0.22 else 0)
            + (1 if ungrounded_sup_flag else 0)
            + (1 if ungrounded_event_verb_flag else 0)
            + (1 if modality_mismatch_flag else 0)
            + (1 if not ans_type_ok else 0)
        )
        high_overlap_mismatch = min(1.0, exact_overlap * (0.45 * n_surgical_defects)) if n_surgical_defects > 0 else 0.0

        # 10. Compose Natural-Logic Relations via MacCartney Join + Monotonicity Projection!
        mono = Monotonicity.DOWNWARD if q_cl.polarity == "NEGATED" else (
            Monotonicity.NON_MONOTONE if q_cl.quantifier == "ONLY" else Monotonicity.UPWARD
        )
        projected_rels: list[NatLogRel] = [
            pol_rel,
            imp_rel,
            quant_rel,
            project_monotonicity(pred_rel, mono),
            date_num_rel,
        ]
        for rd in role_details:
            projected_rels.append(project_monotonicity(rd.relation, mono))
        if antonym_conflicts:
            projected_rels.append(NatLogRel.ALTERNATION)
        if sent_entity_splice_flag:
            projected_rels.append(NatLogRel.ALTERNATION)
        if taxonomic_violations:
            projected_rels.append(NatLogRel.REVERSE)

        # Determine overall contradiction & composite natural-logic relation
        contradiction_reasons: list[str] = []
        if pol_rel == NatLogRel.NEGATION:
            contradiction_reasons.append("polarity_negation_contradiction")
        if imp_rel in (NatLogRel.NEGATION, NatLogRel.ALTERNATION):
            contradiction_reasons.append(f"implicative_contradiction:{q_cl.implicative}")
        if antonym_conflicts:
            contradiction_reasons.append(f"antonym_contradiction:{antonym_conflicts[0][0]}!={antonym_conflicts[0][1]}")
        if role_swaps:
            contradiction_reasons.append(role_swaps[0])
        if sent_spliced_entities:
            contradiction_reasons.append(f"cross_sentence_entity_splice:{','.join(sent_spliced_entities[:2])}")
        if date_mismatches:
            contradiction_reasons.append(date_mismatches[0])
        if taxonomic_violations:
            contradiction_reasons.append(taxonomic_violations[0])
        if mod_mismatches:
            contradiction_reasons.append(mod_mismatches[0])
        if quant_rel == NatLogRel.REVERSE:
            contradiction_reasons.append(f"quantifier_scope_unsupported:{q_cl.quantifier}")
        if missing_entities:
            contradiction_reasons.append(f"missing_entities:{','.join(missing_entities[:2])}")
        if missing_nums:
            contradiction_reasons.append(f"missing_numbers:{','.join(missing_nums[:2])}")
        if not ans_type_ok:
            contradiction_reasons.append(f"missing_answer_type:{q_graph.expected_answer_type}")
        if ungrounded_sup_flag:
            contradiction_reasons.append(f"ungrounded_superlative:{ungrounded_sup_words[0]}")
        if ungrounded_event_verb_flag:
            contradiction_reasons.append(f"ungrounded_event_verb:{ungrounded_event_verbs[0]}")
        if modality_mismatch_flag:
            contradiction_reasons.append("epistemic_modality_mismatch")
        if clause_split_gap >= 0.25:
            contradiction_reasons.append(f"cross_clause_splice_gap:{clause_split_gap:.2f}")

        if any(r == NatLogRel.NEGATION for r in projected_rels):
            overall_rel = NatLogRel.NEGATION
        elif any(r == NatLogRel.ALTERNATION for r in projected_rels):
            overall_rel = NatLogRel.ALTERNATION
        elif any(r == NatLogRel.REVERSE for r in projected_rels):
            overall_rel = NatLogRel.REVERSE
        else:
            overall_rel = compose_relation_chain(projected_rels)

        contradicted = overall_rel in (NatLogRel.NEGATION, NatLogRel.ALTERNATION)
        entails = (
            (overall_rel in (NatLogRel.EQUIV, NatLogRel.FORWARD))
            and (not contradicted)
            and ans_type_ok
            and (not missing_entities)
            and (not sent_entity_splice_flag)
            and (content_sent_cov >= 0.45)
        )

        # Combined continuous structural alignment score in [0, 1]
        score = (
            0.24 * content_sent_cov
            + 0.12 * content_pass_cov
            + 0.18 * ent_sent_cov
            + 0.14 * role_score
            + 0.12 * pred_score
            + 0.10 * mod_score
            + 0.06 * wl_sim
            + 0.04 * qehdc_sim
        )
        if pol_rel == NatLogRel.NEGATION:
            score -= 0.40
        if imp_rel in (NatLogRel.NEGATION, NatLogRel.ALTERNATION):
            score -= 0.35
        if antonym_conflicts:
            score -= 0.38
        if role_swaps:
            score -= 0.42
        if sent_entity_splice_flag:
            score -= 0.36
        if date_mismatches:
            score -= 0.36
        if taxonomic_violations:
            score -= 0.30
        if hard_mod_conflicts:
            score -= min(0.32, 0.16 * hard_mod_conflicts)
        if missing_entities:
            score -= min(0.38, 0.28 * (len(missing_entities) / max(1, len(q_graph.entities))))
        if missing_nums:
            score -= 0.26
        if not ans_type_ok:
            score -= 0.38
        if quant_rel == NatLogRel.REVERSE:
            score -= 0.22
        if ungrounded_sup_flag:
            score -= 0.28
        if ungrounded_event_verb_flag:
            score -= 0.28
        if modality_mismatch_flag:
            score -= 0.34
        score -= 0.26 * spliced_other_sent_frac + 0.28 * clause_split_gap + 0.18 * cross_sent_ent_gap
        score = max(0.0, min(1.0, score))

        return NaturalLogicAlignment(
            evidence_index=evidence_index,
            evidence_text=e_graph.text,
            aligned_clause_id=best_e_cl.clause_id,
            entailment_relation=overall_rel,
            entails=entails,
            contradicted=contradicted,
            wl_structural_sim=round(wl_sim, 4),
            qehdc_sim=round(qehdc_sim, 4),
            predicate_relation=pred_rel,
            predicate_score=round(pred_score, 4),
            role_alignment_score=round(role_score, 4),
            modifier_attachment_score=round(mod_score, 4),
            polarity_relation=pol_rel,
            implicative_relation=imp_rel,
            quantifier_relation=quant_rel,
            date_number_relation=date_num_rel,
            entity_sent_cov=round(ent_sent_cov, 4),
            entity_pass_cov=round(ent_pass_cov, 4),
            content_sent_cov=round(content_sent_cov, 4),
            content_pass_cov=round(content_pass_cov, 4),
            ungrounded_content_frac=round(ungrounded_sent_frac, 4),
            ungrounded_in_passage_frac=round(ungrounded_pass_frac, 4),
            cross_sentence_content_gap=round(cross_sent_content_gap, 4),
            cross_sentence_entity_gap=round(cross_sent_ent_gap, 4),
            exact_lexical_overlap=round(exact_overlap, 4),
            high_overlap_mismatch_signal=round(high_overlap_mismatch, 4),
            answer_type_satisfied=ans_type_ok,
            role_details=tuple(role_details),
            role_swaps_detected=tuple(role_swaps),
            antonym_conflicts=tuple(antonym_conflicts),
            modifier_mismatches=tuple(mod_mismatches),
            taxonomic_violations=tuple(taxonomic_violations),
            date_mismatches=tuple(date_mismatches),
            missing_entities=tuple(missing_entities),
            missing_numbers=tuple(missing_nums),
            ungrounded_content_words=tuple(ungrounded_pass),
            contradiction_reasons=tuple(dict.fromkeys(contradiction_reasons)),
            combined_alignment_score=round(score, 4),
            competing_slot_substitutions=tuple(dict.fromkeys(competing_subs)),
            clause_split_gap=round(clause_split_gap, 4),
            spliced_other_sent_frac=round(spliced_other_sent_frac, 4),
            sent_entity_splice_flag=sent_entity_splice_flag,
            hard_modifier_conflict_count=hard_mod_conflicts,
            ungrounded_superlative_flag=ungrounded_sup_flag,
            ungrounded_event_verb_flag=ungrounded_event_verb_flag,
            modality_mismatch_flag=modality_mismatch_flag,
        )
