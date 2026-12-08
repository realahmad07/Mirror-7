"""Stage S15 HotpotQA Multi-Hop Semantic Reasoning & Role-Directed Span Solver.

Combines:
1. Joint 2-Hop Bridge-Graph Retrieval (title-link + reverse-link + union question coverage).
2. Structured Comparison & Yes/No Natural-Logic Resolver (attribute extraction via
   OEWN 2024 taxonomy, full calendar date comparison, unit-scaled numeric comparison,
   co-hyponym alternation detection, and shared-attribute extraction).
3. Bridge Question Decomposition + Stage S15 ``RoleDirectedSpanExtractor`` (detecting
   bridge-entity-as-answer via OEWN/lead-sentence typing vs Hop-2 role-filled span).

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ stdlib ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
- ZERO hardcoded benchmark task IDs or answers.
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Sequence

from research.semantic_logic_s15.lexicon import (
    CLOSED_COHYPONYM_GROUPS,
    NUMBER_WORD_TO_DIGIT,
    SemanticLexicon,
    simple_stem,
)
from research.semantic_logic_s15.natural_logic import (
    QUESTION_META_WORDS,
    NaturalLogicAligner,
)
from research.semantic_logic_s15.parser import (
    MONTH_MAP,
    STOPWORDS_GRAMMAR,
    MicroEGraphParser,
    ParsedDate,
    ascii_fold,
    extract_dates,
    extract_entities,
)
from research.semantic_logic_s15.span_extractor import RoleDirectedSpanExtractor

_YES_NO_RE = re.compile(r"^\s*(?:are|were|is|was|did|do|does|have|has|had|can|could)\b", re.I)
_COMP_OLDER_RE = re.compile(
    r"\b(?:older|earlier|first|born\s+first|founded\s+first|started\s+first|established\s+first|released\s+first|opened\s+first|created\s+first|preceded|before|eldest|oldest)\b",
    re.I,
)
_COMP_NEWER_RE = re.compile(
    r"\b(?:younger|newer|later|more\s+recent|born\s+later|founded\s+later|started\s+later|released\s+later|after|last|newest|youngest|most\s+recent)\b",
    re.I,
)
_COMP_MORE_RE = re.compile(
    r"\b(?:more|larger|bigger|higher|greater|longer|taller|heavier|wider|deeper|richer|faster|stronger|further|farther|most|largest|biggest|highest|longest|tallest)\b",
    re.I,
)
_COMP_LESS_RE = re.compile(
    r"\b(?:fewer|less|smaller|shorter|lower|lighter|narrower|shallower|slower|weaker|least|smallest|shortest|lowest)\b",
    re.I,
)
_IN_COMMON_RE = re.compile(r"\b(?:in\s+common|both\s+(?:share|belong|have)|what\s+(?:[a-z]+\s+){0,2}(?:are|were|do|did)\s+both)\b", re.I)
_MONTH_NUM: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_UNIT_MULT: dict[str, float] = {
    "trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3, "hundred": 1e2,
}
_SCALED_NUM_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(trillion|billion|bn|million|thousand|hundred)?\b",
    re.I,
)
_NATIONALITIES: frozenset[str] = CLOSED_COHYPONYM_GROUPS[7]
_COUNTRIES: frozenset[str] = CLOSED_COHYPONYM_GROUPS[8]
_COMMON_OCCUPATIONS: frozenset[str] = frozenset(
    {
        "actor", "actress", "director", "filmmaker", "producer", "screenwriter", "writer",
        "author", "novelist", "poet", "journalist", "singer", "songwriter", "musician",
        "composer", "pianist", "guitarist", "rapper", "politician", "president", "senator",
        "governor", "minister", "king", "queen", "emperor", "duke", "scientist", "physicist",
        "chemist", "biologist", "mathematician", "astronomer", "inventor", "engineer",
        "architect", "painter", "sculptor", "artist", "photographer", "player", "footballer",
        "basketball", "baseball", "cricketer", "boxer", "swimmer", "coach", "manager",
        "businessman", "entrepreneur", "economist", "philosopher", "historian", "lawyer",
        "judge", "doctor", "physician", "general", "admiral", "explorer", "band", "group",
        "magazine", "newspaper", "film", "movie", "novel", "book", "song", "album", "series",
        "university", "college", "school", "company", "corporation", "city", "town", "village",
        "river", "mountain", "lake", "island", "airport", "stadium", "museum", "genus", "species",
    }
)


def _strip_disambig(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def _toks(text: str) -> list[str]:
    return [
        simple_stem(w)
        for w in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(text))
        if len(w) > 1 and w not in STOPWORDS_GRAMMAR
    ]


def _raw_words(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(text))
        if len(w) > 1 and w not in STOPWORDS_GRAMMAR
    ]


def _bm25(query_toks: Sequence[str], docs_toks: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n = len(docs_toks)
    if n == 0 or not query_toks:
        return [0.0] * n
    df: Counter[str] = Counter()
    lens = [len(d) for d in docs_toks]
    avgdl = sum(lens) / max(1, n)
    tfs = [Counter(d) for d in docs_toks]
    for tf in tfs:
        for k in tf:
            df[k] += 1
    q_uniq = list(dict.fromkeys(query_toks))
    scores: list[float] = []
    for tf, dl in zip(tfs, lens):
        s = 0.0
        for q in q_uniq:
            f = tf.get(q, 0)
            if f <= 0:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append(s)
    return scores


def _date_sort_key(d: ParsedDate) -> tuple[int, int, int] | None:
    if not d.year:
        return None
    m_yr = re.match(r"(\d{4})", d.year)
    if not m_yr:
        return None
    yr = int(m_yr.group(1))
    mo = _MONTH_NUM.get(d.month, 6)
    dy = int(d.day) if d.day.isdigit() else 15
    return (yr, mo, dy)


def _extract_scaled_numbers(text: str, *, exclude_years: bool = True) -> list[float]:
    vals: list[float] = []
    for m in _SCALED_NUM_RE.finditer(text):
        raw_n = m.group(1).replace(",", "")
        unit = (m.group(2) or "").casefold()
        try:
            v = float(raw_n)
        except ValueError:
            continue
        if exclude_years and not unit and 1500 <= v <= 2030 and "." not in raw_n:
            continue
        v *= _UNIT_MULT.get(unit, 1.0)
        vals.append(v)
    return vals


class S15HotpotMultiHopSolver:
    """CPU-native Stage S15 Multi-Hop QA solver using Micro-E-Graphs + Natural Logic + Role Span Extraction."""

    def __init__(
        self,
        lexicon: SemanticLexicon,
        parser: MicroEGraphParser | None = None,
        aligner: NaturalLogicAligner | None = None,
        span_extractor: RoleDirectedSpanExtractor | None = None,
    ) -> None:
        self.lexicon = lexicon
        self.parser = parser or MicroEGraphParser(lexicon)
        self.aligner = aligner or NaturalLogicAligner(lexicon)
        self.span_extractor = span_extractor or RoleDirectedSpanExtractor(lexicon)

    def _match_titles_in_question(self, question: str, paragraphs: Sequence[tuple[str, tuple[str, ...]]]) -> list[int]:
        q_fold = ascii_fold(question)
        q_raw_set = set(_raw_words(question))
        matched: list[tuple[float, int]] = []
        for idx, (title, _sents) in enumerate(paragraphs):
            t_clean = ascii_fold(_strip_disambig(title))
            if len(t_clean) >= 3 and t_clean in q_fold:
                # Require word boundary match for short titles so "It" / "Art" don't false-match inside words
                if len(t_clean) <= 5:
                    if not re.search(r"\b" + re.escape(t_clean) + r"\b", q_fold):
                        continue
                matched.append((float(len(t_clean)) + 10.0, idx))
            else:
                # Partial exact overlap on multi-word distinctive titles (e.g., last name or core phrase)
                t_words = [w for w in _raw_words(t_clean) if len(w) >= 3]
                if len(t_words) >= 2 and all(w in q_raw_set for w in t_words):
                    matched.append((float(len(t_clean)), idx))
        matched.sort(reverse=True)
        # Deduplicate overlapping substring titles where a longer title completely subsumes a shorter one
        chosen: list[int] = []
        chosen_strs: list[str] = []
        for _sc, idx in matched:
            tc = ascii_fold(_strip_disambig(paragraphs[idx][0]))
            if any(tc in prev and tc != prev for prev in chosen_strs):
                continue
            chosen.append(idx)
            chosen_strs.append(tc)
        return chosen

    def _extract_attributes_from_lead(self, title: str, sents: Sequence[str]) -> dict[str, set[str]]:
        """Extract structured nationality, country, location, occupation/type, and copula attributes from a paragraph."""
        lead = sents[0] if sents else ""
        full = " ".join(sents[:3])
        lead_words = _raw_words(lead)
        full_words = _raw_words(full)
        title_words = set(_raw_words(_strip_disambig(title)))

        nats = {w for w in full_words if w in _NATIONALITIES}
        ctrys = {w for w in full_words if w in _COUNTRIES}
        occs = {self.lexicon.lemmatize(w, pos_hint="n") for w in lead_words if w not in title_words and (w in _COMMON_OCCUPATIONS or self.lexicon.lemmatize(w, pos_hint="n") in _COMMON_OCCUPATIONS)}
        # Extract copula predicate words ("X is an American film director...")
        m_cop = re.search(r"\b(?:is|was|are|were)\s+(?:a|an|the)?\s*([^.,;()]{3,80})", lead, re.I)
        cop_words: set[str] = set()
        if m_cop:
            for w in _raw_words(m_cop.group(1)):
                if w not in title_words:
                    cop_words.add(self.lexicon.lemmatize(w))
        locs = {ascii_fold(e) for e in extract_entities(full) if ascii_fold(e) != ascii_fold(_strip_disambig(title)) and ("LOCATION" in self.lexicon.semantic_categories(e) or ascii_fold(e) in _COUNTRIES)}
        return {
            "nationality": nats,
            "country": ctrys | nats,
            "occupation": occs,
            "copula": cop_words,
            "location": locs | ctrys,
        }

    def _resolve_comparison(
        self,
        question: str,
        paragraphs: Sequence[tuple[str, tuple[str, ...]]],
        idx_a: int,
        idx_b: int,
    ) -> dict[str, Any]:
        q_low = ascii_fold(question)
        q_toks = _toks(question)
        title_a, sents_a = paragraphs[idx_a]
        title_b, sents_b = paragraphs[idx_b]
        clean_a = _strip_disambig(title_a)
        clean_b = _strip_disambig(title_b)

        sa_scores = _bm25(q_toks, [_toks(s) for s in sents_a])
        sb_scores = _bm25(q_toks, [_toks(s) for s in sents_b])
        best_sa = max(range(len(sa_scores)), key=lambda i: sa_scores[i]) if sa_scores else 0
        best_sb = max(range(len(sb_scores)), key=lambda i: sb_scores[i]) if sb_scores else 0

        txt_a = " ".join(sents_a)
        txt_b = " ".join(sents_b)
        sent_a = sents_a[best_sa] if sents_a else ""
        sent_b = sents_b[best_sb] if sents_b else ""
        cited_facts = [(title_a, best_sa), (title_b, best_sb)]
        if best_sa != 0 and sents_a:
            cited_facts.append((title_a, 0))
        if best_sb != 0 and sents_b:
            cited_facts.append((title_b, 0))
        cited_facts = list(dict.fromkeys(cited_facts))[:3]

        attr_a = self._extract_attributes_from_lead(title_a, sents_a)
        attr_b = self._extract_attributes_from_lead(title_b, sents_b)
        title_words = set(_raw_words(clean_a)) | set(_raw_words(clean_b))

        # --- Case 1: Yes/No Comparison ("Are/Were X and Y both ...?", "Were X and Y of the same ...?") ---
        if _YES_NO_RE.search(question):
            if "same" in q_low:
                # Identify WHICH attribute is asked to be the same!
                if re.search(r"\b(?:nationality|country|nation|citizenship)\b", q_low):
                    if attr_a["country"] and attr_b["country"]:
                        ans = "yes" if (attr_a["country"] & attr_b["country"]) else "no"
                    else:
                        ans = "yes" if (attr_a["location"] & attr_b["location"]) else "no"
                elif re.search(r"\b(?:state|city|region|location|located|based|place|county|province|continent)\b", q_low):
                    if attr_a["location"] and attr_b["location"]:
                        ans = "yes" if (attr_a["location"] & attr_b["location"]) else "no"
                    else:
                        ents_a = {ascii_fold(e) for e in extract_entities(sent_a)} - {ascii_fold(clean_a)}
                        ents_b = {ascii_fold(e) for e in extract_entities(sent_b)} - {ascii_fold(clean_b)}
                        ans = "yes" if (ents_a & ents_b) else "no"
                elif re.search(r"\b(?:profession|occupation|job|career|field|industry|type|kind|category|genre|sport|instrument|position|genus|family|species)\b", q_low):
                    shared = (attr_a["occupation"] & attr_b["occupation"]) | (attr_a["copula"] & attr_b["copula"])
                    shared -= {"american", "british", "english", "french", "german", "born", "known", "first", "one", "two", "also", "former", "based"}
                    ans = "yes" if shared else "no"
                elif re.search(r"\b(?:year|century|decade|era|date|time)\b", q_low):
                    ya = {d.year for d in extract_dates(txt_a) if d.year}
                    yb = {d.year for d in extract_dates(txt_b) if d.year}
                    ans = "yes" if (ya & yb) else "no"
                else:
                    # General "same <X>": check shared specific entities or non-generic copula lemmas
                    ents_a = {ascii_fold(e) for e in extract_entities(sent_a)} - {ascii_fold(clean_a)}
                    ents_b = {ascii_fold(e) for e in extract_entities(sent_b)} - {ascii_fold(clean_b)}
                    shared_cop = (attr_a["copula"] & attr_b["copula"]) - {"known", "born", "former", "also", "first", "one", "located", "based", "named"}
                    ans = "yes" if (ents_a & ents_b) or len(shared_cop) >= 1 else "no"
            else:
                # Explicit property check: "Are X and Y both <PROP>?"
                prop_words = [
                    w for w in _raw_words(question)
                    if w not in title_words
                    and w not in QUESTION_META_WORDS
                    and w not in {"both", "same", "either", "neither", "located", "based", "born", "from", "made", "known", "still"}
                ]
                if prop_words:
                    a_bag = set(_raw_words(txt_a)) | {self.lexicon.lemmatize(w) for w in _raw_words(txt_a)}
                    b_bag = set(_raw_words(txt_b)) | {self.lexicon.lemmatize(w) for w in _raw_words(txt_b)}
                    # Require majority of target property words (or their OEWN synonyms/hyponyms!) in BOTH paragraphs
                    hits_a = 0
                    hits_b = 0
                    for pw in prop_words:
                        p_syns = self.lexicon.synonyms(pw) | {pw, self.lexicon.lemmatize(pw)}
                        if p_syns & a_bag or any(self.lexicon.is_hyponym_of(w, pw) for w in attr_a["copula"]):
                            hits_a += 1
                        if p_syns & b_bag or any(self.lexicon.is_hyponym_of(w, pw) for w in attr_b["copula"]):
                            hits_b += 1
                    req = max(1, (len(prop_words) + 1) // 2)
                    ans = "yes" if (hits_a >= req and hits_b >= req) else "no"
                else:
                    shared = (attr_a["copula"] & attr_b["copula"]) - {"known", "born", "former"}
                    ans = "yes" if shared else "no"
            return {"answer": ans, "cited_titles": [title_a, title_b], "cited_facts": cited_facts[:2]}

        # --- Case 2: Shared Attribute Question ("What <attr> do A and B have in common?") ---
        if _IN_COMMON_RE.search(question):
            if re.search(r"\b(?:nationality|country)\b", q_low) and (attr_a["nationality"] & attr_b["nationality"]):
                ans = sorted(attr_a["nationality"] & attr_b["nationality"])[0].title()
            elif attr_a["occupation"] & attr_b["occupation"]:
                ans = sorted(attr_a["occupation"] & attr_b["occupation"])[0]
            elif attr_a["location"] & attr_b["location"]:
                ans = sorted(attr_a["location"] & attr_b["location"])[0].title()
            else:
                shared = (attr_a["copula"] & attr_b["copula"]) - {"known", "born", "former", "also", "first", "one", "two"}
                ans = " ".join(sorted(shared)[:2]) if shared else clean_a
            return {"answer": ans, "cited_titles": [title_a, title_b], "cited_facts": cited_facts[:2]}

        # --- Case 3: Comparative Selection ("Which X was older/newer/more/less/located in Z, A or B?") ---
        # Check temporal comparative (older/earlier/first vs younger/newer/later) using full calendar dates!
        if _COMP_OLDER_RE.search(question) or _COMP_NEWER_RE.search(question):
            # Prefer dates from best-matching sentence first, then lead sentence, then full paragraph
            dates_a = [k for k in (_date_sort_key(d) for d in extract_dates(sent_a)) if k] or [k for k in (_date_sort_key(d) for d in extract_dates(txt_a)) if k]
            dates_b = [k for k in (_date_sort_key(d) for d in extract_dates(sent_b)) if k] or [k for k in (_date_sort_key(d) for d in extract_dates(txt_b)) if k]
            if dates_a and dates_b:
                # For birth/founding/release, earliest date in lead/sentence is typically the event date
                da = min(dates_a)
                db = min(dates_b)
                if _COMP_OLDER_RE.search(question):
                    ans = clean_a if da <= db else clean_b
                else:
                    ans = clean_a if da >= db else clean_b
                return {"answer": ans, "cited_titles": [title_a, title_b], "cited_facts": cited_facts[:2]}

        # Check quantitative comparative (more/larger/higher/longer vs fewer/less/smaller/shorter) with unit scaling!
        if _COMP_MORE_RE.search(question) or _COMP_LESS_RE.search(question):
            na = _extract_scaled_numbers(sent_a) or _extract_scaled_numbers(txt_a)
            nb = _extract_scaled_numbers(sent_b) or _extract_scaled_numbers(txt_b)
            if na and nb:
                va = max(na)
                vb = max(nb)
                if _COMP_MORE_RE.search(question):
                    ans = clean_a if va >= vb else clean_b
                else:
                    ans = clean_a if va <= vb else clean_b
                return {"answer": ans, "cited_titles": [title_a, title_b], "cited_facts": cited_facts[:2]}

        # Non-numeric property selection ("Which of A or B is located in X / directed by Y / a politician?")
        prop_toks = [t for t in q_toks if t not in set(_toks(clean_a)) and t not in set(_toks(clean_b))]
        if prop_toks:
            pa_sc = _bm25(prop_toks, [_toks(txt_a), _toks(txt_b)])
            ans = clean_a if pa_sc[0] >= pa_sc[1] else clean_b
        else:
            ans = clean_a if (sa_scores[best_sa] if sa_scores else 0.0) >= (sb_scores[best_sb] if sb_scores else 0.0) else clean_b
        return {"answer": ans, "cited_titles": [title_a, title_b], "cited_facts": cited_facts[:2]}

    def _bridge_entity_is_answer(
        self,
        q_graph: Any,
        bridge_title: str,
        p2_sents: Sequence[str],
        p2_best_sent: str,
    ) -> bool:
        """Decide structurally whether the Hop-2 article title itself IS the answer to Q."""
        q_low = ascii_fold(q_graph.text)
        b_clean = _strip_disambig(bridge_title)
        b_fold = ascii_fold(b_clean)
        if not b_clean or b_fold in q_low:
            return False
        # Never return article title if Q asks for year/date/number/percentage/reason/manner/modifier
        if q_graph.expected_answer_type in ("YEAR", "DATE_TIME", "NUMERIC", "PERCENTAGE", "REASON", "MANNER", "MODIFIER", "BOOLEAN"):
            return False
        if re.search(r"\b(?:when|where|what\s+year|how\s+many|how\s+much|how\s+old|how\s+long|what\s+percentage|what\s+nationality|what\s+position|what\s+role|what\s+occupation|what\s+genre|what\s+city|what\s+state|what\s+country|located\s+in|born\s+in|died\s+in|capital\s+of|population|nickname)\b", q_low):
            # Exception: "Which country/city/state..." where the bridge title IS a country/city/state!
            if not re.match(r"^\s*(?:which|what)\s+(?:country|city|state|town|film|movie|book|novel|song|album|band|team|university|company|person|actor|director|author|president|king|river|mountain|magazine|newspaper|show|series|game|character|actor|actress|singer|player)\b", q_low):
                return False

        lead = p2_sents[0] if p2_sents else ""
        wh_head = q_graph.wh_head_noun.casefold()
        # Check if Q starts with "Who ..." or "Which <N> ..." or "What <N> ..." where <N> describes bridge_title!
        if re.match(r"^\s*who\b", q_low):
            is_person_p2 = bool(re.search(r"\(\s*(?:born|\d{4}\s*[–-])", lead)) or ("PERSON" in self.lexicon.semantic_categories(b_clean))
            # If Q asks "Who was/is <description>?" or "Who <verb> <hop1> and <verb> ...?" where p2 is a person
            # and Q is NOT asking "Who directed/wrote/founded/formed <b_clean>?" -> b_clean IS the answer!
            if is_person_p2:
                return True
        if wh_head and wh_head not in QUESTION_META_WORDS:
            lead_low = ascii_fold(lead)
            wh_st = simple_stem(wh_head)
            lead_stems = {simple_stem(w) for w in _raw_words(lead[:220])}
            # e.g., Q: "Which film starring X...", "What is the name for the adventure in..." + lead mentions wh_head
            if wh_st in lead_stems or self.lexicon.is_hyponym_of(b_clean, wh_head):
                if re.match(r"^\s*(?:which|what)\s+(?:is\s+the\s+name\s+(?:of|for)\s+the\s+)?(?:[a-z]+\s+){0,3}" + re.escape(wh_head) + r"\b", q_low):
                    return True
        if re.match(r"^\s*what\s+(?:is|was)\s+the\s+name\s+(?:of|for)\s+(?:the\s+)?([a-z]+)", q_low):
            m_nm = re.match(r"^\s*what\s+(?:is|was)\s+the\s+name\s+(?:of|for)\s+(?:the\s+)?([a-z]+)", q_low)
            if m_nm and simple_stem(m_nm.group(1)) in {simple_stem(w) for w in _raw_words(lead[:220])}:
                return True
        return False

    def predict(self, item: Any) -> dict[str, Any]:
        """Predict answer, cited_titles, and cited_facts for a ``PublicHotpotItem``."""
        question = str(item.question)
        paragraphs: Sequence[tuple[str, tuple[str, ...]]] = item.paragraphs
        n = len(paragraphs)
        if n == 0:
            return {"answer": "", "cited_titles": [], "cited_facts": []}

        q_low = ascii_fold(question)
        q_toks = _toks(question)
        q_tok_set = set(q_toks)
        doc_texts = [title + " " + " ".join(sents) for title, sents in paragraphs]
        doc_toks = [_toks(dt) for dt in doc_texts]
        bm25 = _bm25(q_toks, doc_toks)
        title_hits = self._match_titles_in_question(question, paragraphs)

        # 1. Comparison detection (2 title anchors + comparative/yes-no/both/or cues)
        is_explicit_comp = (
            bool(_YES_NO_RE.search(question))
            or bool(_IN_COMMON_RE.search(question))
            or (
                len(title_hits) >= 2
                and (
                    "both" in q_low
                    or "same" in q_low
                    or " or " in q_low
                    or bool(_COMP_OLDER_RE.search(question))
                    or bool(_COMP_NEWER_RE.search(question))
                    or bool(_COMP_MORE_RE.search(question))
                    or bool(_COMP_LESS_RE.search(question))
                )
            )
            or ("both" in q_low and " and " in q_low)
        )
        if is_explicit_comp and n >= 2:
            if len(title_hits) >= 2:
                idx_a, idx_b = title_hits[0], title_hits[1]
            else:
                ranked = sorted(range(n), key=lambda i: bm25[i] + (3.5 if i in title_hits else 0.0), reverse=True)
                idx_a, idx_b = ranked[0], ranked[1]
            return self._resolve_comparison(question, paragraphs, idx_a, idx_b)

        # 2. Joint 2-Hop Bridge-Graph Retrieval
        # Precompute clean titles, lowercase full paragraph texts, and per-sentence BM25
        clean_titles = [ascii_fold(_strip_disambig(t)) for t, _ in paragraphs]
        para_lows = [ascii_fold(" ".join(sents)) for _, sents in paragraphs]
        sent_toks_all = [[_toks(s) for s in sents] for _, sents in paragraphs]
        sent_bm25_all = [_bm25(q_toks, st) for st in sent_toks_all]

        # Candidate Hop-1 anchors: all title hits + top-4 BM25 paragraphs
        cand_p1 = list(dict.fromkeys(
            list(title_hits[:3]) + sorted(range(n), key=lambda i: bm25[i], reverse=True)[:4]
        ))

        best_pair: tuple[float, int, int, int, int] | None = None  # (score, p1, s1, p2, s2)
        for p1 in cand_p1:
            t1_c = clean_titles[p1]
            s1_scores = sent_bm25_all[p1]
            best_s1 = max(range(len(s1_scores)), key=lambda i: s1_scores[i]) if s1_scores else 0
            s1_low = ascii_fold(paragraphs[p1][1][best_s1]) if paragraphs[p1][1] else ""
            s1_toks = set(sent_toks_all[p1][best_s1]) if sent_toks_all[p1] else set()
            p1_anchor_bonus = 3.2 if p1 in title_hits else 0.0

            # Build bridge query combining Q tokens + novel tokens from s1
            bridge_toks = [t for t in s1_toks if t not in q_tok_set]
            hop2_q = list(q_toks) + bridge_toks[:12]
            hop2_bm25 = _bm25(hop2_q, doc_toks)

            for p2 in range(n):
                if p2 == p1:
                    continue
                t2_c = clean_titles[p2]
                link_sc = 0.0
                s1_for_link = best_s1
                # Direct link from p1's best sentence (or any sentence in p1) to p2's title!
                if len(t2_c) >= 3 and t2_c in s1_low:
                    link_sc += 6.0
                elif len(t2_c) >= 3 and t2_c in para_lows[p1]:
                    link_sc += 4.2
                    # Find which sentence in p1 actually links to t2!
                    for si, stxt in enumerate(paragraphs[p1][1]):
                        if t2_c in ascii_fold(stxt):
                            s1_for_link = si
                            break
                # Reverse link: p2 mentions p1's title!
                if len(t1_c) >= 3 and t1_c in para_lows[p2]:
                    link_sc += 3.0

                # Joint union question token coverage across (p1, p2)
                union_toks = set(doc_toks[p1]) | set(doc_toks[p2])
                union_cov = len(q_tok_set & union_toks) / max(1, len(q_tok_set))

                # Best sentence in p2: focus strongly on UNCOVERED question tokens (the Hop-2 predicate/target!)
                # so Hop-2 picks "served as Chief of Protocol" instead of re-matching Hop-1 tokens!
                q_uncovered = [t for t in q_toks if t not in set(doc_toks[p1])]
                s2_q = (q_uncovered * 2) + list(q_toks) + bridge_toks[:6]
                s2_scores = _bm25(s2_q, sent_toks_all[p2])
                best_s2 = 0
                best_s2_v = -1e9
                for si, sc2 in enumerate(s2_scores):
                    bonus2 = 1.2 if (len(t1_c) >= 3 and t1_c in ascii_fold(paragraphs[p2][1][si])) else 0.0
                    bonus2 += 0.30 if si == 0 else 0.0
                    if sc2 + bonus2 > best_s2_v:
                        best_s2_v = sc2 + bonus2
                        best_s2 = si

                pair_sc = bm25[p1] + p1_anchor_bonus + 0.85 * hop2_bm25[p2] + link_sc + 4.0 * union_cov
                if best_pair is None or pair_sc > best_pair[0]:
                    best_pair = (pair_sc, p1, s1_for_link, p2, best_s2)

        if best_pair is None:
            t0, sents0 = paragraphs[0]
            return {"answer": _strip_disambig(t0), "cited_titles": [t0], "cited_facts": [(t0, 0)]}

        _, p1, s1_idx, p2, s2_idx = best_pair
        t1, sents1 = paragraphs[p1]
        t2, sents2 = paragraphs[p2]

        # Decide which hop holds the final answer (normally p2, unless p2 was already in Q and p1 was NOT!)
        if p2 in title_hits and p1 not in title_hits:
            p1, p2 = p2, p1
            s1_idx, s2_idx = s2_idx, s1_idx
            t1, sents1 = paragraphs[p1]
            t2, sents2 = paragraphs[p2]

        s1_text = sents1[s1_idx] if sents1 else ""
        s2_text = sents2[s2_idx] if sents2 else ""
        qg = self.parser.parse(question, is_question=True)

        # Collect cited supporting facts (include s1_idx + top BM25 sentence of p1 if different and strong, and s2_idx)
        cited_facts: list[tuple[str, int]] = [(t1, s1_idx), (t2, s2_idx)]
        top_s1_bm25 = max(range(len(sent_bm25_all[p1])), key=lambda i: sent_bm25_all[p1][i]) if sent_bm25_all[p1] else 0
        if top_s1_bm25 != s1_idx and sent_bm25_all[p1] and sent_bm25_all[p1][top_s1_bm25] > 0.6 * max(1e-6, sent_bm25_all[p1][s1_idx]):
            cited_facts.append((t1, top_s1_bm25))
        cited_facts = list(dict.fromkeys(cited_facts))

        # 3. Check if Hop-2 bridge title ITSELF is the exact answer!
        if self._bridge_entity_is_answer(qg, t2, sents2, s2_text):
            return {
                "answer": _strip_disambig(t2),
                "cited_titles": [t1, t2],
                "cited_facts": cited_facts,
            }

        # 4. Decomposed Hop-2 Role-Directed Span Extraction across p2's sentences!
        # Score EVERY sentence of p2 with Stage S15 NaturalLogicAligner + RoleDirectedSpanExtractor
        p2_graphs, p2_acros = self.parser.parse_passage_with_coref(sents2)
        b_clean = _strip_disambig(t2)
        t1_clean = _strip_disambig(t1)

        # Construct decomposed question emphasizing the bridge entity `b_clean` + Q's core WH query
        best_span_ans = ""
        best_span_sc = -1e9
        best_span_s2 = s2_idx
        for si, eg in enumerate(p2_graphs):
            prev_ents = p2_graphs[si - 1].entities[:2] if si > 0 else (b_clean,)
            al = self.aligner.align_sentence(
                qg,
                eg,
                evidence_index=si,
                passage_graphs=p2_graphs,
                passage_acronyms=p2_acros,
                prev_subject_entities=prev_ents,
                use_role_alignment=True,
                use_natural_logic=True,
            )
            cand = self.span_extractor.extract_from_aligned(
                qg,
                eg,
                al,
                exclude_spans=(t1_clean, b_clean),
            )
            # Combine sentence alignment, answer-type satisfaction, and role-span score
            sent_prior = 0.35 if si == s2_idx else 0.0
            type_bonus = 0.65 if cand.semantic_type_matched else 0.0
            total = cand.score + 1.40 * al.combined_alignment_score + type_bonus + sent_prior
            if cand.span and total > best_span_sc:
                best_span_sc = total
                best_span_ans = cand.span
                best_span_s2 = si

        if best_span_s2 != s2_idx and (t2, best_span_s2) not in cited_facts:
            cited_facts.append((t2, best_span_s2))

        return {
            "answer": best_span_ans or b_clean,
            "cited_titles": [t1, t2],
            "cited_facts": cited_facts[:3],
        }
