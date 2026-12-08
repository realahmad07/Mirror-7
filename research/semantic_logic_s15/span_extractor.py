"""Stage S15 Role-Directed Span Extractor.

Extracts the exact phrase filling the questioned ``?answer`` role from an aligned
Micro-E-Graph pair ``(Q, E)`` using:
1. Direct predicate-argument role projection (``arg0`` with passive ``by``-agent recovery,
   ``arg1``/copula/appositive complement, ``pp_location``, ``pp_time``, ``pp_reason``,
   ``pp_manner``, ``quantity``, ``percentage``, pre-nominal ``modifier``).
2. OEWN 2024 taxonomic semantic-type & ``wh_head_noun`` hyponym verification
   (e.g., ``Georgia ⊑ country``, ``telecommunications`` modifying ``company``).
3. Clean NP / entity / date / quantity boundary trimming with novelty & predicate-anchor scoring.

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ stdlib ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

from research.semantic_logic_s15.lexicon import (
    CLOSED_COHYPONYM_GROUPS,
    NUMBER_WORD_TO_DIGIT,
    SemanticLexicon,
    simple_stem,
)
from research.semantic_logic_s15.natural_logic import (
    QUESTION_META_WORDS,
    NaturalLogicAlignment,
)
from research.semantic_logic_s15.parser import (
    DETERMINERS,
    PREPOSITIONS,
    STOPWORDS_GRAMMAR,
    WH_WORDS,
    ClauseFrame,
    MicroEGraph,
    ascii_fold,
    clean_text,
    extract_dates,
    extract_entities,
    extract_numbers,
)

_NAMED_PATTERN_RE = re.compile(
    r"\b(?:known\s+as|called|named|branded|termed|referred\s+to\s+as|defined\s+as|titled|entitled|dubbed|nicknamed)\s+(?:a\s+|an\s+|the\s+)?[\"“']?([^.,;:!?()\[\]\"”]{2,65})",
    re.I,
)
_PAREN_APPOSITIVE_RE = re.compile(r"\((?:branded\s+|also\s+known\s+as\s+|or\s+|formerly\s+)?([^()]{2,55})\)")
_PERCENT_RE = re.compile(
    r"(?:\d+(?:[.,]\d+)?\s*(?:%|percent|per\s+cent)|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)-(?:half|thirds?|fourths?|quarters?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?)\b|\b(?:half|quarter|third|majority|minority)\b)",
    re.I,
)
_REASON_CLAUSE_RE = re.compile(
    r"\b(?:because\s+of|due\s+to|as\s+a\s+result\s+of|in\s+order\s+to|because|since|to\s+[a-z]{3,})\s+([^.;!?]{4,90})",
    re.I,
)
_MANNER_CLAUSE_RE = re.compile(
    r"\b(?:by|through|via|using|with\s+the\s+help\s+of)\s+(?:a\s+|an\s+|the\s+)?([^.,;:!?]{3,75})",
    re.I,
)
_COPULA_COMP_RE = re.compile(
    r"\b(?:is|are|was|were|became|become|serves?\s+as|served\s+as|worked\s+as|acted\s+as)\s+(?:a\s+|an\s+|the\s+)?([^.,;:!?()]{2,70})",
    re.I,
)
_QUOTED_SPAN_RE = re.compile(r"(?:\"([^\"\n]{2,75})\"|“([^”\n]{2,75})”)")
_POSITION_ROLE_RE = re.compile(
    r"\b(?:served\s+as|worked\s+as|acted\s+as|appointed(?:\s+as)?|elected(?:\s+as)?|named(?:\s+as)?|held\s+the\s+(?:position|office|post|title|rank)\s+of|became)\s+(?:a\s+|an\s+|the\s+)?([^.,;:!?()]{3,75})",
    re.I,
)
_DEMONYMS: frozenset[str] = CLOSED_COHYPONYM_GROUPS[7]
_BAD_SINGLE_SPANS: frozenset[str] = STOPWORDS_GRAMMAR | frozenset(
    {
        "closely", "most", "more", "many", "several", "some", "all", "both", "each",
        "every", "few", "other", "another", "such", "however", "therefore", "furthermore",
        "moreover", "meanwhile", "otherwise", "likewise", "instead", "thus", "hence",
        "still", "also", "even", "just", "only", "very", "much", "well", "then", "now",
        "here", "there", "earlier", "later", "formerly", "currently", "recently",
        "generally", "typically", "especially", "particularly", "mainly", "mostly",
        "nearly", "almost", "overall", "specifically", "notably", "additionally",
        "hangul", "japanese", "korean", "chinese", "latin", "greek", "french", "german",
    }
)
_TRAILING_VERB_PREP_RE = re.compile(
    r"\b([a-z]{3,}(?:ed|en|ing|s|e)?)\s+(by|on|of|for|to|from|in|with|as|into|at|through)\s*\??\s*$",
    re.I,
)
_DURATION_SPAN_RE = re.compile(
    r"\b((?:from\s+\d{4}\s+(?:to|until|through)\s+\d{4}|\d{4}\s*(?:to|until|through|–|-)\s*\d{4}|(?:until|since|into|for|during|over|within)\s+(?:the\s+)?(?:[a-z0-9'-]+\s+){0,3}(?:century|centuries|decade|decades|year|years|month|months|day|days|week|weeks|hour|hours|\d{4})))\b",
    re.I,
)


@dataclass(frozen=True)
class RoleSpanCandidate:
    """Extracted answer phrase with role provenance and confidence score."""

    span: str
    role_source: str
    score: float
    evidence_index: int
    char_start: int
    char_end: int
    semantic_type_matched: bool


def _strip_clean(s: str) -> str:
    s = clean_text(s)
    s = s.strip(" \t\r\n.,;:!?()[]\"“”'—–-")
    # Trim leading stray determiners ONLY if phrase is long (> 3 words) or begins with standalone 'the/a/an'
    m = re.match(r"^(?:the|a|an)\s+(.+)$", s, re.I)
    if m and len(m.group(1).split()) >= 1:
        # Keep 'the' inside proper orgs like 'The Beatles' only when capitalized at start & proper
        if not (s.startswith("The ") and m.group(1)[0].isupper() and len(s.split()) <= 3):
            s = m.group(1).strip()
    return s


def _trim_to_np(phrase: str, max_words: int = 6) -> str:
    """Trim a clause fragment cleanly at subordination/punctuation boundaries."""
    s = clean_text(phrase)
    s = re.split(r"[,;:]|\b(?:which|who|whom|whose|that|although|though|while|whereas|because|where|when)\b", s, maxsplit=1, flags=re.I)[0]
    s = _strip_clean(s)
    words = s.split()
    if len(words) > max_words:
        s = " ".join(words[:max_words])
    return _strip_clean(s)


class RoleDirectedSpanExtractor:
    """Extracts the exact span filling the questioned ``?answer`` slot in aligned ``(Q, E)``."""

    def __init__(self, lexicon: SemanticLexicon) -> None:
        self.lexicon = lexicon

    def _semantic_type_matches(self, span: str, exp_type: str, wh_head: str) -> bool:
        sl = ascii_fold(span)
        if not sl:
            return False
        if exp_type == "YEAR":
            return bool(re.search(r"\b(?:1[0-9]{3}|20[0-9]{2}|century|decade)\b", sl))
        if exp_type == "DATE_TIME":
            return bool(extract_dates(span) or re.search(r"\b(?:century|decade|era|period|spring|summer|autumn|winter)\b", sl))
        if exp_type == "PERCENTAGE":
            return bool(_PERCENT_RE.search(span))
        if exp_type == "NUMERIC":
            return bool(
                re.search(r"\d", span)
                or any(w in NUMBER_WORD_TO_DIGIT for w in sl.split())
            )
        if exp_type == "LOCATION":
            cats = self.lexicon.semantic_categories(span)
            if "LOCATION" in cats:
                return True
            if wh_head and self.lexicon.is_hyponym_of(span, wh_head):
                return True
            return bool(span and span[0].isupper())
        if exp_type == "PERSON_ORG":
            cats = self.lexicon.semantic_categories(span)
            if cats & {"PERSON", "ORGANIZATION"}:
                return True
            if wh_head and self.lexicon.is_hyponym_of(span, wh_head):
                return True
            return bool(any(w and w[0].isupper() for w in span.split()))
        if wh_head and wh_head not in QUESTION_META_WORDS:
            if self.lexicon.is_hyponym_of(span, wh_head):
                return True
        return False

    def extract_from_aligned(
        self,
        q_graph: MicroEGraph,
        e_graph: MicroEGraph,
        alignment: NaturalLogicAlignment,
        *,
        exclude_spans: Sequence[str] = (),
        idf_lookup: Mapping[str, float] | None = None,
    ) -> RoleSpanCandidate:
        """Extract the highest-scoring role-directed span from ``e_graph`` for ``q_graph``."""
        text = e_graph.text
        if not text:
            return RoleSpanCandidate("", "empty", 0.0, alignment.evidence_index, 0, 0, False)

        wh_slot = q_graph.wh_slot
        wh_head = q_graph.wh_head_noun.casefold()
        exp_type = q_graph.expected_answer_type
        q_low = ascii_fold(q_graph.text)
        q_toks = set(re.findall(r"[a-z0-9][a-z0-9'-]*", q_low))
        q_lemmas = {self.lexicon.lemmatize(t) for t in q_toks if t not in STOPWORDS_GRAMMAR}
        q_stems = {simple_stem(t) for t in q_toks if t not in STOPWORDS_GRAMMAR}
        q_non_meta_stems = {simple_stem(t) for t in q_toks if t not in STOPWORDS_GRAMMAR and t not in QUESTION_META_WORDS}
        ex_folded = {ascii_fold(x) for x in exclude_spans if x}

        # Find aligned clause in e_graph
        aligned_cl: ClauseFrame = e_graph.primary_clause
        for cl in e_graph.clauses:
            if cl.clause_id == alignment.aligned_clause_id:
                aligned_cl = cl
                break

        # Collect anchor character positions of Q's non-meta content words inside E
        anchors: list[tuple[int, float]] = []
        for tok in e_graph.tokens:
            if tok.pos == "PUNCT" or tok.is_stop:
                continue
            st = simple_stem(tok.folded)
            if tok.folded in q_toks or tok.lemma in q_lemmas or st in q_non_meta_stems:
                w = float((idf_lookup or {}).get(st, 2.0))
                if tok.lemma == q_graph.primary_clause.pred:
                    w *= 1.6
                if wh_head and (tok.lemma == wh_head or st == simple_stem(wh_head)):
                    w *= 1.8
                anchors.append(((tok.start + tok.end) // 2, w))
        total_aw = sum(w for _, w in anchors) or 1.0

        # Candidate pool: list of (span_str, role_source, role_bonus, char_start, char_end)
        raw_cands: list[tuple[str, str, float, int, int]] = []
        seen_cands: set[str] = set()

        def _add(span_raw: str, source: str, bonus: float, cs: int = -1, ce: int = -1) -> None:
            sp = _strip_clean(span_raw)
            if not sp or len(sp) > 100:
                return
            sf = ascii_fold(sp)
            if sf in ex_folded or any(sf == e for e in ex_folded):
                return
            if cs < 0:
                idx = text.casefold().find(sp.casefold())
                cs = idx if idx >= 0 else 0
                ce = cs + len(sp)
            if sf in seen_cands:
                # Keep higher role bonus if already added
                for k_i, prev in enumerate(raw_cands):
                    if ascii_fold(prev[0]) == sf and bonus > prev[2]:
                        raw_cands[k_i] = (sp, source, bonus, cs, ce)
                return
            seen_cands.add(sf)
            raw_cands.append((sp, source, bonus, cs, ce))

        # --- 1. Role-Specific Targeted Extractions ---
        is_naming_q = bool(re.search(r"\b(?:called|named|known\s+as|referred\s+to\s+as|termed|defined\s+as|brand|name\s+of|title\s+of)\b", q_low))
        is_position_q = bool(re.search(r"\b(?:position|office|post|role|title|rank|occupation|profession|job|held\s+by|served\s+as)\b", q_low))
        asks_nationality = bool(re.search(r"\b(?:nationality|citizenship|ethnicity|heritage|origin|country|nation|language)\b", q_low))
        if is_naming_q:
            for m in _NAMED_PATTERN_RE.finditer(text):
                _add(_trim_to_np(m.group(1), 6), "role_appositive_named", 1.15, m.start(1), m.end(1))
            for m in _PAREN_APPOSITIVE_RE.finditer(text):
                _add(m.group(1), "role_paren_appositive", 0.95, m.start(1), m.end(1))
            for m in _QUOTED_SPAN_RE.finditer(text):
                g = m.group(1) or m.group(2) or ""
                _add(g, "role_quoted_name", 1.05, m.start(), m.end())
        if is_position_q:
            for m in _POSITION_ROLE_RE.finditer(text):
                _add(_trim_to_np(m.group(1), 8), "role_position_comp", 1.45, m.start(1), m.end(1))

        # 1a. Trailing Verb+Preposition Right-Complement Extraction
        # ("What is X characterized by?", "formed by who?", "based in what city?", "caused by what?")
        m_vp = _TRAILING_VERB_PREP_RE.search(q_low)
        if not m_vp:
            m_vp = re.search(r"\b([a-z]{4,}(?:ed|en|s)?)\s+(by|in|on|of|from|as)\s+(?:who|whom|what|which)\b", q_low)
        if m_vp:
            v_stem = simple_stem(m_vp.group(1))
            prep_w = m_vp.group(2).casefold()
            if len(v_stem) >= 3 and v_stem not in ("be", "do", "hav", "get"):
                vp_pat = re.compile(
                    rf"\b{re.escape(v_stem)}[a-z]*\s+(?:[a-z0-9'-]+\s+){{0,3}}{re.escape(prep_w)}\s+([^.;!?()]+)",
                    re.I,
                )
                for m_hit in vp_pat.finditer(text):
                    comp_raw = _trim_to_np(m_hit.group(1), 9)
                    if comp_raw:
                        _add(comp_raw, "role_verb_prep_comp", 1.50, m_hit.start(1), m_hit.end(1))
                        for ent in extract_entities(comp_raw):
                            _add(ent, "role_verb_prep_ent", 1.45)

        # 1b. Definition Appositive Extraction ("What was <ENTITY>?" -> "<ENTITY>, <APPOSITIVE>")
        if re.match(r"^\s*what\s+(?:is|was|are|were)\s+(?:the\s+|a\s+|an\s+)?[A-Z]", q_graph.text) and q_graph.entities:
            q_subj_ent = q_graph.entities[-1]
            m_app = re.search(
                re.escape(q_subj_ent) + r"\s*(?:,\s*|\s+(?:is|was|are|were)\s+)([^.;!?]{4,95})",
                text,
                re.I,
            )
            if m_app:
                _add(_trim_to_np(m_app.group(1), 12), "role_def_appositive", 1.50, m_app.start(1), m_app.end(1))

        # 1c. Parenthetical Gloss Inversion (`<PHRASE> ("supposedly reformed")` when Q quotes/matches the gloss!)
        for m_pg in re.finditer(r"([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-z0-9À-ÖØ-öø-ÿ'’\s-]{2,40}?)\s*\(([^()]{3,65})\)", text):
            gloss_stems = {simple_stem(w) for w in re.findall(r"[a-z]{3,}", ascii_fold(m_pg.group(2))) if w not in STOPWORDS_GRAMMAR}
            if gloss_stems and len(gloss_stems & q_non_meta_stems) >= max(1, len(gloss_stems) // 2):
                head_pre = m_pg.group(1).strip()
                # Trim leading preposition/determiner/verb before the glossed term
                head_pre = re.sub(r"^(?:.*?\b(?:the|a|an|of|in|as|that|called|named|known\s+as)\s+)", "", head_pre, flags=re.I)
                if head_pre:
                    _add(_trim_to_np(head_pre, 5), "role_pre_gloss_term", 1.45, m_pg.start(1), m_pg.end(1))

        # 1d. Explicit Duration / Timeframe Phrase Extraction ("How long...", "during what timeframe...")
        if wh_head == "duration" or exp_type == "DATE_TIME":
            for m_dur in _DURATION_SPAN_RE.finditer(text):
                _add(m_dur.group(1), "role_duration_span", 1.55, m_dur.start(1), m_dur.end(1))

        # 1e. Method / Instrument ("What method/way..." -> "by <V-ing> <NP>")
        if wh_head in ("method", "way", "means", "technique", "process", "device", "tool"):
            for m_by in re.finditer(r"\bby\s+(?:[a-z]+ing\s+)?([^.,;:!?()]{4,70})", text, re.I):
                _add(_trim_to_np(m_by.group(1), 7), "role_by_method", 1.35, m_by.start(1), m_by.end(1))
                m_ving = re.match(r"^[a-z]+ing\s+(.+)$", m_by.group(1).strip(), re.I)
                if m_ving:
                    _add(_trim_to_np(m_ving.group(1), 6), "role_by_method_np", 1.45)

        # Direct arg0 / arg1 / pp role projections from aligned clause (and all clauses)
        for cl in (aligned_cl,) + tuple(c for c in e_graph.clauses if c.clause_id != aligned_cl.clause_id):
            cl_boost = 0.25 if cl.clause_id == aligned_cl.clause_id else 0.0
            if wh_slot == "arg0" and cl.arg0:
                _add(_trim_to_np(cl.arg0, 6), "role_arg0", 0.95 + cl_boost)
                # Also extract proper entities inside arg0
                for ent in extract_entities(cl.arg0):
                    _add(ent, "role_arg0_ent", 1.05 + cl_boost)
            if wh_slot == "arg1" and cl.arg1:
                _add(_trim_to_np(cl.arg1, 6), "role_arg1", 0.85 + cl_boost)
                for ent in extract_entities(cl.arg1):
                    _add(ent, "role_arg1_ent", 0.95 + cl_boost)
            # Copula reverse check: if Q asks "What/Who is X?" and E has "Y is X" -> extract Y (arg0)!
            if cl.pred in ("be", "become") and wh_slot in ("arg0", "arg1"):
                if cl.arg0:
                    _add(_trim_to_np(cl.arg0, 6), "role_copula_subj", 0.80 + cl_boost)
                if cl.arg1:
                    _add(_trim_to_np(cl.arg1, 6), "role_copula_comp", 0.80 + cl_boost)
            if wh_slot == "pp_location":
                for loc_p in cl.pp_roles.get("pp_location", ()) + cl.pp_roles.get("pp_to", ()) + cl.pp_roles.get("pp_from", ()):
                    _add(_trim_to_np(loc_p, 5), "role_pp_location", 1.05 + cl_boost)
                    for ent in extract_entities(loc_p):
                        _add(ent, "role_pp_location_ent", 1.15 + cl_boost)
            if wh_slot == "pp_time":
                for tp in cl.pp_roles.get("pp_time", ()):
                    _add(_trim_to_np(tp, 5), "role_pp_time", 0.90 + cl_boost)

        # Pre-nominal modifier & wh_head-anchored NP extraction
        # ("What kind of <wh_head>?" -> modifier before <wh_head>;
        #  "What theorem / field / region / class / protocol / program..." -> `<MOD>+ <wh_head>` NP!)
        if wh_head and wh_head not in ("person", "year", "date", "number", "percentage", "reason", "manner", "distance", "duration", "name"):
            wh_head_st = simple_stem(wh_head)
            toks = e_graph.tokens
            for i, tok in enumerate(toks):
                if tok.lemma == wh_head or simple_stem(tok.folded) == wh_head_st:
                    # Collect 1..4 preceding ADJ/NOUN/CONJ modifiers (handles "time and space hierarchy theorems", "speed-up theorem"!)
                    mods: list[str] = []
                    start_idx = i
                    for back in range(i - 1, max(-1, i - 5), -1):
                        bt = toks[back]
                        if bt.pos in ("ADJ", "NOUN", "NUM") and not bt.is_stop:
                            mods.insert(0, bt.text)
                            start_idx = back
                        elif bt.lower in ("and", "of") and mods and back > 0 and toks[back - 1].pos in ("ADJ", "NOUN"):
                            mods.insert(0, bt.text)
                            start_idx = back
                        else:
                            break
                    if mods:
                        if wh_slot == "modifier":
                            _add(mods[-1], "role_modifier_head", 1.35, toks[i - 1].start, toks[i - 1].end)
                            if len(mods) >= 2:
                                _add(" ".join(mods), "role_modifier_phrase", 1.25, toks[start_idx].start, toks[i - 1].end)
                        else:
                            full_np = text[toks[start_idx].start : tok.end]
                            _add(full_np, "role_wh_head_np", 1.42, toks[start_idx].start, tok.end)
                            _add(" ".join(mods), "role_wh_head_mod", 1.15, toks[start_idx].start, toks[i - 1].end)

        # Date / Year extractions
        for d in e_graph.dates:
            bonus = 1.25 if exp_type in ("YEAR", "DATE_TIME") else 0.20
            if exp_type == "YEAR" and d.year:
                _add(d.year, "role_year", 1.40)
            _add(d.surface, "role_date", bonus)

        # Percentage extractions
        for m in _PERCENT_RE.finditer(text):
            bonus = 1.40 if exp_type == "PERCENTAGE" else 0.25
            _add(m.group(0), "role_percentage", bonus, m.start(), m.end())

        # Quantity / numeric extractions (plus number + unit phrase!)
        for num in e_graph.numbers:
            is_yr = bool(re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", num.strip()))
            if exp_type == "NUMERIC":
                bonus = -0.20 if (is_yr and wh_head != "year") else 1.20
            elif exp_type == "YEAR" and is_yr:
                bonus = 1.35
            else:
                bonus = 0.20
            _add(num, "role_quantity", bonus)
        if exp_type == "NUMERIC":
            for i, tok in enumerate(e_graph.tokens):
                # Skip bare ordinals ("first", "second", "third") for duration/quantity!
                if tok.lower in ("first", "second", "third", "fourth", "fifth") and wh_head in ("duration", "distance", "number", ""):
                    continue
                if tok.lower in NUMBER_WORD_TO_DIGIT or tok.is_num:
                    # Check if followed by wh_head or unit word
                    nxt_w = e_graph.tokens[i + 1].text if i + 1 < len(e_graph.tokens) else ""
                    if nxt_w.casefold() in ("million", "billion", "thousand", "percent", "%", "years", "months", "days", "hours", "miles", "km", "meters", "feet", "pounds", "dollars", "euros"):
                        _add(f"{tok.text} {nxt_w}", "role_quantity_unit", 1.35, tok.start, e_graph.tokens[i + 1].end)
                    elif wh_head and i + 1 < len(e_graph.tokens) and simple_stem(e_graph.tokens[i + 1].folded) == simple_stem(wh_head):
                        _add(tok.text, "role_quantity_before_head", 1.35, tok.start, tok.end)
                    else:
                        _add(tok.text, "role_quantity_word", 0.95, tok.start, tok.end)

        # Reason / Manner clauses
        if wh_slot == "pp_reason":
            for m in _REASON_CLAUSE_RE.finditer(text):
                _add(_trim_to_np(m.group(1), 10), "role_reason_clause", 1.25, m.start(1), m.end(1))
        if wh_slot == "pp_manner":
            for m in _MANNER_CLAUSE_RE.finditer(text):
                _add(_trim_to_np(m.group(1), 8), "role_manner_clause", 1.20, m.start(1), m.end(1))

        # --- 2. General Proper Entities, Quoted Spans, Copula Complements & Noun Chunks ---
        for ent in e_graph.entities:
            b = 0.75 if exp_type in ("PERSON_ORG", "LOCATION", "ENTITY") else 0.25
            _add(ent, "proper_entity", b)

        for m in _QUOTED_SPAN_RE.finditer(text):
            g = m.group(1) or m.group(2) or ""
            _add(g, "quoted_span", 0.70, m.start(), m.end())

        for m in _PAREN_APPOSITIVE_RE.finditer(text):
            _add(m.group(1), "paren_span", 0.50, m.start(1), m.end(1))

        for m in _COPULA_COMP_RE.finditer(text):
            _add(_trim_to_np(m.group(1), 6), "copula_comp", 0.45, m.start(1), m.end(1))

        # Noun chunks from POS tags (ADJ* NOUN+)
        toks = e_graph.tokens
        i = 0
        n_t = len(toks)
        while i < n_t:
            if toks[i].pos in ("ADJ", "NOUN", "NUM") and not toks[i].is_stop:
                j = i + 1
                while j < n_t and (j - i) < 5 and toks[j].pos in ("ADJ", "NOUN", "NUM") and not toks[j].is_stop:
                    j += 1
                cs, ce = toks[i].start, toks[j - 1].end
                chunk = text[cs:ce]
                _add(chunk, "noun_chunk", 0.35, cs, ce)
                # Also add head-trimmed sub-chunks for 3+ word chunks
                if j - i >= 2:
                    for sub_s in range(i, j):
                        if toks[sub_s].pos == "NOUN":
                            _add(toks[sub_s].text, "noun_head", 0.25, toks[sub_s].start, toks[sub_s].end)
                i = j
            else:
                i += 1

        if not raw_cands:
            return RoleSpanCandidate(_trim_to_np(text, 8), "fallback_sentence", 0.1, alignment.evidence_index, 0, min(80, len(text)), False)

        # --- 3. Score every candidate span ---
        best_cand: RoleSpanCandidate | None = None
        for sp, src, role_bonus, cs, ce in raw_cands:
            sp_words = re.findall(r"[a-z0-9][a-z0-9'-]*", ascii_fold(sp))
            if not sp_words:
                continue
            # Reject stray single-word adverbs/quantifiers/discourse-connectives/language-glosses ("Closely", "Most", "Hangul")
            if len(sp_words) == 1 and sp_words[0] in _BAD_SINGLE_SPANS and (not asks_nationality):
                continue
            if len(sp_words) == 1 and sp_words[0].endswith("ly") and exp_type not in ("MANNER", "MODIFIER"):
                continue
            sp_content = [w for w in sp_words if w not in STOPWORDS_GRAMMAR]
            # Novelty: must contain at least one novel token not copied verbatim from Q!
            if sp_content:
                novel = sum(1 for w in sp_content if simple_stem(w) not in q_stems and w not in q_toks) / len(sp_content)
            else:
                novel = 1.0 if ascii_fold(sp) not in q_low else 0.0
            if novel <= 0.05:
                continue

            # Exclude spans that overlap > 75% with excluded bridge titles (HotpotQA Hop-2)
            if ex_folded:
                sf = ascii_fold(sp)
                if any(sf in ex or ex in sf for ex in ex_folded if len(ex) >= 3):
                    continue

            type_match = self._semantic_type_matches(sp, exp_type, wh_head)
            type_score = 0.55 if type_match else (-0.45 if exp_type in ("YEAR", "DATE_TIME", "PERCENTAGE", "NUMERIC") else 0.0)

            # Hyponym bonus against wh_head_noun ("Which country..." -> Georgia ⊑ country!)
            hyp_bonus = 0.0
            if wh_head and wh_head not in ("person", "year", "date", "number", "percentage", "reason", "manner"):
                if self.lexicon.is_hyponym_of(sp, wh_head) or (sp_words and self.lexicon.is_hyponym_of(sp_words[-1], wh_head)):
                    hyp_bonus = 0.50

            # Proximity to question anchors inside E
            center = (cs + ce) // 2
            if anchors:
                density = sum(aw / (1.0 + abs(center - ap) / 28.0) for ap, aw in anchors) / total_aw
                min_dist = min(abs(center - ap) for ap, _ in anchors)
                prox = 0.50 * density + 0.25 / (1.0 + min_dist / 24.0)
            else:
                prox = 0.0

            # Conciseness prior matching answer type
            nw = len(sp.split())
            if wh_slot in ("pp_reason", "pp_manner"):
                conc = 0.20 if 2 <= nw <= 9 else -0.05
            elif exp_type in ("YEAR", "PERCENTAGE", "NUMERIC"):
                conc = 0.25 if 1 <= nw <= 2 else (0.10 if nw == 3 else -0.15)
            else:
                conc = 0.22 if 1 <= nw <= 3 else (0.10 if nw <= 5 else -0.15)

            # Penalize bare demonyms ("American", "British") unless Q asks for nationality/country/language
            demonym_pen = -0.65 if ((not asks_nationality) and len(sp_words) == 1 and sp_words[0] in _DEMONYMS) else 0.0

            total = role_bonus + type_score + hyp_bonus + prox + 0.35 * novel + conc + demonym_pen
            cand = RoleSpanCandidate(
                span=sp,
                role_source=src,
                score=round(total, 4),
                evidence_index=alignment.evidence_index,
                char_start=cs,
                char_end=ce,
                semantic_type_matched=type_match,
            )
            if best_cand is None or cand.score > best_cand.score:
                best_cand = cand

        if best_cand is None:
            return RoleSpanCandidate(_trim_to_np(text, 6), "fallback_trim", 0.1, alignment.evidence_index, 0, min(60, len(text)), False)
        return best_cand
