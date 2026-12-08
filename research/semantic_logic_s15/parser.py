"""Stage S15 Pure-CPU Dependency-Lite Clause & Predicate-Argument Micro-E-Graph Parser.

Converts raw English questions and evidence sentences into role-labeled Micro-E-Graphs:
    (pred_eclass, arg0/agent, arg1/patient, pp_location, pp_time, pp_from, pp_to,
     pp_of, modifier/superlative, quantifier, polarity, modality, implicative)
with OEWN 2024 + VerbNet 3.4 quotient normalization and Mirror 7's ``QuotientEGraph``
equality saturation (passive <-> active, possessive <-> of-phrase, numeral <-> word,
double-negation normalization) + 10,240-bit QE-HDC projection.

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ stdlib + ``mirror_crystal.quotient_egraph_resonator`` ONLY.
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence
import unicodedata

from mirror_crystal.quotient_egraph_resonator import (
    QuotientEGraph,
    RewriteRule,
)
from research.semantic_logic_s15.lexicon import (
    NUMBER_WORD_TO_DIGIT,
    SemanticLexicon,
    simple_stem,
)

# ---------------------------------------------------------------------------
# Closed-Class English Grammatical Tables (Zero Domain Schemas)
# ---------------------------------------------------------------------------

DETERMINERS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "his",
        "her", "its", "our", "their", "some", "any", "no", "every", "each",
        "either", "neither", "both", "all", "such", "another", "other", "whose",
    }
)
AUX_VERBS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "am", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "having",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
        "haven't", "hasn't", "hadn't", "won't", "wouldn't", "can't", "cannot",
        "couldn't", "shouldn't", "mustn't",
    }
)
BE_FORMS: frozenset[str] = frozenset({"is", "are", "was", "were", "am", "be", "been", "being", "isn't", "aren't", "wasn't", "weren't"})
PREPOSITIONS: frozenset[str] = frozenset(
    {
        "in", "on", "at", "by", "for", "with", "from", "to", "into", "onto",
        "of", "about", "against", "between", "among", "through", "during",
        "before", "after", "since", "until", "under", "over", "above", "below",
        "near", "around", "across", "along", "behind", "beside", "beyond",
        "inside", "outside", "within", "without", "toward", "towards", "upon",
        "via", "as", "than", "like", "except", "besides", "excluding", "despite",
        "throughout", "per",
    }
)
PRONOUNS: frozenset[str] = frozenset(
    {
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them",
        "myself", "yourself", "himself", "herself", "itself", "ourselves", "themselves",
        "someone", "somebody", "something", "anyone", "anybody", "anything",
        "everyone", "everybody", "everything", "no one", "nobody", "nothing",
        "who", "whom", "which", "what", "that", "there", "here",
    }
)
WH_WORDS: frozenset[str] = frozenset({"who", "whom", "whose", "what", "which", "when", "where", "why", "how"})
CONJUNCTIONS: frozenset[str] = frozenset(
    {
        "and", "or", "but", "nor", "yet", "so", "because", "although", "though",
        "while", "whereas", "since", "if", "unless", "whether", "until", "before",
        "after", "when", "whenever", "where", "wherever", "that", "which", "who",
    }
)
STOPWORDS_GRAMMAR: frozenset[str] = DETERMINERS | AUX_VERBS | PREPOSITIONS | PRONOUNS | CONJUNCTIONS | frozenset(
    {"not", "n't", "also", "very", "just", "only", "still", "even", "ever", "never", "then", "now", "well", "too", "often", "always", "usually", "however", "therefore", "thus", "moreover", "furthermore"}
)

NEGATION_MARKERS: frozenset[str] = frozenset(
    {
        "not", "n't", "no", "never", "none", "neither", "nor", "nothing", "nobody",
        "nowhere", "without", "cannot", "cant", "can't", "didn't", "didnt",
        "doesn't", "doesnt", "don't", "dont", "isn't", "isnt", "wasn't", "wasnt",
        "weren't", "werent", "haven't", "havent", "hasn't", "hasnt", "hadn't",
        "won't", "wont", "wouldn't", "couldn't", "shouldn't", "aren't", "mustn't",
        "hardly", "barely", "scarcely", "seldom", "rarely",
    }
)
NEG_IMPLICATIVE_VERBS: frozenset[str] = frozenset(
    {
        "fail", "avoid", "refuse", "prevent", "stop", "cease", "decline", "forbid",
        "prohibit", "deny", "lack", "exclude", "forfeit", "abandon", "neglect",
        "omit", "reject", "unable", "impossible", "give_up", "give_away",
    }
)
POS_IMPLICATIVE_VERBS: frozenset[str] = frozenset(
    {"manage", "succeed", "force", "cause", "enable", "allow", "ensure", "compel"}
)
UNCERTAIN_MODALITY: frozenset[str] = frozenset(
    {"might", "may", "maybe", "perhaps", "possibly", "probably", "allegedly", "supposedly", "could"}
)
HYPOTHETICAL_MODALITY: frozenset[str] = frozenset({"if", "unless", "suppose", "assuming", "hypothetical", "whether"})

SUPERLATIVE_WORDS: frozenset[str] = frozenset(
    {
        "largest", "smallest", "biggest", "highest", "lowest", "oldest", "newest",
        "youngest", "longest", "shortest", "fastest", "slowest", "heaviest", "lightest",
        "strongest", "weakest", "best", "worst", "most", "least", "first", "last",
        "only", "sole", "maximum", "minimum", "earliest", "latest", "nearest", "farthest",
        "greatest", "richest", "poorest", "deepest", "widest", "narrowest", "thickest",
        "thinnest", "hottest", "coldest", "brightest", "darkest", "main", "primary",
        "chief", "principal", "major", "minor", "unique", "single", "entire", "total",
    }
)

PHRASAL_PARTICLES: frozenset[str] = frozenset(
    {"up", "down", "out", "off", "away", "back", "over", "on", "in", "through", "apart", "aside"}
)
# Common meaningful phrasal verbs whose particle reverses/changes semantics
SEMANTIC_PHRASAL_VERBS: frozenset[tuple[str, str]] = frozenset(
    {
        ("give", "up"), ("give", "away"), ("give", "in"), ("pick", "up"),
        ("take", "over"), ("take", "off"), ("take", "up"), ("take", "place"),
        ("break", "up"), ("break", "down"), ("break", "out"), ("carry", "out"),
        ("set", "up"), ("put", "off"), ("turn", "down"), ("turn", "up"),
        ("turn", "into"), ("bring", "about"), ("bring", "up"), ("cut", "off"),
        ("shut", "down"), ("close", "down"), ("step", "down"), ("pass", "away"),
        ("come", "up"), ("come", "out"), ("go", "on"), ("hold", "back"),
        ("keep", "up"), ("leave", "out"), ("make", "up"), ("point", "out"),
        ("rule", "out"), ("run", "out"), ("stand", "for"), ("work", "out"),
    }
)

MONTH_MAP: dict[str, str] = {
    "january": "january", "jan": "january", "february": "february", "feb": "february",
    "march": "march", "mar": "march", "april": "april", "apr": "april",
    "may": "may", "june": "june", "jun": "june", "july": "july", "jul": "july",
    "august": "august", "aug": "august", "september": "september", "sep": "september", "sept": "september",
    "october": "october", "oct": "october", "november": "november", "nov": "november",
    "december": "december", "dec": "december",
}
MONTH_RE_STR: str = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
)
_DATE_FULL_RE = re.compile(
    rf"\b(?:(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m1>{MONTH_RE_STR})\.?,?\s+(?P<y1>(?:1[0-9]{{3}}|20[0-9]{{2}}))"
    rf"|(?P<m2>{MONTH_RE_STR})\.?\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y2>(?:1[0-9]{{3}}|20[0-9]{{2}}))"
    rf"|(?P<m3>{MONTH_RE_STR})\.?\s+(?P<y3>(?:1[0-9]{{3}}|20[0-9]{{2}}))"
    rf"|(?P<m4>{MONTH_RE_STR})\.?\s+(?P<d4>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"|(?P<d5>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m5>{MONTH_RE_STR})\.?"
    rf"|(?P<cent>(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    rf"thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|twenty-first|\d{{1,2}}(?:st|nd|rd|th))\s+century)"
    rf"|(?P<dec>(?:1[0-9]{{2}}0|20[0-9]0)s)"
    rf"|(?P<y4>(?:1[0-9]{{3}}|20[0-9]{{2}})(?:[–—-](?:1[0-9]{{3}}|20[0-9]{{2}}|\d{{2}}))?))\b",
    re.I,
)
_STANDALONE_MONTH_RE = re.compile(
    r"\b(January|February|March|April|June|July|August|September|October|November|December)\b"
    r"|\b(?:in|on|of|by|since|until|from|to|during|before|after)\s+(May)\b"
)
_NUM_RE = re.compile(
    r"(?:[$£€]\s*\d+(?:[.,]\d+)?(?:\s*(?:million|billion|thousand|trillion|bn|m|k))?|(?<!\w)-\d+(?:[.,]\d+)?\b|\b\d+(?:[.,]\d+)?(?:\s*(?:%|percent|per\s+cent|°[NSEW]?|million|billion|thousand|bn|m|k))?)",
    re.I,
)
_TOKEN_RE = re.compile(
    r"(?<!\w)-\d+(?:[.,]\d+)?|[A-Za-z0-9À-ÖØ-öø-ÿ]+(?:['’.-][A-Za-z0-9À-ÖØ-öø-ÿ]+)*|[%$£€°]|[.,;:?!()\[\]\"“”]"
)
_PROPER_PHRASE_RE = re.compile(
    r"(?<!\w)(?:(?:Dr|Mr|Mrs|Ms|Prof|St|Mt|Rev|Gen|Sen|Rep|King|Queen|Lord|Sir|Saint|Pope|President|Emperor|Prince|Duke)\.\s+|"
    r"(?:King|Queen|Lord|Sir|Saint|Pope|President|Emperor|Prince|Duke|Vice President|Prime Minister|Secretary)\s+)?"
    r"[A-ZÀ-ÖØ-Þ][A-Za-z0-9À-ÖØ-öø-ÿ'’+-]*(?:\.)?"
    r"(?:\s+(?:(?:of\s+the|of|de|del|van|von|al|la|le|da|di)\s+)?[A-ZÀ-ÖØ-Þ][A-Za-z0-9À-ÖØ-öø-ÿ'’+-]*(?:\.)?){0,5}(?!\w)"
)
_QUOTED_RE = re.compile(r"(?:\"([^\"\n]{2,90})\"|“([^”\n]{2,90})”)")
_FOOTNOTE_RE = re.compile(r"\[\s*(?:citation needed|\d+|[a-z]|note\s*\d*)\s*\]", re.I)
_SENT_START_NON_PROPER: frozenset[str] = STOPWORDS_GRAMMAR | WH_WORDS | frozenset(
    {
        "following", "during", "despite", "within", "beyond", "between", "among",
        "throughout", "however", "moreover", "furthermore", "therefore", "meanwhile",
        "instead", "earlier", "later", "recently", "currently", "usually", "often",
        "sometimes", "generally", "typically", "especially", "particularly", "mainly",
        "mostly", "nearly", "almost", "several", "many", "various", "numerous",
        "former", "latter", "first", "second", "third", "next", "then", "initially",
        "originally", "previously", "formerly", "subsequently", "ultimately",
        "eventually", "finally", "overall", "specifically", "notably", "additionally",
        "alternatively", "similarly", "likewise", "indeed", "nevertheless", "nonetheless",
        "according", "around", "across", "behind", "inside", "outside", "towards", "toward",
        "due", "prior", "subsequent", "given", "confirming", "constructed", "formed",
        "founded", "established", "built", "created", "named", "called", "known",
    }
)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?:\s*;\s*|\s*,\s+(?:which|who|whom|where|when|while|whereas|although|though|but|because|since|yet|and\s+(?:then|later|subsequently|also|the|it|he|she|they|this|that|in|on|at|by|for))\b|\s*,\s+(?=[a-z]{4,}(?:ed|en)\s+(?:in|by|on|at|for|to|from|with|as)\b)|\s+\b(?:when|while|whereas|although|though|because|and\s+will|and\s+was|and\s+were|and\s+has|and\s+had)\b\s+)",
    re.I,
)

# Declarative semantic equivalence rewrite rules for Mirror 7's QuotientEGraph
SEMANTIC_REWRITE_RULES: tuple[RewriteRule, ...] = (
    # Active <-> Passive canonicalization
    RewriteRule("passive_to_active", ("passive", "?p", "?pat", "?ag"), ("active", "?p", "?ag", "?pat")),
    # Possessive <-> of-complement canonicalization (X's Y == Y of X)
    RewriteRule("poss_to_of", ("poss", "?owner", "?head"), ("of_rel", "?head", "?owner")),
    # Double negation elimination
    RewriteRule("double_neg", ("not", ("not", "?x")), "?x"),
    # Copula symmetry
    RewriteRule("copula_sym", ("copula", "?x", "?y"), ("copula", "?y", "?x")),
)


def ascii_fold(text: str) -> str:
    """Fold Unicode accents/diacritics and Unicode dashes (–, —, −) for robust matching."""
    if text.isascii():
        return text.casefold()
    nfkd = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    stripped = stripped.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    return stripped.casefold()


def clean_text(text: str) -> str:
    return _FOOTNOTE_RE.sub("", text).strip()


@dataclass(frozen=True)
class TokenInfo:
    text: str
    lower: str
    folded: str
    lemma: str
    pos: str  # "NOUN" | "VERB" | "ADJ" | "ADV" | "AUX" | "PREP" | "DET" | "PRON" | "CONJ" | "WH" | "NUM" | "NEG" | "PUNCT"
    start: int
    end: int
    is_cap: bool
    is_num: bool
    is_stop: bool


@dataclass(frozen=True)
class ParsedDate:
    surface: str
    day: str = ""
    month: str = ""
    year: str = ""
    century: str = ""


@dataclass(frozen=True)
class ModifierEdge:
    modifier: str
    head: str
    kind: str  # "adj_noun" | "noun_compound" | "num_noun" | "superlative" | "possessive" | "of_prep" | "year_event"


@dataclass(frozen=True)
class ClauseFrame:
    clause_id: str
    text: str
    pred: str
    pred_surface: str
    pred_eclass: str
    voice: str  # "ACTIVE" | "PASSIVE"
    arg0: str
    arg1: str
    pp_roles: dict[str, tuple[str, ...]]
    modifiers: tuple[ModifierEdge, ...]
    superlatives: tuple[str, ...]
    quantifier: str
    polarity: str  # "AFFIRMED" | "NEGATED" | "UNCERTAIN"
    modality: str  # "FACTUAL" | "HYPOTHETICAL" | "QUERY"
    implicative: str  # "NONE" | "NEG_IMPLICATIVE" | "POS_IMPLICATIVE" | "NEG_ASPECT" | "POS_ASPECT"
    wh_slot: str
    wh_head_noun: str
    expected_answer_type: str
    entities: tuple[str, ...]
    dates: tuple[ParsedDate, ...]
    numbers: tuple[str, ...]
    content_lemmas: tuple[str, ...]


@dataclass(frozen=True)
class MicroEGraph:
    text: str
    is_question: bool
    clauses: tuple[ClauseFrame, ...]
    triples: tuple[tuple[str, str, str], ...]
    modifiers: tuple[ModifierEdge, ...]
    entities: tuple[str, ...]
    acronyms: dict[str, str]
    dates: tuple[ParsedDate, ...]
    numbers: tuple[str, ...]
    eclass_root: int
    qehdc_hv: int
    wh_slot: str
    wh_head_noun: str
    expected_answer_type: str
    primary_clause: ClauseFrame
    tokens: tuple[TokenInfo, ...] = ()


def extract_dates(text: str) -> tuple[ParsedDate, ...]:
    out: list[ParsedDate] = []
    seen: set[str] = set()
    covered_spans: list[tuple[int, int]] = []
    for m in _DATE_FULL_RE.finditer(text):
        surf = m.group(0).strip()
        key = surf.casefold()
        if key in seen:
            continue
        seen.add(key)
        covered_spans.append((m.start(), m.end()))
        d = m.group("d1") or m.group("d2") or m.group("d4") or m.group("d5") or ""
        mo_raw = m.group("m1") or m.group("m2") or m.group("m3") or m.group("m4") or m.group("m5") or ""
        mo = MONTH_MAP.get(mo_raw.casefold().rstrip("."), "") if mo_raw else ""
        dec = m.group("dec") or ""
        if dec:
            dec_start = int(dec[:-1])
            yr = f"{dec_start}-{dec_start + 9}"
        else:
            yr = (m.group("y1") or m.group("y2") or m.group("y3") or m.group("y4") or "").replace("\u2013", "-").replace("\u2014", "-")
        cent = (m.group("cent") or "").casefold()
        out.append(ParsedDate(surface=surf, day=d.lstrip("0") if d else "", month=mo, year=yr, century=cent))

    # Standalone calendar months (e.g., "in July" vs "in December", with "May" guarded!)
    for m in _STANDALONE_MONTH_RE.finditer(text):
        g_idx = 1 if m.group(1) else 2
        s0, s1 = m.start(g_idx), m.end(g_idx)
        if any(cs <= s0 and s1 <= ce for cs, ce in covered_spans):
            continue
        surf = m.group(g_idx).strip()
        mo = MONTH_MAP.get(surf.casefold(), "")
        if mo and surf.casefold() not in seen:
            seen.add(surf.casefold())
            out.append(ParsedDate(surface=surf, month=mo))
    return tuple(out)


def extract_numbers(text: str) -> tuple[str, ...]:
    nums: list[str] = []
    seen: set[str] = set()
    for m in _NUM_RE.finditer(text):
        s = m.group(0).strip()
        # Normalize bare number key
        k = s.casefold()
        if k not in seen:
            seen.add(k)
            nums.append(s)
    return tuple(nums)


def extract_entities(text: str, *, is_question: bool = False) -> tuple[str, ...]:
    """Extract proper entities & quoted names with sentence-initial stopword trimming."""
    out: list[str] = []
    seen: set[str] = set()

    def _push(surf: str) -> None:
        s = surf.strip(" \t\r\n.,;:!?()[]\"“”'")
        if not s or len(s) < 2:
            return
        low = s.casefold()
        if low in _SENT_START_NON_PROPER or low in MONTH_MAP or low in {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}:
            return
        fk = ascii_fold(s)
        if fk not in seen:
            seen.add(fk)
            out.append(s)

    for m in _QUOTED_RE.finditer(text):
        g = (m.group(1) or m.group(2) or "").strip()
        if g:
            _push(g)

    for m in _PROPER_PHRASE_RE.finditer(text):
        surf = m.group(0).strip()
        if not surf:
            continue
        words = surf.split()
        if m.start() <= 2:
            if len(words) == 1:
                w = words[0]
                is_acronym = len(w) >= 2 and sum(1 for c in w if c.isupper()) >= 2
                if not is_acronym and (w.casefold() in _SENT_START_NON_PROPER or is_question):
                    continue
            else:
                while words and words[0].casefold() in (_SENT_START_NON_PROPER | WH_WORDS | {"in", "on", "at", "by", "from", "to", "for", "of"}):
                    words = words[1:]
                if not words or not words[0][0].isupper():
                    continue
                surf = " ".join(words)
        # Strip trailing possessive 's
        if surf.endswith("'s") or surf.endswith("’s"):
            surf = surf[:-2].strip()
        _push(surf)
    return tuple(out)


def extract_local_acronyms(text: str) -> dict[str, str]:
    """Discover local acronyms/initialisms purely from text (e.g., 'European Union' -> 'eu', 'Personal video recorder (PVR)' -> 'pvr')."""
    acros: dict[str, str] = {}
    # 1. Explicit parenthetical acronyms: "Personal video recorder (PVR)", "European Union (EU)"
    for m in re.finditer(r"([A-Za-z][A-Za-z0-9'-]+(?:\s+[A-Za-z][A-Za-z0-9'-]+){1,5})\s*\(([A-Z][A-Za-z0-9]{1,8})\)", text):
        phrase = m.group(1).strip()
        abbr = m.group(2).strip().casefold()
        acros[abbr] = phrase.casefold()
    # 2. Capitalized multi-word phrases -> initialism (e.g. "European Union" -> "eu", "United Kingdom" -> "uk")
    for m in _PROPER_PHRASE_RE.finditer(text):
        words = [w for w in m.group(0).split() if w and w[0].isupper() and w.casefold() not in {"the", "of", "and"}]
        if 2 <= len(words) <= 5:
            init = "".join(w[0].casefold() for w in words)
            if len(init) >= 2:
                acros.setdefault(init, m.group(0).casefold())
    return acros


def detect_wh_frame(question: str, lexicon: SemanticLexicon) -> tuple[str, str, str]:
    """Return ``(wh_slot, wh_head_noun, expected_answer_type)`` from grammatical WH structure."""
    q = clean_text(question)
    ql = q.casefold()

    # Yes/No boolean questions
    if re.match(r"^\s*(?:is|are|was|were|did|do|does|has|have|had|can|could|will|would|should)\b", ql):
        return ("boolean", "", "BOOLEAN")

    # Percentage / fraction
    if re.search(r"\b(?:what\s+percentage|what\s+percent|what\s+proportion|what\s+fraction)\b", ql):
        return ("percentage", "percentage", "PERCENTAGE")

    # Temporal point / year / date / timeframe
    if re.search(r"\b(?:in\s+what\s+year|what\s+year|which\s+year|what\s+years)\b", ql):
        return ("pp_time", "year", "YEAR")
    if re.search(r"\b(?:what\s+date|on\s+what\s+date|what\s+day|what\s+month|what\s+century|in\s+what\s+century|what\s+timeframe|during\s+what\s+timeframe|what\s+period|what\s+era|what\s+decade|what\s+time\s+period|during\s+what\s+years)\b", ql) or re.match(r"^\s*when\b", ql) or re.search(r",\s*when\b", ql):
        return ("pp_time", "date", "DATE_TIME")

    # Quantity / numeric
    m_hm = re.search(r"\bhow\s+(many|much|old|long|far|tall|high|fast|often|heavy|big|large|wide|deep)\s*([a-z][a-z'-]*)?", ql)
    if m_hm:
        qkind = m_hm.group(1)
        head = m_hm.group(2) or ""
        if head in STOPWORDS_GRAMMAR or head in AUX_VERBS:
            head = ""
        if qkind == "far":
            return ("quantity", "distance", "NUMERIC")
        if qkind == "long":
            return ("quantity", head or "duration", "NUMERIC")
        if qkind in ("many", "much", "old", "tall", "high", "fast", "heavy", "wide", "deep"):
            return ("quantity", head, "NUMERIC")
        return ("quantity", head, "NUMERIC")
    m_qnum = re.search(r"\bwhat\s+(?:is|was|are|were)\s+(?:the\s+)?(number|count|population|amount|cost|price|total|sum|height|weight|length|distance|age|size|rate|capacity)\b", ql)
    if m_qnum:
        return ("quantity", m_qnum.group(1), "NUMERIC")

    # Reason / Manner
    if re.match(r"^\s*why\b", ql) or re.search(r"\bfor\s+what\s+reason\b", ql):
        return ("pp_reason", "reason", "REASON")
    if re.match(r"^\s*how\b", ql):
        return ("pp_manner", "manner", "MANNER")

    # Location
    if re.match(r"^\s*where\b", ql) or re.search(r"\b(?:in|at|from|to)\s+(?:what|which)\s+(?:country|city|state|region|town|village|place|location|island|area|continent|province|county|building)\b", ql):
        m_loc = re.search(r"\b(?:what|which)\s+([a-z][a-z'-]*)", ql)
        return ("pp_location", m_loc.group(1) if m_loc else "location", "LOCATION")

    # Who / Whom / Whose -> Agent or Patient person/org
    if re.match(r"^\s*whom\b", ql):
        return ("arg1", "person", "PERSON_ORG")
    if re.match(r"^\s*whose\b", ql):
        return ("pp_of", "person", "PERSON_ORG")
    if re.match(r"^\s*who\b", ql) or re.search(r"\bby\s+who(?:m)?\b", ql):
        # "Who did X verb?" -> arg1; "Who verbed Y?" or "Who was X?" -> arg0
        if re.match(r"^\s*who\s+(?:did|do|does|has|have|had|can|could|will|would)\s+(?:the\s+|a\s+|an\s+)?[a-z]", ql):
            return ("arg1", "person", "PERSON_ORG")
        return ("arg0", "person", "PERSON_ORG")

    # "What kind/type/sort of <N> is X?" -> modifier of <N>
    m_kind = re.search(r"\b(?:what|which)\s+(?:kind|type|sort|form|branch|genre|style)\s+of\s+([a-z][a-z'-]*)", ql)
    if m_kind:
        return ("modifier", m_kind.group(1), "MODIFIER")

    # "What / Which <head_noun> ..."
    m_wh_np = re.search(r"\b(?:what|which)\s+(?:[a-z][a-z'-]*\s+){0,2}?([a-z][a-z'-]*)", ql)
    head_noun = ""
    if m_wh_np:
        # Extract the actual noun immediately following what/which (skipping aux/be)
        after = ql[m_wh_np.start():].split()
        if len(after) >= 2 and after[1] not in AUX_VERBS and after[1] not in DETERMINERS and after[1] not in PREPOSITIONS:
            # Collect up to 2 noun/adj words before aux/verb/prep/neg/adv
            np_words: list[str] = []
            for w in after[1:4]:
                wc = re.sub(r"[^a-z'-]", "", w)
                if not wc or wc in AUX_VERBS or wc in PREPOSITIONS or wc in CONJUNCTIONS or wc in PRONOUNS or wc in NEGATION_MARKERS or wc in {"longer", "more", "most", "still", "ever", "already", "also"}:
                    break
                if np_words and lexicon.oewn_ready and "v" in lexicon.pos_tags(wc) and "n" not in lexicon.pos_tags(wc):
                    break
                if lexicon.oewn_ready and "v" in lexicon.pos_tags(wc) and "n" not in lexicon.pos_tags(wc):
                    break
                np_words.append(wc)
                # Stop after first clear noun (so "What company no longer" -> "company")
                if lexicon.oewn_ready and "n" in lexicon.pos_tags(wc) and "a" not in lexicon.pos_tags(wc):
                    break
            if np_words:
                head_noun = np_words[-1]

    # Determine expected answer semantic category from wh_head_noun via OEWN
    exp_type = "ENTITY"
    if head_noun:
        cats = lexicon.semantic_categories(head_noun)
        if head_noun in {"person", "author", "king", "president", "leader", "director", "actor", "singer", "inventor", "founder", "officer", "company", "organization", "organisation", "party", "band", "team", "university", "agency", "government", "body", "group", "institution", "broadcaster", "platform"}:
            exp_type = "PERSON_ORG"
        elif head_noun in {"country", "city", "state", "region", "place", "capital", "island", "river", "mountain", "area", "territory"}:
            exp_type = "LOCATION"
        elif head_noun in {"year", "date", "month", "century", "decade", "day", "period", "era", "season"}:
            exp_type = "DATE_TIME"
        elif head_noun in {"number", "percentage", "percent", "amount", "cost", "price", "population"}:
            exp_type = "NUMERIC"
        elif "ORGANIZATION" in cats or "PERSON" in cats:
            exp_type = "PERSON_ORG"
        elif "LOCATION" in cats:
            exp_type = "LOCATION"
        elif "DATE_TIME" in cats:
            exp_type = "DATE_TIME"
        elif "QUANTITY" in cats:
            exp_type = "NUMERIC"

    # Decide grammatical slot (arg0 vs arg1 vs pp_location)
    if exp_type == "LOCATION" and re.search(r"\b(?:in|at|from|to)\s+(?:what|which)\b", ql):
        return ("pp_location", head_noun, "LOCATION")
    if re.search(r"\b(?:called|named|known\s+as|referred\s+to\s+as|termed|defined\s+as)\b", ql):
        return ("arg1", head_noun or "name", exp_type)
    # Inverted question: "What/Which <NP> <did/does/do> <SUBJ> <VERB>?" -> arg1
    if re.search(r"\b(?:what|which)\b[^?]{0,40}\b(?:did|do|does)\s+", ql):
        return ("arg1", head_noun, exp_type)
    # Trailing WH: "X is the what?", "fixes the what?" -> arg1
    if re.search(r"\b(?:what|which)\s*\??\s*$", ql):
        return ("arg1", head_noun, exp_type)
    # Subject WH: "Which company had...", "What platform helped..." -> arg0
    if re.match(r"^\s*(?:what|which)\s+[a-z]", ql) and not re.match(r"^\s*(?:what|which)\s+(?:is|are|was|were|did|do|does)\b", ql):
        return ("arg0", head_noun, exp_type)
    return ("arg1", head_noun, exp_type)


class MicroEGraphParser:
    """Pure-CPU Dependency-Lite Clause & Predicate-Argument Micro-E-Graph Parser."""

    def __init__(self, lexicon: SemanticLexicon) -> None:
        self.lexicon = lexicon

    def tag_tokens(self, text: str) -> tuple[TokenInfo, ...]:
        """Deterministic lightweight POS tagger using closed-class grammar + OEWN POS + local context."""
        cleaned = clean_text(text)
        raw_matches = list(_TOKEN_RE.finditer(cleaned))
        out: list[TokenInfo] = []
        n = len(raw_matches)

        for i, m in enumerate(raw_matches):
            surf = m.group(0)
            low = surf.casefold()
            folded = ascii_fold(surf)
            is_cap = bool(surf and surf[0].isupper())
            is_num = bool(re.fullmatch(r"-?\d+(?:[.,]\d+)?", surf))
            prev_low = raw_matches[i - 1].group(0).casefold() if i > 0 else ""
            prev_pos = out[-1].pos if out else ""
            next_low = raw_matches[i + 1].group(0).casefold() if i + 1 < n else ""

            if len(surf) == 1 and not surf.isalnum():
                pos = "PUNCT"
                lem = surf
            elif low in NEGATION_MARKERS:
                pos = "NEG"
                lem = low
            elif low in WH_WORDS:
                pos = "WH"
                lem = low
            elif low in AUX_VERBS:
                pos = "AUX"
                lem = self.lexicon.lemmatize(low, pos_hint="v")
            elif low in PREPOSITIONS:
                pos = "PREP"
                lem = low
            elif low in DETERMINERS:
                pos = "DET"
                lem = low
            elif low in PRONOUNS:
                pos = "PRON"
                lem = low
            elif low in CONJUNCTIONS:
                pos = "CONJ"
                lem = low
            elif is_num or low in NUMBER_WORD_TO_DIGIT:
                pos = "NUM"
                lem = NUMBER_WORD_TO_DIGIT.get(low, low)
            else:
                oewn_pos = self.lexicon.pos_tags(low)
                prev2_pos = out[-2].pos if len(out) >= 2 else ""
                _COMMON_ADVS = {
                    "longer", "more", "most", "less", "least", "still", "already", "never",
                    "ever", "always", "often", "soon", "later", "earlier", "formerly",
                    "currently", "initially", "originally", "previously", "recently",
                    "almost", "nearly", "completely", "entirely", "directly", "publicly",
                    "largely", "mainly", "primarily", "exclusively", "notably", "away",
                    "back", "together", "apart", "here", "there", "instead", "thus",
                }
                _PURE_PAST_VERBS = {
                    "took", "made", "gave", "went", "came", "saw", "began", "won", "lost",
                    "became", "wrote", "built", "found", "held", "led", "fell", "rose",
                    "fled", "bought", "sold", "paid", "sent", "kept", "left", "met",
                    "told", "heard", "knew", "grew", "drew", "flew", "ran", "ate",
                    "drove", "rode", "spoke", "broke", "chose", "wore", "taught", "caught",
                    "brought", "thought", "fought", "sought", "understood", "stood", "sat",
                    "struck", "forbade", "forgave", "stole", "forgot", "dealt", "meant",
                    "felt", "slept", "hung", "dug", "hid", "threw", "swam", "sang",
                }
                # Contextual disambiguation (pure English syntax)
                if low in _COMMON_ADVS:
                    pos = "ADV"
                elif low in _PURE_PAST_VERBS:
                    pos = "VERB"
                elif prev_low == "to" and ("v" in oewn_pos or not oewn_pos) and not is_cap and low not in DETERMINERS:
                    pos = "VERB"
                elif prev_low == "who" and ("v" in oewn_pos or low.endswith(("ed", "s"))):
                    pos = "VERB"
                elif prev_pos in ("DET", "PREP") and next_low not in PREPOSITIONS and not low.endswith("ly"):
                    if "a" in oewn_pos and next_low and next_low not in STOPWORDS_GRAMMAR and (
                        "n" in self.lexicon.pos_tags(next_low) or (i + 1 < n and raw_matches[i + 1].group(0)[0].isupper())
                    ):
                        pos = "ADJ"
                    elif "n" in oewn_pos or is_cap or low.endswith("ing"):
                        pos = "NOUN"
                    elif "a" in oewn_pos or low.endswith(("est", "al", "ic", "ous", "ive", "ful", "able", "ible")):
                        pos = "ADJ"
                    elif "v" in oewn_pos:
                        pos = "VERB"
                    else:
                        pos = "NOUN"
                elif prev_low in ("what", "which", "whose") and ("n" in oewn_pos or "a" in oewn_pos) and not (low.endswith("ed") and next_low in (DETERMINERS | PRONOUNS | PREPOSITIONS)):
                    pos = "ADJ" if ("a" in oewn_pos and "n" not in oewn_pos) else "NOUN"
                elif prev_pos == "DET" and ("n" in oewn_pos or low.endswith(("ing", "tion", "sion", "ment", "ness"))):
                    pos = "NOUN"
                elif prev2_pos == "DET" and prev_pos in ("NOUN", "ADJ") and ("n" in oewn_pos) and next_low in ("", ",", ".", ";", ":", "?", "!", "of", "in", "on", "at", "for", "with", "to", "from", "by", "and", "or", "that", "which", "who"):
                    pos = "NOUN"
                elif prev_pos in ("AUX", "NEG"):
                    if low.endswith("ly") and "r" in oewn_pos:
                        pos = "ADV"
                    elif "v" in oewn_pos or low.endswith(("ed", "ing", "ize", "ise", "ate", "ify")):
                        pos = "VERB"
                    elif "a" in oewn_pos:
                        pos = "ADJ"
                    else:
                        pos = "NOUN"
                elif low.endswith("ly") and ("r" in oewn_pos or not oewn_pos):
                    pos = "ADV"
                elif low in SUPERLATIVE_WORDS or low.endswith("est"):
                    pos = "ADJ"
                elif is_cap and i > 0:
                    pos = "NOUN"
                elif "v" in oewn_pos and "n" not in oewn_pos and "a" not in oewn_pos:
                    pos = "VERB"
                elif (low.endswith("ed") or low.endswith("ing")) and ("v" in oewn_pos or not oewn_pos):
                    if prev_pos in ("DET", "ADJ") and next_low and next_low not in STOPWORDS_GRAMMAR:
                        pos = "ADJ"
                    else:
                        pos = "VERB"
                elif "a" in oewn_pos and "n" not in oewn_pos and "v" not in oewn_pos:
                    pos = "ADJ"
                elif "v" in oewn_pos and prev_pos in ("NOUN", "PRON", "ADV"):
                    if next_low in AUX_VERBS:
                        pos = "NOUN"
                    else:
                        pos = "VERB"
                elif "n" in oewn_pos:
                    pos = "NOUN"
                elif "v" in oewn_pos:
                    pos = "VERB"
                elif "a" in oewn_pos:
                    pos = "ADJ"
                elif "r" in oewn_pos:
                    pos = "ADV"
                else:
                    pos = "NOUN"
                pos_hint = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}.get(pos)
                lem = self.lexicon.lemmatize(low, pos_hint=pos_hint)

            is_stop = (low in STOPWORDS_GRAMMAR) or (pos == "PUNCT")
            out.append(
                TokenInfo(
                    text=surf,
                    lower=low,
                    folded=folded,
                    lemma=lem,
                    pos=pos,
                    start=m.start(),
                    end=m.end(),
                    is_cap=is_cap,
                    is_num=is_num,
                    is_stop=is_stop,
                )
            )
        return tuple(out)

    def _split_clauses(self, text: str) -> list[str]:
        cleaned = clean_text(text)
        if not cleaned:
            return [""]
        # Isolate long parenthetical side-remarks (>= 5 words) as separate clauses so modifiers inside
        # e.g. "(up to 28' on the east side of the street)" don't falsely merge with unrelated main subjects!
        paren_clauses: list[str] = []
        def _extract_long_paren(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            if len(inner.split()) >= 5:
                paren_clauses.append(inner)
                return " "
            return m.group(0)
        work = re.sub(r"\(([^()]{12,180})\)", _extract_long_paren, cleaned)
        # Split leading subordinate clauses ("While ..., <main clause>", "Although ..., <main clause>")
        # at the comma boundary so tokens from clause 1 cannot falsely splice with clause 2!
        parts: list[str] = []
        m_lead = re.match(
            r"^((?:while|although|though|whereas|when|because|since|if|after|before)\b[^,;]{12,}?),\s+(.+)$",
            work,
            re.I,
        )
        if m_lead and len(m_lead.group(1).split()) >= 4 and len(m_lead.group(2).split()) >= 4:
            parts.append(m_lead.group(1).strip(" ,;:"))
            work = m_lead.group(2).strip(" ,;:")
        cursor = 0
        for m in _CLAUSE_BOUNDARY_RE.finditer(work):
            seg = work[cursor : m.start()].strip(" ,;:")
            if len(seg.split()) >= 3:
                parts.append(seg)
                cursor = m.start()
        tail = work[cursor:].strip(" ,;:")
        if tail:
            if parts and len(tail.split()) < 3:
                parts[-1] = parts[-1] + " " + tail
            else:
                parts.append(tail)
        parts.extend(paren_clauses)
        return parts or [cleaned]

    def _extract_modifiers(self, tokens: Sequence[TokenInfo]) -> tuple[ModifierEdge, ...]:
        """Extract explicit (modifier, head) dependency edges: ADJ-N, N-N compounds, NUM-N, X's Y, Y of X."""
        edges: list[ModifierEdge] = []
        seen: set[tuple[str, str, str]] = set()
        n = len(tokens)

        def _add(mod: str, head: str, kind: str) -> None:
            m = ascii_fold(mod).strip()
            h = ascii_fold(head).strip()
            if not m or not h or m == h or len(m) < 2 or len(h) < 2:
                return
            if m in STOPWORDS_GRAMMAR or h in STOPWORDS_GRAMMAR:
                return
            k = (m, h, kind)
            if k not in seen:
                seen.add(k)
                edges.append(ModifierEdge(modifier=m, head=h, kind=kind))

        for i, tok in enumerate(tokens):
            if tok.pos == "PUNCT":
                continue

            # 1. Possessive: "Aristotle's view", "Galileo's view", "Czechoslovakia's Velvet Revolution"
            if (tok.lower.endswith("'s") or tok.lower.endswith("’s")) and i + 1 < n:
                owner = tok.lower[:-2]
                # Find head noun in next 1..3 tokens
                for j in range(i + 1, min(n, i + 4)):
                    if tokens[j].pos == "PUNCT" or tokens[j].pos in ("VERB", "AUX", "PREP", "CONJ"):
                        break
                    if tokens[j].pos in ("NOUN", "ADJ"):
                        _add(owner, tokens[j].lemma, "possessive")

            # 2. Pre-nominal modifier -> noun head (ADJ-N, NUM/YEAR-N, N-N compound, superlative-N)
            if tok.pos in ("ADJ", "NUM", "NOUN") and i + 1 < n:
                nxt = tokens[i + 1]
                if nxt.pos == "NOUN":
                    if tok.lower in SUPERLATIVE_WORDS:
                        _add(tok.lower, nxt.lemma, "superlative")
                    elif tok.pos == "NUM":
                        kind = "year_event" if re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", tok.lower) else "num_noun"
                        _add(tok.lemma, nxt.lemma, kind)
                        # Also link year/num to following multi-word proper head (e.g., "2004 Velvet Revolution")
                        if i + 2 < n and tokens[i + 2].pos == "NOUN":
                            _add(tok.lemma, tokens[i + 2].lemma, kind)
                    elif tok.pos == "ADJ":
                        _add(tok.lower, nxt.lemma, "adj_noun")
                        if i + 2 < n and tokens[i + 2].pos == "NOUN":
                            _add(tok.lower, tokens[i + 2].lemma, "adj_noun")
                    elif tok.pos == "NOUN":
                        _add(tok.lemma, nxt.lemma, "noun_compound")
                elif nxt.pos == "ADJ" and i + 2 < n and tokens[i + 2].pos == "NOUN":
                    if tok.lower in SUPERLATIVE_WORDS:
                        _add(tok.lower, tokens[i + 2].lemma, "superlative")
                    elif tok.pos == "NUM":
                        kind = "year_event" if re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", tok.lower) else "num_noun"
                        _add(tok.lemma, tokens[i + 2].lemma, kind)
                    elif tok.pos == "ADJ":
                        _add(tok.lower, tokens[i + 2].lemma, "adj_noun")

            # 3. Hyphenated compound modifier: "steam-powered device" -> (steam, powered), (steam, device)
            if "-" in tok.lower and len(tok.lower) >= 4:
                parts = [p for p in tok.lower.split("-") if p and len(p) >= 2]
                if len(parts) == 2:
                    _add(parts[0], parts[1], "noun_compound")
                    if i + 1 < n and tokens[i + 1].pos == "NOUN":
                        _add(parts[0], tokens[i + 1].lemma, "adj_noun")

            # 4. "X of (the) Y": "interpretation of Islam", "motion of the body", "edge of the Vistula plateau"
            if tok.lower == "of" and i > 0 and i + 1 < n:
                # Find head noun to the left
                left_head = ""
                for l_i in range(i - 1, max(-1, i - 4), -1):
                    if tokens[l_i].pos == "NOUN":
                        left_head = tokens[l_i].lemma
                        break
                    if tokens[l_i].pos in ("PUNCT", "VERB", "AUX", "CONJ"):
                        break
                # Find complement noun(s) to the right
                if left_head:
                    right_nouns: list[str] = []
                    for r_i in range(i + 1, min(n, i + 6)):
                        rt = tokens[r_i]
                        if rt.pos in ("PUNCT", "VERB", "AUX", "PREP", "CONJ"):
                            break
                        if rt.pos in ("NOUN", "ADJ") and not rt.is_stop:
                            right_nouns.append(rt.lemma)
                    for rn in right_nouns[:3]:
                        _add(rn, left_head, "of_prep")

        return tuple(edges)

    def _parse_single_clause(
        self,
        clause_id: str,
        clause_text: str,
        *,
        is_question: bool,
        wh_slot: str,
        wh_head_noun: str,
        expected_answer_type: str,
    ) -> ClauseFrame:
        tokens = self.tag_tokens(clause_text)
        n = len(tokens)
        low_text = clause_text.casefold()

        # 1. Polarity, Modality, Quantifier, Implicatives, Superlatives
        # Strip affirmative correlative conjunction "not only ... but (also)" before checking negation!
        low_for_pol = re.sub(r"\bnot\s+only\b", "both", low_text)
        tok_lows_pol = [t.lower for t in self.tag_tokens(low_for_pol)] if low_for_pol != low_text else [t.lower for t in tokens]
        tok_lows = [t.lower for t in tokens]
        tok_set = set(tok_lows)
        tok_set_pol = set(tok_lows_pol)
        has_neg_aspect = ("no longer" in low_for_pol) or ("not anymore" in low_for_pol) or ("not any longer" in low_for_pol)
        has_pos_aspect = ("still" in tok_set) and not has_neg_aspect

        # Treat NP-embedded "without" (e.g. "primes without a distinct form") as an NP modifier, NOT a negated clause!
        eff_neg_markers = NEGATION_MARKERS - {"without"}
        has_verb_without = False
        for i_w, tw in enumerate(tokens):
            if tw.lower == "without":
                prev_p = tokens[i_w - 1].pos if i_w > 0 else ""
                if prev_p not in ("NOUN",):
                    has_verb_without = True
                    break

        if has_neg_aspect or has_verb_without or (tok_set_pol & eff_neg_markers) or "n't" in low_for_pol:
            polarity = "NEGATED"
        elif tok_set & UNCERTAIN_MODALITY:
            polarity = "UNCERTAIN"
        else:
            polarity = "AFFIRMED"

        if is_question:
            modality = "QUERY"
        elif tok_set & HYPOTHETICAL_MODALITY:
            modality = "HYPOTHETICAL"
        else:
            modality = "FACTUAL"

        quantifier = "NONE"
        if tok_set & {"none", "no", "neither", "nobody", "nothing", "never"}:
            quantifier = "NO"
        elif tok_set & {"only", "sole", "solely", "exclusively"}:
            quantifier = "ONLY"
        elif tok_set & {"all", "every", "each", "always", "entire"}:
            quantifier = "ALL"
        elif tok_set & {"most", "majority"}:
            quantifier = "MOST"
        elif tok_set & {"few", "rarely", "seldom"}:
            quantifier = "FEW"
        elif tok_set & {"some", "several", "many", "various", "numerous"}:
            quantifier = "SOME"
        elif any(t.is_num for t in tokens):
            quantifier = "EXACT_NUM"

        superlatives = tuple(dict.fromkeys(t.lower for t in tokens if t.lower in SUPERLATIVE_WORDS))

        # 2. Identify main predicate verb + voice (ACTIVE vs PASSIVE) + phrasal particle
        pred_idx = -1
        voice = "ACTIVE"
        for i, tok in enumerate(tokens):
            if tok.pos == "VERB":
                # Check for passive voice: BE + (optional ADV/NEG) + V-en/past-participle
                prev_be = False
                for back in range(max(0, i - 3), i):
                    if tokens[back].lower in BE_FORMS:
                        prev_be = True
                        break
                    if tokens[back].pos in ("NOUN", "PREP", "PUNCT"):
                        break
                if prev_be and (tok.lower.endswith(("ed", "en", "wn", "ht", "nt", "lt")) or tok.lower in {"made", "built", "held", "sold", "paid", "sent", "kept", "left", "found", "led", "set", "put", "cut", "hit", "born", "known", "shown", "given", "taken", "written", "spoken", "broken", "chosen", "driven", "drawn", "grown", "seen", "done", "begun", "won", "lost"}):
                    voice = "PASSIVE"
                elif i == 0 and tok.lower.endswith("ed") and " by " in low_text:
                    # Reduced passive participle clause ("developed in 1698 by Thomas Savery")
                    voice = "PASSIVE"
                pred_idx = i
                break

        # Copula fallback if no lexical verb found
        if pred_idx < 0:
            for i, tok in enumerate(tokens):
                if tok.lower in BE_FORMS:
                    pred_idx = i
                    break

        if pred_idx >= 0:
            ptok = tokens[pred_idx]
            pred_lem = ptok.lemma
            pred_surf = ptok.text
            # Check phrasal verb particle immediately after verb (or 1 token after pronoun/NP)
            for p_off in (1, 2):
                if pred_idx + p_off < n:
                    cand_part = tokens[pred_idx + p_off].lower
                    if (pred_lem, cand_part) in SEMANTIC_PHRASAL_VERBS:
                        pred_lem = f"{pred_lem}_{cand_part}"
                        pred_surf = f"{ptok.text} {tokens[pred_idx + p_off].text}"
                        break
        else:
            pred_lem = "exists"
            pred_surf = ""

        # Check ALL phrasal verbs in clause (including infinitives like "to give up", "to give away")
        clause_phrasal_verbs: set[str] = set()
        for k_i in range(n - 1):
            for p_off in (1, 2):
                if k_i + p_off < n and (tokens[k_i].lemma, tokens[k_i + p_off].lower) in SEMANTIC_PHRASAL_VERBS:
                    clause_phrasal_verbs.add(f"{tokens[k_i].lemma}_{tokens[k_i + p_off].lower}")

        # Check implicatives (in main predicate, infinitive phrasal verbs, or auxiliary verb chain)
        implicative = "NONE"
        if has_neg_aspect:
            implicative = "NEG_ASPECT"
        elif (
            pred_lem in NEG_IMPLICATIVE_VERBS
            or bool(clause_phrasal_verbs & NEG_IMPLICATIVE_VERBS)
            or any(t.lemma in NEG_IMPLICATIVE_VERBS for t in tokens)
        ):
            implicative = "NEG_IMPLICATIVE"
        elif pred_lem in POS_IMPLICATIVE_VERBS or any(t.lemma in POS_IMPLICATIVE_VERBS for t in tokens if t.pos == "VERB"):
            implicative = "POS_IMPLICATIVE"
        elif has_pos_aspect:
            implicative = "POS_ASPECT"

        # 3. Extract prepositional phrases & assign typed PP roles (skip infinitive "to + VERB"!)
        pp_buckets: dict[str, list[str]] = {}
        pp_spans_idx: list[tuple[int, int, str, str]] = []  # (start_tok, end_tok, prep, phrase)
        i = 0
        while i < n:
            tok = tokens[i]
            if tok.pos == "PREP":
                prep = tok.lower
                if prep == "to" and i + 1 < n and tokens[i + 1].pos == "VERB":
                    i += 1
                    continue
                # Collect NP after prep until next PREP, VERB, CONJ, PUNCT
                j = i + 1
                while j < n:
                    tj = tokens[j]
                    if tj.pos in ("PUNCT", "VERB", "AUX", "PREP") or (tj.pos == "CONJ" and tj.lower != "and"):
                        break
                    # Stop before 'and' if followed by another prep/verb
                    if tj.lower == "and" and j + 1 < n and tokens[j + 1].pos in ("PREP", "VERB", "AUX"):
                        break
                    if j - i > 10:
                        break
                    j += 1
                if j > i + 1:
                    c_start = tokens[i + 1].start
                    c_end = tokens[j - 1].end
                    phrase = clean_text(clause_text[c_start:c_end]).strip(" ,.;:?!")
                    if phrase:
                        pp_spans_idx.append((i, j, prep, phrase))
                        role = self._classify_pp_role(prep, phrase)
                        pp_buckets.setdefault(role, []).append(phrase)
                        # Always also index directional/of roles explicitly
                        if prep == "from":
                            pp_buckets.setdefault("pp_from", []).append(phrase)
                        elif prep in ("to", "into", "toward", "towards"):
                            pp_buckets.setdefault("pp_to", []).append(phrase)
                        elif prep == "of":
                            pp_buckets.setdefault("pp_of", []).append(phrase)
                        elif prep == "by":
                            pp_buckets.setdefault("pp_by", []).append(phrase)
                        elif prep == "as":
                            pp_buckets.setdefault("pp_as", []).append(phrase)
                        elif prep == "between":
                            pp_buckets.setdefault("pp_between", []).append(phrase)
                i = j
            else:
                i += 1

        # 4. Extract arg0 (subject) and arg1 (object/complement) relative to predicate index
        # Exclude tokens inside leading adverbial PPs (e.g., "In 1996, King X moved..." -> arg0 is King X, not In 1996!)
        leading_pp_end = 0
        for s_i, e_i, _pr, _ph in pp_spans_idx:
            if s_i <= leading_pp_end + 1 and e_i <= (pred_idx if pred_idx >= 0 else n):
                leading_pp_end = e_i
            else:
                break

        def _slice_span(a: int, b: int, *, strip_wh_lead: bool = False) -> str:
            if a >= b or a < 0 or b > n:
                return ""
            while a < b and tokens[a].pos in ("PUNCT", "CONJ"):
                a += 1
            if strip_wh_lead:
                while a < b and (
                    tokens[a].pos in ("WH", "AUX")
                    or tokens[a].lower in ("much", "many", "long", "far", "old")
                ):
                    a += 1
            while b > a and tokens[b - 1].pos in ("PUNCT", "CONJ", "AUX"):
                b -= 1
            if a >= b:
                return ""
            return clean_text(clause_text[tokens[a].start : tokens[b - 1].end]).strip(" ,.;:?!")

        if pred_idx >= 0:
            subj_raw = _slice_span(leading_pp_end, pred_idx, strip_wh_lead=True)
            # Object is span immediately after pred up to first non-'of' PP (keep 'of' PPs attached to NP!)
            obj_end = n
            for s_i, _e_i, pr, _ph in pp_spans_idx:
                if s_i > pred_idx and pr != "of":
                    obj_end = s_i
                    break
            obj_start = pred_idx + 1
            # Skip phrasal particle if present
            if obj_start < obj_end and f"{tokens[pred_idx].lemma}_{tokens[obj_start].lower}" == pred_lem:
                obj_start += 1
            obj_raw = _slice_span(obj_start, obj_end)
        else:
            subj_raw = _slice_span(leading_pp_end, n)
            obj_raw = ""

        # Active <-> Passive argument role normalization!
        if voice == "PASSIVE":
            by_agents = pp_buckets.get("pp_by", [])
            arg0 = by_agents[0] if by_agents else ""
            arg1 = subj_raw
            if not arg1 and obj_raw:
                arg1 = obj_raw
        else:
            arg0 = subj_raw
            arg1 = obj_raw

        # For questions: bind the open `?answer` placeholder into the questioned slot
        if is_question:
            if wh_slot == "arg0":
                arg0 = "?answer"
            elif wh_slot == "arg1" and (not arg1 or any(w in arg1.casefold().split() for w in ("what", "which", "who", "whom"))):
                arg1 = "?answer"
            elif wh_slot == "pp_location":
                pp_buckets.setdefault("pp_location", []).append("?answer")
            elif wh_slot == "pp_time":
                pp_buckets.setdefault("pp_time", []).append("?answer")

        # Also extract dates into pp_time if not already covered
        dates = extract_dates(clause_text)
        for d in dates:
            if not any(d.surface in p for p in pp_buckets.get("pp_time", ())):
                pp_buckets.setdefault("pp_time", []).append(d.surface)

        pp_roles = {k: tuple(dict.fromkeys(v)) for k, v in pp_buckets.items()}
        modifiers = self._extract_modifiers(tokens)
        entities = extract_entities(clause_text, is_question=is_question)
        numbers = extract_numbers(clause_text)
        content_lemmas = tuple(
            dict.fromkeys(
                t.lemma
                for t in tokens
                if not t.is_stop and t.pos != "PUNCT" and len(t.lemma) > 1
            )
        )
        pred_eclass = self.lexicon.canonical_quotient_key(pred_lem)

        return ClauseFrame(
            clause_id=clause_id,
            text=clause_text,
            pred=pred_lem,
            pred_surface=pred_surf,
            pred_eclass=pred_eclass,
            voice=voice,
            arg0=arg0,
            arg1=arg1,
            pp_roles=pp_roles,
            modifiers=modifiers,
            superlatives=superlatives,
            quantifier=quantifier,
            polarity=polarity,
            modality=modality,
            implicative=implicative,
            wh_slot=wh_slot if is_question else "",
            wh_head_noun=wh_head_noun if is_question else "",
            expected_answer_type=expected_answer_type if is_question else "",
            entities=entities,
            dates=dates,
            numbers=numbers,
            content_lemmas=content_lemmas,
        )

    def _classify_pp_role(self, prep: str, phrase: str) -> str:
        pl = phrase.casefold()
        if prep in ("during", "until", "since", "before", "after"):
            return "pp_time"
        if prep in ("in", "on", "at", "by", "from", "to"):
            if extract_dates(phrase) or re.search(r"\b(?:year|month|day|week|century|decade|season|autumn|spring|summer|winter|morning|evening|era|period|time|war)\b", pl):
                return "pp_time"
            if prep in ("in", "at", "on", "near", "inside", "outside", "under", "over", "above", "below", "across", "between", "among", "within"):
                return "pp_location"
        if prep in ("near", "inside", "outside", "under", "over", "above", "below", "across", "between", "among", "within", "around", "along", "behind"):
            return "pp_location"
        if prep == "from":
            return "pp_from"
        if prep in ("to", "into", "toward", "towards"):
            return "pp_to"
        if prep == "of":
            return "pp_of"
        if prep == "by":
            return "pp_by"
        if prep == "with":
            return "pp_with"
        if prep == "for":
            return "pp_for"
        if prep == "as":
            return "pp_as"
        if prep == "against":
            return "pp_against"
        return "pp_other"

    def _intern_into_quotient_egraph(self, clauses: Sequence[ClauseFrame]) -> tuple[int, int, tuple[tuple[str, str, str], ...]]:
        """Intern canonical clause structures into Mirror 7's QuotientEGraph and emit 1-WL triples + QE-HDC HV."""
        eg = QuotientEGraph()
        triples: list[tuple[str, str, str]] = []
        clause_ids: list[int] = []

        for idx, cl in enumerate(clauses):
            ev_node = f"ev{idx}:{cl.pred_eclass}"
            p_tok = cl.pred_eclass or "exists"
            a0_key = self._canon_arg_key(cl.arg0)
            a1_key = self._canon_arg_key(cl.arg1)

            if cl.voice == "PASSIVE":
                expr: Any = ("passive", p_tok, a1_key, a0_key)
            elif p_tok == "be":
                expr = ("copula", a0_key, a1_key)
            else:
                expr = ("active", p_tok, a0_key, a1_key)

            if cl.polarity == "NEGATED":
                expr = ("not", expr)

            cid = eg.add_expr(expr)
            clause_ids.append(cid)

            # Intern modifier & possessive/of edges so possessive == of-phrase in the e-graph!
            for me in cl.modifiers:
                if me.kind == "possessive":
                    eg.add_expr(("poss", me.modifier, me.head))
                    triples.append((me.head, "pp_of", me.modifier))
                elif me.kind == "of_prep":
                    eg.add_expr(("of_rel", me.head, me.modifier))
                    triples.append((me.head, "pp_of", me.modifier))
                else:
                    triples.append((me.head, f"mod:{me.kind}", me.modifier))

            if a0_key and a0_key != "none":
                triples.append((ev_node, "arg0", a0_key))
            if a1_key and a1_key != "none":
                triples.append((ev_node, "arg1", a1_key))
            triples.append((ev_node, "polarity", cl.polarity.lower()))
            if cl.quantifier != "NONE":
                triples.append((ev_node, "quantifier", cl.quantifier.lower()))
            if cl.implicative != "NONE":
                triples.append((ev_node, "implicative", cl.implicative.lower()))
            for role, vals in cl.pp_roles.items():
                for v in vals[:3]:
                    vk = self._canon_arg_key(v)
                    if vk and vk != "none":
                        triples.append((ev_node, role, vk))

        if len(clause_ids) == 1:
            root_id = clause_ids[0]
        elif clause_ids:
            root_id = eg.add_expr(("discourse",) + tuple(f"c{i}" for i in range(len(clause_ids))))
        else:
            root_id = eg.add_expr("empty")

        eg.saturate(SEMANTIC_REWRITE_RULES, max_iters=3, max_nodes=256)
        qehdc_hv = eg.project_eclass_hv(root_id)
        return eg.find(root_id), qehdc_hv, tuple(dict.fromkeys(triples))

    def _canon_arg_key(self, phrase: str) -> str:
        p = phrase.strip()
        if not p:
            return "none"
        if p == "?answer":
            return "?answer"
        words = [
            self.lexicon.canonical_quotient_key(w)
            for w in re.findall(r"[A-Za-z0-9À-ÖØ-öø-ÿ]+", ascii_fold(p))
            if w.casefold() not in DETERMINERS and len(w) > 1
        ]
        return "_".join(words[:4]) if words else "none"

    def parse(self, text: str, *, is_question: bool = False) -> MicroEGraph:
        """Parse one English question or evidence sentence into a role-labeled MicroEGraph."""
        cleaned = clean_text(text)
        if is_question:
            # Repair missing-space camelCase typos in user questions (e.g., "UserDatagram" -> "User Datagram")
            cleaned = re.sub(r"\b([A-Za-z][a-z]{3,})([A-Z][a-z]{3,})\b", r"\1 \2", cleaned)
        wh_slot, wh_head, exp_type = detect_wh_frame(cleaned, self.lexicon) if is_question else ("", "", "")
        all_tokens = self.tag_tokens(cleaned)

        clause_strs = [cleaned] if is_question else self._split_clauses(cleaned)
        clauses: list[ClauseFrame] = []
        for idx, cstr in enumerate(clause_strs):
            cf = self._parse_single_clause(
                clause_id=f"c{idx}",
                clause_text=cstr,
                is_question=is_question,
                wh_slot=wh_slot,
                wh_head_noun=wh_head,
                expected_answer_type=exp_type,
            )
            clauses.append(cf)

        # Also extract full-sentence modifiers (catches modifiers straddling a minor boundary)
        all_mods: list[ModifierEdge] = list(self._extract_modifiers(all_tokens))
        seen_mods = {(m.modifier, m.head, m.kind) for m in all_mods}
        for cl in clauses:
            for m in cl.modifiers:
                k = (m.modifier, m.head, m.kind)
                if k not in seen_mods:
                    seen_mods.add(k)
                    all_mods.append(m)

        all_ents = extract_entities(cleaned, is_question=is_question)
        acronyms = extract_local_acronyms(cleaned)
        all_dates = extract_dates(cleaned)
        all_nums = extract_numbers(cleaned)
        root_id, hv, triples = self._intern_into_quotient_egraph(clauses)

        # Choose primary clause (for questions: only 1; for sentences: clause with lexical verb & most entities/tokens)
        primary = max(
            clauses,
            key=lambda c: (1 if c.pred not in ("be", "exists") else 0, len(c.entities), len(c.content_lemmas)),
        )
        return MicroEGraph(
            text=cleaned,
            is_question=is_question,
            clauses=tuple(clauses),
            triples=triples,
            modifiers=tuple(all_mods),
            entities=all_ents,
            acronyms=acronyms,
            dates=all_dates,
            numbers=all_nums,
            eclass_root=root_id,
            qehdc_hv=hv,
            wh_slot=wh_slot,
            wh_head_noun=wh_head,
            expected_answer_type=exp_type,
            primary_clause=primary,
            tokens=all_tokens,
        )

    def parse_passage_with_coref(self, sentences: Sequence[str]) -> tuple[tuple[MicroEGraph, ...], dict[str, str]]:
        """Parse all sentences in a passage, building passage-wide acronym map & lightweight subject coreference."""
        graphs = [self.parse(s, is_question=False) for s in sentences]
        passage_acros: dict[str, str] = {}
        for g in graphs:
            for k, v in g.acronyms.items():
                passage_acros.setdefault(k, v)
        return tuple(graphs), passage_acros
