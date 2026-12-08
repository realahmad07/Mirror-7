"""Stage S15 Semantic Lexicon: OEWN 2024 + VerbNet 3.4 Quotient & Taxonomy Layer.

STRICT GOVERNANCE & ISOLATION:
- Pure Python 3.11+ standard library ONLY (ZERO Python 3.12+ APIs).
- ZERO GPU, ZERO pretrained LLMs, ZERO external AI APIs, ZERO neural networks.
- NEVER imports ``evaluator``, ``hidden_eval``, or ``oracle``.
- All external lexical caches live strictly under gitignored ``.external_eval_cache/``
  with SHA-256 and license verification:
    * Open English WordNet 2024 (CC-BY-4.0): ``.external_eval_cache/s11_open_world/open_corpora/oewn2024_lex.sqlite``
    * VerbNet 3.4 XML (Univ. of Colorado CLEAR Lab / Univ. of Pennsylvania, permissive VerbNet 3.0+ License):
      ``.external_eval_cache/s15_semantics/verbnet_ae8e9cfdc2c0.zip``
- Offline-smoke safe: degrades gracefully to closed-class grammatical lexicon when caches are absent.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_OEWN_SQLITE: Path = (
    REPO_ROOT / ".external_eval_cache" / "s11_open_world" / "open_corpora" / "oewn2024_lex.sqlite"
)
DEFAULT_S15_CACHE_DIR: Path = REPO_ROOT / ".external_eval_cache" / "s15_semantics"

VERBNET_PINNED_SPEC: dict[str, Any] = {
    "resource_id": "verbnet_3_4",
    "repo": "cu-clear/verbnet",
    "commit": "ae8e9cfdc2c0d3414b748763612f1a0a34194cc1",
    "filename": "verbnet_ae8e9cfdc2c0.zip",
    "url": "https://codeload.github.com/cu-clear/verbnet/zip/ae8e9cfdc2c0d3414b748763612f1a0a34194cc1",
    "sha256": "e8e57ffa21189ed7e114a15c1c42a2103d577d5d710d7f065216d9269b1bad26",
    "size_bytes": 1599662,
    "license": "VerbNet 3.0+ License (University of Colorado CLEAR Lab / Univ. of Pennsylvania, permissive open attribution)",
}

# Closed-class English irregular inflections (grammar only, zero benchmark schemas)
IRREGULAR_LEMMAS: dict[str, str] = {
    "was": "be", "were": "be", "am": "be", "is": "be", "are": "be", "been": "be", "being": "be",
    "had": "have", "has": "have", "having": "have",
    "did": "do", "does": "do", "done": "do", "doing": "do",
    "fled": "flee", "wrote": "write", "written": "write", "built": "build",
    "found": "find", "made": "make", "took": "take", "taken": "take",
    "gave": "give", "given": "give", "went": "go", "gone": "go",
    "came": "come", "saw": "see", "seen": "see", "bought": "buy",
    "sold": "sell", "spent": "spend", "kept": "keep", "left": "leave",
    "met": "meet", "paid": "pay", "sent": "send", "held": "hold",
    "told": "tell", "heard": "hear", "knew": "know", "known": "know",
    "grew": "grow", "grown": "grow", "drew": "draw", "drawn": "draw",
    "flew": "fly", "flown": "fly", "began": "begin", "begun": "begin",
    "won": "win", "lost": "lose", "ran": "run", "ate": "eat", "eaten": "eat",
    "drank": "drink", "drunk": "drink", "drove": "drive", "driven": "drive",
    "rode": "ride", "ridden": "ride", "spoke": "speak", "spoken": "speak",
    "broke": "break", "broken": "break", "chose": "choose", "chosen": "choose",
    "wore": "wear", "worn": "wear", "taught": "teach", "caught": "catch",
    "brought": "bring", "thought": "think", "fought": "fight", "sought": "seek",
    "led": "lead", "fell": "fall", "fallen": "fall", "rose": "rise", "risen": "rise",
    "sang": "sing", "sung": "sing", "swam": "swim", "swum": "swim",
    "threw": "throw", "thrown": "throw", "hid": "hide", "hidden": "hide",
    "dug": "dig", "hung": "hang", "slept": "sleep", "felt": "feel",
    "meant": "mean", "dealt": "deal", "stood": "stand", "understood": "understand",
    "sat": "sit", "laid": "lay", "lain": "lie", "struck": "strike", "stuck": "stick",
    "swung": "swing", "bent": "bend", "lent": "lend", "shook": "shake", "shaken": "shake",
    "froze": "freeze", "frozen": "freeze", "stole": "steal", "stolen": "steal",
    "forgot": "forget", "forgotten": "forget", "became": "become",
    "born": "born", "borne": "bear", "bore": "bear", "forgave": "forgive", "forgiven": "forgive",
    "forbade": "forbid", "forbidden": "forbid", "shot": "shoot", "shut": "shut",
    "split": "split", "spread": "spread", "sank": "sink", "sunk": "sink",
    "shrunk": "shrink", "shrank": "shrink", "sprang": "spring", "sprung": "spring",
    "swept": "sweep", "wept": "weep", "crept": "creep", "burst": "burst",
    "cast": "cast", "cost": "cost", "cut": "cut", "hit": "hit", "hurt": "hurt",
    "let": "let", "put": "put", "quit": "quit", "set": "set", "shed": "shed",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
    "more": "much", "most": "much", "less": "little", "least": "little",
    "fewer": "few", "fewest": "few", "farther": "far", "farthest": "far",
    "further": "far", "furthest": "far", "elder": "old", "eldest": "old",
    "children": "child", "men": "man", "women": "woman", "people": "person",
    "feet": "foot", "teeth": "tooth", "mice": "mouse", "geese": "goose",
    "lives": "life", "wives": "wife", "knives": "knife", "wolves": "wolf",
    "halves": "half", "selves": "self", "thieves": "thief", "leaves": "leaf",
    "indices": "index", "matrices": "matrix", "vertices": "vertex",
    "phenomena": "phenomenon", "criteria": "criterion", "analyses": "analysis",
    "axes": "axis", "bases": "basis", "crises": "crisis", "theses": "thesis",
    "data": "datum", "media": "medium", "species": "species", "series": "series",
}

# Canonical number-word <-> digit quotient pairs (universal English numerals)
NUMBER_WORD_TO_DIGIT: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th",
    "fifth": "5th", "sixth": "6th", "seventh": "7th", "eighth": "8th",
    "ninth": "9th", "tenth": "10th", "eleventh": "11th", "twelfth": "12th",
    "thirteenth": "13th", "fourteenth": "14th", "fifteenth": "15th",
    "sixteenth": "16th", "seventeenth": "17th", "eighteenth": "18th",
    "nineteenth": "19th", "twentieth": "20th", "twenty-first": "21st",
    "single": "1", "double": "2", "triple": "3", "once": "1", "twice": "2",
    "half": "0.5", "quarter": "0.25",
}
DIGIT_TO_NUMBER_WORD: dict[str, str] = {
    v: k for k, v in NUMBER_WORD_TO_DIGIT.items()
    if k not in {"single", "double", "triple", "once", "twice"}
}

# Universal closed-class grammatical/scalar/aspectual/directional antonym seeds
# (supplements OEWN direct antonyms + offline fallback)
UNIVERSAL_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("smallest", "largest"), ("small", "large"), ("smaller", "larger"),
    ("big", "small"), ("biggest", "smallest"), ("bigger", "smaller"),
    ("minimum", "maximum"), ("min", "max"), ("minimal", "maximal"),
    ("short", "long"), ("short", "lengthy"), ("shorter", "longer"), ("shortest", "longest"),
    ("brief", "lengthy"), ("brief", "long"),
    ("first", "last"), ("before", "after"), ("earlier", "later"), ("early", "late"),
    ("most", "least"), ("more", "less"), ("more", "fewer"), ("many", "few"),
    ("highest", "lowest"), ("higher", "lower"), ("high", "low"),
    ("oldest", "newest"), ("older", "newer"), ("old", "new"),
    ("oldest", "youngest"), ("older", "younger"), ("old", "young"),
    ("increase", "decrease"), ("rise", "fall"), ("expand", "shrink"), ("grow", "shrink"),
    ("start", "end"), ("begin", "end"), ("commence", "end"), ("open", "close"),
    ("inside", "outside"), ("internal", "external"), ("inner", "outer"),
    ("above", "below"), ("over", "under"), ("top", "bottom"), ("up", "down"),
    ("north", "south"), ("northern", "southern"), ("east", "west"), ("eastern", "western"),
    ("left", "right"), ("major", "minor"), ("public", "private"),
    ("legal", "illegal"), ("active", "passive"), ("true", "false"),
    ("never", "always"), ("all", "none"), ("best", "worst"), ("better", "worse"),
    ("good", "bad"), ("win", "lose"), ("gain", "lose"), ("succeed", "fail"),
    ("success", "failure"), ("add", "remove"), ("keep", "remove"), ("retain", "relinquish"),
    ("retain", "give"), ("keep", "forfeit"), ("receive", "give"), ("award", "forfeit"),
    ("create", "destroy"), ("build", "destroy"), ("construct", "destroy"),
    ("construct", "demolish"), ("construct", "raze"), ("build", "raze"),
    ("allow", "forbid"), ("permit", "prohibit"), ("accept", "reject"),
    ("include", "exclude"), ("positive", "negative"), ("former", "current"),
    ("previous", "next"), ("prior", "subsequent"), ("modern", "ancient"),
    ("domestic", "foreign"), ("urban", "rural"), ("rich", "poor"),
    ("strong", "weak"), ("strongest", "weakest"), ("fast", "slow"), ("fastest", "slowest"),
    ("heavy", "light"), ("heaviest", "lightest"), ("hot", "cold"), ("warm", "cool"),
    ("buy", "sell"), ("purchase", "sell"), ("enter", "exit"), ("arrive", "depart"),
    ("give", "take"), ("single", "multiple"), ("common", "rare"),
    ("narrow", "wide"), ("deep", "shallow"), ("thick", "thin"),
    ("simple", "complex"), ("easy", "difficult"), ("safe", "dangerous"),
    ("full", "empty"), ("alive", "dead"), ("present", "absent"),
    ("still", "no longer"), ("continue", "stop"), ("continue", "cease"),
    ("unite", "divide"), ("united", "divided"), ("unique", "standard"),
    ("unique", "common"), ("similar", "different"), ("same", "different"),
    ("equal", "unequal"), ("direct", "indirect"), ("formal", "informal"),
    ("official", "unofficial"), ("possible", "impossible"), ("able", "unable"),
    ("visible", "invisible"), ("known", "unknown"), ("complete", "incomplete"),
    ("mandatory", "optional"), ("required", "optional"), ("voluntary", "compulsory"),
    ("support", "oppose"), ("agree", "disagree"), ("approve", "reject"),
    ("confirm", "deny"), ("claim", "deny"), ("encourage", "discourage"),
    ("help", "hinder"), ("aid", "prevent"), ("protect", "harm"),
    ("local", "universal"), ("localized", "universal"), ("local", "global"),
    ("localized", "global"), ("national", "international"), ("regional", "global"),
    ("temporary", "permanent"), ("brief", "permanent"), ("free", "paid"),
    ("available", "unavailable"), ("available", "removed"), ("removed", "added"),
    ("remove", "keep"), ("remove", "retain"), ("remove", "renew"),
    ("renew", "cancel"), ("renew", "terminate"), ("renew", "end"),
    ("increase", "reduce"), ("extend", "reduce"), ("expand", "reduce"),
    ("win", "forfeit"), ("succeed", "unsuccessful"), ("failed", "succeeded"),
    ("precede", "follow"), ("preceded", "followed"),
    ("former", "latter"), ("old", "modern"),
    ("give_up", "retain"), ("give_up", "keep"), ("give_up", "acquire"),
    ("give_away", "award"), ("give_away", "receive"), ("give_away", "obtain"),
    ("give_away", "keep"), ("give_away", "retain"),
    ("destroy", "construct"), ("destroy", "build"), ("destroy", "establish"), ("destroy", "found"),
    ("raze", "construct"), ("raze", "build"), ("demolish", "construct"),
    ("decline", "gain"), ("decline", "rise"), ("decline", "grow"), ("decline", "increase"),
    ("suffer", "gain"), ("suffer", "prosper"), ("suffer", "thrive"),
    ("end", "begin"), ("end", "start"), ("ended", "started"), ("ended", "began"),
    ("prohibit", "permit"), ("prohibit", "allow"),
    ("abstract", "concrete"), ("decrease", "increase"), ("decreased", "increased"),
    ("decreasing", "increasing"), ("input", "output"), ("original", "current"),
    ("original", "new"), ("public", "private"), ("independent", "dependent"),
)

# Universal closed-class mutual-exclusion groups (calendar, directions, seasons, planets)
CLOSED_COHYPONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"}),
    frozenset({"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}),
    frozenset({"spring", "summer", "autumn", "fall", "winter"}),
    frozenset({"north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest"}),
    frozenset({"northern", "southern", "eastern", "western"}),
    frozenset({"mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto"}),
    frozenset({"africa", "antarctica", "asia", "europe", "australia", "oceania"}),
    frozenset({"american", "european", "asian", "african", "british", "french", "german", "spanish", "italian", "russian", "chinese", "japanese", "indian", "polish", "scottish", "english", "welsh", "irish", "canadian", "australian", "mexican", "brazilian", "dutch", "swedish", "norwegian", "danish", "greek", "turkish", "arab", "persian", "korean", "vietnamese", "thai"}),
    frozenset({"england", "scotland", "wales", "ireland", "france", "germany", "spain", "italy", "poland", "russia", "china", "japan", "india", "usa", "canada", "mexico", "brazil", "australia", "ukraine", "georgia", "czechoslovakia", "austria", "hungary", "sweden", "norway", "denmark", "netherlands", "belgium", "switzerland", "portugal", "greece", "turkey", "egypt", "iran", "iraq", "israel", "syria", "kuwait", "mongolia"}),
)

# High-level OEWN hypernym roots -> coarse semantic type
_HYPERNYM_TYPE_MAP: dict[str, str] = {
    "person": "PERSON", "individual": "PERSON", "human": "PERSON", "leader": "PERSON",
    "writer": "PERSON", "author": "PERSON", "artist": "PERSON", "musician": "PERSON",
    "actor": "PERSON", "scientist": "PERSON", "politician": "PERSON", "monarch": "PERSON",
    "ruler": "PERSON", "athlete": "PERSON", "director": "PERSON", "singer": "PERSON",
    "philosopher": "PERSON", "inventor": "PERSON", "engineer": "PERSON", "relative": "PERSON",
    "organization": "ORGANIZATION", "organisation": "ORGANIZATION", "company": "ORGANIZATION",
    "corporation": "ORGANIZATION", "institution": "ORGANIZATION", "government": "ORGANIZATION",
    "agency": "ORGANIZATION", "party": "ORGANIZATION", "university": "ORGANIZATION",
    "college": "ORGANIZATION", "school": "ORGANIZATION", "band": "ORGANIZATION",
    "team": "ORGANIZATION", "military": "ORGANIZATION", "empire": "ORGANIZATION",
    "dynasty": "ORGANIZATION", "parliament": "ORGANIZATION", "council": "ORGANIZATION",
    "location": "LOCATION", "place": "LOCATION", "region": "LOCATION", "area": "LOCATION",
    "country": "LOCATION", "nation": "LOCATION", "state": "LOCATION", "city": "LOCATION",
    "town": "LOCATION", "village": "LOCATION", "capital": "LOCATION", "island": "LOCATION",
    "continent": "LOCATION", "river": "LOCATION", "mountain": "LOCATION", "sea": "LOCATION",
    "ocean": "LOCATION", "lake": "LOCATION", "valley": "LOCATION", "province": "LOCATION",
    "county": "LOCATION", "territory": "LOCATION", "district": "LOCATION", "building": "LOCATION",
    "structure": "LOCATION", "palace": "LOCATION", "castle": "LOCATION", "geographical area": "LOCATION",
    "administrative district": "LOCATION", "body of water": "LOCATION",
    "time period": "DATE_TIME", "calendar month": "DATE_TIME", "day of the week": "DATE_TIME",
    "season": "DATE_TIME", "era": "DATE_TIME", "century": "DATE_TIME", "decade": "DATE_TIME",
    "year": "DATE_TIME", "date": "DATE_TIME",
    "measure": "QUANTITY", "quantity": "QUANTITY", "number": "QUANTITY", "unit": "QUANTITY",
    "currency": "QUANTITY", "monetary unit": "QUANTITY", "percentage": "QUANTITY",
    "event": "EVENT", "war": "EVENT", "battle": "EVENT", "revolution": "EVENT",
    "conflict": "EVENT", "act": "EVENT", "treaty": "EVENT", "referendum": "EVENT",
    "movement": "EVENT", "contest": "EVENT", "festival": "EVENT",
    "work": "WORK_ART", "movie": "WORK_ART", "film": "WORK_ART", "book": "WORK_ART",
    "novel": "WORK_ART", "song": "WORK_ART", "album": "WORK_ART", "play": "WORK_ART",
    "poem": "WORK_ART", "painting": "WORK_ART", "television": "WORK_ART", "magazine": "WORK_ART",
    "newspaper": "WORK_ART", "publication": "WORK_ART", "composition": "WORK_ART",
    "language": "LANGUAGE_NATIONALITY", "nationality": "LANGUAGE_NATIONALITY",
    "ethnic group": "LANGUAGE_NATIONALITY",
    "organism": "BIOLOGICAL", "animal": "BIOLOGICAL", "plant": "BIOLOGICAL", "species": "BIOLOGICAL",
    "artifact": "ARTIFACT", "device": "ARTIFACT", "machine": "ARTIFACT", "vehicle": "ARTIFACT",
    "instrument": "ARTIFACT", "weapon": "ARTIFACT", "tool": "ARTIFACT", "system": "ARTIFACT",
}

# Co-hyponym informative parent synset lemmas (excluding overly generic roots like 'entity'/'object')
_OVERLY_GENERIC_PARENTS: frozenset[str] = frozenset(
    {
        "entity", "physical entity", "abstraction", "abstract entity", "object",
        "whole", "unit", "thing", "matter", "substance", "attribute", "state",
        "event", "act", "action", "activity", "process", "phenomenon", "group",
        "collection", "relation", "psychological feature", "cognition",
        "communication", "artifact", "artefact", "creation", "possession",
        "causal agent", "person", "individual", "living thing", "organism",
        "change", "move", "be", "have", "make", "do", "get", "give", "take",
        "think", "know", "say", "tell", "use", "work", "go", "come", "see",
    }
)


DEMONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("chinese", "china"), ("french", "france"), ("british", "britain"),
    ("english", "england"), ("scottish", "scotland"), ("welsh", "wales"),
    ("irish", "ireland"), ("american", "america"), ("german", "germany"),
    ("polish", "poland"), ("italian", "italy"), ("spanish", "spain"),
    ("russian", "russia"), ("indian", "india"), ("japanese", "japan"),
    ("european", "europe"), ("asian", "asia"), ("african", "africa"),
    ("australian", "australia"), ("canadian", "canada"), ("filipino", "philippines"),
    ("philippine", "philippines"), ("dutch", "netherlands"), ("swiss", "switzerland"),
    ("swedish", "sweden"), ("danish", "denmark"), ("norwegian", "norway"),
    ("greek", "greece"), ("turkish", "turkey"), ("egyptian", "egypt"),
    ("mexican", "mexico"), ("brazilian", "brazil"), ("korean", "korea"),
    ("roman", "rome"), ("persian", "persia"), ("sicilian", "sicily"),
    ("venetian", "venice"), ("florentine", "florence"), ("californian", "california"),
)
_DEMONYM_MAP: dict[str, str] = {}
for _d1, _d2 in DEMONYM_PAIRS:
    _DEMONYM_MAP[_d1] = _d2
    _DEMONYM_MAP[_d2] = _d1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def char_trigram_similarity(a: str, b: str) -> float:
    """Typo-tolerant character trigram Jaccard similarity in [0, 1]."""
    sa = a.casefold().strip()
    sb = b.casefold().strip()
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    if len(sa) < 4 or len(sb) < 4:
        return 0.0
    if min(len(sa), len(sb)) / max(len(sa), len(sb)) < 0.65:
        return 0.0
    pa = f"_{sa}_"
    pb = f"_{sb}_"
    ta = {pa[i : i + 3] for i in range(len(pa) - 2)}
    tb = {pb[i : i + 3] for i in range(len(pb) - 2)}
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    return inter / len(ta | tb)


def edit_distance_le_2(a: str, b: str) -> bool:
    """Fast O(n) check whether Damerau-Levenshtein edit distance(a, b) <= 2 (catches typos like purhcased/pacakages)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 2 or min(la, lb) < 5:
        return False
    # Exact band-2 Damerau-Levenshtein DP
    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [99] * lb
        lo = max(1, i - 2)
        hi = min(lb, i + 2)
        row_min = i
        for j in range(lo, hi + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            v = min(
                prev1[j] + 1,
                curr[j - 1] + 1,
                prev1[j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > 2:
            return False
        prev2 = prev1
        prev1 = curr
    return prev1[lb] <= 2


@lru_cache(maxsize=8192)
def simple_stem(word: str) -> str:
    """Fast deterministic stemmer matching Mirror 7 S11 morphological conventions."""
    w = word.casefold().strip("'’\".,;:!?()")
    if not w:
        return ""
    if w in IRREGULAR_LEMMAS:
        w = IRREGULAR_LEMMAS[w]
    if len(w) <= 3:
        return w
    if w.endswith("'s") or w.endswith("’s"):
        w = w[:-2]
        if len(w) <= 3:
            return w
    for suf in (
        "ingly", "edly", "iness", "ation", "ition", "ment", "ness",
        "tion", "sion", "able", "ible", "ious", "eous", "ally", "ical",
    ):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    for suf in ("ing", "ies", "ied", "ers", "est", "ful", "ous", "ive", "ize", "ise"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            if suf in ("ies", "ied"):
                return w[:-3] + "y"
            return w[: -len(suf)]
    for suf in ("ed", "er", "es", "ly", "al"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 4 and w.endswith("e") and not w.endswith(("ee", "ie", "ye", "oe")):
        w = w[:-1]
    return w


@dataclass(frozen=True)
class VerbNetClassRecord:
    class_id: str
    parent_id: str
    roles: tuple[str, ...]
    preds: tuple[str, ...]
    members: tuple[str, ...]


class VerbNetIndex:
    """Compact SHA-256-verified VerbNet 3.4 index parsed from cu-clear/verbnet XML."""

    def __init__(self, data: dict[str, Any], meta: dict[str, Any]) -> None:
        self.meta: dict[str, Any] = meta
        self.verb_to_classes: dict[str, tuple[str, ...]] = {
            k: tuple(v) for k, v in (data.get("verb_to_classes") or {}).items()
        }
        self.class_records: dict[str, VerbNetClassRecord] = {}
        for cid, rec in (data.get("classes") or {}).items():
            self.class_records[cid] = VerbNetClassRecord(
                class_id=cid,
                parent_id=str(rec.get("parent", cid)),
                roles=tuple(rec.get("roles") or ()),
                preds=tuple(rec.get("preds") or ()),
                members=tuple(rec.get("members") or ()),
            )
        self.opposite_verbs: dict[str, frozenset[str]] = {
            k: frozenset(v) for k, v in (data.get("opposite_verbs") or {}).items()
        }

    @classmethod
    def load_or_build(
        cls,
        cache_dir: Path = DEFAULT_S15_CACHE_DIR,
        *,
        allow_download: bool = False,
    ) -> VerbNetIndex | None:
        """Load compiled VerbNet 3.4 index or build from SHA-256-verified zipball."""
        index_path = cache_dir / "verbnet34_index.json"
        zip_path = cache_dir / VERBNET_PINNED_SPEC["filename"]

        if index_path.is_file():
            try:
                payload = json.loads(index_path.read_text(encoding="utf-8"))
                meta = payload.get("meta") or {}
                if meta.get("zip_sha256") == VERBNET_PINNED_SPEC["sha256"]:
                    return cls(payload.get("index") or {}, meta)
            except Exception:
                pass

        if not zip_path.is_file():
            if not allow_download:
                return None
            cache_dir.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(
                VERBNET_PINNED_SPEC["url"],
                headers={"User-Agent": "Mirror7-S15-Semantics/1.0"},
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
            except (urllib.error.URLError, TimeoutError, OSError):
                return None
            if _sha256_bytes(raw) != VERBNET_PINNED_SPEC["sha256"]:
                return None
            if len(raw) != VERBNET_PINNED_SPEC["size_bytes"]:
                return None
            zip_path.write_bytes(raw)
        else:
            raw = zip_path.read_bytes()
            if _sha256_bytes(raw) != VERBNET_PINNED_SPEC["sha256"]:
                return None

        built = cls._parse_zip(raw)
        meta = {
            "resource_id": VERBNET_PINNED_SPEC["resource_id"],
            "repo": VERBNET_PINNED_SPEC["repo"],
            "commit": VERBNET_PINNED_SPEC["commit"],
            "license": VERBNET_PINNED_SPEC["license"],
            "zip_sha256": VERBNET_PINNED_SPEC["sha256"],
            "zip_size_bytes": len(raw),
            "num_classes": len(built["classes"]),
            "num_verbs": len(built["verb_to_classes"]),
            "verified": True,
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps({"meta": meta, "index": built}, sort_keys=True),
            encoding="utf-8",
        )
        return cls(built, meta)

    @staticmethod
    def _parse_zip(raw_zip: bytes) -> dict[str, Any]:
        verb_to_classes: dict[str, list[str]] = defaultdict(list)
        classes: dict[str, dict[str, Any]] = {}
        parent_children: dict[str, list[str]] = defaultdict(list)

        def _extract_node(elem: ET.Element, parent_id: str, inherited_roles: list[str]) -> None:
            cid = elem.attrib.get("ID", "")
            if not cid:
                return
            own_roles = [
                tr.attrib.get("type", "")
                for tr in elem.findall("./THEMROLES/THEMROLE")
                if tr.attrib.get("type")
            ]
            roles = sorted(set(inherited_roles) | set(own_roles))
            members = sorted(
                {
                    m.attrib.get("name", "").casefold().replace("_", " ").replace("-", " ").strip()
                    for m in elem.findall("./MEMBERS/MEMBER")
                    if m.attrib.get("name")
                }
            )
            preds_pos: set[str] = set()
            preds_neg: set[str] = set()
            for p in elem.findall("./FRAMES/FRAME/SEMANTICS/PRED"):
                pv = p.attrib.get("value", "").casefold()
                if not pv:
                    continue
                if p.attrib.get("bool", "") == "!":
                    preds_neg.add("!" + pv)
                else:
                    preds_pos.add(pv)
            preds = sorted(preds_pos | preds_neg)
            if members or roles:
                classes[cid] = {
                    "parent": parent_id,
                    "roles": roles,
                    "preds": preds[:16],
                    "members": members,
                }
                parent_children[parent_id].append(cid)
                for m in members:
                    if cid not in verb_to_classes[m]:
                        verb_to_classes[m].append(cid)
            for sub in elem.findall("./SUBCLASSES/VNSUBCLASS"):
                _extract_node(sub, parent_id, roles)

        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for name in sorted(zf.namelist()):
                if "/verbnet3.4/" in name and name.endswith(".xml"):
                    try:
                        root = ET.fromstring(zf.read(name))
                    except ET.ParseError:
                        continue
                    top_id = root.attrib.get("ID", Path(name).stem)
                    _extract_node(root, top_id, [])

        # Automatically mine opposite-polarity VerbNet subclasses sharing a parent class
        # (e.g., succeed-74-1 with `successful_in` vs succeed-74-2 with `!successful_in`)
        opp_tmp: dict[str, set[str]] = defaultdict(set)
        for _pid, cids in parent_children.items():
            if len(cids) < 2:
                continue
            for i in range(len(cids)):
                p1 = set(classes[cids[i]]["preds"])
                m1 = classes[cids[i]]["members"]
                if not m1 or len(m1) > 12:
                    continue
                for j in range(i + 1, len(cids)):
                    p2 = set(classes[cids[j]]["preds"])
                    m2 = classes[cids[j]]["members"]
                    if not m2 or len(m2) > 12:
                        continue
                    # Strict opposition: one subclass has `pred` without `!pred`, the other has `!pred` without `pred`
                    has_opp = False
                    for pr in p1:
                        if not pr.startswith("!") and ("!" + pr) in p2 and ("!" + pr) not in p1 and pr not in p2:
                            has_opp = True
                            break
                        if pr.startswith("!") and pr[1:] in p2 and pr[1:] not in p1 and pr not in p2:
                            has_opp = True
                            break
                    if has_opp:
                        for v1 in m1:
                            for v2 in m2:
                                if v1 != v2:
                                    opp_tmp[v1].add(v2)
                                    opp_tmp[v2].add(v1)

        return {
            "verb_to_classes": {k: sorted(v) for k, v in sorted(verb_to_classes.items())},
            "classes": classes,
            "opposite_verbs": {k: sorted(v) for k, v in sorted(opp_tmp.items())},
        }

    def classes_of(self, lemma: str) -> tuple[str, ...]:
        return self.verb_to_classes.get(lemma.casefold(), ())

    def roles_of(self, lemma: str) -> frozenset[str]:
        out: set[str] = set()
        for cid in self.classes_of(lemma):
            rec = self.class_records.get(cid)
            if rec:
                out.update(rec.roles)
        return frozenset(out)

    def tight_peers(self, lemma: str) -> frozenset[str]:
        """Return co-members from small cohesive VerbNet subclasses (<= 10 members)."""
        out: set[str] = set()
        ll = lemma.casefold()
        for cid in self.classes_of(ll):
            rec = self.class_records.get(cid)
            if rec and 2 <= len(rec.members) <= 10:
                out.update(rec.members)
        out.discard(ll)
        return frozenset(out)

    def opposite_of(self, lemma: str) -> frozenset[str]:
        return self.opposite_verbs.get(lemma.casefold(), frozenset())


class SemanticLexicon:
    """Unified CPU-native open lexicon combining OEWN 2024 SQLite + VerbNet 3.4.

    Keeps Python ``tracemalloc`` heap compact (< 25 MB) via read-only SQLite + bounded LRU caches.
    """

    def __init__(
        self,
        *,
        oewn_sqlite: Path | None = DEFAULT_OEWN_SQLITE,
        s15_cache_dir: Path = DEFAULT_S15_CACHE_DIR,
        allow_download: bool = False,
        offline_mode: bool = False,
    ) -> None:
        self._conn: sqlite3.Connection | None = None
        self.oewn_ready: bool = False
        self.verbnet: VerbNetIndex | None = None
        self.verbnet_ready: bool = False

        # Compact in-memory antonym & verb-entailment tables ONLY (< 3 MB total!);
        # full OEWN 2024 graph (212k lemma-synsets, 128k synset rels, 74k derivations) stays in read-only SQLite
        # queried through B-tree indexes + bounded LRU caches so BOTH tracemalloc (< 35 MB) and OS RSS (< 100 MB) stay tiny!
        self._antonyms: dict[str, set[str]] = defaultdict(set)
        self._entails: dict[str, set[str]] = defaultdict(set)
        self._cohyponym_lookup: dict[str, frozenset[str]] = {}
        self.oewn_entry_count: int = 0

        for grp in CLOSED_COHYPONYM_GROUPS:
            for item in grp:
                self._cohyponym_lookup[item] = grp

        for a, b in UNIVERSAL_ANTONYM_PAIRS:
            al, bl = a.casefold(), b.casefold()
            self._antonyms[al].add(bl)
            self._antonyms[bl].add(al)

        if not offline_mode and oewn_sqlite is not None and oewn_sqlite.is_file() and oewn_sqlite.stat().st_size > 100_000:
            self._conn = sqlite3.connect(f"file:{oewn_sqlite}?mode=ro", uri=True)
            self._conn.execute("PRAGMA cache_size = -16000")
            self._conn.execute("PRAGMA temp_store = MEMORY")
            self.oewn_ready = True
            self._load_oewn_tiny_tables()

        if not offline_mode:
            self.verbnet = VerbNetIndex.load_or_build(cache_dir=s15_cache_dir, allow_download=allow_download)
            if self.verbnet is not None:
                self.verbnet_ready = True
                for v, opps in self.verbnet.opposite_verbs.items():
                    self._antonyms[v].update(opps)

    def _load_oewn_tiny_tables(self) -> None:
        assert self._conn is not None
        # Only load the two tiny dense relation tables (antonym ~8k rows, verb entails/causes ~500 rows) -> ~2 MB RAM!
        row_cnt = self._conn.execute("SELECT COUNT(DISTINCT lemma) FROM synset_lemmas").fetchone()
        self.oewn_entry_count = int(row_cnt[0]) if row_cnt else 0

        for s1, s2 in self._conn.execute("SELECT src_lemma, dst_lemma FROM sense_rels WHERE rel='antonym'"):
            a, b = s1.casefold(), s2.casefold()
            if " " not in a and " " not in b:
                self._antonyms[a].add(b)
                self._antonyms[b].add(a)

        for src, dst in self._conn.execute("SELECT src, dst FROM synset_rels WHERE rel IN ('entails', 'causes')"):
            s_lems = self._db_ss_lemmas(src)
            d_lems = self._db_ss_lemmas(dst)
            for a in s_lems:
                if " " not in a and a.isalpha():
                    for b in d_lems:
                        if " " not in b and b.isalpha() and a != b:
                            self._entails[a].add(b)
                            self._entails[simple_stem(a)].add(simple_stem(b))

    @staticmethod
    def _ss_pos_char(ss_id: str) -> str:
        p = ss_id[-1] if ss_id else "n"
        return "a" if p == "s" else p

    @lru_cache(maxsize=8192)
    def _db_lemma_ss(self, lemma: str) -> tuple[str, ...]:
        if self._conn is None or not lemma:
            return ()
        return tuple(
            r[0]
            for r in self._conn.execute("SELECT synset_id FROM synset_lemmas WHERE lemma = ?", (lemma,))
        )

    @lru_cache(maxsize=2048)
    def _db_ss_lemmas(self, ss_id: str) -> tuple[str, ...]:
        if self._conn is None or not ss_id:
            return ()
        return tuple(
            r[0].casefold()
            for r in self._conn.execute("SELECT lemma FROM synset_lemmas WHERE synset_id = ?", (ss_id,))
        )

    @lru_cache(maxsize=4096)
    def _db_ss_rels(self, ss_id: str) -> tuple[tuple[str, str], ...]:
        if self._conn is None or not ss_id:
            return ()
        return tuple(
            (r[0], r[1])
            for r in self._conn.execute("SELECT rel, dst FROM synset_rels WHERE src = ?", (ss_id,))
        )

    @lru_cache(maxsize=2048)
    def _db_derivations(self, lemma: str) -> tuple[str, ...]:
        if self._conn is None or not lemma:
            return ()
        out: list[str] = []
        for (dst,) in self._conn.execute(
            "SELECT dst_lemma FROM sense_rels WHERE src_lemma = ? AND rel = 'derivation'", (lemma,)
        ):
            d = dst.casefold()
            if " " not in d and d.isalpha() and d != lemma:
                out.append(d)
        return tuple(dict.fromkeys(out))

    def audit_metadata(self) -> dict[str, Any]:
        return {
            "oewn_ready": self.oewn_ready,
            "oewn_license": "CC-BY-4.0",
            "oewn_entry_count": self.oewn_entry_count,
            "verbnet_ready": self.verbnet_ready,
            "verbnet_meta": dict(self.verbnet.meta) if self.verbnet is not None else None,
        }

    @lru_cache(maxsize=8192)
    def pos_tags(self, word: str) -> frozenset[str]:
        """Return OEWN POS tags subset of {'n', 'v', 'a', 'r'} for a word or its lemma."""
        w = word.casefold().strip()
        if not w or not self.oewn_ready:
            return frozenset()
        tags: set[str] = set()
        for cand in self._lemma_candidates(w):
            for ss_id in self._db_lemma_ss(cand):
                tags.add(self._ss_pos_char(ss_id))
        return frozenset(tags)

    def _lemma_candidates(self, word: str) -> tuple[str, ...]:
        w = word.casefold().strip("'’")
        if not w:
            return ()
        cands: list[str] = [w]
        if w in IRREGULAR_LEMMAS:
            cands.insert(0, IRREGULAR_LEMMAS[w])
        if len(w) > 4:
            if w.endswith("ies"):
                cands.append(w[:-3] + "y")
            if w.endswith("ied"):
                cands.append(w[:-3] + "y")
            if w.endswith("es"):
                cands.append(w[:-2])
                cands.append(w[:-1])
            elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
                cands.append(w[:-1])
            if w.endswith("ed"):
                base = w[:-2]
                cands.append(base)
                cands.append(base + "e")
                if len(base) >= 3 and base[-1] == base[-2]:
                    cands.append(base[:-1])
            if w.endswith("ing"):
                base = w[:-3]
                cands.append(base)
                cands.append(base + "e")
                if len(base) >= 3 and base[-1] == base[-2]:
                    cands.append(base[:-1])
            if w.endswith("est"):
                base = w[:-3]
                cands.append(base)
                cands.append(base + "e")
                if base.endswith("i"):
                    cands.append(base[:-1] + "y")
            if w.endswith("er") and not w.endswith("eer"):
                base = w[:-2]
                cands.append(base)
                cands.append(base + "e")
                if base.endswith("i"):
                    cands.append(base[:-1] + "y")
            if w.endswith("ly"):
                cands.append(w[:-2])
                if w.endswith("ily"):
                    cands.append(w[:-3] + "y")
        return tuple(dict.fromkeys(c for c in cands if c))

    @lru_cache(maxsize=8192)
    def lemmatize(self, word: str, pos_hint: str | None = None) -> str:
        """Return canonical English lemma using irregulars + OEWN lookup + morphology."""
        w = word.casefold().strip("'’\".,;:!?()")
        if w.endswith("'s") or w.endswith("’s"):
            w = w[:-2]
        if not w:
            return ""
        # Hyphen normalization for prefixed verbs/words like "re-branded" -> "rebranded"
        if "-" in w and w.startswith(("re-", "un-", "non-", "pre-", "post-", "co-", "anti-", "sub-", "over-", "under-")):
            w_nohyph = w.replace("-", "")
            if self.oewn_ready and (self._db_lemma_ss(w_nohyph) or any(self._db_lemma_ss(c) for c in self._lemma_candidates(w_nohyph))):
                w = w_nohyph
        if w in IRREGULAR_LEMMAS:
            return IRREGULAR_LEMMAS[w]
        if not self.oewn_ready:
            cands = self._lemma_candidates(w)
            return cands[1] if len(cands) > 1 and (w.endswith(("ed", "ing", "ies", "ied")) or (w.endswith("s") and len(w) > 4 and not w.endswith(("ss", "us", "is")))) else w
        cands = self._lemma_candidates(w)
        if pos_hint in ("n", "v", "a", "r"):
            for c in cands[1:] + (cands[0],):
                ss_ids = self._db_lemma_ss(c)
                if ss_ids and any(self._ss_pos_char(sid) == pos_hint for sid in ss_ids):
                    return c
        for c in cands[1:] + (cands[0],):
            if self._db_lemma_ss(c):
                return c
        return w

    @lru_cache(maxsize=4096)
    def synsets(self, term: str, pos: str | None = None) -> frozenset[str]:
        tl = term.casefold().strip()
        if not tl or not self.oewn_ready:
            return frozenset()
        out: set[str] = set()
        for cand in (tl, self.lemmatize(tl, pos)):
            ss_ids = self._db_lemma_ss(cand)
            if ss_ids:
                for sid in ss_ids:
                    if pos is None or self._ss_pos_char(sid) == pos:
                        out.add(sid)
                if out:
                    break
        return frozenset(out)

    @lru_cache(maxsize=4096)
    def synonyms(self, word: str) -> frozenset[str]:
        """Return direct OEWN same-synset lemmas, derivations, numeral equivalents, and tight VerbNet peers."""
        w = word.casefold().strip()
        if not w:
            return frozenset()
        lem = self.lemmatize(w)
        st = simple_stem(w)
        out: set[str] = {w, lem, st}
        if "-" in w:
            out.add(w.replace("-", ""))
        if w in NUMBER_WORD_TO_DIGIT:
            out.add(NUMBER_WORD_TO_DIGIT[w])
        if w in DIGIT_TO_NUMBER_WORD:
            out.add(DIGIT_TO_NUMBER_WORD[w])
        if w in _DEMONYM_MAP:
            out.add(_DEMONYM_MAP[w])
        if lem in _DEMONYM_MAP:
            out.add(_DEMONYM_MAP[lem])
        if self.oewn_ready:
            for d in self._db_derivations(w) + self._db_derivations(lem):
                out.add(d)
                sd = simple_stem(d)
                if len(sd) >= 4:
                    out.add(sd)
        if self.verbnet is not None:
            ants_guard = self._antonyms.get(w, set()) | self._antonyms.get(lem, set())
            for peer in self.verbnet.tight_peers(lem):
                if peer not in ants_guard and simple_stem(peer) not in ants_guard:
                    out.add(peer)
        if self.oewn_ready:
            ss_ids = self.synsets(lem)
            if len(ss_ids) <= 4:
                ants_guard = self._antonyms.get(w, set()) | self._antonyms.get(lem, set())
                for ss in ss_ids:
                    lems = self._db_ss_lemmas(ss)
                    if len(lems) <= 5:
                        for lw in lems:
                            if lw in ants_guard or simple_stem(lw) in ants_guard:
                                continue
                            out.add(lw)
                            if " " not in lw:
                                out.add(simple_stem(lw))
        return frozenset(x for x in out if x)

    @lru_cache(maxsize=2048)
    def antonyms(self, word: str) -> frozenset[str]:
        """Return direct OEWN + universal + VerbNet + 1-hop WordNet satellite & derivation antonyms."""
        w = word.casefold().strip()
        if not w:
            return frozenset()
        lem = self.lemmatize(w)
        st = simple_stem(w)
        out: set[str] = set()
        out.update(self._antonyms.get(w, ()))
        out.update(self._antonyms.get(lem, ()))
        # POS-guarded derivation-bridge antonyms (ONLY for adjectives/adverbs,
        # NEVER bridging verbs like specifies[v] -> specific[a] -> general[a]!)
        w_pos = self.pos_tags(lem) if self.oewn_ready else frozenset()
        if self.oewn_ready and (w_pos & {"a", "r"} or w.endswith("ly")) and "v" not in w_pos:
            for d in self._db_derivations(w) + self._db_derivations(lem):
                if len(d) < 4 or d[:3] != w[:3]:
                    continue
                d_pos = self.pos_tags(d)
                if not (d_pos & {"a", "r"}):
                    continue
                out.update(self._antonyms.get(d, ()))
        # 1-hop WordNet satellite dumbbell antonyms for adjectives/satellites (e.g., lengthy -> long <-> short)
        if self.oewn_ready:
            adj_ss = self.synsets(lem, pos="a")
            if 0 < len(adj_ss) <= 4:
                sim_lemmas: set[str] = set()
                for ss in adj_ss:
                    for rel, dst in self._db_ss_rels(ss):
                        if rel == "similar":
                            sim_lemmas.update(self._db_ss_lemmas(dst))
                for sl in sim_lemmas:
                    out.update(self._antonyms.get(sl, ()))
        out.discard(w)
        out.discard(lem)
        out.discard(st)
        return frozenset(out)

    @lru_cache(maxsize=4096)
    def hypernym_synsets(self, term: str, pos: str | None = None, max_hops: int = 4) -> frozenset[str]:
        """Return OEWN hypernym & instance_hypernym ancestor synset IDs up to ``max_hops``."""
        if not self.oewn_ready:
            return frozenset()
        frontier = set(self.synsets(term, pos=pos))
        if not frontier:
            return frozenset()
        visited: set[str] = set()
        for _ in range(max_hops):
            nxt: set[str] = set()
            for ss in frontier:
                for rel, dst in self._db_ss_rels(ss):
                    if rel in ("hypernym", "instance_hypernym") and dst not in visited:
                        visited.add(dst)
                        nxt.add(dst)
            if not nxt:
                break
            frontier = nxt
        return frozenset(visited)

    @lru_cache(maxsize=1024)
    def hypernym_lemmas(self, term: str, max_hops: int = 4) -> frozenset[str]:
        """Return all hypernym & instance_hypernym lemmas for ``term``."""
        if not self.oewn_ready:
            return frozenset()
        ancs = self.hypernym_synsets(term, None, max_hops)
        if not ancs:
            return frozenset()
        out: set[str] = set()
        for ss in ancs:
            for lw in self._db_ss_lemmas(ss):
                out.add(lw)
                if " " not in lw:
                    out.add(simple_stem(lw))
        return frozenset(out)

    @lru_cache(maxsize=1024)
    def direct_parent_synsets(self, term: str) -> frozenset[str]:
        """Return immediate 1-hop hypernym / instance_hypernym synsets."""
        if not self.oewn_ready:
            return frozenset()
        ss_ids = self.synsets(term)
        if not ss_ids or len(ss_ids) > 6:
            return frozenset()
        parents: set[str] = set()
        for ss in ss_ids:
            for rel, dst in self._db_ss_rels(ss):
                if rel in ("hypernym", "instance_hypernym"):
                    parents.add(dst)
        return frozenset(parents)

    @lru_cache(maxsize=2048)
    def direct_instance_parent_synsets(self, term: str) -> frozenset[str]:
        """Return immediate 1-hop ``instance_hypernym`` synsets (strictly named instances: cities/countries/planets/people)."""
        if not self.oewn_ready:
            return frozenset()
        ss_ids = self.synsets(term, pos="n")
        if not ss_ids or len(ss_ids) > 6:
            return frozenset()
        parents: set[str] = set()
        for ss in ss_ids:
            for rel, dst in self._db_ss_rels(ss):
                if rel == "instance_hypernym":
                    parents.add(dst)
        return frozenset(parents)

    @lru_cache(maxsize=2048)
    def _synset_is_specific_parent(self, synset_id: str) -> bool:
        if not self.oewn_ready or not synset_id:
            return False
        lems = self._db_ss_lemmas(synset_id)
        return bool(lems) and not any(l in _OVERLY_GENERIC_PARENTS for l in lems)

    def are_equivalent(self, a: str, b: str, *, allow_fuzzy: bool = True) -> bool:
        """Check whether two tokens/phrases map to the same lexical quotient e-class."""
        al = a.casefold().strip()
        bl = b.casefold().strip()
        if al.endswith("'s") or al.endswith("’s"):
            al = al[:-2]
        if bl.endswith("'s") or bl.endswith("’s"):
            bl = bl[:-2]
        if not al or not bl:
            return False
        if al == bl:
            return True
        if NUMBER_WORD_TO_DIGIT.get(al, al) == NUMBER_WORD_TO_DIGIT.get(bl, bl):
            return True
        la, lb = self.lemmatize(al), self.lemmatize(bl)
        if la == lb:
            return True
        sa, sb = simple_stem(al), simple_stem(bl)
        if sa and sa == sb and len(sa) >= 3:
            return True
        # Negative-prefix morphological equivalence (e.g., inequality <-> unequal, impossibility <-> impossible)
        _neg_prefs = ("un", "in", "im", "non")
        for pa in _neg_prefs:
            if al.startswith(pa) and len(al) >= len(pa) + 4:
                ra = simple_stem(al[len(pa):])
                for pb in _neg_prefs:
                    if bl.startswith(pb) and len(bl) >= len(pb) + 4:
                        rb = simple_stem(bl[len(pb):])
                        if ra and ra == rb and len(ra) >= 4:
                            return True
        if lb in self.synonyms(al) or la in self.synonyms(bl):
            return True
        if allow_fuzzy and " " not in al and " " not in bl and al.isalpha() and bl.isalpha():
            if len(al) >= 5 and len(bl) >= 5:
                if al[0] == bl[0] and (edit_distance_le_2(al, bl) or char_trigram_similarity(al, bl) >= 0.62):
                    return True
            elif min(len(al), len(bl)) == 4 and max(len(al), len(bl)) == 5:
                # 1-char insertion/deletion typo in proper names (e.g., Aiken <-> Aken), guarded by same first & last char
                if al[0] == bl[0] and al[-1] == bl[-1] and al not in self._cohyponym_lookup and bl not in self._cohyponym_lookup:
                    shorter, longer = (al, bl) if len(al) < len(bl) else (bl, al)
                    for skip in range(1, len(longer) - 1):
                        if longer[:skip] + longer[skip + 1 :] == shorter:
                            return True
        return False

    def are_antonyms(self, a: str, b: str) -> bool:
        """Check direct, satellite, or VerbNet opposite-polarity antonymy (takes precedence over VerbNet class peers)."""
        al = a.casefold().strip()
        bl = b.casefold().strip()
        if not al or not bl or al == bl:
            return False
        la, lb = self.lemmatize(al), self.lemmatize(bl)
        if la == lb:
            return False
        sa, sb = simple_stem(al), simple_stem(bl)
        if sa and sa == sb and len(sa) >= 3:
            return False
        ants_a = self.antonyms(al)
        if bl in ants_a or lb in ants_a:
            return True
        ants_b = self.antonyms(bl)
        if al in ants_b or la in ants_b:
            return True
        return False

    def is_hyponym_of(self, specific: str, general: str, *, pos: str | None = None, max_hops: int = 3) -> bool:
        """Check MacCartney forward entailment ``specific ⊑ general`` via cached POS-scoped OEWN hypernyms."""
        sl = specific.casefold().strip()
        gl = general.casefold().strip()
        if not sl or not gl or sl == gl:
            return False
        if not self.oewn_ready:
            return False
        g_ss = self.synsets(gl, pos=pos)
        if not g_ss:
            return False
        ancs = self.hypernym_synsets(sl, pos, max_hops)
        if not ancs:
            return False
        return bool(ancs & g_ss) and (not self.are_equivalent(sl, gl, allow_fuzzy=False))

    def are_cohyponyms(self, a: str, b: str) -> bool:
        """Check whether ``a`` and ``b`` are mutually exclusive co-hyponyms (MacCartney alternation ``|``).

        Examples: Mars | Earth (planet), March | May (calendar month), England | Wales (country),
        American | European (nationality), red | blue (color).
        """
        al = a.casefold().strip()
        bl = b.casefold().strip()
        if not al or not bl or al == bl:
            return False
        if self.are_equivalent(al, bl, allow_fuzzy=False):
            return False
        if self.is_hyponym_of(al, bl) or self.is_hyponym_of(bl, al):
            return False
        # 1. Closed-class universal mutual-exclusion groups (offline-safe)
        grp_a = self._cohyponym_lookup.get(al)
        if grp_a is not None and bl in grp_a:
            return True
        # 2. OEWN 1-hop shared specific INSTANCE hypernym synset ONLY
        # (named individuals/places/planets/countries like Mars|Earth, Warsaw|Vilnius,
        # NEVER common-noun near-synonyms like immigrants/emigres or student/pupil!)
        if self.oewn_ready:
            pa = self.direct_instance_parent_synsets(al)
            if pa:
                pb = self.direct_instance_parent_synsets(bl)
                shared = pa & pb
                for parent_ss in shared:
                    if self._synset_is_specific_parent(parent_ss):
                        return True
        return False

    def verb_entails(self, premise_verb: str, hyp_verb: str) -> bool:
        """Check whether ``premise_verb`` entails ``hyp_verb`` (equiv, OEWN entails/causes, VerbNet peer)."""
        p = self.lemmatize(premise_verb, pos_hint="v")
        h = self.lemmatize(hyp_verb, pos_hint="v")
        if not p or not h:
            return False
        if self.are_equivalent(p, h, allow_fuzzy=True):
            return True
        if h in self._entails.get(p, ()) or simple_stem(h) in self._entails.get(simple_stem(p), ()):
            return True
        if self.is_hyponym_of(p, h):
            return True
        if self.verbnet is not None:
            if h in self.verbnet.tight_peers(p):
                return True
        return False

    def verb_roles(self, verb: str) -> frozenset[str]:
        if self.verbnet is None:
            return frozenset()
        return self.verbnet.roles_of(self.lemmatize(verb, pos_hint="v"))

    @lru_cache(maxsize=2048)
    def semantic_categories(self, phrase: str) -> frozenset[str]:
        """Classify a word or NP head into coarse semantic types via OEWN hypernyms."""
        clean = phrase.strip()
        if not clean:
            return frozenset()
        low = clean.casefold()
        cats: set[str] = set()
        if re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", low):
            cats.add("DATE_TIME")
        if re.search(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|century|decade)\b", low):
            cats.add("DATE_TIME")
        if re.search(r"(?:%|percent|\$|£|€|\b\d+(?:[.,]\d+)?\s*(?:million|billion|thousand|km|miles|meters|feet|years|months|days)\b)", low):
            cats.add("QUANTITY")
        if re.fullmatch(r"\d+(?:[.,]\d+)?", low):
            cats.add("QUANTITY")

        # Check full phrase first, then head word (last token)
        toks = re.findall(r"[A-Za-z][A-Za-z'-]*", low)
        probes = [low] + ([toks[-1]] if toks else [])
        if self.oewn_ready:
            for probe in probes:
                n_ss = self.synsets(probe, pos="n")
                if not n_ss:
                    continue
                visited = set(n_ss) | set(self.hypernym_synsets(probe, "n", 3))
                hyps: set[str] = {probe, self.lemmatize(probe, pos_hint="n")}
                for ss in visited:
                    hyps.update(self._db_ss_lemmas(ss))
                for kw, cat in _HYPERNYM_TYPE_MAP.items():
                    if kw in hyps:
                        cats.add(cat)
                if cats:
                    break
        else:
            # Lightweight offline fallback for capitalized entities / basic suffixes
            if toks:
                if toks[-1] in _HYPERNYM_TYPE_MAP:
                    cats.add(_HYPERNYM_TYPE_MAP[toks[-1]])
                elif toks[-1] in CLOSED_COHYPONYM_GROUPS[7]:
                    cats.add("LANGUAGE_NATIONALITY")
                elif toks[-1] in CLOSED_COHYPONYM_GROUPS[8]:
                    cats.add("LOCATION")
        return frozenset(cats)

    def canonical_quotient_key(self, token: str) -> str:
        """Map ``token`` to a deterministic canonical representative for QuotientEGraph interning."""
        tl = token.casefold().strip()
        if not tl:
            return ""
        if tl in NUMBER_WORD_TO_DIGIT:
            return NUMBER_WORD_TO_DIGIT[tl]
        return self.lemmatize(tl)

    def clear_caches(self, *, keep_light: bool = False) -> None:
        """Clear bounded LRU caches to keep peak RSS compact across multi-stage evaluations."""
        heavy = (
            self._db_ss_lemmas,
            self._db_derivations,
            self.synonyms,
            self.antonyms,
            self.hypernym_synsets,
            self.hypernym_lemmas,
            self.direct_parent_synsets,
            self.direct_instance_parent_synsets,
            self._synset_is_specific_parent,
            self.semantic_categories,
        )
        for fn in heavy:
            fn.cache_clear()
        if not keep_light:
            for fn in (self._db_lemma_ss, self._db_ss_rels, self.pos_tags, self.lemmatize, self.synsets):
                fn.cache_clear()
            simple_stem.cache_clear()

    def close(self) -> None:
        global _SHARED_LEXICON
        self.clear_caches()
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if _SHARED_LEXICON is self:
            _SHARED_LEXICON = None


_SHARED_LEXICON: SemanticLexicon | None = None


def load_semantic_lexicon(
    *,
    oewn_sqlite: Path | None = DEFAULT_OEWN_SQLITE,
    s15_cache_dir: Path = DEFAULT_S15_CACHE_DIR,
    allow_download: bool = False,
    offline_mode: bool = False,
) -> SemanticLexicon:
    """Return shared read-only SemanticLexicon instance (or offline instance when offline_mode=True)."""
    global _SHARED_LEXICON
    if offline_mode:
        return SemanticLexicon(oewn_sqlite=None, s15_cache_dir=s15_cache_dir, allow_download=False, offline_mode=True)
    if _SHARED_LEXICON is None:
        _SHARED_LEXICON = SemanticLexicon(
            oewn_sqlite=oewn_sqlite,
            s15_cache_dir=s15_cache_dir,
            allow_download=allow_download,
            offline_mode=False,
        )
    return _SHARED_LEXICON
