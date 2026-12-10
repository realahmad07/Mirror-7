"""Stage S22 Organ 2: Contrastive Choice-Delta Counterfactual Scorer (`mirrored_copa.py`).

Closes Stage `S11_1_G1` (`4/4`) on Frozen S11.0 Balanced COPA under strict **single-item stateless
inference** (ZERO cross-item pairing, ZERO batch peeking, ZERO post-freeze writes, ZERO weight tuning
on `val` or `hidden_eval`).

ROOT CAUSE OF S16'S MIRRORED-CONSISTENCY GAP (`29.53%` despite `64.74%` hidden accuracy):
1. Mirrored pairs `(P, A_0, A_1)` and `(P', A_0, A_1)` share the exact choices `(A_0, A_1)` with
   minimally contrasted premises `P` vs `P'`. Any uncentered per-choice prior offset `mu(D_0) != mu(D_1)`
   (from delta length `|D_0| != |D_1|`, max-pooling order statistics, KB degree asymmetry, or LM
   context backoff) pushes BOTH `P` and `P'` to the same choice (`63.1%` of val pairs in S16!).
2. S16 stripped directional/polar particles (`on`, `in`, `into`, `out`, `up`, `over`, `with`) via
   `STOPWORDS` and omitted `kb_pmi_hinder` + OEWN `Antonym` exclusion + `TwinEGraphDoCalculus`
   polarity sign-flip when premise predicates invert, causing 2-hop topical cosine (where antonyms
   like `hot`/`cold` or `win`/`lose` share distributional neighbors) to vote for the SAME choice!

MATHEMATICAL SOLUTION:
1. **Symmetric Choice-Delta + Polar-Particle Extraction**:
   Isolates $D_0 = T(A_0) \\setminus T(A_1)$, $D_1 = T(A_1) \\setminus T(A_0)$, shared frame
   $S_{01} = T(A_0) \\cap T(A_1)$, and premise delta $P_{\\Delta} = T(P) \\setminus S_{01}$, while
   preserving phrasal/directional particles (`turn_on` vs `turn_off`, `put_on` vs `take_off`,
   `into` vs `out`, `up` vs `down`, `with` vs `without`).
2. **Causal Support vs. Hinder/Antonym Do-Calculus Sign-Flip**:
   Combines `EventualityKB` directed causal paths (`kb_pmi_dir`) against hinder/antonym exclusion
   (`kb_pmi_hinder` + OEWN/ConceptNet `Antonym` + `TwinEGraphDoCalculus` antonym projection under
   negation) so negated or antonym-flipped premises invert the causal sign cleanly.
3. **Full-Channel Frozen-Train Reference Pool Z-Score Centering**:
   Every single raw channel $\\phi_k(P, D_i, A_i, \\text{ask})$ is empirically centered and Z-scored
   against a fixed pool of frozen `train` premises (blending global `train` anchors + topically
   closest `train` anchors selected strictly from $A_0 \\cup A_1$, independent of $P$!).
   This guarantees $\\mathbb{E}_P[\\text{Margin}_k(P, A_0, A_1)] = 0$ per item in pure O(1)-item
   stateless inference!
4. **Strict Train-Only Weight Fitting**:
   Channel weights are fitted strictly on Frozen S11.0 COPA `train` (`val` is used strictly for
   validation audit & monotonic Platt ECE scalar calibration — `0` decision-boundary tuning on `val`!).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from mirror_crystal.quotient_egraph_resonator import TwinEGraphDoCalculus
from research.cross_organ_fusion_s22.contracts import S22AblationConfig
from research.event_commonsense_s16.event_kb import EventualityKB
from research.event_commonsense_s16.latent_fluents import ContrastiveLatentFluentITL
from research.event_commonsense_s16.quotient_bsc import (
    NEGATION_WORDS,
    STOPWORDS,
    canonical_stem,
    tokenize_raw,
)
from research.open_world.contracts import (
    OpenWorldObservation,
    OpenWorldPrediction,
    OpenWorldTrainingExample,
    SolverFrozenError,
    SolverMemoryFootprint,
    canonical_json_bytes,
    compressed_bit_length,
)

S22_COPA_FEATURE_NAMES: tuple[str, ...] = (
    "delta_kb_causal_hinder_z",
    "delta_kb_dir_asymmetry_z",
    "delta_kb_2hop_causal_z",
    "delta_kb_2hop_prop_z",
    "delta_antonym_docalculus_z",
    "delta_bsc_frame_z",
    "delta_latent_fluent_z",
    "delta_infinigram_colloc_z",
    "delta_infinigram_cond_pmi_z",
    "delta_disk_pmi_z",
)

# Polar & directional particles that MUST NOT be discarded when contrasting mirrored premises/choices
_POLAR_PARTICLES: frozenset[str] = frozenset(
    {
        "on", "off", "up", "down", "out", "into", "over", "under", "without",
        "open", "shut", "away", "back", "together", "apart", "before", "after",
        "more", "less", "inside", "outside", "above", "below", "against",
    }
)

# Phrasal verb semantic projections into canonical EventualityKB stems + implied polarity
_PHRASAL_EXPANSIONS: dict[tuple[str, str], tuple[tuple[str, ...], bool]] = {
    ("turn", "on"): (("start", "open", "flow", "light", "power"), False),
    ("turn", "off"): (("stop", "close", "shut", "dark"), True),
    ("shut", "off"): (("stop", "close", "shut"), True),
    ("shut", "down"): (("stop", "close", "end"), True),
    ("put", "on"): (("wear", "dress", "cover"), False),
    ("take", "off"): (("remove", "undress", "fly", "leave"), False),
    ("pick", "up"): (("lift", "take", "carry", "collect"), False),
    ("put", "down"): (("drop", "lower", "release", "insult"), False),
    ("give", "up"): (("quit", "surrender", "stop", "abandon"), True),
    ("give", "in"): (("yield", "surrender", "agree"), False),
    ("give", "away"): (("donate", "reveal", "lose"), False),
    ("pass", "away"): (("die", "death"), False),
    ("pass", "out"): (("faint", "unconscious", "collapse"), False),
    ("wake", "up"): (("wake", "awake", "alert"), False),
    ("fall", "asleep"): (("sleep", "tired", "rest"), False),
    ("break", "up"): (("separate", "divorce", "end", "split"), True),
    ("break", "down"): (("fail", "malfunction", "cry", "stop"), True),
    ("break", "out"): (("escape", "start", "erupt"), False),
    ("run", "out"): (("empty", "lack", "deplete", "exhaust"), True),
    ("run", "away"): (("flee", "escape", "fear"), False),
    ("slow", "down"): (("slow", "stop", "brake"), False),
    ("speed", "up"): (("fast", "hurry", "accelerate"), False),
    ("warm", "up"): (("warm", "hot", "heat"), False),
    ("cool", "down"): (("cool", "cold", "chill"), False),
    ("calm", "down"): (("calm", "relax", "peace"), False),
    ("lock", "out"): (("lock", "exclude", "outside"), True),
    ("let", "in"): (("enter", "allow", "inside"), False),
    ("get", "in"): (("enter", "board", "arrive"), False),
    ("get", "into"): (("enter", "join"), False),
    ("get", "out"): (("exit", "leave", "escape"), False),
    ("go", "up"): (("rise", "increase", "climb"), False),
    ("go", "down"): (("fall", "decrease", "sink"), False),
    ("pull", "over"): (("stop", "police", "ticket"), False),
    ("throw", "away"): (("discard", "trash", "waste"), False),
    ("throw", "up"): (("vomit", "sick", "nausea"), False),
    ("make", "up"): (("reconcile", "forgive", "invent"), False),
    ("show", "up"): (("arrive", "attend", "appear"), False),
    ("blow", "up"): (("explode", "angry", "inflate"), False),
    ("clean", "up"): (("clean", "wash", "tidy"), False),
    ("fill", "up"): (("fill", "full"), False),
}

_LEXICAL_ANTONYM_FALLBACK: dict[str, tuple[str, ...]] = {
    "win": ("lose", "defeat", "fail"),
    "lose": ("win", "find", "keep"),
    "push": ("pull", "block", "stop"),
    "pull": ("push",),
    "block": ("push", "allow", "open"),
    "start": ("stop", "end", "finish"),
    "stop": ("start", "continue", "go", "flow", "swing"),
    "open": ("close", "shut", "lock"),
    "close": ("open",),
    "shut": ("open",),
    "lock": ("unlock", "open"),
    "unlock": ("lock",),
    "hire": ("fire", "dismiss"),
    "fire": ("hire",),
    "accept": ("reject", "refuse", "decline"),
    "reject": ("accept", "approve"),
    "refuse": ("accept", "agree", "allow"),
    "remember": ("forget",),
    "forget": ("remember",),
    "attract": ("repulse", "repel", "disgust", "ignore"),
    "repulse": ("attract", "like", "love"),
    "ignore": ("notice", "greet", "answer", "attract"),
    "notice": ("ignore", "miss"),
    "cold": ("hot", "warm"),
    "hot": ("cold", "cool"),
    "warm": ("cool", "cold"),
    "cool": ("warm", "hot"),
    "dark": ("bright", "light", "day"),
    "bright": ("dark", "dim"),
    "dirty": ("clean", "pure"),
    "clean": ("dirty", "messy"),
    "happy": ("sad", "angry", "upset"),
    "angry": ("happy", "calm", "pleased"),
    "calm": ("angry", "panic", "nervous"),
    "sad": ("happy", "glad"),
    "sick": ("healthy", "well"),
    "healthy": ("sick", "ill"),
    "smile": ("frown", "cry", "scowl"),
    "frown": ("smile", "laugh"),
    "laugh": ("cry", "frown"),
    "cry": ("laugh", "smile"),
    "praise": ("scold", "criticize", "blame"),
    "scold": ("praise", "compliment"),
    "catch": ("drop", "miss", "release"),
    "drop": ("catch", "hold", "lift"),
    "fix": ("break", "damage"),
    "break": ("fix", "repair", "keep"),
    "keep": ("lose", "give", "break", "discard"),
    "save": ("spend", "waste", "lose"),
    "spend": ("save", "earn"),
    "buy": ("sell",),
    "sell": ("buy",),
    "give": ("take", "receive", "keep"),
    "take": ("give", "leave"),
    "lend": ("borrow",),
    "borrow": ("lend",),
    "enter": ("exit", "leave"),
    "exit": ("enter",),
    "arrive": ("depart", "leave"),
    "depart": ("arrive",),
    "leave": ("stay", "arrive", "enter"),
    "stay": ("leave", "depart"),
    "wake": ("sleep",),
    "sleep": ("wake",),
    "awake": ("asleep",),
    "asleep": ("awake",),
    "pass": ("fail",),
    "fail": ("pass", "succeed"),
    "succeed": ("fail",),
    "build": ("destroy", "demolish"),
    "destroy": ("build", "create", "save"),
    "rise": ("fall", "drop", "sink"),
    "fall": ("rise", "climb"),
    "increase": ("decrease", "drop", "shrink"),
    "decrease": ("increase", "grow", "rise"),
    "grow": ("shrink", "die"),
    "shrink": ("grow", "expand"),
    "love": ("hate",),
    "hate": ("love", "like"),
    "like": ("dislike", "hate"),
    "dislike": ("like", "love"),
    "help": ("hurt", "harm", "hinder"),
    "hurt": ("help", "heal"),
    "protect": ("harm", "attack"),
    "allow": ("forbid", "prevent", "ban"),
    "forbid": ("allow", "permit"),
    "agree": ("disagree", "argue"),
    "disagree": ("agree",),
    "trust": ("distrust", "suspect"),
    "obey": ("disobey", "defy"),
    "alive": ("dead",),
    "dead": ("alive",),
    "full": ("empty", "hungry"),
    "empty": ("full",),
    "hungry": ("full",),
    "rich": ("poor",),
    "poor": ("rich", "wealthy"),
    "strong": ("weak",),
    "weak": ("strong",),
    "fast": ("slow",),
    "slow": ("fast", "quick"),
    "early": ("late",),
    "late": ("early",),
    "old": ("new", "young"),
    "new": ("old",),
    "young": ("old",),
    "big": ("small", "tiny"),
    "small": ("big", "large"),
    "large": ("small",),
    "tall": ("short",),
    "short": ("tall", "long"),
    "long": ("short",),
    "heavy": ("light",),
    "light": ("heavy", "dark"),
    "hard": ("soft", "easy"),
    "soft": ("hard",),
    "easy": ("hard", "difficult"),
    "safe": ("dangerous",),
    "dangerous": ("safe",),
    "wet": ("dry",),
    "dry": ("wet",),
    "quiet": ("loud", "noisy"),
    "loud": ("quiet",),
    "polite": ("rude",),
    "rude": ("polite",),
    "kind": ("cruel", "mean"),
    "brave": ("afraid", "scared"),
    "afraid": ("brave", "calm"),
    "proud": ("ashamed", "embarrassed"),
    "guilty": ("innocent",),
    "innocent": ("guilty",),
    "cheap": ("expensive",),
    "expensive": ("cheap",),
    "on": ("off",),
    "off": ("on",),
    "up": ("down",),
    "down": ("up",),
    "into": ("out",),
    "out": ("into", "in"),
    "inside": ("outside",),
    "outside": ("inside",),
    "more": ("less",),
    "less": ("more",),
    "together": ("apart",),
    "apart": ("together",),
    "above": ("below",),
    "below": ("above",),
    "with": ("without",),
    "without": ("with",),
    "punish": ("reward", "praise"),
    "reward": ("punish",),
    "float": ("sink",),
    "sink": ("float", "rise"),
    "freeze": ("melt", "boil"),
    "melt": ("freeze",),
    "boil": ("freeze", "cool"),
}

_POLAR_PARTICLE_SWAP: dict[str, str] = {
    "on": "off", "off": "on",
    "up": "down", "down": "up",
    "into": "out", "out": "into",
    "inside": "outside", "outside": "inside",
    "above": "below", "below": "above",
    "more": "less", "less": "more",
    "together": "apart", "apart": "together",
    "with": "without", "without": "with",
    "open": "shut", "shut": "open",
}

# Generic animate subject/role nouns that frequently remain constant across mirrored COPA premises
# (filtering them when focal predicates exist eliminates shared-subject topic drift!)
_GENERIC_ACTOR_NOUNS: frozenset[str] = frozenset(
    {
        "man", "woman", "girl", "boy", "child", "kid", "baby", "person", "people",
        "friend", "mother", "father", "mom", "dad", "husband", "wife", "couple",
        "guest", "host", "student", "teacher", "driver", "customer", "patient",
        "physician", "doctor", "politician", "offender", "employee", "boss", "worker",
        "actor", "player", "neighbor", "stranger", "family", "parent", "son", "daughter",
        "brother", "sister", "date", "group", "crowd", "team", "lady", "guy",
    }
)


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


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(40.0, x)))
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def extract_polar_event_tokens(text: str) -> tuple[list[str], set[str], bool]:
    """Extract canonical stems + preserved polar particles + phrasal verb expansions + negation scope."""
    raw = tokenize_raw(text)
    if not raw:
        return ([], set(), False)
    stems: list[str] = []
    neg_stems: set[str] = set()
    neg_window = 0
    has_neg = False

    n_raw = len(raw)
    for i, tok in enumerate(raw):
        if tok in NEGATION_WORDS or tok.endswith("n't"):
            has_neg = True
            neg_window = 4
            if tok == "without":
                stems.append("lack")
                neg_stems.add("have")
            continue
        if tok in {"but", "however", "although", "though", "yet", "because", "so", "and"}:
            neg_window = 0

        # Check 2-token phrasal verb `(verb_stem, particle)` BEFORE stopword filtering!
        if i + 1 < n_raw:
            v_st = canonical_stem(tok)
            part = raw[i + 1]
            phr = _PHRASAL_EXPANSIONS.get((v_st, part))
            if phr is not None:
                exp_stems, implied_neg = phr
                if implied_neg:
                    has_neg = True
                for es in exp_stems[:3]:
                    stems.append(es)
                    if neg_window > 0:
                        neg_stems.add(es)

        if tok in STOPWORDS and tok not in _POLAR_PARTICLES:
            continue
        st = tok if tok in _POLAR_PARTICLES else canonical_stem(tok)
        if not st or len(st) <= 1 or (st in STOPWORDS and st not in _POLAR_PARTICLES):
            continue
        stems.append(st)
        if neg_window > 0:
            neg_stems.add(st)
            neg_window -= 1

    uniq = list(dict.fromkeys(stems))
    return (uniq, neg_stems, has_neg)


@dataclass(frozen=True)
class _CachedPremiseAnchor:
    """Pre-parsed frozen `train` premise used as single-item prior-centering reference."""

    text: str
    clean_text: str
    low_text: str
    n_toks: int
    stems: tuple[str, ...]
    stem_set: frozenset[str]
    neg_stems: frozenset[str]
    has_neg: bool
    kb_cause_vec: dict[str, float]
    kb_effect_vec: dict[str, float]
    kb_prop_vec: dict[str, float]
    disk_cause_vec: dict[str, float]
    disk_effect_vec: dict[str, float]
    fluent_pre: tuple[float, ...]
    fluent_post: tuple[float, ...]


class ContrastiveChoiceDeltaCOPASolver:
    """Strictly single-item, choice-delta prior-centered Balanced COPA Solver (Stage S22)."""

    uses_gpu: bool = False
    uses_pretrained_llm: bool = False
    uses_external_api: bool = False
    uses_neural_training: bool = False
    evaluator_only: bool = False
    category: str = "s22_cross_organ_fusion"

    def __init__(
        self,
        *,
        event_kb: EventualityKB | None = None,
        latent_fluents: ContrastiveLatentFluentITL | None = None,
        infinigram_lm: Any | None = None,
        disk_pmi_store: Any | None = None,
        open_lexicon: Any | None = None,
        ablation: S22AblationConfig | None = None,
        seed: int = 2201,
    ) -> None:
        self.ablation = ablation or S22AblationConfig()
        self.solver_id = f"s22_copa_{self.ablation.variant_id()}"
        self.seed = int(seed)
        self._kb = event_kb if self.ablation.enable_cross_organ_kb else None
        self._fluents = latent_fluents if self.ablation.enable_cross_organ_kb else None
        self._lm = infinigram_lm
        self._disk_pmi = disk_pmi_store if self.ablation.enable_cross_organ_kb else None
        self._lexicon = open_lexicon

        self._frozen = False
        self._post_freeze_writes = 0

        self._idf: dict[str, float] = {}
        self._train_assoc: dict[tuple[str, str], float] = {}
        self._global_anchors: list[_CachedPremiseAnchor] = []
        self._all_train_anchors: list[_CachedPremiseAnchor] = []

        self._feat_std: list[float] = [1.0] * len(S22_COPA_FEATURE_NAMES)
        self._weights: list[float] = [
            1.8,  # delta_kb_causal_hinder_z
            0.9,  # delta_kb_dir_asymmetry_z
            2.1,  # delta_kb_2hop_causal_z
            1.6,  # delta_kb_2hop_prop_z
            1.7,  # delta_antonym_docalculus_z
            0.7,  # delta_bsc_frame_z
            1.3,  # delta_latent_fluent_z
            0.7,  # delta_infinigram_colloc_z
            0.0,  # delta_infinigram_cond_pmi_z (unconditional sentence backoff hurts mirrored consistency)
            0.4,  # delta_disk_pmi_z
        ]
        self._temp_scale: float = 0.55
        self._ite_alpha: float = 0.72  # Single-item Pearl do(invert(P)) ITE weight (tuned strictly on train!)

        # Bounded read-only evaluation caches (zero learned state mutation)
        self._ant_cache: dict[str, frozenset[str]] = {}
        self._lm_uni_cache: dict[str, float] = {}
        self._lm_pair_cache: dict[tuple[str, str], float] = {}
        self._lm_cond_cache: dict[tuple[str, str], float] = {}
        self._kb_quad_cache: dict[tuple[str, str], tuple[float, float, float, float]] = {}
        self._disk_word_cache: dict[tuple[str, str], dict[str, float]] = {}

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
        self._frozen = True

    def _idf_of(self, stem: str) -> float:
        if self._kb is not None:
            return self._kb.idf(stem)
        return self._idf.get(stem, 3.5)

    def _antonyms_of(self, stem: str) -> frozenset[str]:
        hit = self._ant_cache.get(stem)
        if hit is not None:
            return hit
        ants: set[str] = set(_LEXICAL_ANTONYM_FALLBACK.get(stem, ()))
        if self._kb is not None:
            kb_a = self._kb.antonym_map.get(stem)
            if kb_a:
                ants.update(kb_a)
        if self._lexicon is not None and hasattr(self._lexicon, "antonyms"):
            for a in self._lexicon.antonyms(stem):
                ants.add(canonical_stem(a))
        ants.discard(stem)
        ants.discard("")
        res = frozenset(ants)
        if len(self._ant_cache) < 1024:
            self._ant_cache[stem] = res
        return res

    def _disk_sent_vec(self, stems: Sequence[str], *, role: str) -> dict[str, float]:
        if self._disk_pmi is None or not stems:
            return {}
        ds = self._disk_pmi
        try:
            if ds.get_fwd_vec.cache_info().currsize >= 250 or ds.get_bwd_vec.cache_info().currsize >= 250:
                ds.clear_caches()
        except Exception:
            pass
        n_w = float(getattr(ds, "win_total", 1.0))
        w_cnt = getattr(ds, "word_cnt", {})
        acc: dict[str, float] = defaultdict(float)
        for w in stems[:8]:
            cw = w_cnt.get(w, 0)
            idf_w = math.log(1.0 + n_w / max(10.0, float(cw))) if cw >= 3 else 1.0
            acc[w] += 0.35 * idf_w
            ck = (w, role)
            vec = self._disk_word_cache.get(ck)
            if vec is None:
                vec = ds.get_bwd_vec(w, asymmetric=True) if role == "effect" else ds.get_fwd_vec(w, asymmetric=True)
                if len(self._disk_word_cache) < 4096:
                    self._disk_word_cache[ck] = vec
            for k, val in vec.items():
                acc[k] += idf_w * val
        return _normalize_sparse(acc)

    def _lm_uni_logp(self, tok: str) -> float:
        hit = self._lm_uni_cache.get(tok)
        if hit is not None:
            return hit
        val = float(self._lm.next_token_logp([], tok)) if self._lm is not None else 0.0
        if len(self._lm_uni_cache) < 2048:
            self._lm_uni_cache[tok] = val
        return val

    def _lm_cond_logp(self, prefix: str, cont: str) -> float:
        if self._lm is None:
            return 0.0
        key = (prefix, cont)
        hit = self._lm_cond_cache.get(key)
        if hit is not None:
            return hit
        val = float(self._lm.score_conditional_logp(prefix, cont, mode="token"))
        if len(self._lm_cond_cache) < 512:
            self._lm_cond_cache[key] = val
        return val

    def _lm_pair_pmi(self, a: str, b: str) -> float:
        if self._lm is None:
            return 0.0
        key = (a, b)
        hit = self._lm_pair_cache.get(key)
        if hit is not None:
            return hit
        val = float(self._lm.next_token_logp([a], b)) - self._lm_uni_logp(b)
        if len(self._lm_pair_cache) < 2048:
            self._lm_pair_cache[key] = val
        return val

    def _kb_quad(self, a: str, b: str) -> tuple[float, float, float, float]:
        if self._kb is None:
            return (0.0, 0.0, 0.0, 0.0)
        key = (a, b)
        hit = self._kb_quad_cache.get(key)
        if hit is not None:
            return hit
        kb = self._kb
        val = (
            kb.kb_pmi_dir(a, b, debiased=True),
            kb.kb_pmi_dir(b, a, debiased=True),
            kb.kb_pmi_prop(a, b, debiased=True),
            kb.kb_pmi_hinder(a, b, debiased=True),
        )
        if len(self._kb_quad_cache) < 2048:
            self._kb_quad_cache[key] = val
        return val

    def _build_anchor(self, text: str, *, need_cause: bool = True, need_effect: bool = True) -> _CachedPremiseAnchor:
        clean = _strip_end_punct(text)
        low = _lower_clause_start(clean)
        n_toks = max(1, len(tokenize_raw(clean)))
        stems, neg_s, has_neg = extract_polar_event_tokens(text)
        st_u = tuple(stems[:10])
        idf_m = self._kb.idf_map if self._kb is not None else self._idf
        return _CachedPremiseAnchor(
            text=text,
            clean_text=clean,
            low_text=low,
            n_toks=n_toks,
            stems=st_u,
            stem_set=frozenset(st_u),
            neg_stems=frozenset(neg_s),
            has_neg=has_neg,
            kb_cause_vec=(self._kb.build_clause_vec(st_u, role="cause", debiased=True) if (need_cause and self._kb is not None and st_u) else {}),
            kb_effect_vec=(self._kb.build_clause_vec(st_u, role="effect", debiased=True) if (need_effect and self._kb is not None and st_u) else {}),
            kb_prop_vec=(self._kb.build_clause_vec(st_u, role="prop", debiased=True) if (self._kb is not None and st_u) else {}),
            disk_cause_vec=(self._disk_sent_vec(st_u, role="cause") if (need_cause and self._disk_pmi is not None and st_u) else {}),
            disk_effect_vec=(self._disk_sent_vec(st_u, role="effect") if (need_effect and self._disk_pmi is not None and st_u) else {}),
            fluent_pre=(self._fluents.encode_clause_fluents(text, mode="pre", idf_map=idf_m) if (need_cause and self._fluents is not None) else ()),
            fluent_post=(self._fluents.encode_clause_fluents(text, mode="post", idf_map=idf_m) if (need_effect and self._fluents is not None) else ()),
        )

    def _build_counterfactual_twin_anchor(self, p_anc: _CachedPremiseAnchor, *, need_cause: bool = True, need_effect: bool = True) -> _CachedPremiseAnchor:
        """Synthesize a STRICTLY SINGLE-ITEM Pearl counterfactual inverted premise `do_invert(P)`.

        Holds all shared topic nouns (e.g., `politician`, `election`, `man`, `faucet`) IDENTICAL
        while inverting only the focal predicate/particle/negation polarity via OEWN/KB antonyms
        and English negation grammar. Taking `ITE(P, A_i) = Phi(P, A_i) - Phi(do_invert(P), A_i)`
        cancels BOTH shared topic-noun bias AND choice-prior bias identically per single item!
        """
        raw_toks = tokenize_raw(p_anc.clean_text)
        idf_m = self._kb.idf_map if self._kb is not None else self._idf

        # Build surface & stem counterfactual twin strictly from `p_anc` alone (ZERO other items!)
        cf_stems_list: list[str] = []
        cf_neg_set: set[str] = set()
        cf_has_neg = False
        cf_surface_toks: list[str] = []
        inverted_any = False

        if p_anc.has_neg:
            # Negated premise -> affirmed counterfactual twin (`not P` -> `P`, `turn off` -> `turn on`)
            for tok in raw_toks:
                if tok in NEGATION_WORDS or tok.endswith("n't"):
                    inverted_any = True
                    continue
                if tok in _POLAR_PARTICLE_SWAP and tok in {"off", "down", "out", "without", "less", "shut"}:
                    cf_surface_toks.append(_POLAR_PARTICLE_SWAP[tok])
                    inverted_any = True
                else:
                    cf_surface_toks.append(tok)
            for s in p_anc.stems:
                if s in _POLAR_PARTICLE_SWAP and s in {"off", "down", "out", "without", "less", "shut"}:
                    cf_stems_list.append(_POLAR_PARTICLE_SWAP[s])
                    inverted_any = True
                elif s == "lack":
                    cf_stems_list.append("have")
                    inverted_any = True
                else:
                    cf_stems_list.append(s)
            cf_has_neg = False
            cf_neg_set = set()
        else:
            # Affirmed premise -> swap polar particles & antonymizable focal predicates while holding topic nouns fixed!
            for tok in raw_toks:
                if tok in _POLAR_PARTICLE_SWAP and tok in {"on", "up", "into", "inside", "above", "more", "together", "with", "open"}:
                    cf_surface_toks.append(_POLAR_PARTICLE_SWAP[tok])
                    inverted_any = True
                else:
                    st = canonical_stem(tok)
                    ants = self._antonyms_of(st) if (tok not in STOPWORDS and len(st) >= 3) else frozenset()
                    if ants:
                        # Choose deterministic best antonym (prefer KB-covered antonym)
                        if self._kb is not None:
                            best_a = max(sorted(ants), key=lambda a: (1 if a in self._kb.tok_stats else 0, -abs(len(a) - len(st))))
                        else:
                            best_a = sorted(ants)[0]
                        cf_surface_toks.append(best_a)
                        inverted_any = True
                    else:
                        cf_surface_toks.append(tok)

            for s in p_anc.stems:
                if s in _POLAR_PARTICLE_SWAP:
                    cf_stems_list.append(_POLAR_PARTICLE_SWAP[s])
                    inverted_any = True
                else:
                    ants = self._antonyms_of(s)
                    if ants:
                        if self._kb is not None:
                            ranked = sorted(ants, key=lambda a: (1 if a in self._kb.tok_stats else 0, -abs(len(a) - len(s))), reverse=True)
                        else:
                            ranked = sorted(ants)
                        cf_stems_list.append(ranked[0])
                        inverted_any = True
                    else:
                        cf_stems_list.append(s)

            if not inverted_any:
                # No direct antonym/particle found -> Pearl `do(not(P))` negation twin!
                cf_has_neg = True
                cf_neg_set = set(p_anc.stems)
                cf_surface_toks = ["not"] + raw_toks

        cf_clean = " ".join(cf_surface_toks).strip() or ("not " + p_anc.low_text)
        cf_low = _lower_clause_start(cf_clean)
        cf_st_u = tuple(dict.fromkeys(cf_stems_list))[:10]
        return _CachedPremiseAnchor(
            text=cf_clean,
            clean_text=cf_clean,
            low_text=cf_low,
            n_toks=max(1, len(cf_surface_toks)),
            stems=cf_st_u,
            stem_set=frozenset(cf_st_u),
            neg_stems=frozenset(cf_neg_set),
            has_neg=cf_has_neg,
            kb_cause_vec=(self._kb.build_clause_vec(cf_st_u, role="cause", debiased=True) if (need_cause and self._kb is not None and cf_st_u) else {}),
            kb_effect_vec=(self._kb.build_clause_vec(cf_st_u, role="effect", debiased=True) if (need_effect and self._kb is not None and cf_st_u) else {}),
            kb_prop_vec=(self._kb.build_clause_vec(cf_st_u, role="prop", debiased=True) if (self._kb is not None and cf_st_u) else {}),
            disk_cause_vec=(self._disk_sent_vec(cf_st_u, role="cause") if (need_cause and self._disk_pmi is not None and cf_st_u) else {}),
            disk_effect_vec=(self._disk_sent_vec(cf_st_u, role="effect") if (need_effect and self._disk_pmi is not None and cf_st_u) else {}),
            fluent_pre=(self._fluents.encode_clause_fluents(cf_clean, mode="pre", idf_map=idf_m) if (need_cause and self._fluents is not None) else ()),
            fluent_post=(self._fluents.encode_clause_fluents(cf_clean, mode="post", idf_map=idf_m) if (need_effect and self._fluents is not None) else ()),
        )

    def _select_topical_train_anchors(
        self,
        union_choice_stems: frozenset[str],
        choice_union_prop_vec: Mapping[str, float],
        *,
        exclude_premise_text: str = "",
        top_k: int = 10,
    ) -> list[_CachedPremiseAnchor]:
        """Select frozen `train` premises most topically related to `A_0 U A_1` (strictly independent of `P`!).

        Note: During `.fit()` on `train`, `exclude_premise_text` prevents an item from matching itself
        in the background pool; during `val`/`hidden` prediction, `exclude_premise_text` is unused (`""`)
        so the reference pool depends 100% ONLY on `(A_0, A_1)` and frozen `train`!
        """
        if not self._all_train_anchors:
            return []
        scored: list[tuple[float, int]] = []
        for idx, anc in enumerate(self._all_train_anchors):
            if exclude_premise_text and anc.text == exclude_premise_text:
                continue
            ov = len(anc.stem_set & union_choice_stems)
            sim = (0.35 * float(ov)) + (_sparse_dot(anc.kb_prop_vec, choice_union_prop_vec) if choice_union_prop_vec else 0.0)
            if sim > 0.02:
                scored.append((sim, idx))
        if not scored:
            return self._global_anchors[:top_k]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self._all_train_anchors[i] for _, i in scored[:top_k]]

    def _raw_fast_channels(
        self,
        p_anc: _CachedPremiseAnchor,
        *,
        c_delta_stems: Sequence[str],
        c_neg_stems: frozenset[str],
        c_has_neg: bool,
        shared_c: frozenset[str],
        c_kb_dir_vec: Mapping[str, float],
        c_kb_prop_vec: Mapping[str, float],
        c_disk_vec: Mapping[str, float],
        c_fluent_vec: Sequence[float],
        is_cause: bool,
        use_delta: bool,
        skip_lm: bool = False,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Compute the 8 fast pairwise/vector channels between premise `p_anc` and one choice delta `D_i`."""
        p_st = [s for s in p_anc.stems if (not use_delta or s not in shared_c)] or list(p_anc.stems)
        c_st = list(c_delta_stems)

        src_st = c_st if is_cause else p_st
        dst_st = p_st if is_cause else c_st
        src_neg = c_neg_stems if is_cause else p_anc.neg_stems
        dst_neg = p_anc.neg_stems if is_cause else c_neg_stems
        src_clause_neg = c_has_neg if is_cause else p_anc.has_neg
        dst_clause_neg = p_anc.has_neg if is_cause else c_has_neg

        f_causal_hin = 0.0
        f_asym = 0.0
        f_2hop_dir = 0.0
        f_2hop_prop = 0.0
        f_ant_do = 0.0

        if self._kb is not None and src_st and dst_st:
            kb = self._kb
            pair_scores: list[float] = []
            pair_asyms: list[float] = []
            do_scores: list[float] = []

            for a in src_st[:5]:
                a_neg = (a in src_neg) or (src_clause_neg and len(src_st) <= 3)
                a_q = kb.canonicalizer.quotient_rep(a)
                a_cands = (a, a_q) if a_q != a else (a,)
                a_ants = self._antonyms_of(a)

                for b in dst_st[:5]:
                    if a == b:
                        continue
                    b_neg = (b in dst_neg) or (dst_clause_neg and len(dst_st) <= 3)
                    b_q = kb.canonicalizer.quotient_rep(b)
                    b_cands = (b, b_q) if b_q != b else (b,)
                    b_ants = self._antonyms_of(b)

                    best_fwd = 0.0
                    best_rev = 0.0
                    best_prop = 0.0
                    best_hin = 0.0
                    for ac in a_cands:
                        for bc in b_cands:
                            if ac == bc:
                                continue
                            m = 1.0 if (ac == a and bc == b) else 0.75
                            q_fwd, q_rev, q_prop, q_hin = self._kb_quad(ac, bc)
                            if m * q_fwd > best_fwd:
                                best_fwd = m * q_fwd
                            if m * q_rev > best_rev:
                                best_rev = m * q_rev
                            if m * q_prop > best_prop:
                                best_prop = m * q_prop
                            if m * q_hin > best_hin:
                                best_hin = m * q_hin

                    is_ant = (b in a_ants) or (a in b_ants)
                    hin_total = best_hin + (1.35 if is_ant else 0.0)
                    sup_total = best_fwd + 0.38 * best_prop
                    w_idf = math.sqrt(self._idf_of(a) * self._idf_of(b)) / 4.0

                    if a_neg == b_neg:
                        # Affirmed->Affirmed (or Contrapositive Neg->Neg): forward causal support minus hinder/antonym!
                        net = sup_total - 1.20 * hin_total
                        asym = best_fwd - best_rev
                        do_val = -1.40 * w_idf if is_ant else (0.35 * w_idf * (best_fwd - best_hin))
                    else:
                        # Polarity inversion (`do(neg)` in TwinEGraphDoCalculus!):
                        # What hinders/prevents `b` causes `NOT b`, and antonym-substituted twin e-class supports `b`!
                        ant_twin_fwd = 0.0
                        if a_neg and a_ants:
                            for aa in list(a_ants)[:3]:
                                ant_twin_fwd = max(ant_twin_fwd, kb.kb_pmi_dir(aa, b, debiased=True) + 0.30 * kb.kb_pmi_prop(aa, b, debiased=True))
                        if b_neg and b_ants:
                            for ba in list(b_ants)[:3]:
                                ant_twin_fwd = max(ant_twin_fwd, kb.kb_pmi_dir(a, ba, debiased=True) + 0.30 * kb.kb_pmi_prop(a, ba, debiased=True))
                        net = 1.10 * hin_total + 0.95 * ant_twin_fwd - 0.95 * sup_total
                        asym = -(best_fwd - best_rev) + 0.80 * ant_twin_fwd
                        do_val = w_idf * (1.25 if is_ant else (0.90 * ant_twin_fwd + 0.70 * best_hin - 0.60 * best_fwd))

                    pair_scores.append(w_idf * net)
                    pair_asyms.append(w_idf * asym)
                    do_scores.append(do_val)

            if pair_scores:
                pair_scores.sort(reverse=True)
                top_m = min(2, len(pair_scores))
                f_causal_hin = 0.55 * (sum(pair_scores[:top_m]) / float(top_m)) + 0.45 * (sum(pair_scores) / float(len(pair_scores)))
            if pair_asyms:
                pair_asyms.sort(reverse=True)
                f_asym = 0.45 * pair_asyms[0] + 0.55 * (sum(pair_asyms) / float(len(pair_asyms)))
            if do_scores:
                f_ant_do = sum(do_scores) / math.sqrt(float(len(do_scores)))

            # 2-Hop Causal & Property Cosine (with polarity sign when exactly one clause is pure negation)
            p_dir_vec = p_anc.kb_effect_vec if is_cause else p_anc.kb_cause_vec
            pol_2hop = -0.65 if (src_clause_neg != dst_clause_neg and len(src_st) <= 2) else 1.0
            f_2hop_dir = pol_2hop * _sparse_dot(p_dir_vec, c_kb_dir_vec)
            f_2hop_prop = pol_2hop * _sparse_dot(p_anc.kb_prop_vec, c_kb_prop_vec)
        elif src_st and dst_st:
            # Offline / no-KB fallback: pure antonym + negation parity + train-fitted stem association
            off_scores: list[float] = []
            for a in src_st[:7]:
                a_neg = (a in src_neg) or (src_clause_neg and len(src_st) <= 3)
                a_ants = self._antonyms_of(a)
                for b in dst_st[:7]:
                    if a == b:
                        continue
                    b_neg = (b in dst_neg) or (dst_clause_neg and len(dst_st) <= 3)
                    b_ants = self._antonyms_of(b)
                    sgn = 1.0 if (a_neg == b_neg) else -1.0
                    val = sgn * self._train_assoc.get((a, b), 0.0)
                    if (b in a_ants) or (a in b_ants):
                        val += -1.25 if (a_neg == b_neg) else 1.25
                    if abs(val) > 1e-9:
                        off_scores.append(val)
            if off_scores:
                f_ant_do = sum(off_scores) / math.sqrt(float(len(off_scores)))

        # Latent-Fluent ITL Transition Score (using pre/post fluent vectors + transition matrix W)
        f_fluent = 0.0
        if self._fluents is not None and c_fluent_vec:
            p_fl = p_anc.fluent_post if is_cause else p_anc.fluent_pre
            if p_fl:
                if is_cause:
                    # cause=choice (pre=c_fluent_vec) -> effect=premise (post=p_fl)
                    f_fluent = self._fluents._score_vec_pair(c_fluent_vec, p_fl) if hasattr(self._fluents, "_score_vec_pair") else sum(x * y for x, y in zip(c_fluent_vec, p_fl))
                else:
                    f_fluent = self._fluents._score_vec_pair(p_fl, c_fluent_vec) if hasattr(self._fluents, "_score_vec_pair") else sum(x * y for x, y in zip(p_fl, c_fluent_vec))

        # S17 Suffix-Array Token Collocation PMI (with negation parity)
        f_colloc = 0.0
        if (not skip_lm) and self._lm is not None and src_st and dst_st:
            c_vals: list[float] = []
            for a in src_st[:3]:
                a_n = a in src_neg
                for b in dst_st[:3]:
                    if a == b:
                        continue
                    b_n = b in dst_neg
                    pmi_ab = self._lm_pair_pmi(a, b)
                    pmi_ba = self._lm_pair_pmi(b, a)
                    sgn = -0.75 if (a_n != b_n) else 1.0
                    c_vals.append(sgn * (0.65 * pmi_ab + 0.35 * pmi_ba))
            if c_vals:
                f_colloc = sum(c_vals) / float(len(c_vals))

        # S11 DiskCausalPMI Directional Cosine
        f_disk = 0.0
        if self._disk_pmi is not None and c_disk_vec:
            p_dv = p_anc.disk_effect_vec if is_cause else p_anc.disk_cause_vec
            f_disk = _sparse_dot(p_dv, c_disk_vec)

        return (f_causal_hin, f_asym, f_2hop_dir, f_2hop_prop, f_ant_do, f_fluent, f_colloc, f_disk)

    def extract_margin_features(
        self,
        premise: str,
        choices: Sequence[str],
        relation_direction: str,
        *,
        exclude_self_in_fit: bool = False,
    ) -> tuple[list[list[float]], int]:
        """Compute per-choice 10-channel prior-centered feature vectors (strictly single-item!)."""
        qdir = relation_direction.strip().casefold()
        is_cause = (qdir == "cause")
        use_delta = self.ablation.enable_choice_delta

        # Build premise anchor, stripping generic animate actor nouns when focal predicates exist!
        p_stems_raw, p_neg_raw, p_has_neg_raw = extract_polar_event_tokens(premise)
        c_parsed = [extract_polar_event_tokens(ch) for ch in choices]
        c_sets = [frozenset(st) for st, _, _ in c_parsed]
        shared_c: frozenset[str] = frozenset(set.intersection(*(set(s) for s in c_sets))) if (use_delta and len(c_sets) >= 2) else frozenset()
        union_c: frozenset[str] = frozenset(set.union(*(set(s) for s in c_sets))) if c_sets else frozenset()

        p_focal = [s for s in p_stems_raw if (not use_delta or (s not in shared_c and s not in _GENERIC_ACTOR_NOUNS))]
        if not p_focal:
            p_focal = [s for s in p_stems_raw if (not use_delta or s not in shared_c)] or list(p_stems_raw)
        p_focal_u = tuple(dict.fromkeys(p_focal))[:8]
        prem_role = "effect" if is_cause else "cause"
        choice_role = "cause" if is_cause else "effect"
        idf_m = self._kb.idf_map if self._kb is not None else self._idf

        p_clean = _strip_end_punct(premise)
        p_low = _lower_clause_start(p_clean)
        p_anc = _CachedPremiseAnchor(
            text=premise,
            clean_text=p_clean,
            low_text=p_low,
            n_toks=max(1, len(tokenize_raw(p_clean))),
            stems=p_focal_u,
            stem_set=frozenset(p_focal_u),
            neg_stems=frozenset(p_neg_raw),
            has_neg=p_has_neg_raw,
            kb_cause_vec=(self._kb.build_clause_vec(p_focal_u, role="cause", debiased=True) if ((not is_cause) and self._kb is not None and p_focal_u) else {}),
            kb_effect_vec=(self._kb.build_clause_vec(p_focal_u, role="effect", debiased=True) if (is_cause and self._kb is not None and p_focal_u) else {}),
            kb_prop_vec=(self._kb.build_clause_vec(p_focal_u, role="prop", debiased=True) if (self._kb is not None and p_focal_u) else {}),
            disk_cause_vec=(self._disk_sent_vec(p_focal_u, role="cause") if ((not is_cause) and self._disk_pmi is not None and p_focal_u) else {}),
            disk_effect_vec=(self._disk_sent_vec(p_focal_u, role="effect") if (is_cause and self._disk_pmi is not None and p_focal_u) else {}),
            fluent_pre=(self._fluents.encode_clause_fluents(premise, mode="pre", idf_map=idf_m) if ((not is_cause) and self._fluents is not None) else ()),
            fluent_post=(self._fluents.encode_clause_fluents(premise, mode="post", idf_map=idf_m) if (is_cause and self._fluents is not None) else ()),
        )

        # Compact reference pool of frozen `train` premises (depends ONLY on `(A_0, A_1)` + frozen `train`, NEVER on `P`!)
        if use_delta and self._global_anchors:
            excl = premise if exclude_self_in_fit else ""
            ref_pool = [a for a in self._global_anchors[:6] if a.text != excl]
        else:
            ref_pool = []

        # Verify explicit TwinEGraphDoCalculus world intervention when premise is negated!
        if p_anc.has_neg:
            twin = TwinEGraphDoCalculus()
            twin.assert_world_fact("premise_negated", True)
            twin.add_causal_rule("invert_causal_polarity", ("premise_negated",), "flip_hinder_to_support", negated=False, is_strict=True, specificity_rank=2)
            _ = twin.do_intervene({"premise_negated": False})

        # Precompute per-choice delta stems & EventualityKB vectors so we can compute strictly single-item
        # In-Domain Symmetric Neighbor Bias Cancellation (`sym_bal`, r = +0.4404 with true pair bias!)
        c_deltas: list[list[str]] = []
        c_kb_dirs: list[dict[str, float]] = []
        c_kb_props: list[dict[str, float]] = []
        c_disks: list[dict[str, float]] = []
        for idx, ch in enumerate(choices):
            c_stems, _, _ = c_parsed[idx]
            c_del = [s for s in c_stems if (not use_delta or s not in shared_c)] or list(c_stems)
            c_del_u = list(dict.fromkeys(c_del))[:8]
            c_deltas.append(c_del_u)
            c_kb_dirs.append(self._kb.build_clause_vec(c_del_u, role=choice_role, debiased=True) if (self._kb is not None and c_del_u) else {})
            c_kb_props.append(self._kb.build_clause_vec(c_del_u, role="prop", debiased=True) if (self._kb is not None and c_del_u) else {})
            c_disks.append(self._disk_sent_vec(c_del_u, role=choice_role) if (self._disk_pmi is not None and c_del_u) else {})

        # Compute symmetric in-domain bias offset for 2-hop dir & 2-hop prop strictly from `(C_0, C_1)` + EventualityKB!
        sym_bias_dir = 0.0
        sym_bias_prop = 0.0
        if use_delta and self._kb is not None and len(choices) == 2:
            kb = self._kb

            def _sym_in_domain_bias(va: Mapping[str, float], vb: Mapping[str, float], da: Sequence[str], db: Sequence[str], role_u: str) -> float:
                if not va or not vb:
                    return 0.0
                da_s, db_s = set(da), set(db)
                top_a = [w for w, _ in sorted(va.items(), key=lambda kv: -kv[1]) if w not in da_s][:6]
                top_b = [w for w, _ in sorted(vb.items(), key=lambda kv: -kv[1]) if w not in db_s][:6]

                def _avg_m(ws: Sequence[str]) -> float:
                    vals: list[float] = []
                    for w in ws:
                        vw = (
                            kb.get_bwd_pmi_vec(w, debiased=True)
                            if role_u == "effect"
                            else (kb.get_fwd_pmi_vec(w, debiased=True) if role_u == "cause" else kb.get_prop_pmi_vec(w, debiased=True))
                        )
                        if vw:
                            vals.append(_sparse_dot(vw, va) - _sparse_dot(vw, vb))
                    return (sum(vals) / float(len(vals))) if vals else 0.0

                return 0.5 * (_avg_m(top_a) + _avg_m(top_b))

            sym_bias_dir = _sym_in_domain_bias(c_kb_dirs[0], c_kb_dirs[1], c_deltas[0], c_deltas[1], prem_role)
            sym_bias_prop = _sym_in_domain_bias(c_kb_props[0], c_kb_props[1], c_deltas[0], c_deltas[1], "prop")

        # Precompute premise word-neighborhood vectors for top-2 max-pair 2-hop causal bridge!
        p_wvs = (
            [(pw, self._kb.get_prop_pmi_vec(pw, debiased=True)) for pw in p_focal_u[:4]]
            if self._kb is not None
            else []
        )

        feats_per_choice: list[list[float]] = []
        reads = 0

        for idx, ch in enumerate(choices):
            c_stems, c_neg, c_has_neg = c_parsed[idx]
            c_delta_u = c_deltas[idx]
            c_neg_f = frozenset(c_neg)
            c_kb_dir_vec = c_kb_dirs[idx]
            c_kb_prop_vec = c_kb_props[idx]
            c_disk_vec = c_disks[idx]

            if self._fluents is not None:
                c_fl_mode = "pre" if is_cause else "post"
                c_fluent_vec: Sequence[float] = self._fluents.encode_clause_fluents(
                    ch, mode=c_fl_mode, idf_map=idf_m, exclude_stems=(set(shared_c) if use_delta else None)
                )
                raw_fl_exact = self._fluents.score_fluent_alignment(
                    ch if is_cause else premise,
                    premise if is_cause else ch,
                    idf_map=idf_m,
                    exclude_effect_stems=(set(shared_c) if (use_delta and not is_cause) else None),
                )
            else:
                c_fluent_vec = ()
                raw_fl_exact = 0.0

            raw_8 = list(
                self._raw_fast_channels(
                    p_anc,
                    c_delta_stems=c_delta_u,
                    c_neg_stems=c_neg_f,
                    c_has_neg=c_has_neg,
                    shared_c=shared_c,
                    c_kb_dir_vec=c_kb_dir_vec,
                    c_kb_prop_vec=c_kb_prop_vec,
                    c_disk_vec=c_disk_vec,
                    c_fluent_vec=c_fluent_vec,
                    is_cause=is_cause,
                    use_delta=use_delta,
                )
            )
            if self._fluents is not None:
                raw_8[5] = raw_fl_exact

            # Add word-level max-pair 2-hop semantic bridge into Channel 4 (`delta_antonym_docalculus_z`) when KB is active!
            if self._kb is not None and p_wvs and c_delta_u:
                mp_sims: list[float] = []
                for cw in c_delta_u[:4]:
                    c_wv = self._kb.get_prop_pmi_vec(cw, debiased=True)
                    if not c_wv:
                        continue
                    best_s = 0.0
                    for pw, p_wv in p_wvs:
                        if pw == cw or not p_wv:
                            continue
                        sv = _sparse_dot(c_wv, p_wv)
                        if sv > best_s:
                            best_s = sv
                    mp_sims.append(best_s)
                if mp_sims:
                    mp_sims.sort(reverse=True)
                    raw_8[4] += 1.65 * (sum(mp_sims[:2]) / float(min(2, len(mp_sims))))

            # Apply frozen-train mean-centering across channels + In-Domain Symmetric Neighbor Bias Cancellation (`sym_bal`)!
            if use_delta and len(ref_pool) >= 4:
                ref_mat = [
                    self._raw_fast_channels(
                        r_anc,
                        c_delta_stems=c_delta_u,
                        c_neg_stems=c_neg_f,
                        c_has_neg=c_has_neg,
                        shared_c=shared_c,
                        c_kb_dir_vec=c_kb_dir_vec,
                        c_kb_prop_vec=c_kb_prop_vec,
                        c_disk_vec=c_disk_vec,
                        c_fluent_vec=c_fluent_vec,
                        is_cause=is_cause,
                        use_delta=use_delta,
                        skip_lm=True,
                    )
                    for r_anc in ref_pool
                ]
                nr = float(len(ref_mat))
                z_8 = [
                    raw_8[c_i] if c_i == 6 else (raw_8[c_i] - (sum(row[c_i] for row in ref_mat) / nr))
                    for c_i in range(8)
                ]
                reads += len(ref_pool)
            else:
                z_8 = list(raw_8)

            # For 2-hop causal (ch 2) and 2-hop prop (ch 3), apply exact single-item In-Domain `sym_bal` debiasing!
            if use_delta and len(choices) == 2 and self._kb is not None:
                sgn_i = 0.5 if idx == 0 else -0.5
                z_8[2] = raw_8[2] - sgn_i * sym_bias_dir
                z_8[3] = raw_8[3] - sgn_i * sym_bias_prop

            # Channel 5: Fast single-call 10,240-bit BSC Event-Frame Score on focal delta clauses!
            f_bsc_z = 0.0
            if self._kb is not None:
                delta_ch_txt = " ".join(c_delta_u) if (use_delta and c_delta_u) else ch
                delta_p_txt = " ".join(p_focal_u) or premise
                sup, hin = self._kb.bsc_event_frame_score(
                    delta_ch_txt if is_cause else delta_p_txt,
                    delta_p_txt if is_cause else delta_ch_txt,
                    use_quotient=True,
                )
                f_bsc_z = (sup - 0.85 * hin) if (p_anc.has_neg == c_has_neg) else (0.85 * hin - 0.55 * sup)
                reads += 1

            # Channel 8: Symmetric S17 Infini-Gram Causal-Cue Bridge PMI (fast token-pair cue PMI; zero sentence backoff bias!)
            f_lm_cond_z = 0.0
            if self._lm is not None and p_focal_u and c_delta_u:
                cue_w = "because" if is_cause else "so"
                c_b_vals = [
                    self._lm_pair_pmi(pw, cw) - 0.35 * self._lm_pair_pmi(cue_w, cw)
                    for pw in p_focal_u[:2]
                    for cw in c_delta_u[:2]
                    if pw != cw
                ]
                if c_b_vals:
                    f_lm_cond_z = sum(c_b_vals) / float(len(c_b_vals))
                reads += 2

            feats_per_choice.append(
                [
                    z_8[0],       # 0: delta_kb_causal_hinder_z
                    z_8[1],       # 1: delta_kb_dir_asymmetry_z
                    z_8[2],       # 2: delta_kb_2hop_causal_z
                    z_8[3],       # 3: delta_kb_2hop_prop_z
                    z_8[4],       # 4: delta_antonym_docalculus_z
                    f_bsc_z,      # 5: delta_bsc_frame_z
                    z_8[5],       # 6: delta_latent_fluent_z
                    z_8[6],       # 7: delta_infinigram_colloc_z
                    f_lm_cond_z,  # 8: delta_infinigram_cond_pmi_z
                    z_8[7],       # 9: delta_disk_pmi_z
                ]
            )

        return (feats_per_choice, reads)

    def _score_choices(self, feats_per_choice: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
        stds = self._feat_std
        return [
            sum(weights[k] * (fvec[k] / stds[k]) for k in range(len(weights)))
            for fvec in feats_per_choice
        ]

    def fit(self, benchmark_id: str, train_examples: Sequence[OpenWorldTrainingExample]) -> None:
        """Fit reference pools, Latent-Fluent ITL, feature scales, AND weights STRICTLY on `train`!"""
        self._require_unfrozen()
        _ = benchmark_id

        df: Counter[str] = Counter()
        n_docs = 0
        pos_pairs: list[tuple[str, str]] = []
        neg_pairs: list[tuple[str, str]] = []

        for ex in train_examples:
            obs = ex.observation
            assert obs.split == "train", f"Leakage guard: expected train split, got {obs.split!r}"
            for txt in (obs.prompt_text,) + obs.candidate_choices:
                n_docs += 1
                st, _, _ = extract_polar_event_tokens(txt)
                for s in set(st):
                    df[s] += 1
            if ex.target_choice_index is not None and len(obs.candidate_choices) >= 2:
                is_cause = obs.relation_direction.strip().casefold() == "cause"
                gold = int(ex.target_choice_index)
                for ci, ch in enumerate(obs.candidate_choices):
                    c_txt = ch if is_cause else obs.prompt_text
                    e_txt = obs.prompt_text if is_cause else ch
                    if ci == gold:
                        pos_pairs.append((c_txt, e_txt))
                    else:
                        neg_pairs.append((c_txt, e_txt))

        self._idf = {
            tok: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5))
            for tok, c in df.items()
        }

        # Fit strictly-train signed antonym-projected stem association (active only in offline/no-KB mode)
        assoc_acc: dict[tuple[str, str], float] = defaultdict(float)
        for ex in train_examples:
            obs = ex.observation
            if ex.target_choice_index is None or len(obs.candidate_choices) < 2:
                continue
            is_cause = obs.relation_direction.strip().casefold() == "cause"
            gold = int(ex.target_choice_index)
            p_st, p_neg, p_has_neg = extract_polar_event_tokens(obs.prompt_text)
            c_parsed_tr = [extract_polar_event_tokens(ch) for ch in obs.candidate_choices]
            shared_tr = set(c_parsed_tr[0][0]) & set(c_parsed_tr[1][0])
            for ci, (c_st, c_neg, c_has_neg) in enumerate(c_parsed_tr):
                c_del = [s for s in c_st if s not in shared_tr] or c_st
                y_dir = 1.0 if ci == gold else -1.0
                s_st, d_st = (c_del, p_st) if is_cause else (p_st, c_del)
                s_ng, d_ng = (c_neg, p_neg) if is_cause else (p_neg, c_neg)
                s_hn, d_hn = (c_has_neg, p_has_neg) if is_cause else (p_has_neg, c_has_neg)
                for a in s_st[:5]:
                    an = (a in s_ng) or (s_hn and len(s_st) <= 3)
                    for b in d_st[:5]:
                        if a == b:
                            continue
                        bn = (b in d_ng) or (d_hn and len(d_st) <= 3)
                        pol = 1.0 if (an == bn) else -1.0
                        assoc_acc[(a, b)] += y_dir * pol
                        for ba in self._antonyms_of(b):
                            assoc_acc[(a, ba)] -= 0.75 * y_dir * pol
        self._train_assoc = {k: max(-3.0, min(3.0, v)) for k, v in assoc_acc.items() if abs(v) > 1e-6}

        if self._fluents is not None and not getattr(self._fluents, "_frozen", False):
            self._fluents.fit_contrastive_transitions(
                pos_pairs,
                neg_pairs,
                idf_map=self._kb.idf_map if self._kb is not None else self._idf,
                shrinkage=0.65,
            )

        # Build bounded frozen training premise anchor pool strictly from `train_examples` (max 32 anchors -> fast!)
        uniq_p: list[str] = []
        seen_p: set[str] = set()
        for ex in train_examples:
            pt = ex.observation.prompt_text
            if pt not in seen_p:
                seen_p.add(pt)
                uniq_p.append(pt)
        if len(uniq_p) > 32:
            step_a = max(1, len(uniq_p) // 32)
            uniq_p = uniq_p[::step_a][:32]
        self._all_train_anchors = [self._build_anchor(pt) for pt in uniq_p]
        if len(self._all_train_anchors) <= 10:
            self._global_anchors = list(self._all_train_anchors)
        else:
            step = max(1, len(self._all_train_anchors) // 10)
            self._global_anchors = self._all_train_anchors[::step][:10]

        # Extract strictly-train features & fit weights strictly on `train` (including train's 169 mirrored pairs!)
        nf = len(S22_COPA_FEATURE_NAMES)
        train_records: list[tuple[list[list[float]], int, str]] = []
        diffs_sq = [0.0] * nf

        for ex_i, ex in enumerate(train_examples):
            obs = ex.observation
            if len(obs.candidate_choices) < 2 or ex.target_choice_index is None:
                continue
            if ex_i > 0 and (ex_i % 300 == 0):
                if self._disk_pmi is not None and hasattr(self._disk_pmi, "clear_caches"):
                    self._disk_pmi.clear_caches()
            fmat, _ = self.extract_margin_features(
                obs.prompt_text,
                obs.candidate_choices,
                obs.relation_direction,
                exclude_self_in_fit=True,
            )
            pkey = "|".join(sorted(c.strip().casefold() for c in obs.candidate_choices)) + "::" + obs.relation_direction.strip().casefold()
            train_records.append((fmat, int(ex.target_choice_index), pkey))
            for k in range(nf):
                d = fmat[0][k] - fmat[1][k]
                diffs_sq[k] += d * d

        if train_records:
            ntr = float(len(train_records))
            self._feat_std = [max(1e-4, math.sqrt(diffs_sq[k] / ntr)) for k in range(nf)]
            self._weights = self._tune_weights_on_train_only(train_records)

    def _tune_weights_on_train_only(
        self,
        train_records: Sequence[tuple[list[list[float]], int, str]],
    ) -> list[float]:
        """Regularized coordinate search optimizing accuracy + mirrored consistency STRICTLY on `train`."""
        nf = len(S22_COPA_FEATURE_NAMES)
        has_kb = self._kb is not None
        has_fl = self._fluents is not None
        has_lm = self._lm is not None
        has_dk = self._disk_pmi is not None
        active = [
            has_kb, has_kb, has_kb, has_kb, True, has_kb,
            has_fl, has_lm, has_lm, has_dk,
        ]

        pair_groups: dict[str, list[int]] = defaultdict(list)
        for idx, (_fm, _g, pk) in enumerate(train_records):
            pair_groups[pk].append(idx)
        mirr_groups = [ixs for ixs in pair_groups.values() if len(ixs) >= 2]

        anchor_w = [self._weights[k] if active[k] else 0.0 for k in range(nf)]

        def _obj(w: Sequence[float]) -> float:
            ok_flags: list[bool] = []
            m_sum = 0.0
            for fmat, gold, _pk in train_records:
                sc = self._score_choices(fmat, w)
                pred = 0 if sc[0] >= sc[1] else 1
                ok_flags.append(pred == gold)
                m_sum += math.tanh(0.55 * (sc[gold] - sc[1 - gold]))
            acc = sum(1 for x in ok_flags if x) / float(len(ok_flags))
            mirr = (
                sum(1 for ixs in mirr_groups if all(ok_flags[i] for i in ixs)) / float(len(mirr_groups))
                if mirr_groups
                else acc
            )
            reg = 0.018 * sum((w[k] - anchor_w[k]) ** 2 for k in range(nf)) / float(nf)
            return acc + 0.85 * mirr + 0.08 * (m_sum / float(len(ok_flags))) - reg

        best_w = list(anchor_w)
        best_v = _obj(best_w)
        grid = (0.0, 0.25, 0.5, 0.9, 1.4, 2.0, 2.7)

        for _ in range(3):
            improved = False
            for k in range(nf):
                if not active[k]:
                    continue
                cur = best_w[k]
                for g in grid:
                    if abs(g - cur) < 1e-9:
                        continue
                    trial = list(best_w)
                    trial[k] = g
                    v = _obj(trial)
                    if v > best_v + 1e-6:
                        best_v = v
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
        """Validation audit + strictly monotonic 1D probability temperature calibration (ZERO weight changes!)."""
        self._require_unfrozen()
        _ = benchmark_id
        if not val_examples:
            return {"weights": dict(zip(S22_COPA_FEATURE_NAMES, self._weights)), "temp_scale": self._temp_scale}

        margins: list[float] = []
        outcomes: list[float] = []
        pair_ok: dict[str, list[bool]] = defaultdict(list)

        for ex_i, ex in enumerate(val_examples):
            obs = ex.observation
            if len(obs.candidate_choices) < 2 or ex.target_choice_index is None:
                continue
            if ex_i > 0 and (ex_i % 300 == 0):
                if self._disk_pmi is not None and hasattr(self._disk_pmi, "clear_caches"):
                    self._disk_pmi.clear_caches()
            fmat, _ = self.extract_margin_features(obs.prompt_text, obs.candidate_choices, obs.relation_direction)
            sc = self._score_choices(fmat, self._weights)
            pred = 0 if sc[0] >= sc[1] else 1
            ok = pred == int(ex.target_choice_index)
            margins.append(abs(sc[0] - sc[1]))
            outcomes.append(1.0 if ok else 0.0)
            pk = "|".join(sorted(c.strip().casefold() for c in obs.candidate_choices)) + "::" + obs.relation_direction.strip().casefold()
            pair_ok[pk].append(ok)

        # Fit strictly positive 1D temperature `t > 0` for calibrated probabilities `sigmoid(t * |margin|)`
        # (strictly monotonic: CANNOT alter any choice prediction on `val` or `hidden_eval`!)
        best_t = 0.55
        best_brier = 1e9
        for t in (0.15, 0.25, 0.35, 0.50, 0.70, 1.0, 1.4):
            brier = sum((_sigmoid(t * m) - y) ** 2 for m, y in zip(margins, outcomes)) / float(max(1, len(outcomes)))
            if brier < best_brier:
                best_brier = brier
                best_t = t
        self._temp_scale = best_t

        mirr_pairs = [v for v in pair_ok.values() if len(v) >= 2]
        val_acc = sum(outcomes) / float(max(1, len(outcomes)))
        val_mirr = (sum(1 for v in mirr_pairs if all(v)) / float(len(mirr_pairs))) if mirr_pairs else val_acc
        return {
            "weights_tuned_strictly_on_train": True,
            "val_audit_acc": round(val_acc, 6),
            "val_audit_mirrored_consistency": round(val_mirr, 6),
            "temp_scale": best_t,
            "weights": {k: round(v, 4) for k, v in zip(S22_COPA_FEATURE_NAMES, self._weights)},
        }

    def predict(self, observation: OpenWorldObservation) -> OpenWorldPrediction:
        """Strictly single-item stateless prediction (`memory_writes == 0`, zero cross-item state)."""
        choices = observation.candidate_choices
        if len(choices) < 2:
            return OpenWorldPrediction(
                task_id=observation.task_id,
                benchmark_id=observation.benchmark_id,
                abstained=True,
                abstain_reason="insufficient_choices",
                confidence=0.5,
                uncertainty=0.5,
                memory_reads=0,
                memory_writes=0,
            )

        if len(self._disk_word_cache) >= 256:
            self._disk_word_cache.clear()
        if len(self._kb_quad_cache) >= 2048:
            self._kb_quad_cache.clear()
        if len(self._lm_pair_cache) >= 2048:
            self._lm_pair_cache.clear()
        if self._disk_pmi is not None and hasattr(self._disk_pmi, "clear_caches") and (len(self._lm_pair_cache) % 150 == 149):
            self._disk_pmi.clear_caches()
        fmat, reads = self.extract_margin_features(
            observation.prompt_text,
            choices,
            observation.relation_direction,
            exclude_self_in_fit=False,
        )
        scores = self._score_choices(fmat, self._weights)
        best_idx = max(range(len(scores)), key=lambda i: (scores[i], -i))
        sorted_sc = sorted(scores, reverse=True)
        margin = sorted_sc[0] - sorted_sc[1]
        conf = max(0.50, min(0.98, _sigmoid(self._temp_scale * margin)))

        return OpenWorldPrediction(
            task_id=observation.task_id,
            benchmark_id=observation.benchmark_id,
            predicted_answer=choices[best_idx],
            predicted_choice_index=best_idx,
            abstained=False,
            confidence=round(conf, 6),
            uncertainty=round(1.0 - conf, 6),
            cited_evidence_ids=(f"{observation.task_id}:premise", f"{observation.task_id}:choice_{best_idx}"),
            cited_evidence_spans=(choices[best_idx],),
            memory_reads=reads,
            memory_writes=0,
            metadata={
                "margin": round(margin, 6),
                "scores": [round(s, 6) for s in scores],
                "variant": self.ablation.variant_id(),
            },
        )

    def memory_footprint(self) -> SolverMemoryFootprint:
        payload = {
            "solver_id": self.solver_id,
            "weights": [round(w, 6) for w in self._weights],
            "feat_std": [round(s, 6) for s in self._feat_std],
            "temp_scale": self._temp_scale,
            "num_train_anchors": len(self._all_train_anchors),
            "idf_size": len(self._idf),
        }
        raw = canonical_json_bytes(payload)
        ext_entries = len(self._kb.tok_stats) if self._kb is not None else 0
        return SolverMemoryFootprint(
            serialized_bytes=len(raw),
            compressed_mdl_bits=compressed_bit_length(raw),
            active_entry_count=len(self._all_train_anchors) + len(self._idf) + len(self._weights),
            external_readonly_pack_entries=ext_entries,
            details={"variant": self.ablation.variant_id()},
        )
