"""Pragmatic Intent Compiler & Intuitionistic Linear-Logic HTN DAG (Stage S31).

Implements Mirror 7 v2 Law 5 / Pillar III §2.1-2.2:
1. `InducedCCGPragmaticParser`: Compositionally parses compound multi-constraint
   user prompts into a typed Segmented Discourse Representation Structure (`SDRSGraph`)
   with speech acts, definite presuppositions, centering-based anaphora bindings,
   register/format constraints (`tone`, `bullet_count`, `max_words`, `required_sections`,
   `no_jargon`, `language`, `format_kind`), and meta-epistemic policy overrides `Pi_meta`.
2. `LinearHTNCompiler`: Compiles `SDRSGraph` into a type-checked Intuitionistic
   Linear-Logic (`otimes`, `-o`, `oplus`, `!`) HTN execution DAG (`LinearHTNDAG`),
   structurally forbidding `RealizeDiscourse` from consuming unverified linear
   hypotheses or patches before `!Verified` promotion.

ZERO neural networks, ZERO external LLMs, ZERO hardcoded prompt-to-output lookups.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from research.semantic_logic_s15.lexicon import NUMBER_WORD_TO_DIGIT, simple_stem
from research.truth_locked_dialogue_s31.contracts import (
    HTNNode,
    LinearHTNDAG,
    LinearResource,
    RegisterConstraints,
    SDRSGraph,
    SpeechActNode,
)

# ---------------------------------------------------------------------------
# Compositional VerbNet / PropBank Pragmatic Frame Lexicon
# ---------------------------------------------------------------------------

_VERB_FRAMES: dict[str, tuple[str, str]] = {
    # (canonical_predicate, target_organ)
    "review": ("audit_repo", "ccg_repo"),
    "audit": ("audit_repo", "ccg_repo"),
    "inspect": ("audit_repo", "ccg_repo"),
    "check": ("audit_repo", "ccg_repo"),
    "analyze": ("audit_repo", "ccg_repo"),
    "analyse": ("audit_repo", "ccg_repo"),
    "scan": ("audit_repo", "ccg_repo"),
    "diagnose": ("audit_repo", "ccg_repo"),
    "fix": ("repair_fault", "tf_cegis"),
    "repair": ("repair_fault", "tf_cegis"),
    "patch": ("repair_fault", "tf_cegis"),
    "resolve": ("repair_fault", "tf_cegis"),
    "debug": ("repair_fault", "tf_cegis"),
    "correct": ("repair_fault", "tf_cegis"),
    "explain": ("explain", "discourse"),
    "describe": ("explain", "discourse"),
    "clarify": ("explain", "discourse"),
    "elaborate": ("explain", "discourse"),
    "detail": ("explain", "discourse"),
    "summarize": ("summarize", "discourse"),
    "summarise": ("summarize", "discourse"),
    "recap": ("summarize", "discourse"),
    "condense": ("summarize", "discourse"),
    "compare": ("compare", "dq_sheaf"),
    "contrast": ("compare", "dq_sheaf"),
    "diff": ("compare", "ccg_repo"),
    "test": ("verify_tests", "sandbox"),
    "verify": ("verify_tests", "sandbox"),
    "validate": ("verify_tests", "sandbox"),
    "run": ("verify_tests", "sandbox"),
    "find": ("query_memory", "personal_crystal"),
    "search": ("query_memory", "personal_crystal"),
    "locate": ("query_memory", "ccg_repo"),
    "recall": ("query_memory", "personal_crystal"),
    "remember": ("query_memory", "personal_crystal"),
    "write": ("synthesize_code", "tf_cegis"),
    "implement": ("synthesize_code", "tf_cegis"),
    "create": ("synthesize_code", "tf_cegis"),
    "build": ("synthesize_code", "tf_cegis"),
    "generate": ("synthesize_code", "tf_cegis"),
    "refactor": ("repair_fault", "tf_cegis"),
    "list": ("list_items", "discourse"),
    "outline": ("summarize", "discourse"),
    "show": ("explain", "discourse"),
    "tell": ("explain", "discourse"),
}

_STOPWORDS_NP: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "my",
        "your",
        "our",
        "this",
        "that",
        "these",
        "those",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "me",
        "us",
        "you",
        "please",
        "just",
        "only",
    }
)

_PRONOUNS: frozenset[str] = frozenset({"it", "this", "that", "them", "they"})

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;|,(?:\s*(?:and|then|but|while|before|after)\b)?|\b(?:and\s+then|and|then|while)\b)\s*",
    re.IGNORECASE,
)

_BULLET_RE = re.compile(
    r"(?:in|using|as|with|exactly|into)?\s*\b(\d+|"
    + "|".join(sorted(NUMBER_WORD_TO_DIGIT.keys(), key=len, reverse=True))
    + r")\s+(?:bullet\s*points?|bullets?|key\s*points?|points?)\b",
    re.IGNORECASE,
)

_MAX_WORDS_RE = re.compile(
    r"(?:under|below|max(?:imum)?|at\s+most|no\s+more\s+than|within|<=|<)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)

_MIN_WORDS_RE = re.compile(
    r"(?:at\s+least|min(?:imum)?|>=|>)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)

_SECTIONS_RE = re.compile(
    r"(?:include|with|use|required?)\s+(?:the\s+)?(?:sections?|headers?|headings?)\s*:?\s*([A-Za-z0-9_,\s&-]+?)(?=$|[.;]|\b(?:and\s+(?:ask|explain|keep|make|use|avoid)|in\s+\d+|under\s+\d+))",
    re.IGNORECASE,
)

_LANG_RE = re.compile(
    r"\b(?:respond|answer|write|explain|output)\s+in\s+(english|spanish|french|german|japanese|python|json)\b",
    re.IGNORECASE,
)

_POLICY_ASK_RE = re.compile(
    r"\bask\s+(?:me\s+)?(?:if|when|whether)\s+(?:you\s+)?(?:need|are\s+unsure|have\s+questions|miss(?:ing)?)\s*(.*?)$",
    re.IGNORECASE,
)

_POLICY_NO_ASK_RE = re.compile(
    r"\b(?:do\s+not|don't|never)\s+ask\b|\bno\s+(?:clarifying\s+)?questions\b|\bjust\s+proceed\b",
    re.IGNORECASE,
)


def _parse_int_or_word(tok: str) -> int | None:
    t = tok.strip().casefold()
    if t.isdigit():
        return int(t)
    val = NUMBER_WORD_TO_DIGIT.get(t)
    return int(val) if val is not None else None


def _split_clauses_preserving_quotes(text: str) -> list[str]:
    """Split compound prompt into clauses without breaking quoted spans, backticks, or section lists."""
    spans: list[str] = []

    def _mask_sections(m: re.Match[str]) -> str:
        idx = len(spans)
        spans.append(m.group(0))
        return f"__SPAN_{idx}__"

    pre_masked = _SECTIONS_RE.sub(_mask_sections, text)
    masked: list[str] = []
    i = 0
    n = len(pre_masked)
    while i < n:
        ch = pre_masked[i]
        if ch in ("'", '"', "`"):
            end = pre_masked.find(ch, i + 1)
            if end != -1:
                idx = len(spans)
                spans.append(pre_masked[i : end + 1])
                masked.append(f"__SPAN_{idx}__")
                i = end + 1
                continue
        masked.append(ch)
        i += 1
    masked_str = "".join(masked)
    raw_parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(masked_str) if p and p.strip()]
    restored: list[str] = []
    for part in raw_parts:
        s = part
        for idx, orig in enumerate(spans):
            s = s.replace(f"__SPAN_{idx}__", orig)
        s = s.strip(" .")
        if s:
            restored.append(s)
    return restored if restored else [text.strip()]


class InducedCCGPragmaticParser:
    """Compositional non-neural pragmatic parser producing typed `SDRSGraph`."""

    def parse(self, prompt: str) -> SDRSGraph:
        raw = prompt.strip()
        register = self._extract_register_constraints(raw)
        policy_overrides = self._extract_policy_overrides(raw)
        clauses = _split_clauses_preserving_quotes(raw)

        acts: list[SpeechActNode] = []
        relations: list[tuple[str, str, str]] = []
        anaphora: dict[str, str] = {}
        salience_stack: list[str] = []

        for idx, clause in enumerate(clauses):
            act_id = f"act_{idx}"
            low = clause.casefold().strip()

            # Check if clause is purely a meta-policy override
            if _POLICY_ASK_RE.search(low) or _POLICY_NO_ASK_RE.search(low):
                topic = self._extract_policy_topic(low)
                act = SpeechActNode(
                    act_id=act_id,
                    act_type="POLICY_OVERRIDE",
                    predicate="set_ask_policy",
                    args=(topic,) if topic else ("general",),
                    target_organ="epistemic_gate",
                    raw_clause=clause,
                    temporal_order=idx,
                )
                acts.append(act)
                if idx > 0:
                    relations.append((acts[-2].act_id, "META_POLICY", act_id))
                continue

            # Check if clause is purely a formatting/register constraint modifier
            if self._is_pure_constraint_clause(low) and acts:
                relations.append((acts[-1].act_id, "REGISTER_MOD", act_id))
                continue

            act_type = self._classify_act_type(clause)
            pred, organ, obj_phrase, presuppositions = self._extract_predicate_and_args(clause)

            resolved_refs: list[tuple[str, str]] = []
            tokens = re.findall(r"[A-Za-z0-9_'-]+", low)
            for tok in tokens:
                if tok in _PRONOUNS and salience_stack:
                    antecedent = salience_stack[-1]
                    anaphora[f"{act_id}:{tok}"] = antecedent
                    resolved_refs.append((tok, antecedent))
                    if not obj_phrase or obj_phrase in _PRONOUNS:
                        obj_phrase = antecedent

            if obj_phrase and obj_phrase not in _PRONOUNS:
                salience_stack.append(obj_phrase)
            elif pred in ("audit_repo", "repair_fault", "explain", "summarize") and pred not in salience_stack:
                salience_stack.append(f"{pred}_result")

            args = (obj_phrase,) if obj_phrase else ()
            act = SpeechActNode(
                act_id=act_id,
                act_type=act_type,
                predicate=pred,
                args=args,
                presuppositions=tuple(presuppositions),
                resolved_referents=tuple(resolved_refs),
                target_organ=organ,
                raw_clause=clause,
                temporal_order=idx,
            )
            acts.append(act)
            if len(acts) >= 2:
                prev = acts[-2]
                rel = "CONDITION" if prev.act_type == "CONDITIONAL" else "SEQUENCE"
                relations.append((prev.act_id, rel, act_id))

        if not acts:
            acts.append(
                SpeechActNode(
                    act_id="act_0",
                    act_type="IMPERATIVE",
                    predicate="explain",
                    args=(raw,),
                    target_organ="discourse",
                    raw_clause=raw,
                    temporal_order=0,
                )
            )

        return SDRSGraph(
            raw_prompt=raw,
            acts=tuple(acts),
            discourse_relations=tuple(relations),
            register=register,
            policy_overrides=policy_overrides,
            anaphora_bindings=anaphora,
        )

    def _extract_register_constraints(self, prompt: str) -> RegisterConstraints:
        low = prompt.casefold()

        bullet_count: int | None = None
        m_bul = _BULLET_RE.search(prompt)
        if m_bul:
            bullet_count = _parse_int_or_word(m_bul.group(1))

        max_words: int | None = None
        m_max = _MAX_WORDS_RE.search(prompt)
        if m_max:
            max_words = int(m_max.group(1))

        min_words: int | None = None
        m_min = _MIN_WORDS_RE.search(prompt)
        if m_min:
            min_words = int(m_min.group(1))

        tone = "neutral"
        if any(
            k in low
            for k in (
                "simply",
                "simple terms",
                "plain english",
                "eli5",
                "beginner",
                "easy to understand",
                "layman",
            )
        ):
            tone = "pedagogical_simple"
        elif any(k in low for k in ("formally", "technical", "rigorous", "precisely", "academic")):
            tone = "formal_technical"
        elif any(k in low for k in ("concisely", "briefly", "tldr", "tl;dr", "short")):
            tone = "concise"
            if max_words is None:
                max_words = 80

        no_jargon = any(
            k in low for k in ("no jargon", "without jargon", "avoid jargon", "plain language")
        )

        sections: tuple[str, ...] = ()
        m_sec = _SECTIONS_RE.search(prompt)
        if m_sec:
            raw_secs = re.split(r"\s*(?:,|&|\band\b)\s*", m_sec.group(1).strip())
            sections = tuple(s.strip(" .:") for s in raw_secs if s.strip(" .: "))

        language = "en"
        m_lang = _LANG_RE.search(prompt)
        if m_lang:
            lang_tok = m_lang.group(1).casefold()
            if lang_tok == "english":
                language = "en"
            elif lang_tok in ("python", "json"):
                language = "en"
            else:
                language = lang_tok

        format_kind = "prose"
        if "json" in low and ("as json" in low or "in json" in low or "json format" in low):
            format_kind = "json"
        elif bullet_count is not None or any(
            k in low for k in ("bulleted", "bullet list", "bullet points", "as bullets")
        ):
            format_kind = "bullets"
        elif any(k in low for k in ("numbered list", "numbered steps", "step-by-step", "step by step")):
            format_kind = "numbered"
        elif sections:
            format_kind = "sections"

        return RegisterConstraints(
            tone=tone,
            bullet_count=bullet_count,
            max_words=max_words,
            min_words=min_words,
            required_sections=sections,
            language=language,
            no_jargon=no_jargon,
            format_kind=format_kind,
        )

    def _extract_policy_overrides(self, prompt: str) -> dict[str, float]:
        low = prompt.casefold()
        overrides: dict[str, float] = {}
        if _POLICY_NO_ASK_RE.search(low):
            overrides["ask_cost_multiplier"] = 10.0
        m_ask = _POLICY_ASK_RE.search(low)
        if m_ask:
            overrides["ask_cost_multiplier"] = 0.05
            topic = self._extract_policy_topic(low)
            if topic:
                overrides[f"topic:{topic}"] = 0.05
        return overrides

    def _extract_policy_topic(self, low_clause: str) -> str:
        m = _POLICY_ASK_RE.search(low_clause)
        if not m:
            return ""
        tail = m.group(1).strip(" .?")
        words = [w for w in re.findall(r"[a-z0-9_]+", tail) if w not in _STOPWORDS_NP]
        return "_".join(words[:3]) if words else "config"

    def _is_pure_constraint_clause(self, low_clause: str) -> bool:
        if any(tok in _VERB_FRAMES for tok in re.findall(r"[a-z]+", low_clause)[:3]):
            return False
        return bool(
            _BULLET_RE.search(low_clause)
            or _MAX_WORDS_RE.search(low_clause)
            or _MIN_WORDS_RE.search(low_clause)
            or _SECTIONS_RE.search(low_clause)
            or "no jargon" in low_clause
            or "without jargon" in low_clause
        )

    def _classify_act_type(self, clause: str) -> str:
        low = clause.casefold().strip()
        if low.endswith("?") or re.match(
            r"^(?:what|why|how|when|where|who|which|is|are|does|do|did|can|could|would|should)\b",
            low,
        ):
            return "INTERROGATIVE"
        if re.match(r"^(?:if|unless|when|whenever|provided)\b", low):
            return "CONDITIONAL"
        first_tok = re.findall(r"[a-z]+", low)
        if first_tok and (first_tok[0] in _VERB_FRAMES or first_tok[0] == "please"):
            return "IMPERATIVE"
        return "ASSERTIVE"

    def _extract_predicate_and_args(
        self, clause: str
    ) -> tuple[str, str, str, list[str]]:
        clean = re.sub(
            r"(?:in|using|as|with|exactly|into)?\s*\b(?:\d+|"
            + "|".join(sorted(NUMBER_WORD_TO_DIGIT.keys(), key=len, reverse=True))
            + r")\s+(?:bullet\s*points?|bullets?|key\s*points?|points?)\b",
            "",
            clause,
            flags=re.IGNORECASE,
        )
        clean = _MAX_WORDS_RE.sub("", clean)
        clean = _MIN_WORDS_RE.sub("", clean)
        clean = re.sub(
            r"\b(?:simply|concisely|briefly|formally|with\s+no\s+jargon|without\s+jargon|no\s+jargon|please)\b",
            "",
            clean,
            flags=re.IGNORECASE,
        ).strip()

        words = re.findall(r"[A-Za-z0-9_'-]+", clean)
        pred = "explain"
        organ = "discourse"
        verb_idx = -1
        for i, w in enumerate(words):
            wl = w.casefold()
            stem = simple_stem(wl)
            if wl in _VERB_FRAMES:
                pred, organ = _VERB_FRAMES[wl]
                verb_idx = i
                break
            if stem in _VERB_FRAMES:
                pred, organ = _VERB_FRAMES[stem]
                verb_idx = i
                break

        tail_words = words[verb_idx + 1 :] if verb_idx >= 0 else words
        if pred == "audit_repo" and any(w.casefold() in ("test", "tests", "suite") for w in tail_words):
            pred = "verify_tests"
            organ = "sandbox"
        presuppositions: list[str] = []
        for i, w in enumerate(tail_words[:-1]):
            if w.casefold() in ("the", "my", "our"):
                np = " ".join(tail_words[i + 1 : i + 4])
                if np:
                    presuppositions.append(np)

        content_tokens = [w for w in tail_words if w.casefold() not in _STOPWORDS_NP]
        obj_phrase = " ".join(content_tokens[:6]) if content_tokens else ""
        return pred, organ, obj_phrase, presuppositions


class LinearHTNCompiler:
    """Compiles `SDRSGraph` into a type-checked Intuitionistic Linear-Logic HTN DAG."""

    def compile(self, sdrs: SDRSGraph) -> LinearHTNDAG:
        nodes: list[HTNNode] = []
        available_exponentials: set[str] = {"!Repo", "!Register"}
        linear_pool: dict[str, LinearResource] = {}
        last_verified_ids: list[str] = []
        gate_inserted = False

        for act in sdrs.acts:
            if act.act_type == "POLICY_OVERRIDE":
                continue

            if act.predicate == "audit_repo":
                n_inspect = HTNNode(
                    node_id=f"htn_{act.act_id}_inspect",
                    method_name="InspectRepo",
                    organ="ccg_repo",
                    act_id=act.act_id,
                    inputs=(LinearResource("!Repo", "Repo", is_exponential=True, producer_id="env"),),
                    outputs=(
                        LinearResource("CodeCrystal", "CodeCrystal", is_exponential=False),
                        LinearResource("SuspectSet", "SuspectSet", is_exponential=False),
                        LinearResource("!AuditReport", "AuditReport", is_exponential=True),
                    ),
                    dependencies=(),
                    params={"target": act.args[0] if act.args else "repo"},
                )
                nodes.append(n_inspect)
                linear_pool["CodeCrystal"] = n_inspect.outputs[0]
                linear_pool["SuspectSet"] = n_inspect.outputs[1]
                available_exponentials.add("!AuditReport")
                last_verified_ids.append(n_inspect.node_id)

            elif act.predicate in ("repair_fault", "synthesize_code"):
                if not gate_inserted:
                    deps = [n.node_id for n in nodes[-1:]]
                    in_res = []
                    if "SuspectSet" in linear_pool:
                        in_res.append(linear_pool.pop("SuspectSet"))
                    else:
                        in_res.append(LinearResource("UnboundEnv", "UnboundEnv", is_exponential=False))
                    n_gate = HTNNode(
                        node_id=f"htn_{act.act_id}_gate",
                        method_name="EpistemicGate",
                        organ="epistemic_gate",
                        act_id=act.act_id,
                        inputs=tuple(in_res),
                        outputs=(
                            LinearResource("!ResolvedTarget", "ResolvedTarget", is_exponential=True),
                        ),
                        dependencies=tuple(deps),
                        requires_epistemic_gate=True,
                        params={"target": act.args[0] if act.args else "fault"},
                    )
                    nodes.append(n_gate)
                    available_exponentials.add("!ResolvedTarget")
                    gate_inserted = True

                crystal_in = linear_pool.pop(
                    "CodeCrystal",
                    LinearResource("CodeCrystal", "CodeCrystal", is_exponential=False, producer_id="env"),
                )
                n_synth = HTNNode(
                    node_id=f"htn_{act.act_id}_synth",
                    method_name="SynthesizePatch",
                    organ="tf_cegis",
                    act_id=act.act_id,
                    inputs=(
                        crystal_in,
                        LinearResource("!ResolvedTarget", "ResolvedTarget", is_exponential=True),
                    ),
                    outputs=(
                        LinearResource(
                            "CandidatePatch",
                            "CandidatePatch",
                            is_exponential=False,
                            producer_id=f"htn_{act.act_id}_synth",
                        ),
                    ),
                    dependencies=(nodes[-1].node_id,),
                    params={"target": act.args[0] if act.args else "patch"},
                )
                nodes.append(n_synth)
                cand_res = n_synth.outputs[0]

                n_verify = HTNNode(
                    node_id=f"htn_{act.act_id}_verify",
                    method_name="VerifySandbox",
                    organ="sandbox",
                    act_id=act.act_id,
                    inputs=(cand_res,),
                    outputs=(LinearResource("!VerifiedPatch", "VerifiedPatch", is_exponential=True),),
                    dependencies=(n_synth.node_id,),
                    params={"require_sandbox": True},
                )
                nodes.append(n_verify)
                available_exponentials.add("!VerifiedPatch")
                last_verified_ids.append(n_verify.node_id)

            elif act.predicate == "verify_tests":
                deps = (nodes[-1].node_id,) if nodes else ()
                n_test = HTNNode(
                    node_id=f"htn_{act.act_id}_verify",
                    method_name="VerifySandbox",
                    organ="sandbox",
                    act_id=act.act_id,
                    inputs=(LinearResource("!Repo", "Repo", is_exponential=True, producer_id="env"),),
                    outputs=(LinearResource("!TestReport", "TestReport", is_exponential=True),),
                    dependencies=deps,
                    params={"target": act.args[0] if act.args else "tests"},
                )
                nodes.append(n_test)
                available_exponentials.add("!TestReport")
                last_verified_ids.append(n_test.node_id)

            elif act.predicate in ("query_memory", "compare"):
                deps = (nodes[-1].node_id,) if nodes else ()
                n_q = HTNNode(
                    node_id=f"htn_{act.act_id}_query",
                    method_name="QueryKnowledge",
                    organ=act.target_organ,
                    act_id=act.act_id,
                    inputs=(LinearResource("!Repo", "Repo", is_exponential=True, producer_id="env"),),
                    outputs=(LinearResource("!VerifiedClaims", "VerifiedClaims", is_exponential=True),),
                    dependencies=deps,
                    requires_epistemic_gate=True,
                    params={"query": act.args[0] if act.args else act.raw_clause},
                )
                nodes.append(n_q)
                available_exponentials.add("!VerifiedClaims")
                last_verified_ids.append(n_q.node_id)

            elif act.predicate in ("explain", "summarize", "list_items"):
                exp_inputs: list[LinearResource] = [
                    LinearResource("!Register", "Register", is_exponential=True, producer_id="sdrs")
                ]
                for exp_name in sorted(available_exponentials):
                    if exp_name not in ("!Repo", "!Register"):
                        exp_inputs.append(
                            LinearResource(exp_name, exp_name.lstrip("!"), is_exponential=True)
                        )
                if len(exp_inputs) == 1:
                    exp_inputs.append(
                        LinearResource("!VerifiedClaims", "VerifiedClaims", is_exponential=True)
                    )
                    available_exponentials.add("!VerifiedClaims")

                n_real = HTNNode(
                    node_id=f"htn_{act.act_id}_realize",
                    method_name="RealizeDiscourse",
                    organ="discourse",
                    act_id=act.act_id,
                    inputs=tuple(exp_inputs),
                    outputs=(LinearResource("TruthLockedProse", "TruthLockedProse", is_exponential=False),),
                    dependencies=tuple(last_verified_ids) if last_verified_ids else ((nodes[-1].node_id,) if nodes else ()),
                    params={
                        "mode": act.predicate,
                        "tone": sdrs.register.tone,
                        "bullet_count": sdrs.register.bullet_count,
                        "max_words": sdrs.register.max_words,
                    },
                )
                nodes.append(n_real)

        # Ensure every DAG terminates with a RealizeDiscourse node if none was explicitly added
        if not any(n.method_name == "RealizeDiscourse" for n in nodes):
            exp_inputs = [
                LinearResource("!Register", "Register", is_exponential=True, producer_id="sdrs")
            ]
            for exp_name in sorted(available_exponentials):
                if exp_name not in ("!Repo", "!Register"):
                    exp_inputs.append(
                        LinearResource(exp_name, exp_name.lstrip("!"), is_exponential=True)
                    )
            if len(exp_inputs) == 1:
                exp_inputs.append(
                    LinearResource("!VerifiedClaims", "VerifiedClaims", is_exponential=True)
                )
            nodes.append(
                HTNNode(
                    node_id="htn_final_realize",
                    method_name="RealizeDiscourse",
                    organ="discourse",
                    act_id="final",
                    inputs=tuple(exp_inputs),
                    outputs=(LinearResource("TruthLockedProse", "TruthLockedProse", is_exponential=False),),
                    dependencies=tuple(last_verified_ids) if last_verified_ids else ((nodes[-1].node_id,) if nodes else ()),
                    params={"tone": sdrs.register.tone},
                )
            )

        topo = tuple(n.node_id for n in nodes)
        valid, diags = self.verify_ill_typing(nodes)
        return LinearHTNDAG(
            sdrs=sdrs,
            nodes=tuple(nodes),
            topo_order=topo,
            ill_type_valid=valid,
            ill_diagnostics=tuple(diags),
        )

    @staticmethod
    def verify_ill_typing(nodes: Sequence[HTNNode]) -> tuple[bool, list[str]]:
        """Verify Intuitionistic Linear-Logic discipline:
        1. RealizeDiscourse only consumes `!` exponential verified inputs.
        2. Linear resources (non-`!`) are consumed at most once.
        3. Every dependency precedes its consumer in topological order.
        """
        diags: list[str] = []
        seen_ids: set[str] = set()
        consumed_linear: set[str] = set()

        for node in nodes:
            for dep in node.dependencies:
                if dep not in seen_ids:
                    diags.append(f"Topological violation: {node.node_id} depends on unseen {dep}")
            if node.method_name == "RealizeDiscourse":
                for inp in node.inputs:
                    if not inp.is_exponential:
                        diags.append(
                            f"ILL violation: RealizeDiscourse cannot consume unverified linear {inp.name}"
                        )
            for inp in node.inputs:
                if not inp.is_exponential and inp.producer_id != "env":
                    key = f"{inp.name}:{inp.producer_id}"
                    if key in consumed_linear:
                        diags.append(f"ILL linear double-consumption: {inp.name}")
                    consumed_linear.add(key)
            seen_ids.add(node.node_id)

        return (len(diags) == 0, diags)
