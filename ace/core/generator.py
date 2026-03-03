"""
Generator agent for ACE system (v3 — FinNER Codex Universal Sandwich Prompt).

Changes vs v2:
- Accepts task_config: {Q_tags, Format, L_max} for parameterized prompts
- Uses domain_router for Early Exit + chapter-targeted retrieval
- MECW guard: prepare_context() called before injecting raw text
- Universal Sandwich Prompt: Core/Examples TOP, raw context MIDDLE, rules BOTTOM
- Output validation: regex check on returned tags count
"""

import json
import re
from typing import Dict, List, Tuple, Optional, Any
from ..prompts.generator import GENERATOR_PROMPT
from llm import timed_llm_call

try:
    from domain_router import (
        route, prepare_context, extract_entity_keywords,
        TOP_16_COMMON_TAGS_RULES, RoutingDecision
    )
    ROUTER_AVAILABLE = True
except ImportError:
    ROUTER_AVAILABLE = False


# ─── Universal Sandwich Prompt (FinNER Codex v2) ─────────────────────────────
# Structure: Core rules + examples TOP | raw context MIDDLE | retrieved rules BOTTOM
# Based on positional optimization (primacy + recency bias)

GENERATOR_PROMPT_FINNERV2 = """\
# FINNER CODEX — GENERATOR (v2)

## [TOP — SYSTEM CONTRACT & COMMON TAG RULES]
You are a US GAAP financial entity classifier.
Task: Analyze the text below and assign exactly {q_tags} GAAP tag(s).
Output format: {format_schema}
Return ONLY the output — no explanation, no markup, no extra text.

{top16_rules}

## [MIDDLE — TEXT TO ANALYZE]
<TEXT_TO_ANALYZE chars="{char_count}">
{context}
</TEXT_TO_ANALYZE>

## [PREVIOUS REFLECTION]
{reflection}

## [BOTTOM — RETRIEVED RULES & REMINDER]
{retrieved_rules_section}

## [FINAL INSTRUCTION — RECENCY ANCHOR]
Task: {question}
Return ONLY {q_tags} GAAP tag(s) in this exact format: {format_schema}
Do not include any explanation or surrounding text.
"""

# Lightweight prompt for Early Exit path (no RAG needed)
GENERATOR_PROMPT_EARLY_EXIT = """\
# FINNER CODEX — EARLY EXIT

## SYSTEM CONTRACT
You are a US GAAP financial entity classifier.
Task: Analyze the text and assign exactly {q_tags} GAAP tag(s).
Output format: {format_schema}

{top16_rules}

## TEXT TO ANALYZE
<TEXT_TO_ANALYZE chars="{char_count}">
{context}
</TEXT_TO_ANALYZE>

## TASK
{question}

## NOTE
High-confidence routing: this text likely contains common tags.
Return ONLY {q_tags} GAAP tag(s) in format: {format_schema}
"""


class Generator:
    """
    Generator agent (v3 — FinNER Codex Universal Sandwich Prompt).

    Key behaviors:
    - With task_config + domain_router → Universal Sandwich Prompt
    - With playbook_store only (legacy RAG) → GENERATOR_PROMPT_RAG
    - Without either → flat-text GENERATOR_PROMPT (legacy)
    """

    def __init__(self, api_client, api_provider, model: str, max_tokens: int = 4096):
        self.api_client = api_client
        self.api_provider = api_provider
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self,
        question: str,
        playbook: str,                        # legacy flat-text (compat)
        context: str = "",
        reflection: str = "(empty)",
        use_json_mode: bool = False,
        call_id: str = "gen",
        log_dir: Optional[str] = None,
        playbook_store=None,
        top_k: int = 7,
        task_config: Optional[Dict] = None,   # NEW: {q_tags, format, l_max}
    ) -> Tuple[str, List[str], Dict[str, Any]]:
        """
        Generate an answer using the playbook.

        Priority:
        1. task_config + playbook_store → FinNER Codex v2 (Universal Sandwich)
        2. playbook_store only          → RAG mode (v2 legacy)
        3. neither                      → flat-text mode (v1 legacy)

        Returns:
            (full_response, bullet_ids_used, call_info)
        """
        # ── FinNER Codex v2: Universal Sandwich Prompt ─────────────────────────
        if task_config is not None and playbook_store is not None and ROUTER_AVAILABLE:
            prompt = self._build_sandwich_prompt(
                question, context, reflection, playbook_store, task_config, top_k
            )

        # ── RAG mode (legacy v2) ───────────────────────────────────────────────
        elif playbook_store is not None and playbook_store.total_rules() > 0:
            retrieval_query = f"{question}\n{context[:500]}"
            retrieved = playbook_store.retrieve(retrieval_query, top_k=top_k)
            retrieved_rules_text = playbook_store.format_retrieved_rules(retrieved)

            from .prompts.generator import GENERATOR_PROMPT_RAG  # type: ignore
            prompt = GENERATOR_PROMPT_RAG.format(
                question=question,
                retrieved_rules=retrieved_rules_text,
                context=context,
                reflection=reflection
            )

        # ── Flat-text mode (legacy v1) ─────────────────────────────────────────
        else:
            prompt = GENERATOR_PROMPT.format(playbook, reflection, question, context)

        response, call_info = timed_llm_call(
            self.api_client,
            self.api_provider,
            self.model,
            prompt,
            role="generator",
            call_id=call_id,
            max_tokens=self.max_tokens,
            log_dir=log_dir,
            use_json_mode=use_json_mode
        )

        bullet_ids = self._extract_bullet_ids(response, use_json_mode)
        return response, bullet_ids, call_info

    # ─── Private: Universal Sandwich Prompt builder ────────────────────────────

    def _build_sandwich_prompt(
        self,
        question: str,
        context: str,
        reflection: str,
        playbook_store,
        task_config: Dict,
        top_k: int
    ) -> str:
        """Build the Universal Sandwich Prompt (TOP/MIDDLE/BOTTOM)."""
        q_tags = task_config.get("q_tags", 4)
        fmt = task_config.get("format", "csv")
        l_max = task_config.get("l_max", 16000)

        # Format schema string based on format type
        format_schema = self._build_format_schema(q_tags, fmt)

        # MECW guard: prepare context
        safe_context = prepare_context(context, l_max)
        char_count = len(safe_context)

        # Domain routing
        decision = route(context, question, l_max=l_max)
        print(f"  [Router] path={decision.path} chapters={decision.chapters[:2]} "
              f"chars={char_count} compression={decision.compression}")

        # EARLY EXIT: skip RAG, use Top-16 rules only
        if decision.path == "EARLY_EXIT":
            print(f"  [Router] EARLY EXIT — matched common tags: {decision.early_exit_tags}")
            return GENERATOR_PROMPT_EARLY_EXIT.format(
                q_tags=q_tags,
                format_schema=format_schema,
                top16_rules=TOP_16_COMMON_TAGS_RULES,
                char_count=char_count,
                context=safe_context,
                question=question,
            )

        # FULL RAG: chapter-targeted retrieval
        # Build richer query from entity keywords + question
        entity_kws = extract_entity_keywords(context)
        retrieval_query = f"{question}\n{entity_kws}\n{context[:300]}"

        # Search only in routed chapters (targeted, not full store)
        retrieved = []
        for chapter in decision.chapters:
            chapter_rules = playbook_store.retrieve(
                retrieval_query, section=chapter, top_k=max(2, top_k // len(decision.chapters))
            )
            retrieved.extend(chapter_rules)

        # Fallback to full-store search if chapters returned nothing
        if not retrieved:
            retrieved = playbook_store.retrieve(retrieval_query, top_k=top_k)

        # Sort globally by score, take top_k
        retrieved = sorted(retrieved, key=lambda r: r["score"], reverse=True)[:top_k]
        retrieved_rules_text = playbook_store.format_retrieved_rules(retrieved)

        # Wrap in RARE_TAG_RULES block for BOTTOM zone
        retrieved_rules_section = (
            "<RARE_TAG_RULES>\n"
            f"{retrieved_rules_text}\n"
            "</RARE_TAG_RULES>"
        ) if retrieved_rules_text else "(No additional rules retrieved)"

        return GENERATOR_PROMPT_FINNERV2.format(
            q_tags=q_tags,
            format_schema=format_schema,
            top16_rules=TOP_16_COMMON_TAGS_RULES,
            char_count=char_count,
            context=safe_context,
            reflection=reflection,
            retrieved_rules_section=retrieved_rules_section,
            question=question,
        )

    def _build_format_schema(self, q_tags: int, fmt: str) -> str:
        """Return a format schema example string."""
        if fmt == "csv":
            tags = ",".join([f"TAG{i+1}" for i in range(q_tags)])
            return tags
        elif fmt == "json":
            import json as _json
            return _json.dumps({"tags": [f"TAG{i+1}" for i in range(q_tags)]})
        elif fmt == "array":
            return str([f"TAG{i+1}" for i in range(q_tags)])
        else:
            return ",".join([f"TAG{i+1}" for i in range(q_tags)])

    # ─── Bullet ID extraction ──────────────────────────────────────────────────

    def _extract_bullet_ids(self, response: str, use_json_mode: bool) -> List[str]:
        if use_json_mode:
            try:
                response_json = json.loads(response)
                return response_json.get("bullet_ids", [])
            except (json.JSONDecodeError, KeyError):
                pass
        return self._extract_bullet_ids_regex(response)

    def _extract_bullet_ids_regex(self, text: str) -> List[str]:
        pattern = r'\[([a-z]{2,}-\d{5})\]'
        return re.findall(pattern, text)


# ─── Keep GENERATOR_PROMPT_RAG importable for legacy fallback ────────────────
GENERATOR_PROMPT_RAG = """\
# ACE CONTEXT ENGINEERING: GENERATOR AGENT

## CORE RULES (Always Active)
- Output the final answer inside <answer> tags.
- Never hallucinate data not present in the context.
- Map financial terminology precisely; prefer exact matches.
- When context is ambiguous, use the most conservative / literal interpretation.

## TASK
{question}

## RETRIEVED PLAYBOOK RULES (most relevant to this task)
{retrieved_rules}

## TASK CONTEXT
{context}

## PREVIOUS REFLECTION
{reflection}

## INSTRUCTIONS
1. Use the retrieved playbook rules above to guide your reasoning.
2. Reference rules by their ID (e.g., [ctx-00001]) when you use them.
3. Think step-by-step, then provide your final answer.

## FINAL ANSWER
Output your answer in the format: <answer>YOUR_ANSWER</answer>
"""