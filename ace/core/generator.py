"""
Generator agent for ACE system (v2 — RAG-enabled).
Generates answers using semantically retrieved playbook rules
rather than loading the full playbook into the prompt.
"""

import json
import re
from typing import Dict, List, Tuple, Optional, Any
from ..prompts.generator import GENERATOR_PROMPT
from llm import timed_llm_call

# Positional optimization: rules placed at top/bottom are recalled better
GENERATOR_PROMPT_RAG = """# ACE CONTEXT ENGINEERING: GENERATOR AGENT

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


class Generator:
    """
    Generator agent that produces answers to questions using knowledge
    from a playbook and previous reflections.
    Supports both legacy flat-text playbook and new PlaybookStore (RAG mode).
    """
    
    def __init__(self, api_client, api_provider, model: str, max_tokens: int = 4096):
        self.api_client = api_client
        self.api_provider = api_provider
        self.model = model
        self.max_tokens = max_tokens
    
    def generate(
        self,
        question: str,
        playbook: str,                        # legacy flat-text (kept for compatibility)
        context: str = "",
        reflection: str = "(empty)",
        use_json_mode: bool = False,
        call_id: str = "gen",
        log_dir: Optional[str] = None,
        playbook_store=None,                  # NEW: PlaybookStore for RAG
        top_k: int = 7                        # Number of rules to retrieve
    ) -> Tuple[str, List[str], Dict[str, Any]]:
        """
        Generate an answer to a question using the playbook.
        
        If `playbook_store` is provided, semantically retrieves the top-K
        most relevant rules (RAG mode) instead of injecting the full playbook.
        Falls back to legacy flat-text behavior when `playbook_store` is None.
        
        Returns:
            Tuple of (full_response, bullet_ids_used, call_info)
        """
        if playbook_store is not None and playbook_store.total_rules() > 0:
            # ── RAG MODE ──────────────────────────────────────────────────────
            # Combine question + context as retrieval query for better signal
            retrieval_query = f"{question}\n{context[:500]}"
            retrieved = playbook_store.retrieve(retrieval_query, top_k=top_k)
            retrieved_rules_text = playbook_store.format_retrieved_rules(retrieved)

            prompt = GENERATOR_PROMPT_RAG.format(
                question=question,
                retrieved_rules=retrieved_rules_text,
                context=context,
                reflection=reflection
            )
        else:
            # ── LEGACY FLAT-TEXT MODE ──────────────────────────────────────────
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
    
    def _extract_bullet_ids(self, response: str, use_json_mode: bool) -> List[str]:
        bullet_ids = []
        if use_json_mode:
            try:
                response_json = json.loads(response)
                bullet_ids = response_json.get("bullet_ids", [])
            except (json.JSONDecodeError, KeyError):
                bullet_ids = self._extract_bullet_ids_regex(response)
        else:
            bullet_ids = self._extract_bullet_ids_regex(response)
        return bullet_ids
    
    def _extract_bullet_ids_regex(self, text: str) -> List[str]:
        pattern = r'\[([a-z]{2,}-\d{5})\]'
        matches = re.findall(pattern, text)
        return matches