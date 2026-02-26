"""
Dynamic Generator agent for ACE system.
Uses DynamicPlaybook for context-optimized prompt assembly instead
of concatenating the entire playbook text.
"""

import json
import re
from typing import Dict, List, Tuple, Optional, Any
from llm import timed_llm_call


class DynamicGenerator:
    """
    Generator agent that produces answers using the Dynamic Playbook's
    multi-tier memory system for context assembly.
    """

    def __init__(self, api_client, api_provider, model: str, max_tokens: int = 4096):
        self.api_client = api_client
        self.api_provider = api_provider
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self,
        question: str,
        playbook,  # DynamicPlaybook instance
        context: str = "",
        reflection: str = "(empty)",
        use_json_mode: bool = False,
        call_id: str = "gen",
        log_dir: Optional[str] = None,
        top_k: int = 5,
    ) -> Tuple[str, List[str], Dict[str, Any]]:
        """
        Generate an answer using DynamicPlaybook's assemble_prompt.

        Args:
            question: The question to answer
            playbook: DynamicPlaybook instance (NOT a string)
            context: Additional context for the question
            reflection: Previous reflection content
            use_json_mode: Whether to use JSON mode
            call_id: Unique identifier for this call
            log_dir: Directory for logging
            top_k: How many rules to retrieve from the vector store

        Returns:
            Tuple of (full_response, bullet_ids_used, call_info)
        """
        # Use DynamicPlaybook to assemble an optimised prompt
        prompt = playbook.assemble_prompt(
            question=question,
            task_context=context,
            reflection=reflection,
            top_k=top_k,
        )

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

        # Extract bullet IDs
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
        pattern = r'\[([a-z]{3,}-\d{5})\]'
        return re.findall(pattern, text)
