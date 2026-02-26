"""
Dynamic Curator agent for ACE system.
Updates the DynamicPlaybook (vector store) instead of a flat text string.
"""

import json
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from ..prompts.curator import CURATOR_PROMPT, CURATOR_PROMPT_NO_GT
from playbook_utils import extract_json_from_text
from logger import log_curator_failure, log_curator_operation_diff, log_playbook_diff
from llm import timed_llm_call


class DynamicCurator:
    """
    Curator agent that manages the DynamicPlaybook by adding, updating,
    and deleting rules in the vector store based on reflection feedback.
    """

    def __init__(self, api_client, api_provider, model: str, max_tokens: int = 4096):
        self.api_client = api_client
        self.api_provider = api_provider
        self.model = model
        self.max_tokens = max_tokens

    def curate(
        self,
        playbook,  # DynamicPlaybook instance
        recent_reflection: str,
        question_context: str,
        current_step: int,
        total_samples: int,
        token_budget: int,
        use_ground_truth: bool = True,
        use_json_mode: bool = False,
        call_id: str = "curate",
        log_dir: Optional[str] = None,
    ) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Curate the DynamicPlaybook based on reflection feedback.

        Returns:
            Tuple of (num_operations_applied, operations_list, call_info)
        """
        # Get stats & export text view for the curator prompt
        playbook_stats = playbook.get_stats()
        stats_str = json.dumps(playbook_stats, indent=2)

        # Export current rules as text for the curator to see
        current_playbook_text = playbook.export_to_text()

        # Select prompt template
        if use_ground_truth:
            prompt = CURATOR_PROMPT.format(
                current_step=current_step,
                total_samples=total_samples,
                token_budget=token_budget,
                playbook_stats=stats_str,
                recent_reflection=recent_reflection,
                current_playbook=current_playbook_text,
                question_context=question_context,
            )
        else:
            prompt = CURATOR_PROMPT_NO_GT.format(
                current_step=current_step,
                total_samples=total_samples,
                token_budget=token_budget,
                playbook_stats=stats_str,
                recent_reflection=recent_reflection,
                current_playbook=current_playbook_text,
                question_context=question_context,
            )

        # Make the LLM call
        response, call_info = timed_llm_call(
            self.api_client,
            self.api_provider,
            self.model,
            prompt,
            role="curator",
            call_id=call_id,
            max_tokens=self.max_tokens,
            log_dir=log_dir,
            use_json_mode=use_json_mode,
        )

        # Handle empty response
        if response.startswith("INCORRECT_DUE_TO_EMPTY_RESPONSE"):
            print("[SKIP] Skipping curator operation due to empty response")
            if log_dir:
                log_curator_failure(log_dir, current_step, "empty_response", response[:200], 0)
            return 0, [], call_info

        # Parse operations
        try:
            if not response or response.strip() == "":
                raise ValueError("Curator returned an empty string")

            operations_info = self._extract_and_validate_operations(response)
            if not operations_info or "operations" not in operations_info:
                raise ValueError("Curator response missing 'operations' field")

            operations = operations_info["operations"]
            print(f"✅ Curator JSON validated: {len(operations)} operations")

            # Snapshot for diff log
            text_before = playbook.export_to_text()

            # Apply operations to DynamicPlaybook
            applied = playbook.apply_curator_operations(operations)

            # Log diffs
            if log_dir:
                text_after = playbook.export_to_text()
                try:
                    log_playbook_diff(
                        log_dir=str(Path(log_dir).parent),
                        step=current_step,
                        playbook_before=text_before,
                        playbook_after=text_after,
                        operations=operations,
                    )
                except Exception as e:
                    print(f"[WARNING] Failed to log playbook diff: {e}")

                for op in operations:
                    try:
                        log_curator_operation_diff(
                            str(Path(log_dir).parent), op, text_before, call_id
                        )
                    except Exception as e:
                        print(f"Warning: Failed to log curator op diff: {e}")

            for op in operations:
                op_type = op.get("type", "UNKNOWN") if isinstance(op, dict) else "INVALID"
                op_reason = op.get("reason", "No reason") if isinstance(op, dict) else "Invalid format"
                print(f"  - {op_type}: {op_reason}")

            return applied, operations, call_info

        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            print(f"[ERROR] Curator JSON parsing failed: {e}")
            print(f"📄 Raw response preview: {response[:300] if response else 'NONE'}...")
            if log_dir:
                log_curator_failure(log_dir, current_step, "json_parse_error", str(e), response[:1000] if response else "NONE")
            return 0, [], call_info

        except Exception as e:
            print(f"❌ Curator operation failed: {e}")
            if log_dir:
                log_curator_failure(log_dir, current_step, "operation_error", response, 0, str(e))
            return 0, [], call_info

    def _extract_and_validate_operations(self, response: str) -> Dict[str, Any]:
        """Extract and validate operations from curator response."""
        operations_info = extract_json_from_text(response, "operations")

        if not operations_info:
            raise ValueError("Failed to extract valid JSON from curator response")

        if "reasoning" not in operations_info:
            raise ValueError("JSON missing required 'reasoning' field")

        if "operations" not in operations_info:
            raise ValueError("JSON missing required 'operations' field")

        if not isinstance(operations_info["reasoning"], str):
            raise ValueError("'reasoning' field must be a string")

        if not isinstance(operations_info["operations"], list):
            raise ValueError("'operations' field must be a list")

        for i, op in enumerate(operations_info["operations"]):
            if not isinstance(op, dict):
                raise ValueError(f"Operation {i} must be a dictionary")
            if "type" not in op:
                raise ValueError(f"Operation {i} missing required 'type' field")
            op_type = op["type"]
            if op_type not in ["ADD", "UPDATE", "MERGE", "DELETE", "CREATE_META"]:
                print(f"Warning: Operation type '{op_type}' may not be fully supported")
            if op_type == "ADD":
                required = {"type", "section", "content"}
                missing = required - set(op.keys())
                if missing:
                    raise ValueError(f"ADD op {i} missing fields: {list(missing)}")

        return operations_info
