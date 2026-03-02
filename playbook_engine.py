"""
==============================================================================
playbook_engine.py - Dynamic AI Playbook (Multi-tier Memory)
==============================================================================

Implements the "Queryable Book" architecture:
  Tier 1: Core Rules (Preface) - cached system instructions
  Tier 2: Table of Contents - lightweight routing index
  Tier 3: Chapters - FAISS vector database storing playbook rules

Reference: dynamic_ai_playbook_design.md
"""
import os
import re
import json
import numpy as np
import faiss
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
from playbook_utils import parse_playbook_line, format_playbook_line
from utils import get_section_slug


# ---------------------------------------------------------------------------
# Tier 1: Core Rules (Preface)
# ---------------------------------------------------------------------------
DEFAULT_CORE_RULES = """You are an analysis expert. Follow these IMMUTABLE rules:
1. Never hallucinate facts. If uncertain, state uncertainty explicitly.
2. Always show step-by-step reasoning before giving a final answer.
3. Output valid JSON when requested. No markdown wrapping.
4. Apply relevant playbook strategies and avoid known common mistakes.
5. Double-check all calculations and logic."""


# ---------------------------------------------------------------------------
# Tier 2: Table of Contents - Chapter definitions
# ---------------------------------------------------------------------------
DEFAULT_CHAPTERS: Dict[str, Dict[str, Any]] = {
    "strategies_and_insights": {
        "title": "Strategies & Insights",
        "description": "General strategies, heuristics and domain insights for solving problems.",
        "slug": "fin",
    },
    "formulas_and_calculations": {
        "title": "Formulas & Calculations",
        "description": "Mathematical formulas, calculation procedures, unit conversions.",
        "slug": "calc",
    },
    "code_snippets_and_templates": {
        "title": "Code Snippets & Templates",
        "description": "Reusable code patterns, templates, programming techniques.",
        "slug": "code",
    },
    "common_mistakes_to_avoid": {
        "title": "Common Mistakes to Avoid",
        "description": "Known pitfalls, traps, and errors to watch out for.",
        "slug": "err",
    },
    "problem_solving_heuristics": {
        "title": "Problem-Solving Heuristics",
        "description": "Step-by-step problem solving approaches and decision frameworks.",
        "slug": "prob",
    },
    "context_clues_and_indicators": {
        "title": "Context Clues & Indicators",
        "description": "Signals, patterns and contextual cues that guide interpretation.",
        "slug": "ctx",
    },
    "others": {
        "title": "Others",
        "description": "Miscellaneous rules that don't fit other categories.",
        "slug": "misc",
    },
}


class DynamicPlaybook:
    """
    The 'Queryable Book' — a 3-tier memory system for playbook rules.

    Usage::

        dp = DynamicPlaybook()
        dp.load_from_text(old_playbook_string)   # bootstrap from legacy format

        # At query time:
        context_prompt = dp.assemble_prompt(
            question="What is the NPV?",
            task_context="Given cash flows ...",
            reflection="(empty)",
        )
        # -> returns a positionally-optimised prompt string

        # After curation:
        dp.add_rule("common_mistakes_to_avoid", "Always discount at period rate, not annual.")
    """

    # ---- construction ----
    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        core_rules: str = DEFAULT_CORE_RULES,
        chapters: Optional[Dict[str, Dict[str, Any]]] = None,
        persist_dir: Optional[str] = None,
    ):
        """
        Args:
            embedding_model_name: sentence-transformers model id.
            core_rules: Tier 1 system prompt text.
            chapters: Tier 2 chapter definitions (default: DEFAULT_CHAPTERS).
            persist_dir: if given, index + metadata are saved/loaded here.
        """
        self.core_rules = core_rules
        self.chapters = chapters or dict(DEFAULT_CHAPTERS)
        self.persist_dir = persist_dir

        # Embedding model (lazy-loaded on first use)
        self._embedding_model_name = embedding_model_name
        self._embedding_model: Optional[SentenceTransformer] = None

        # Tier 3 storage: parallel arrays + FAISS index
        self._rules: List[Dict[str, Any]] = []  # metadata per rule
        self._embeddings: Optional[np.ndarray] = None
        self._faiss_index: Optional[faiss.IndexFlatIP] = None
        self._next_global_id: int = 1

        # Chapter embedding cache (for routing)
        self._chapter_embeddings: Optional[np.ndarray] = None
        self._chapter_keys: List[str] = []

        if persist_dir and os.path.isdir(persist_dir):
            self._load(persist_dir)

    # ---- lazy model loader ----
    @property
    def embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            print(f"[DynamicPlaybook] Loading embedding model: {self._embedding_model_name} ...")
            self._embedding_model = SentenceTransformer(self._embedding_model_name)
        return self._embedding_model

    # ------------------------------------------------------------------
    # Tier 2 helpers: build chapter embeddings for routing
    # ------------------------------------------------------------------
    def _ensure_chapter_embeddings(self):
        if self._chapter_embeddings is not None:
            return
        descriptions = []
        keys = []
        for key, ch in self.chapters.items():
            descriptions.append(f"{ch['title']}. {ch['description']}")
            keys.append(key)
        self._chapter_embeddings = self.embedding_model.encode(
            descriptions, normalize_embeddings=True
        )
        self._chapter_keys = keys

    def route(self, query: str, top_k: int = 2) -> List[str]:
        """
        Tier 2 – Routing: determine which chapter(s) a query belongs to.

        Returns a list of chapter keys ranked by relevance.
        """
        self._ensure_chapter_embeddings()
        q_emb = self.embedding_model.encode([query], normalize_embeddings=True)
        scores = (q_emb @ self._chapter_embeddings.T)[0]
        ranked = np.argsort(-scores)
        return [self._chapter_keys[i] for i in ranked[:top_k]]

    # ------------------------------------------------------------------
    # Tier 3: Vector Store operations
    # ------------------------------------------------------------------
    def _rebuild_index(self):
        """(Re-)build FAISS index from current embeddings."""
        if len(self._rules) == 0:
            self._faiss_index = None
            self._embeddings = None
            return
        texts = [r["content"] for r in self._rules]
        self._embeddings = self.embedding_model.encode(texts, normalize_embeddings=True).astype("float32")
        dim = self._embeddings.shape[1]
        self._faiss_index = faiss.IndexFlatIP(dim)
        self._faiss_index.add(self._embeddings)

    def add_rule(
        self,
        chapter: str,
        content: str,
        helpful: int = 0,
        harmful: int = 0,
        bullet_id: Optional[str] = None,
    ) -> str:
        """
        Add a new rule to Tier 3 (a specific chapter).

        Returns the assigned bullet_id.
        """
        if chapter not in self.chapters:
            print(f"[DynamicPlaybook] Warning: chapter '{chapter}' unknown, using 'others'")
            chapter = "others"

        if bullet_id is None:
            slug = self.chapters[chapter]["slug"]
            bullet_id = f"{slug}-{self._next_global_id:05d}"
            self._next_global_id += 1

        rule = {
            "id": bullet_id,
            "chapter": chapter,
            "content": content,
            "helpful": helpful,
            "harmful": harmful,
        }
        self._rules.append(rule)
        self._rebuild_index()

        # If new chapter was created dynamically, register it
        if chapter not in self.chapters:
            self.chapters[chapter] = {
                "title": chapter.replace("_", " ").title(),
                "description": f"Auto-created chapter for {chapter}",
                "slug": get_section_slug(chapter),
            }
            self._chapter_embeddings = None  # invalidate cache

        return bullet_id

    def retrieve(
        self,
        query: str,
        chapters: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Tier 3 – Targeted Retrieval: fetch the most relevant rules.

        Args:
            query: the search query (usually the user question).
            chapters: restrict search to these chapters (from Tier 2 routing).
                      If None, search all.
            top_k: how many rules to return.
        """
        if self._faiss_index is None or len(self._rules) == 0:
            return []

        q_emb = self.embedding_model.encode([query], normalize_embeddings=True).astype("float32")
        # Retrieve more candidates if filtering by chapter
        search_k = min(top_k * 3, len(self._rules)) if chapters else top_k
        scores, indices = self._faiss_index.search(q_emb, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            rule = self._rules[idx]
            if chapters and rule["chapter"] not in chapters:
                continue
            results.append({**rule, "score": float(score)})
            if len(results) >= top_k:
                break
        return results

    # ------------------------------------------------------------------
    # Step 4: Self-update path (used by Curator)
    # ------------------------------------------------------------------
    def update_rule_counts(self, bullet_id: str, tag: str):
        """Increment helpful/harmful count for a bullet (Counter layer)."""
        for rule in self._rules:
            if rule["id"] == bullet_id:
                if tag == "helpful":
                    rule["helpful"] += 1
                elif tag == "harmful":
                    rule["harmful"] += 1
                return
        print(f"[DynamicPlaybook] Warning: bullet '{bullet_id}' not found for count update")

    def apply_curator_operations(self, operations: List[Dict[str, Any]]) -> int:
        """
        Apply a list of curator operations (ADD, UPDATE, DELETE, etc.).

        Returns the number of operations applied.
        """
        applied = 0
        for op in operations:
            op_type = op.get("type", "").upper()
            if op_type == "ADD":
                section = op.get("section", "others")
                section_key = section.lower().replace(" ", "_").replace("&", "and").replace("-", "_")
                content = op.get("content", "")
                if content:
                    self.add_rule(section_key, content)
                    applied += 1
            elif op_type == "UPDATE":
                bid = op.get("bullet_id", "")
                new_content = op.get("content", "")
                for rule in self._rules:
                    if rule["id"] == bid:
                        rule["content"] = new_content
                        applied += 1
                        break
                self._rebuild_index()
            elif op_type == "DELETE":
                bid = op.get("bullet_id", "")
                self._rules = [r for r in self._rules if r["id"] != bid]
                self._rebuild_index()
                applied += 1
        return applied

    # ------------------------------------------------------------------
    # Context Assembly (Positional Optimisation)
    # ------------------------------------------------------------------
    def assemble_prompt(
        self,
        question: str,
        task_context: str = "",
        reflection: str = "(empty)",
        top_k: int = 5,
        route_top_k: int = 2,
    ) -> str:
        """
        Build a positionally-optimised prompt following the design doc:

        [CONTEXT CACHE]  - Core Rules (Tier 1)
        [HEAD]           - Goal + top-ranked rules
        [MIDDLE]         - Background context + lower-ranked rules
        [TAIL]           - Repeat goal + output format
        """
        # --- Step 1: Route ---
        routed_chapters = self.route(question, top_k=route_top_k) if self._rules else []

        # --- Step 2: Retrieve ---
        retrieved = self.retrieve(question, chapters=routed_chapters, top_k=top_k)

        # Split into primary (top 2) and secondary
        primary_rules = retrieved[:2]
        secondary_rules = retrieved[2:]

        # Format rules
        def fmt(rules):
            lines = []
            for r in rules:
                lines.append(f"[{r['id']}] helpful={r['helpful']} harmful={r['harmful']} :: {r['content']}")
            return "\n".join(lines) if lines else "(no rules retrieved)"

        primary_text = fmt(primary_rules)
        secondary_text = fmt(secondary_rules)

        # --- Step 3: Assemble ---
        prompt_parts = []

        # [CONTEXT CACHE / TIER 1]
        prompt_parts.append(f"=== SYSTEM RULES (IMMUTABLE) ===\n{self.core_rules}\n")

        # [HEAD] – Goal + most relevant rules
        prompt_parts.append("=== PRIMARY TASK ===")
        prompt_parts.append(f"Question: {question}\n")
        if primary_rules:
            prompt_parts.append(f"Most Relevant Playbook Rules:\n{primary_text}\n")

        # [MIDDLE] – Context + secondary rules
        if task_context:
            prompt_parts.append(f"Context:\n{task_context}\n")
        if reflection and reflection != "(empty)":
            prompt_parts.append(f"Reflection from previous attempt:\n{reflection}\n")
        if secondary_rules:
            prompt_parts.append(f"Additional Playbook Rules:\n{secondary_text}\n")

        # [TAIL] – Repeat goal + output format
        prompt_parts.append("=== ANSWER THE QUESTION ===")
        prompt_parts.append(f"Question (reminder): {question}")
        prompt_parts.append(
            'Answer in this exact JSON format:\n'
            '{\n'
            '  "reasoning": "[Your chain of thought / reasoning / thinking process]",\n'
            '  "bullet_ids": ["calc-00001", "fin-00002"],\n'
            '  "final_answer": "[Your concise final answer here]"\n'
            '}\n---'
        )

        return "\n".join(prompt_parts)

    # ------------------------------------------------------------------
    # Serialise / deserialise
    # ------------------------------------------------------------------
    def save(self, directory: Optional[str] = None):
        """Persist the playbook data to disk."""
        d = directory or self.persist_dir
        if not d:
            raise ValueError("No persist_dir specified")
        os.makedirs(d, exist_ok=True)

        meta = {
            "core_rules": self.core_rules,
            "chapters": self.chapters,
            "rules": self._rules,
            "next_global_id": self._next_global_id,
        }
        with open(os.path.join(d, "playbook_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        if self._embeddings is not None:
            np.save(os.path.join(d, "embeddings.npy"), self._embeddings)

        print(f"[DynamicPlaybook] Saved {len(self._rules)} rules to {d}")

    def _load(self, directory: str):
        meta_path = os.path.join(directory, "playbook_meta.json")
        if not os.path.isfile(meta_path):
            return
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.core_rules = meta.get("core_rules", self.core_rules)
        self.chapters = meta.get("chapters", self.chapters)
        self._rules = meta.get("rules", [])
        self._next_global_id = meta.get("next_global_id", 1)

        emb_path = os.path.join(directory, "embeddings.npy")
        if os.path.isfile(emb_path):
            self._embeddings = np.load(emb_path)
            dim = self._embeddings.shape[1]
            self._faiss_index = faiss.IndexFlatIP(dim)
            self._faiss_index.add(self._embeddings)
        else:
            self._rebuild_index()

        print(f"[DynamicPlaybook] Loaded {len(self._rules)} rules from {directory}")

    # ------------------------------------------------------------------
    # Legacy bridge: load from old text-based playbook
    # ------------------------------------------------------------------
    def load_from_text(self, playbook_text: str):
        """
        Import rules from the legacy flat-text playbook format.

        Parses lines like:
          [calc-00001] helpful=3 harmful=0 :: Some rule text
        and inserts them into the vector store.
        """
        current_section = "others"
        lines = playbook_text.strip().split("\n")
        imported = 0

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("##"):
                # Section header
                header = stripped[2:].strip()
                current_section = header.lower().replace(" ", "_").replace("&", "and").replace("-", "_")
                continue
            parsed = parse_playbook_line(stripped)
            if parsed:
                self.add_rule(
                    chapter=current_section,
                    content=parsed["content"],
                    helpful=parsed["helpful"],
                    harmful=parsed["harmful"],
                    bullet_id=parsed["id"],
                )
                imported += 1

        print(f"[DynamicPlaybook] Imported {imported} rules from legacy playbook text")

    # ------------------------------------------------------------------
    # Export back to legacy text format (for backward compatibility)
    # ------------------------------------------------------------------
    def export_to_text(self) -> str:
        """
        Export the current rules back to the legacy flat-text playbook format.
        """
        sections: Dict[str, List[str]] = {}
        for rule in self._rules:
            ch = rule["chapter"]
            line = format_playbook_line(rule["id"], rule["helpful"], rule["harmful"], rule["content"])
            sections.setdefault(ch, []).append(line)

        lines = []
        # Use canonical chapter order
        for key in self.chapters:
            title = self.chapters[key]["title"]
            lines.append(f"## {title.upper()}")
            for bullet in sections.get(key, []):
                lines.append(bullet)
            lines.append("")  # blank line

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Stats (compatible with old get_playbook_stats)
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        """Return statistics compatible with the old playbook_utils.get_playbook_stats."""
        stats = {
            "total_bullets": len(self._rules),
            "high_performing": 0,
            "problematic": 0,
            "unused": 0,
            "by_section": {},
        }
        for rule in self._rules:
            h, d = rule["helpful"], rule["harmful"]
            if h > 5 and d < 2:
                stats["high_performing"] += 1
            elif d >= h and d > 0:
                stats["problematic"] += 1
            elif h + d == 0:
                stats["unused"] += 1

            ch = rule["chapter"]
            if ch not in stats["by_section"]:
                stats["by_section"][ch] = {"count": 0, "helpful": 0, "harmful": 0}
            stats["by_section"][ch]["count"] += 1
            stats["by_section"][ch]["helpful"] += h
            stats["by_section"][ch]["harmful"] += d

        return stats

    @property
    def next_global_id(self) -> int:
        return self._next_global_id

    @next_global_id.setter
    def next_global_id(self, value: int):
        self._next_global_id = value

    def __len__(self):
        return len(self._rules)

    def __repr__(self):
        return f"DynamicPlaybook(rules={len(self._rules)}, chapters={len(self.chapters)})"
