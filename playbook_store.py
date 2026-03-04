"""
==============================================================================
playbook_store.py — Multi-tier Queryable Playbook Store
==============================================================================

Replaces the flat-text approach with a ChromaDB-backed vector store.
The playbook is no longer a single string in memory — it's a searchable
collection of rules, organized by chapter (section).

Architecture:
  - PlaybookStore: main class, wraps ChromaDB
  - Each playbook section = one ChromaDB collection
  - add() / retrieve() / delete() / merge() / get_toc()

Usage:
    store = PlaybookStore()
    store.add("context_clues_and_indicators", "When text says 'revolving credit', map to CreditFacility.", meta={"id": "ctx-00001"})
    rules = store.retrieve("what is a revolving credit facility", top_k=5)
"""

import re
import uuid
from typing import List, Dict, Optional, Any, Tuple

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("[WARNING] chromadb not installed. PlaybookStore will run in flat-text fallback mode.")

# ─── Section → slug mapping (mirrors existing playbook conventions) ───────────
SECTION_SLUGS = {
    "strategies_and_insights": "si",
    "formulas_and_calculations": "fc",
    "code_snippets_and_templates": "cst",
    "common_mistakes_to_avoid": "cm",
    "problem_solving_heuristics": "psh",
    "problem-solving_heuristics": "psh",
    "context_clues_and_indicators": "ctx",
    "others": "oth",
}

ALL_SECTIONS = list(SECTION_SLUGS.keys())

CORE_RULES = """## CORE RULES (Always Active)
- Output the final answer inside <answer> tags.
- Use JSON only when explicitly requested.
- Never hallucinate data not present in the context.
- Always map financial terminology precisely; prefer exact matches over approximations.
- When the context is ambiguous, pick the most conservative / literal interpretation.
"""


def _normalize_section(section: str) -> str:
    """Normalize a section name to a consistent slug key."""
    s = section.strip().lower().replace(" ", "_").replace("&", "and")
    # Tolerate both 'problem_solving' and 'problem-solving'
    if s not in SECTION_SLUGS:
        if "problem" in s and "heuristic" in s:
            return "problem_solving_heuristics"
        return "others"
    return s


class PlaybookStore:
    """
    Vector Database-backed playbook store with semantic retrieval.
    
    Each chapter (section) is a separate ChromaDB collection.
    Rules are stored as documents with embeddings for semantic search.
    """

    def __init__(self, persist_dir: str = "./playbook_db"):
        """
        Initialize PlaybookStore.
        
        Args:
            persist_dir: Directory to persist the ChromaDB data.
        """
        self.persist_dir = persist_dir
        self._toc: Dict[str, List[Dict]] = {s: [] for s in ALL_SECTIONS}
        self._next_id_counter = 1

        if CHROMADB_AVAILABLE:
            self._client = chromadb.PersistentClient(path=persist_dir)
            self._collections: Dict[str, Any] = {}
            for section in ALL_SECTIONS:
                col_name = f"playbook_{section}"
                try:
                    self._collections[section] = self._client.get_or_create_collection(
                        name=col_name,
                        metadata={"hnsw:space": "cosine"}
                    )
                except Exception as e:
                    print(f"[WARNING] Could not create collection {col_name}: {e}")
            print(f"[PlaybookStore] Initialized ChromaDB at {persist_dir}")
        else:
            # Fallback: in-memory list store (no semantic search, just keyword)
            self._collections = {s: [] for s in ALL_SECTIONS}
            print("[PlaybookStore] Running in fallback (in-memory) mode.")

    # ──────────────────────────────────────────────────────────────────────────
    # WRITE OPERATIONS
    # ──────────────────────────────────────────────────────────────────────────

    def add(self, section: str, content: str, rule_id: Optional[str] = None,
            metadata: Optional[Dict] = None) -> str:
        """
        Add a new rule to a chapter.
        
        Returns:
            The assigned rule ID.
        """
        section = _normalize_section(section)
        slug = SECTION_SLUGS.get(section, "oth")

        if rule_id is None:
            rule_id = f"{slug}-{self._next_id_counter:05d}"
            self._next_id_counter += 1

        meta = {
            "rule_id": rule_id,
            "section": section,
            "helpful": 0,
            "harmful": 0,
        }
        if metadata:
            meta.update(metadata)

        if CHROMADB_AVAILABLE:
            col = self._collections.get(section)
            if col:
                try:
                    col.add(
                        documents=[content],
                        metadatas=[meta],
                        ids=[rule_id]
                    )
                except Exception as e:
                    print(f"[PlaybookStore] Add error for {rule_id}: {e}")
        else:
            self._collections[section].append({"id": rule_id, "content": content, "meta": meta})

        # Update in-memory TOC entry
        self._toc[section].append({"id": rule_id, "content": content[:80]})
        print(f"  [PlaybookStore] Added rule {rule_id} → {section}")
        return rule_id

    def update(self, rule_id: str, new_content: str, section: str) -> bool:
        """Update the content of an existing rule."""
        section = _normalize_section(section)
        if CHROMADB_AVAILABLE:
            col = self._collections.get(section)
            if col:
                try:
                    col.update(ids=[rule_id], documents=[new_content])
                    # Sync TOC
                    for entry in self._toc.get(section, []):
                        if entry["id"] == rule_id:
                            entry["content"] = new_content[:80]
                    print(f"  [PlaybookStore] Updated rule {rule_id}")
                    return True
                except Exception as e:
                    print(f"[PlaybookStore] Update error for {rule_id}: {e}")
        else:
            for item in self._collections.get(section, []):
                if item["id"] == rule_id:
                    item["content"] = new_content
                    return True
        return False

    def delete(self, rule_id: str, section: str) -> bool:
        """Remove a rule by ID from its chapter."""
        section = _normalize_section(section)
        if CHROMADB_AVAILABLE:
            col = self._collections.get(section)
            if col:
                try:
                    col.delete(ids=[rule_id])
                    self._toc[section] = [e for e in self._toc.get(section, []) if e["id"] != rule_id]
                    print(f"  [PlaybookStore] Deleted rule {rule_id}")
                    return True
                except Exception as e:
                    print(f"[PlaybookStore] Delete error for {rule_id}: {e}")
        else:
            original = self._collections.get(section, [])
            self._collections[section] = [i for i in original if i["id"] != rule_id]
            return True
        return False

    def merge(self, rule_ids_to_remove: List[str], merged_content: str,
              section: str) -> str:
        """
        Remove source rules and add a single merged rule.
        
        Returns:
            The new merged rule's ID.
        """
        for rid in rule_ids_to_remove:
            self.delete(rid, section)
        return self.add(section, merged_content)

    def update_counts(self, rule_id: str, section: str, delta_helpful: int = 0, delta_harmful: int = 0):
        """Increment helpful/harmful counters for a rule."""
        section = _normalize_section(section)
        if CHROMADB_AVAILABLE:
            col = self._collections.get(section)
            if col:
                try:
                    result = col.get(ids=[rule_id], include=["metadatas"])
                    if result and result["metadatas"]:
                        meta = result["metadatas"][0]
                        meta["helpful"] = meta.get("helpful", 0) + delta_helpful
                        meta["harmful"] = meta.get("harmful", 0) + delta_harmful
                        col.update(ids=[rule_id], metadatas=[meta])
                except Exception as e:
                    print(f"[PlaybookStore] Count update error: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # SURVIVAL SCORING — Phase 6
    # ──────────────────────────────────────────────────────────────────────────

    def auto_prune(self, harmful_threshold: int = 3) -> List[Dict]:
        """
        Scan all collections and remove rules where:
          harmful > harmful_threshold AND harmful > helpful
        
        Returns:
            List of dicts describing pruned rules: [{id, section, helpful, harmful}]
        """
        pruned = []
        if not CHROMADB_AVAILABLE:
            return pruned

        for section, col in self._collections.items():
            if not col or col.count() == 0:
                continue
            try:
                # Fetch ALL rules in this section
                all_data = col.get(include=["metadatas"])
                if not all_data or not all_data["ids"]:
                    continue

                for rule_id, meta in zip(all_data["ids"], all_data["metadatas"]):
                    helpful = meta.get("helpful", 0)
                    harmful = meta.get("harmful", 0)

                    if harmful > harmful_threshold and harmful > helpful:
                        # PRUNE this rule
                        self.delete(rule_id, section)
                        pruned.append({
                            "id": rule_id, "section": section,
                            "helpful": helpful, "harmful": harmful
                        })
                        print(f"  🗑️ [AutoPrune] Removed {rule_id} "
                              f"(helpful={helpful}, harmful={harmful})")
            except Exception as e:
                print(f"[PlaybookStore] AutoPrune error in {section}: {e}")

        if pruned:
            print(f"  [AutoPrune] Total pruned: {len(pruned)} toxic rules")
        else:
            print(f"  [AutoPrune] No toxic rules found (threshold={harmful_threshold})")
        return pruned

    def get_all_rules_with_scores(self, section: Optional[str] = None) -> List[Dict]:
        """
        Return all rules with their helpful/harmful metadata.
        Useful for reporting and debugging score distributions.
        """
        results = []
        sections_to_scan = [_normalize_section(section)] if section else ALL_SECTIONS

        if CHROMADB_AVAILABLE:
            for sec in sections_to_scan:
                col = self._collections.get(sec)
                if not col or col.count() == 0:
                    continue
                try:
                    all_data = col.get(include=["documents", "metadatas"])
                    for rule_id, doc, meta in zip(
                        all_data["ids"], all_data["documents"], all_data["metadatas"]
                    ):
                        results.append({
                            "id": rule_id,
                            "section": sec,
                            "content": doc[:120],  # truncated for display
                            "helpful": meta.get("helpful", 0),
                            "harmful": meta.get("harmful", 0),
                        })
                except Exception as e:
                    print(f"[PlaybookStore] Score scan error in {sec}: {e}")

        return results

    def get_all_embeddings(self, section: Optional[str] = None) -> List[Dict]:
        """
        Return all rules with their embeddings for clustering.
        Used by SemanticMerger.
        """
        results = []
        sections_to_scan = [_normalize_section(section)] if section else ALL_SECTIONS

        if CHROMADB_AVAILABLE:
            for sec in sections_to_scan:
                col = self._collections.get(sec)
                if not col or col.count() == 0:
                    continue
                try:
                    all_data = col.get(include=["documents", "metadatas", "embeddings"])
                    if all_data and all_data.get("embeddings"):
                        for rule_id, doc, meta, emb in zip(
                            all_data["ids"], all_data["documents"],
                            all_data["metadatas"], all_data["embeddings"]
                        ):
                            results.append({
                                "id": rule_id,
                                "section": sec,
                                "content": doc,
                                "embedding": emb,
                                "helpful": meta.get("helpful", 0),
                                "harmful": meta.get("harmful", 0),
                            })
                except Exception as e:
                    print(f"[PlaybookStore] Embedding fetch error in {sec}: {e}")

        return results

    # ──────────────────────────────────────────────────────────────────────────
    # READ OPERATIONS
    # ──────────────────────────────────────────────────────────────────────────

    def retrieve(self, query: str, section: Optional[str] = None,
                 top_k: int = 5) -> List[Dict]:
        """
        Semantically retrieve the top-K most relevant rules.
        
        Args:
            query: Natural language query (the current question/task).
            section: If provided, restrict search to this chapter only.
            top_k: Number of rules to retrieve.
            
        Returns:
            List of dicts with keys: id, content, section, score.
        """
        results = []
        sections_to_search = [_normalize_section(section)] if section else ALL_SECTIONS

        if CHROMADB_AVAILABLE:
            for sec in sections_to_search:
                col = self._collections.get(sec)
                if col and col.count() > 0:
                    try:
                        k = min(top_k, col.count())
                        res = col.query(
                            query_texts=[query],
                            n_results=k,
                            include=["documents", "metadatas", "distances"]
                        )
                        for doc, meta, dist in zip(
                            res["documents"][0],
                            res["metadatas"][0],
                            res["distances"][0]
                        ):
                            results.append({
                                "id": meta.get("rule_id", "unknown"),
                                "content": doc,
                                "section": sec,
                                "score": 1.0 - dist,  # cosine → similarity
                                "helpful": meta.get("helpful", 0),
                                "harmful": meta.get("harmful", 0),
                            })
                    except Exception as e:
                        print(f"[PlaybookStore] Retrieve error in {sec}: {e}")
        else:
            # Fallback: return all rules (no ranking)
            for sec in sections_to_search:
                for item in self._collections.get(sec, []):
                    results.append({
                        "id": item["id"],
                        "content": item["content"],
                        "section": sec,
                        "score": 1.0,
                        "helpful": item["meta"].get("helpful", 0),
                        "harmful": item["meta"].get("harmful", 0),
                    })

        # Sort by score descending, take top_k globally
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def get_toc(self) -> str:
        """
        Return the Table of Contents as a compact text string.
        Lists chapter names and rule counts.
        """
        lines = ["## PLAYBOOK TABLE OF CONTENTS"]
        total = 0
        for section in ALL_SECTIONS:
            if CHROMADB_AVAILABLE:
                col = self._collections.get(section)
                count = col.count() if col else 0
            else:
                count = len(self._collections.get(section, []))
            if count > 0:
                label = section.replace("_", " ").title()
                lines.append(f"  • {label}: {count} rules")
                total += count
        lines.append(f"  TOTAL: {total} rules across {len(ALL_SECTIONS)} sections")
        return "\n".join(lines)

    def format_retrieved_rules(self, rules: List[Dict]) -> str:
        """Format retrieved rules as a compact context string for the LLM."""
        if not rules:
            return "(No relevant rules retrieved)"
        lines = ["## RETRIEVED PLAYBOOK RULES (most relevant first)"]
        for i, r in enumerate(rules, 1):
            lines.append(f"[{r['id']}] helpful={r['helpful']} harmful={r['harmful']} :: {r['content']}")
        return "\n".join(lines)

    def load_from_flat_text(self, flat_playbook: str):
        """
        Bootstrap: migrate an existing flat-text playbook into the vector store.
        Parses section headers and bullet lines.
        """
        current_section = "others"
        bullet_pattern = re.compile(r'\[([^\]]+)\]\s*helpful=(\d+)\s*harmful=(\d+)\s*::\s*(.*)')
        imported = 0

        for line in flat_playbook.split("\n"):
            line = line.strip()
            if line.startswith("##") and not line.startswith("###"):
                header = line[2:].strip()
                current_section = _normalize_section(header)
            elif line:
                m = bullet_pattern.match(line)
                if m:
                    rule_id, helpful, harmful, content = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
                    self.add(
                        section=current_section,
                        content=content,
                        rule_id=rule_id,
                        metadata={"helpful": helpful, "harmful": harmful}
                    )
                    # Keep ID counter in sync
                    id_match = re.search(r'-(\d+)$', rule_id)
                    if id_match:
                        self._next_id_counter = max(self._next_id_counter, int(id_match.group(1)) + 1)
                    imported += 1

        print(f"[PlaybookStore] Migrated {imported} rules from flat-text playbook.")

    def total_rules(self) -> int:
        """Return the total number of rules stored."""
        if CHROMADB_AVAILABLE:
            return sum(col.count() for col in self._collections.values() if col)
        return sum(len(v) for v in self._collections.values())

    def __repr__(self):
        return f"PlaybookStore(total_rules={self.total_rules()}, db={self.persist_dir})"
