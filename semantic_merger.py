"""
==============================================================================
semantic_merger.py — Semantic Cluster Merging for ACE Playbook (Phase 6)
==============================================================================

Groups semantically similar rules using cosine similarity on ChromaDB embeddings,
then uses LLM to extract a single Root Cause principle to replace the cluster.

Part of Method A (Grow-and-Refine) architecture.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from llm import timed_llm_call


# ── Merge Prompt ─────────────────────────────────────────────────────────────
MERGE_PROMPT = """You are a senior knowledge-base curator. Below are {n_rules} rules from a domain-specific playbook that address **very similar issues**.

## RULES TO MERGE
{rules_text}

## YOUR TASK
These rules are near-duplicates or very closely related. Extract ONE concise, atomic Root Cause principle that captures the essence of ALL of them.

REQUIREMENTS:
1. The merged rule must be SELF-CONTAINED — a reader should understand it without seeing the originals.
2. Preserve ALL concrete examples, tag names, regex patterns, and unit-test cases from the originals.
3. If rules contradict each other, prefer the one with higher helpful score.
4. Output ONLY the merged rule text. No commentary, no JSON wrapper.
5. Keep the tone professional and prescriptive (e.g., "Always map X to Y when Z is present").
"""


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class SemanticMerger:
    """
    Semantic Cluster Merging for the ACE Playbook.
    
    Workflow:
    1. find_clusters() — group rules by cosine similarity within each section
    2. merge_cluster() — use LLM to extract root-cause from each cluster
    3. run()          — orchestrate the full merge cycle
    """

    def __init__(
        self,
        similarity_threshold: float = 0.88,
        min_cluster_size: int = 3,
        max_cluster_size: int = 5,
    ):
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.max_cluster_size = max_cluster_size

    def find_clusters(self, playbook_store) -> Dict[str, List[List[Dict]]]:
        """
        Find clusters of semantically similar rules within each section.
        
        Uses a greedy single-linkage approach:
        1. For each section, get all embeddings
        2. Compute pairwise cosine similarity
        3. Group rules where similarity > threshold
        
        Returns:
            Dict mapping section → list of clusters (each cluster = list of rule dicts)
        """
        all_rules = playbook_store.get_all_embeddings()
        
        # Group by section
        by_section = defaultdict(list)
        for rule in all_rules:
            by_section[rule["section"]].append(rule)

        clusters_by_section = {}

        for section, rules in by_section.items():
            if len(rules) < self.min_cluster_size:
                continue

            # Build adjacency: which rules are similar?
            n = len(rules)
            visited = set()
            clusters = []

            for i in range(n):
                if i in visited:
                    continue
                
                cluster = [rules[i]]
                visited.add(i)

                for j in range(i + 1, n):
                    if j in visited:
                        continue
                    if len(cluster) >= self.max_cluster_size:
                        break

                    sim = cosine_similarity(
                        rules[i]["embedding"], rules[j]["embedding"]
                    )
                    if sim >= self.similarity_threshold:
                        cluster.append(rules[j])
                        visited.add(j)

                if len(cluster) >= self.min_cluster_size:
                    clusters.append(cluster)

            if clusters:
                clusters_by_section[section] = clusters

        return clusters_by_section

    def merge_cluster(
        self,
        cluster: List[Dict],
        section: str,
        playbook_store,
        llm_client,
        model: str,
        api_provider: str,
    ) -> Optional[str]:
        """
        Merge a single cluster of similar rules into one Root Cause rule.
        
        Steps:
        1. Format cluster rules for LLM
        2. Call LLM to extract root-cause
        3. Delete old rules from PlaybookStore
        4. Add merged rule to PlaybookStore
        
        Returns:
            The new merged rule ID, or None if merge failed.
        """
        # Format rules for prompt
        rules_text_lines = []
        rule_ids = []
        for r in cluster:
            score_info = f"helpful={r['helpful']} harmful={r['harmful']}"
            rules_text_lines.append(f"[{r['id']}] {score_info} :: {r['content']}")
            rule_ids.append(r["id"])

        rules_text = "\n".join(rules_text_lines)

        prompt = MERGE_PROMPT.format(
            n_rules=len(cluster),
            rules_text=rules_text,
        )

        try:
            merged_content, _ = timed_llm_call(
                client=llm_client,
                api_provider=api_provider,
                model=model,
                prompt=prompt,
                role="curator",
                call_id=f"semantic_merge_{rule_ids[0]}",
                max_tokens=4000,
                retries_on_timeout=2,
            )

            if not merged_content or len(merged_content.strip()) < 20:
                print(f"  ⚠️ [SemanticMerger] LLM returned empty merge for {rule_ids}")
                return None

            # Execute the merge in PlaybookStore
            new_id = playbook_store.merge(rule_ids, merged_content.strip(), section)
            print(f"  🔗 [SemanticMerger] Merged {rule_ids} → {new_id}")
            return new_id

        except Exception as e:
            print(f"  ❌ [SemanticMerger] Merge failed for {rule_ids}: {e}")
            return None

    def run(
        self,
        playbook_store,
        llm_client,
        model: str,
        api_provider: str,
        rule_count_threshold: int = 80,
    ) -> Dict:
        """
        Orchestrate the full semantic merge cycle.
        
        Only triggers if total rules exceed rule_count_threshold.
        
        Returns:
            Summary dict with merge statistics.
        """
        total = playbook_store.total_rules()
        if total < rule_count_threshold:
            print(f"  [SemanticMerger] Skipping — only {total} rules "
                  f"(threshold={rule_count_threshold})")
            return {"skipped": True, "total_rules": total, "merged": 0}

        print(f"\n🔗 SEMANTIC MERGER: Scanning {total} rules for clusters "
              f"(threshold={self.similarity_threshold})...")

        clusters = self.find_clusters(playbook_store)

        total_merged = 0
        total_clusters = 0

        for section, section_clusters in clusters.items():
            for cluster in section_clusters:
                total_clusters += 1
                ids = [r["id"] for r in cluster]
                print(f"  📦 Cluster in {section}: {ids}")

                new_id = self.merge_cluster(
                    cluster, section, playbook_store,
                    llm_client, model, api_provider
                )
                if new_id:
                    total_merged += 1

        summary = {
            "skipped": False,
            "total_rules_before": total,
            "total_rules_after": playbook_store.total_rules(),
            "clusters_found": total_clusters,
            "merges_completed": total_merged,
        }
        print(f"  ✅ [SemanticMerger] Complete: {total_merged}/{total_clusters} "
              f"clusters merged. Rules: {total} → {summary['total_rules_after']}")
        return summary
