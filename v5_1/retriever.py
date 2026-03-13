import tiktoken
from typing import List, Dict, Any

from v5_1.lifecycle import _beta_posterior


# =====================================================================
# Pseudo-classes for external model components
# =====================================================================
class BiEncoderDB:
    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Vector cosine similarity search on DB, filters lifecycle_status != 'pruned'"""
        pass

class CrossEncoderModel:
    def predict(self, pairs: List[List[str]]) -> List[float]:
        """Reranking: returns list of rerank scores"""
        pass


# =====================================================================
# Module 2: Adaptive Retriever (Dual-Stage RAG with Ensemble Signals)
# =====================================================================
class AdaptiveRetriever:
    def __init__(
        self,
        bi_encoder_db: BiEncoderDB,
        cross_encoder_model: CrossEncoderModel,
        encoding_name: str = "cl100k_base",
        prior_alpha: float = 2.0,
        prior_beta: float = 2.0,
    ):
        """
        Args:
            bi_encoder_db:       DB connection for vector search (SQLAlchemy/pgvector).
            cross_encoder_model: Reranker model (ms-marco, etc.).
            encoding_name:       Tokenizer encoding (default OpenAI / LLaMA).
            prior_alpha:         Beta prior pseudo-successes — must match lifecycle engine value.
            prior_beta:          Beta prior pseudo-failures  — must match lifecycle engine value.
        """
        self.vector_db = bi_encoder_db
        self.reranker = cross_encoder_model
        self.tokenizer = tiktoken.get_encoding(encoding_name)
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

    def _count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.tokenizer.encode(text))

    def adaptive_retrieve(self, query_text: str, max_token_budget: int = 1500) -> List[Dict[str, Any]]:
        """
        Intelligent, flexible context retrieval algorithm — no fixed K.

        Scoring pipeline:
            Stage 1 (Bi-Encoder):    Broad semantic search, returns Top-50 non-pruned rules.
            Stage 2 (Cross-Encoder): Precise reranking, assigns semantic relevance score.
            Stage 3 (Ensemble):      Multiply rerank_score by Bayesian P_success to integrate
                                     historical rule performance as a weight.
                                     combined_score = rerank_score * p_success
            Stage 4 (Token Budget):  Greedily add rules top-down until token budget is exhausted.

        This ensures that a high-performing rule (P_success = 0.85) is strongly
        preferred over a semantically similar but historically unreliable one (P_success = 0.52),
        even if their cross-encoder scores are close.

        Args:
            query_text:       Input financial report or query text.
            max_token_budget: Max tokens allocated for retrieved rules in the prompt.
        Returns:
            List of selected rules with attached p_success for prompt assembly.
        """
        # ------------------------------------------------------------------
        # Stage 1 (Bi-Encoder): Query vector DB, get Top-50 non-pruned rules
        # ------------------------------------------------------------------
        candidates = self.vector_db.search(query=query_text, top_k=50)
        
        if not candidates:
            return []

        # ------------------------------------------------------------------
        # Stage 2 (Cross-Encoder): Semantic relevance reranking
        # ------------------------------------------------------------------
        cross_pairs = [[query_text, doc['raw_content']] for doc in candidates]
        rerank_scores = self.reranker.predict(cross_pairs)
        for i, candidate in enumerate(candidates):
            candidate['rerank_score'] = rerank_scores[i]

        # ------------------------------------------------------------------
        # Stage 3 (Ensemble): Combine rerank_score × P_success (Bayesian)
        # Rules that are semantically relevant AND historically accurate
        # float to the top. Rules with no history start at the prior mean.
        # ------------------------------------------------------------------
        for candidate in candidates:
            helpful = candidate.get('helpful_score', 0) or 0
            harmful = candidate.get('harmful_score', 0) or 0
            p_success = _beta_posterior(
                helpful=helpful,
                harmful=harmful,
                alpha=self.prior_alpha,
                beta=self.prior_beta,
            )
            candidate['p_success'] = p_success
            candidate['combined_score'] = candidate['rerank_score'] * p_success

        # Sort by combined_score descending (best ensemble signal first)
        sorted_candidates = sorted(candidates, key=lambda x: x['combined_score'], reverse=True)

        # ------------------------------------------------------------------
        # Stage 4 (Token Budget): Greedy inclusion until budget exhausted
        # ------------------------------------------------------------------
        selected_rules = []
        accumulated_tokens = 0
        
        for rule in sorted_candidates:
            rule_tokens = self._count_tokens(rule['raw_content'])
            if accumulated_tokens + rule_tokens > max_token_budget:
                break
            selected_rules.append(rule)
            accumulated_tokens += rule_tokens
            
        return selected_rules
