import uuid
from typing import List, Dict
from sqlalchemy.orm import Session
from .models import PlaybookRule, MemoryEmbedding, RuleTombstone


def _beta_posterior(helpful: int, harmful: int, alpha: float, beta: float) -> float:
    """
    Bayesian Posterior Expectation using Beta(alpha, beta) conjugate prior.
    
    The posterior after observing `helpful` successes and `harmful` failures,
    starting from a Beta(alpha, beta) prior, is:
        Beta(alpha + helpful, beta + harmful)
    
    The posterior mean (expected value of P_success) is:
        E[P] = (helpful + alpha) / (helpful + harmful + alpha + beta)
    
    When a rule has NO data yet (0, 0), this reduces to:
        E[P] = alpha / (alpha + beta)        ← the prior mean
    
    Args:
        helpful:  Number of times the rule contributed to a correct answer.
        harmful:  Number of times the rule contributed to a wrong answer.
        alpha:    Prior pseudo-successes (hyperparameter, e.g. 2 → neutral prior).
        beta:     Prior pseudo-failures (hyperparameter, e.g. 2 → neutral prior).
    Returns:
        Posterior mean probability of success in [0, 1].
    """
    return (helpful + alpha) / (helpful + harmful + alpha + beta)


class AgenticLifecycleEngine:
    """
    Module 4: Agentic Lifecycle Engine
    
    Manages the full lifecycle of playbook rules using Bayesian decision theory,
    graduated penalty system, and anti-regeneration tombstone caching.
    """
    def __init__(
        self,
        db_session: Session,
        prior_alpha: float = 2.0,
        prior_beta: float = 2.0,
        ev_benefit: float = 1.0,
        ev_cost: float = 1.0,
        min_samples: int = 5,
        max_harm_threshold: int = 5,
        quarantine_max_strikes: int = 3,
        embedder=None,
    ):
        """
        Args:
            db_session:             SQLAlchemy session.
            prior_alpha:            Beta prior pseudo-successes. Default=2 → neutral 50% prior.
            prior_beta:             Beta prior pseudo-failures. Default=2 → symmetric neutral prior.
            ev_benefit:             Reward weight for a correct prediction (used in EV formula).
            ev_cost:                Penalty weight for a wrong prediction (used in EV formula).
            min_samples:            Minimum real observations before Curator acts on a rule.
            max_harm_threshold:     Harmful score at which a rule is immediately evicted.
            quarantine_max_strikes: Number of quarantine strikes before hard deletion.
            embedder:               SentenceTransformer for tombstone embedding (optional).
        """
        self.db = db_session
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.ev_benefit = ev_benefit
        self.ev_cost = ev_cost
        self.min_samples = min_samples
        self.max_harm_threshold = max_harm_threshold
        self.quarantine_max_strikes = quarantine_max_strikes
        self.embedder = embedder

    def reflector_evaluator(self, is_correct: bool, retrieved_rule_ids: List[str]):
        """
        Score rules based on ACTUAL retrieval outcome.
        
        If Generator answered CORRECTLY using these rules → +1 helpful.
        If Generator answered WRONGLY   using these rules → +1 harmful.
        """
        for rule_id_str in retrieved_rule_ids:
            try:
                rule_uuid = uuid.UUID(rule_id_str)
                rule = self.db.query(PlaybookRule).filter(PlaybookRule.rule_id == rule_uuid).first()
                
                if rule and not rule.is_locked:
                    if is_correct:
                        rule.helpful_score += 1
                    else:
                        rule.harmful_score += 1
            except (ValueError, Exception):
                continue
                    
        self.db.commit()

    def _create_tombstone(self, rule: PlaybookRule, ev: float, reason: str):
        """
        Create a tombstone record before deleting a rule.
        This serves as:
        1. Audit log (what was deleted and why)
        2. Anti-regeneration cache (prevent re-creating the same bad rule)
        """
        # Get embedding from the rule's existing memory_embeddings
        existing_embedding = self.db.query(MemoryEmbedding).filter(
            MemoryEmbedding.rule_id == rule.rule_id
        ).first()
        
        embedding_vector = None
        if existing_embedding and existing_embedding.embedding is not None:
            embedding_vector = existing_embedding.embedding
        elif self.embedder is not None:
            # Fallback: re-encode if no embedding found
            embedding_vector = self.embedder.encode(rule.raw_content).tolist()
        
        tombstone = RuleTombstone(
            original_rule_id=rule.rule_id,
            raw_content=rule.raw_content,
            embedding=embedding_vector,
            deletion_reason=reason,
            helpful_score=rule.helpful_score,
            harmful_score=rule.harmful_score,
            ev_at_deletion=round(ev, 4) if ev is not None else None,
        )
        self.db.add(tombstone)
        
        safe_content = rule.raw_content[:60].encode('ascii', 'ignore').decode('ascii')
        print(f"    ⚰️ Tombstone created: [{reason}] EV={ev:.3f} | H={rule.helpful_score} F={rule.harmful_score} | {safe_content}...")

    def _hard_delete_rule(self, rule: PlaybookRule, ev: float, reason: str):
        """
        Hard-delete a rule from the database:
        1. Create tombstone (audit + anti-regeneration)
        2. Delete embeddings
        3. Delete rule record
        """
        self._create_tombstone(rule, ev, reason)
        self.db.query(MemoryEmbedding).filter(MemoryEmbedding.rule_id == rule.rule_id).delete()
        self.db.delete(rule)

    def is_tombstone_match(self, text: str, threshold: float = 0.90) -> bool:
        """
        Check if a proposed new rule is semantically similar to any tombstone.
        If yes → reject (the system already tried and failed with this pattern).
        
        Args:
            text:       The proposed rule text.
            threshold:  Cosine similarity above which we consider it a match.
        Returns:
            True if the rule matches a tombstone (should be rejected).
        """
        if self.embedder is None:
            return False
        
        # Check if any tombstones exist
        tombstone_count = self.db.query(RuleTombstone).count()
        if tombstone_count == 0:
            return False
            
        new_vector = self.embedder.encode(text).tolist()
        
        from sqlalchemy import func
        closest = self.db.query(
            RuleTombstone.embedding.cosine_distance(new_vector).label('dist')
        ).order_by('dist').first()
        
        if closest and closest.dist < (1 - threshold):
            return True
        return False

    def curator_cronjob(self):
        """
        Periodic sweep using Graduated Penalty System:

        Decision logic (applied only after >= min_samples real observations):
            P_success = Beta posterior mean
            EV        = P_success * ev_benefit - (1 - P_success) * ev_cost

        Tier 1 — IMMEDIATE EVICTION (hard delete + tombstone):
            harmful_score >= max_harm_threshold   → 'excessive_harm'

        Tier 2 — CLEARLY TOXIC (hard delete + tombstone):
            EV <= -0.2                            → 'ev_negative'

        Tier 3 — GRADUATED QUARANTINE:
            -0.2 < EV <= 0                        → quarantine_strikes += 1
            If strikes >= quarantine_max_strikes   → hard delete ('quarantine_expired')
            Otherwise                              → status = 'quarantine' (excluded from retrieval boost)

        Tier 4 — HEALTHY RULES (EV > 0):
            P_success < 0.60                       → 'incubation'  (weak signal, keep learning)
            0.60 <= P_success < 0.90               → 'high-trust'  (consistently helpful)
            P_success >= 0.90                      → 'truth'       (locked, near-perfect)

        Expert-curated rules are NEVER touched.
        """
        active_rules = self.db.query(PlaybookRule).filter(
            PlaybookRule.is_locked == False,
            PlaybookRule.lifecycle_status != 'expert-curated'
        ).all()
        
        stats = {"promoted": 0, "quarantined": 0, "deleted": 0, "skipped": 0}
        
        for rule in active_rules:
            total_real = rule.helpful_score + rule.harmful_score
            
            # Need enough real evidence before acting
            if total_real < self.min_samples:
                stats["skipped"] += 1
                continue

            # --- Bayesian Posterior -----------------------------------------------
            p_success = _beta_posterior(
                helpful=rule.helpful_score,
                harmful=rule.harmful_score,
                alpha=self.prior_alpha,
                beta=self.prior_beta,
            )

            # --- Expected Value ---------------------------------------------------
            ev = p_success * self.ev_benefit - (1.0 - p_success) * self.ev_cost

            # --- Tier 1: Excessive Harm (Immediate eviction) ----------------------
            if rule.harmful_score >= self.max_harm_threshold:
                self._hard_delete_rule(rule, ev, 'excessive_harm')
                stats["deleted"] += 1
                continue

            # --- Tier 2: Clearly Toxic (EV <= -0.2) -------------------------------
            if ev <= -0.2:
                self._hard_delete_rule(rule, ev, 'ev_negative')
                stats["deleted"] += 1
                continue

            # --- Tier 3: Quarantine Zone (-0.2 < EV <= 0) -------------------------
            if ev <= 0:
                rule.quarantine_strikes = (rule.quarantine_strikes or 0) + 1
                
                if rule.quarantine_strikes >= self.quarantine_max_strikes:
                    # Exhausted chances → hard delete
                    self._hard_delete_rule(rule, ev, 'quarantine_expired')
                    stats["deleted"] += 1
                else:
                    # Soft quarantine: keep but exclude from retrieval boost
                    rule.lifecycle_status = 'quarantine'
                    stats["quarantined"] += 1
                continue

            # --- Tier 4: Healthy Rules (EV > 0) -----------------------------------
            # Reset quarantine strikes if rule recovers
            if rule.quarantine_strikes and rule.quarantine_strikes > 0:
                rule.quarantine_strikes = 0

            if p_success < 0.60:
                rule.lifecycle_status = 'incubation'      # Weak but positive EV
                stats["promoted"] += 1
            elif p_success < 0.90:
                rule.lifecycle_status = 'high-trust'      # Consistently helpful
                stats["promoted"] += 1
            else:
                rule.lifecycle_status = 'truth'           # Near-perfect rule
                rule.is_locked = True                     # Lock immutably
                stats["promoted"] += 1
                    
        self.db.commit()
        
        print(f"    📊 Curator sweep: {stats['promoted']} promoted | "
              f"{stats['quarantined']} quarantined | "
              f"{stats['deleted']} deleted | "
              f"{stats['skipped']} skipped (insufficient data)")
