import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from .models import PlaybookRule, MemoryEmbedding, RuleTombstone, SystemConfig


def export_playbook_snapshot(db: Session, snapshot_path: str) -> str:
    """
    Export current playbook state to a JSON snapshot file.
    This snapshot is meant for:
      - best-playbook tracking (restore if training degrades)
      - cross-session accumulation (resume from best)
    """
    rules: List[PlaybookRule] = db.query(PlaybookRule).order_by(PlaybookRule.created_date).all()
    embeddings: List[MemoryEmbedding] = db.query(MemoryEmbedding).all()
    tombstones: List[RuleTombstone] = db.query(RuleTombstone).order_by(RuleTombstone.deleted_date).all()
    configs: List[SystemConfig] = db.query(SystemConfig).all()

    payload: Dict[str, Any] = {
        "version": "v5_1",
        "rules": [
            {
                "rule_id": str(r.rule_id),
                "topic_category": r.topic_category,
                "raw_content": r.raw_content,
                "helpful_score": r.helpful_score or 0,
                "harmful_score": r.harmful_score or 0,
                "lifecycle_status": r.lifecycle_status,
                "is_locked": bool(r.is_locked),
                "quarantine_strikes": r.quarantine_strikes or 0,
                "expert_note": r.expert_note,
                "created_date": r.created_date.isoformat() if r.created_date else None,
                "updated_date": r.updated_date.isoformat() if r.updated_date else None,
            }
            for r in rules
        ],
        "embeddings": [
            {
                "chunk_id": str(e.chunk_id),
                "rule_id": str(e.rule_id),
                "granularity_level": e.granularity_level,
                "chunk_text": e.chunk_text,
                "embedding": e.embedding,
                "temporal_weight": float(e.temporal_weight) if e.temporal_weight is not None else None,
            }
            for e in embeddings
        ],
        "tombstones": [
            {
                "tombstone_id": str(t.tombstone_id),
                "original_rule_id": str(t.original_rule_id),
                "raw_content": t.raw_content,
                "embedding": t.embedding,
                "deletion_reason": t.deletion_reason,
                "helpful_score": t.helpful_score or 0,
                "harmful_score": t.harmful_score or 0,
                "ev_at_deletion": float(t.ev_at_deletion) if t.ev_at_deletion is not None else None,
                "deleted_date": t.deleted_date.isoformat() if t.deleted_date else None,
            }
            for t in tombstones
        ],
        "system_config": [
            {"key": c.key, "value": c.value, "updated_date": c.updated_date.isoformat() if c.updated_date else None}
            for c in configs
        ],
    }

    Path(snapshot_path).parent.mkdir(parents=True, exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return snapshot_path


def import_playbook_snapshot(db: Session, snapshot_path: str, clear_first: bool = True) -> None:
    """
    Restore playbook state from a JSON snapshot file.
    NOTE: This will overwrite current DB state if clear_first=True.
    """
    with open(snapshot_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if clear_first:
        # Delete in dependency order
        db.query(MemoryEmbedding).delete()
        db.query(PlaybookRule).delete()
        db.query(RuleTombstone).delete()
        try:
            db.query(SystemConfig).delete()
        except Exception:
            db.rollback()
        db.commit()

    # Re-create rules first
    for r in payload.get("rules", []):
        rule = PlaybookRule(
            rule_id=r.get("rule_id"),
            topic_category=r.get("topic_category"),
            raw_content=r.get("raw_content", ""),
            helpful_score=int(r.get("helpful_score", 0) or 0),
            harmful_score=int(r.get("harmful_score", 0) or 0),
            lifecycle_status=r.get("lifecycle_status") or "incubation",
            is_locked=bool(r.get("is_locked", False)),
            quarantine_strikes=int(r.get("quarantine_strikes", 0) or 0),
            expert_note=r.get("expert_note"),
        )
        db.add(rule)
    db.commit()

    # Embeddings
    for e in payload.get("embeddings", []):
        emb = MemoryEmbedding(
            chunk_id=e.get("chunk_id"),
            rule_id=e.get("rule_id"),
            granularity_level=e.get("granularity_level") or "raw",
            chunk_text=e.get("chunk_text") or "",
            embedding=e.get("embedding"),
            temporal_weight=e.get("temporal_weight"),
        )
        db.add(emb)
    db.commit()

    # Tombstones
    for t in payload.get("tombstones", []):
        tomb = RuleTombstone(
            tombstone_id=t.get("tombstone_id"),
            original_rule_id=t.get("original_rule_id"),
            raw_content=t.get("raw_content") or "",
            embedding=t.get("embedding"),
            deletion_reason=t.get("deletion_reason"),
            helpful_score=int(t.get("helpful_score", 0) or 0),
            harmful_score=int(t.get("harmful_score", 0) or 0),
            ev_at_deletion=t.get("ev_at_deletion"),
        )
        db.add(tomb)
    db.commit()

    # System config (optional)
    for c in payload.get("system_config", []):
        cfg = SystemConfig(key=c.get("key"), value=c.get("value") or "")
        db.add(cfg)
    db.commit()

