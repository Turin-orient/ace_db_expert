import uuid
from datetime import datetime
from sqlalchemy import Column, String, Text, Integer, Numeric, Boolean, DateTime, ForeignKey, FetchedValue
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.dialects.postgresql import UUID
import json

# Fallback for pgvector if not installed / using SQLite
try:
    from pgvector.sqlalchemy import Vector
    # all-MiniLM-L6-v2 produces 384-dimensional embeddings
    VectorType = Vector(384)
except ImportError:
    from sqlalchemy import String
    VectorType = String # Fallback for SQLite testing

Base = declarative_base()

class PlaybookRule(Base):
    """
    Bảng playbook_rules (Quản lý Vòng đời & Điểm số)
    """
    __tablename__ = 'playbook_rules'

    rule_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    topic_category = Column(String(100))       
    raw_content = Column(Text, nullable=False)         
    helpful_score = Column(Integer, default=0)
    harmful_score = Column(Integer, default=0)
    
    # success_rate được sinh tự động bằng GENERATED ALWAYS qua SQL DDL,
    # ở backend ta dùng FetchedValue() để SQLAlchemy tự động fetch sau khi insert/update
    success_rate = Column(Numeric(5, 4), FetchedValue())
    
    lifecycle_status = Column(String(20), default='incubation') # 'incubation', 'quarantine', 'high-trust', 'truth', 'expert-curated'
    is_locked = Column(Boolean, default=False)
    quarantine_strikes = Column(Integer, default=0)  # Graduated penalty: 0=healthy, >=3=delete
    expert_note = Column(Text, default=None)  # Ghi chú của chuyên gia khi chỉnh sửa luật
    created_date = Column(DateTime, default=datetime.utcnow)
    updated_date = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships mapping tới bảng MemoryEmbedding
    embeddings = relationship("MemoryEmbedding", back_populates="rule", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<PlaybookRule(rule_id={self.rule_id}, status='{self.lifecycle_status}')>"


class MemoryEmbedding(Base):
    """
    Bảng memory_embeddings (Lưu trữ Vector đa độ hạt)
    """
    __tablename__ = 'memory_embeddings'

    chunk_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    rule_id = Column(UUID(as_uuid=True), ForeignKey('playbook_rules.rule_id', ondelete='CASCADE'))
    granularity_level = Column(String(20), nullable=False) # 'raw', 'summary', 'keyword'
    chunk_text = Column(Text, nullable=False)          
    embedding = Column(VectorType) # Sử dụng VectorType tự động fallback
    temporal_weight = Column(Numeric(5, 4), default=1.0)

    # Relationship ngược lại bảng PlaybookRule
    rule = relationship("PlaybookRule", back_populates="embeddings")

    def __repr__(self):
        return f"<MemoryEmbedding(chunk_id={self.chunk_id}, rule_id={self.rule_id}, level='{self.granularity_level}')>"


class RuleTombstone(Base):
    """
    Anti-regeneration cache: stores embeddings of deleted rules.
    Before ingesting any new rule, check cosine similarity against tombstones.
    If similarity > 0.90 → reject (the system already tried and failed with this rule pattern).
    """
    __tablename__ = 'rule_tombstones'

    tombstone_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    original_rule_id = Column(UUID(as_uuid=True), nullable=False)
    raw_content = Column(Text, nullable=False)  # Original rule text (for audit)
    embedding = Column(VectorType)              # Vector for similarity check
    deletion_reason = Column(String(50))        # 'ev_negative', 'excessive_harm', 'quarantine_expired'
    helpful_score = Column(Integer, default=0)  # Score at time of deletion (audit)
    harmful_score = Column(Integer, default=0)  # Score at time of deletion (audit)
    ev_at_deletion = Column(Numeric(8, 4))      # EV value when deleted
    deleted_date = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<RuleTombstone(id={self.tombstone_id}, reason='{self.deletion_reason}')>"


class SystemConfig(Base):
    """
    Bảng system_config: lưu các cấu hình toàn cục (ví dụ: chế độ chạy GT / NO_GT).
    Thiết kế dạng key-value để dễ mở rộng về sau.
    """
    __tablename__ = 'system_config'

    key = Column(String(100), primary_key=True)
    value = Column(String(255), nullable=False)
    updated_date = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<SystemConfig(key={self.key}, value='{self.value}')>"
