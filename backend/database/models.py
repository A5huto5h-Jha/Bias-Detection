import uuid
from datetime import datetime, timezone
from pgvector.sqlalchemy import Vector  # Native PostgreSQL vector column type for semantic search
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from backend.core.config import get_settings
from backend.database.session import Base

EMBEDDING_DIM = get_settings().embedding_dim  # Keeps vector dimensions synchronized with config.py


def utcnow() -> datetime:
    # Always store timezone-aware UTC timestamps to prevent temporal leakage bugs (Day 10)
    return datetime.now(timezone.utc)


class Publisher(Base):
    """Curated registry of reference news outlets (Day 3)."""
    __tablename__ = "publishers"

    # UUID primary keys prevent ID enumeration and allow distributed/client-side ID generation
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Unique + indexed domain lets the crawler filter unregistered domains in O(log n) time
    domain: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    region: Mapped[str | None] = mapped_column(String(100))
    outlet_type: Mapped[str | None] = mapped_column(String(100))  # e.g., wire, national, regional
    editorial_policy_url: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)  # Soft-disable outlets
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    articles: Mapped[list["Article"]] = relationship(back_populates="publisher")


class Article(Base):
    """Stores fetched web articles, hashes for deduplication, and embeddings for retrieval."""
    __tablename__ = "articles"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    publisher_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("publishers.id"), index=True)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    # Unique canonical_url prevents storing duplicate tracking-param variants of the same article (Day 4)
    canonical_url: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    author: Mapped[str | None] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_method: Mapped[str] = mapped_column(String(50), default="static")  # static vs playwright
    extraction_status: Mapped[str] = mapped_column(String(50), default="complete")  # complete vs partial (paywall)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)  # SHA-256 for exact matches
    simhash: Mapped[int | None] = mapped_column(BigInteger, index=True)  # 64-bit fingerprint for near-duplicates
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))  # Dense semantic vector
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)  # Indexed for as-of queries
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    publisher: Mapped["Publisher | None"] = relationship(back_populates="articles")


class Event(Base):
    """Clusters multiple articles reporting on the same underlying real-world news event (Day 5)."""
    __tablename__ = "events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    descriptor: Mapped[str] = mapped_column(Text, nullable=False)
    entities: Mapped[dict] = mapped_column(JSONB, default=dict)  # Extracted people, orgs, locations
    centroid_embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))  # Matches new articles to existing events
    event_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ArticleEvent(Base):
    """Many-to-many join table linking articles to events without duplicating article rows."""
    __tablename__ = "article_events"
    # Composite unique constraint ensures an article cannot be linked to the same event twice
    __table_args__ = (UniqueConstraint("article_id", "event_id", name="uq_article_event"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    event_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), nullable=False)
    similarity_score: Mapped[float | None] = mapped_column(Float)


class Evidence(Base):
    """Unified CanonicalEvidence store across ALL modalities (text, OCR, image, audio, video)."""
    __tablename__ = "evidence"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    article_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), index=True)
    investigation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("investigations.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(32), nullable=False)  # text, ocr, image, audio, video
    text: Mapped[str] = mapped_column(Text, nullable=False)  # Normalized text/transcript/OCR output
    source_reference: Mapped[str] = mapped_column(Text, nullable=False)  # URL or uploaded file reference
    # JSONB stores modality-specific provenance: char offsets for text, bounding boxes for OCR, timestamps for audio/video
    location_within_source: Mapped[dict] = mapped_column(JSONB, default=dict)
    extraction_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)  # Detects edited source revisions
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))  # Enables pgvector passage retrieval
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Claim(Base):
    """Atomic factual statements extracted from Evidence with strict verbatim provenance (Day 5)."""
    __tablename__ = "claims"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("events.id", ondelete="SET NULL"), index=True)
    evidence_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evidence.id", ondelete="CASCADE"), nullable=False)
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)  # Normalized standalone claim
    verbatim_sentence: Mapped[str] = mapped_column(Text, nullable=False)  # Must match exact substring in source (anti-hallucination)
    speaker_attribution: Mapped[str | None] = mapped_column(String(255))
    claim_type: Mapped[str] = mapped_column(String(32), nullable=False)  # Separates 'fact' from 'opinion'/'prediction'
    char_start: Mapped[int | None] = mapped_column(Integer)
    char_end: Mapped[int | None] = mapped_column(Integer)
    extraction_confidence: Mapped[float] = mapped_column(Float, nullable=False)  # Computed algorithmically, never from LLM
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SourceRelationship(Base):
    """Tracks wire syndication and copying so 10 rewrites aren't counted as 10 independent sources (Day 4)."""
    __tablename__ = "source_relationships"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    source_article_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    target_article_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    relationship_type: Mapped[str] = mapped_column(String(32), nullable=False)  # duplicate, syndicated, derivative, independent
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    signals: Mapped[dict] = mapped_column(JSONB, default=dict)  # Stores wire tags, overlap %, and time delta
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Investigation(Base):
    """Represents a user submission and tracks asynchronous Celery job progress."""
    __tablename__ = "investigations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_type: Mapped[str] = mapped_column(String(32), nullable=False)  # url, text, image, screenshot, audio, video
    submitted_url: Mapped[str | None] = mapped_column(Text)
    submitted_text: Mapped[str | None] = mapped_column(Text)
    event_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("events.id", ondelete="SET NULL"))
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)  # queued, running, done, failed
    progress: Mapped[int] = mapped_column(Integer, default=0)  # 0-100 percentage for UI polling
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class FramingIndicator(Base):
    """Stores specific framing signals (loaded words, omissions) tied to an exact cited passage (Day 7)."""
    __tablename__ = "framing_indicators"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    investigation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("investigations.id", ondelete="CASCADE"), index=True)
    evidence_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evidence.id", ondelete="CASCADE"), nullable=False)  # Enforces citation rule
    indicator_type: Mapped[str] = mapped_column(String(64), nullable=False)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    score: Mapped[float | None] = mapped_column(Float)
    cited_passage: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Assessment(Base):
    """Final multi-dimensional, cited report with calibrated confidence and abstention support (Day 8)."""
    __tablename__ = "assessments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # unique=True enforces a 1-to-1 relationship between an Investigation and its final Assessment
    investigation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("investigations.id", ondelete="CASCADE"), unique=True)
    dimensions: Mapped[dict] = mapped_column(JSONB, default=dict)  # 5 separate scores rather than 1 opaque score
    effective_independent_sources: Mapped[float] = mapped_column(Float, default=0.0)  # Deduplicated source count
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_interval: Mapped[list[float]] = mapped_column(JSONB, default=list)  # Bootstrap uncertainty bounds
    abstained: Mapped[bool] = mapped_column(Boolean, default=False)  # True when evidence is too thin to judge
    abstention_reason: Mapped[str | None] = mapped_column(Text)
    report_markdown: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict]] = mapped_column(JSONB, default=list)
    limitations: Mapped[list[str]] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PublisherProfile(Base):
    """Aggregates historical framing stats per publisher AND topic with explicit sample sizes (Day 9)."""
    __tablename__ = "publisher_profiles"
    # Topic-conditioning prevents collapsing a publisher's entire identity into one global label
    __table_args__ = (UniqueConstraint("publisher_id", "topic", name="uq_publisher_topic"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    publisher_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("publishers.id", ondelete="CASCADE"), nullable=False)
    topic: Mapped[str] = mapped_column(String(128), nullable=False)
    sample_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)  # Enforces minimum-n threshold
    indicator_stats: Mapped[dict] = mapped_column(JSONB, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class LlmRun(Base):
    """Audit log and cache for every LLM API call so experiments are deterministic and reproducible."""
    __tablename__ = "llm_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_name: Mapped[str] = mapped_column(String(64), nullable=False)
    # Indexed input_hash lets the system return cached outputs instead of paying twice for identical prompts
    input_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    prompt_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    parameters: Mapped[dict] = mapped_column(JSONB, default=dict)
    raw_output: Mapped[dict] = mapped_column(JSONB, default=dict)
    validation_passed: Mapped[bool] = mapped_column(Boolean, default=True)  # Tracks schema/citation failures
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RetrievalRun(Base):
    """Records exact search queries and filtered results so live web retrieval can be audited later."""
    __tablename__ = "retrieval_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    investigation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("investigations.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)  # e.g., brave, tavily
    queries: Mapped[list[str]] = mapped_column(JSONB, default=list)
    results_count: Mapped[int] = mapped_column(Integer, default=0)
    filtered_out_count: Mapped[int] = mapped_column(Integer, default=0)  # Counts unregistered domains dropped
    raw_results: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class ClaimEvidenceLink(Base):
    __tablename__ = "claim_evidence_links"
    __table_args__ = (UniqueConstraint("claim_id", "evidence_id", name="uq_claim_evidence_link"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    claim_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("claims.id", ondelete="CASCADE"), nullable=False, index=True)
    evidence_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("evidence.id", ondelete="CASCADE"), nullable=False, index=True)
    stance: Mapped[str] = mapped_column(String(32), nullable=False)
    entailment_prob: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    contradiction_prob: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    neutral_prob: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    used_llm_second_stage: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
