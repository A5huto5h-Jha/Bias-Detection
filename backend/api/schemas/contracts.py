from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID
from pydantic import BaseModel, Field


# Enums restrict fields to known valid strings and generate clean TypeScript union types for Person B
class Modality(str, Enum):
    TEXT = "text"
    OCR = "ocr"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class ClaimType(str, Enum):
    FACT = "fact"
    QUOTE = "quote"
    OPINION = "opinion"
    PREDICTION = "prediction"


class RelationshipType(str, Enum):
    DUPLICATE = "duplicate"
    SYNDICATED = "syndicated"
    DERIVATIVE = "derivative"
    INDEPENDENT = "independent"


class InvestigationStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class InputType(str, Enum):
    URL = "url"
    TEXT = "text"
    IMAGE = "image"
    SCREENSHOT = "screenshot"
    AUDIO = "audio"
    VIDEO = "video"


class CanonicalEvidence(BaseModel):
    """Core contract: every media adapter (HTML, OCR, audio, video) outputs this exact shape."""
    id: UUID | None = None
    modality: Modality
    text: str = Field(..., min_length=1)  # Rejects empty extractions early
    source_reference: str
    published_at: datetime | None = None
    retrieved_at: datetime
    location_within_source: dict[str, Any] = Field(default_factory=dict)
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)  # Enforces valid [0, 1] probability range
    content_hash: str


class ClaimSchema(BaseModel):
    id: UUID | None = None
    evidence_id: UUID
    claim_text: str
    verbatim_sentence: str
    speaker_attribution: str | None = None
    claim_type: ClaimType
    char_start: int | None = None
    char_end: int | None = None
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)


class SourceRelationshipSchema(BaseModel):
    id: UUID | None = None
    source_article_id: UUID
    target_article_id: UUID
    relationship_type: RelationshipType
    confidence: float = Field(..., ge=0.0, le=1.0)
    signals: dict[str, Any] = Field(default_factory=dict)


class DimensionScore(BaseModel):
    dimension: str
    value: float = Field(..., ge=0.0, le=1.0)
    confidence_interval: tuple[float, float]  # Fixed 2-element tuple [lower, upper]
    evidence_count: int
    explanation: str


class CitationItem(BaseModel):
    citation_id: str
    evidence_id: UUID
    publisher: str
    url: str
    excerpt: str  # Short excerpt only (legal rule: never republish full copyrighted articles)


class AssessmentSchema(BaseModel):
    id: UUID
    investigation_id: UUID
    dimensions: list[DimensionScore]
    effective_independent_sources: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_interval: tuple[float, float]
    abstained: bool = False
    abstention_reason: str | None = None
    report_markdown: str
    citations: list[CitationItem]
    limitations: list[str]
    created_at: datetime


class InvestigationCreateRequest(BaseModel):
    input_type: InputType
    submitted_url: str | None = None
    submitted_text: str | None = None


class InvestigationResponse(BaseModel):
    """Top-level payload returned to the React dashboard when polling an investigation."""
    id: UUID
    input_type: InputType
    submitted_url: str | None = None
    submitted_text: str | None = None
    status: InvestigationStatus
    progress: int = Field(0, ge=0, le=100)
    error_message: str | None = None
    evidence: list[CanonicalEvidence] = Field(default_factory=list)
    claims: list[ClaimSchema] = Field(default_factory=list)
    relationships: list[SourceRelationshipSchema] = Field(default_factory=list)
    assessment: AssessmentSchema | None = None
    created_at: datetime
    updated_at: datetime