import logging
from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from backend.api.schemas.contracts import (
    CanonicalEvidence,
    InputType,
    InvestigationCreateRequest,
    InvestigationResponse,
    InvestigationStatus,
    Modality,
)
from backend.ingestion.article import (
    article_to_canonical_evidence,
    compute_content_hash,
    extract_article,
)
from backend.ingestion.errors import IngestionError
from backend.ingestion.fetcher import SafeAsyncFetcher
from backend.retrieval.browser import render_page_html

logger = logging.getLogger("framinglens.investigations")

router = APIRouter(prefix="/investigations", tags=["investigations"])

# Temporary in-memory dict lets Day 1-2 endpoints work even before PostgreSQL/Celery are wired up
_STUB_STORE: dict[UUID, InvestigationResponse] = {}
_SHARED_FETCHER = SafeAsyncFetcher()


def _update_record(
    inv_id: UUID,
    *,
    status_val: InvestigationStatus | None = None,
    progress: int | None = None,
    error_message: str | None = None,
    evidence: list[CanonicalEvidence] | None = None,
) -> None:
    record = _STUB_STORE.get(inv_id)
    if record is None:
        return
    updates: dict = {"updated_at": datetime.now(timezone.utc)}
    if status_val is not None:
        updates["status"] = status_val
    if progress is not None:
        updates["progress"] = progress
    if error_message is not None:
        updates["error_message"] = error_message
    if evidence is not None:
        updates["evidence"] = evidence
    _STUB_STORE[inv_id] = record.model_copy(update=updates)


async def _run_investigation_ingestion(inv_id: UUID) -> None:
    """Runs Day 2 ingestion in the background and stores CanonicalEvidence or a user-readable error."""
    record = _STUB_STORE.get(inv_id)
    if record is None:
        return

    _update_record(inv_id, status_val=InvestigationStatus.RUNNING, progress=20)

    try:
        if record.input_type == InputType.URL and record.submitted_url:
            _update_record(inv_id, progress=45)
            article = await extract_article(
                record.submitted_url,
                fetcher=_SHARED_FETCHER,
                headless_renderer=render_page_html,
            )
            _update_record(inv_id, progress=85)
            evidence_item = article_to_canonical_evidence(article)
            _update_record(
                inv_id,
                status_val=InvestigationStatus.DONE,
                progress=100,
                evidence=[evidence_item],
            )
            return

        if record.input_type == InputType.TEXT and record.submitted_text:
            clean_text = record.submitted_text.strip()
            first_line = next((line.strip() for line in clean_text.splitlines() if line.strip()), "Submitted text")
            evidence_item = CanonicalEvidence(
                modality=Modality.TEXT,
                text=clean_text,
                source_reference="user://submitted-text",
                retrieved_at=datetime.now(timezone.utc),
                location_within_source={
                    "char_start": 0,
                    "char_end": len(clean_text),
                    "extraction_path": "direct_text",
                    "extraction_status": "static",
                    "title": first_line[:120],
                    "author": None,
                    "publisher": "Direct submission",
                },
                extraction_confidence=1.0,
                content_hash=compute_content_hash(clean_text),
            )
            _update_record(
                inv_id,
                status_val=InvestigationStatus.DONE,
                progress=100,
                evidence=[evidence_item],
            )
            return

        _update_record(
            inv_id,
            status_val=InvestigationStatus.FAILED,
            progress=100,
            error_message=f"Input type '{record.input_type.value}' ingestion is not enabled yet.",
        )
    except IngestionError as exc:
        logger.warning("ingestion_failed", extra={"investigation_id": str(inv_id), "reason": str(exc)})
        _update_record(
            inv_id,
            status_val=InvestigationStatus.FAILED,
            progress=100,
            error_message=exc.user_message,
        )
    except ValueError as exc:
        logger.warning("extraction_empty", extra={"investigation_id": str(inv_id), "reason": str(exc)})
        _update_record(
            inv_id,
            status_val=InvestigationStatus.FAILED,
            progress=100,
            error_message=str(exc),
        )
    except Exception as exc:
        logger.exception("unexpected_ingestion_error", extra={"investigation_id": str(inv_id)})
        _update_record(
            inv_id,
            status_val=InvestigationStatus.FAILED,
            progress=100,
            error_message=f"Unexpected ingestion error: {str(exc) or exc.__class__.__name__}",
        )


@router.get("", response_model=list[InvestigationResponse])
def list_investigations() -> list[InvestigationResponse]:
    return sorted(_STUB_STORE.values(), key=lambda item: item.created_at, reverse=True)


@router.post("", response_model=InvestigationResponse, status_code=status.HTTP_201_CREATED)
def create_investigation(
    payload: InvestigationCreateRequest,
    background_tasks: BackgroundTasks,
) -> InvestigationResponse:
    # Guard against empty submissions before creating a job ID
    if not payload.submitted_url and not payload.submitted_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Either submitted_url or submitted_text must be provided.",
        )
    if payload.input_type == InputType.URL and not payload.submitted_url:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="submitted_url is required when input_type is 'url'.",
        )
    if payload.input_type == InputType.TEXT and not (payload.submitted_text or "").strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="submitted_text cannot be empty when input_type is 'text'.",
        )

    now = datetime.now(timezone.utc)
    inv_id = uuid4()

    # Return a valid InvestigationResponse immediately so the frontend can start polling
    record = InvestigationResponse(
        id=inv_id,
        input_type=payload.input_type,
        submitted_url=payload.submitted_url,
        submitted_text=payload.submitted_text,
        status=InvestigationStatus.QUEUED,
        progress=0,
        created_at=now,
        updated_at=now,
    )
    _STUB_STORE[inv_id] = record
    background_tasks.add_task(_run_investigation_ingestion, inv_id)
    return record


@router.get("/{investigation_id}", response_model=InvestigationResponse)
def get_investigation(investigation_id: UUID) -> InvestigationResponse:
    record = _STUB_STORE.get(investigation_id)
    # Return explicit 404 if the client polls an unknown or expired UUID
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Investigation {investigation_id} not found.",
        )
    return record