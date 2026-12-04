from datetime import datetime, timezone
from uuid import UUID, uuid4
from fastapi import APIRouter, HTTPException, status
from backend.api.schemas.contracts import (
    InvestigationCreateRequest,
    InvestigationResponse,
    InvestigationStatus,
)

router = APIRouter(prefix="/investigations", tags=["investigations"])

# Temporary in-memory dict lets Day 1 endpoints work even before PostgreSQL/Celery are wired up
_STUB_STORE: dict[UUID, InvestigationResponse] = {}


@router.post("", response_model=InvestigationResponse, status_code=status.HTTP_201_CREATED)
def create_investigation(payload: InvestigationCreateRequest) -> InvestigationResponse:
    # Guard against empty submissions before creating a job ID
    if not payload.submitted_url and not payload.submitted_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Either submitted_url or submitted_text must be provided.",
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