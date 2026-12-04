from fastapi import APIRouter, Depends
from backend.core.config import Settings, get_settings

router = APIRouter(tags=["health"])  # Groups health endpoints cleanly in Swagger/OpenAPI docs


@router.get("/health")
def health_check(settings: Settings = Depends(get_settings)) -> dict:
    # Returning loaded config values proves .env was parsed properly without exposing secret API keys
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "environment": settings.app_env,
        "version": settings.app_version,
    }