from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import health, investigations
from backend.core.config import get_settings
from backend.core.logging import setup_logging

settings = get_settings()
setup_logging(settings.log_level)  # Initialize JSON logging before any routes handle requests

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Evidence-grounded multimodal news investigation API",
)

# Allows Person B's Vite/React dev server (e.g., localhost:5173) to call FastAPI without browser CORS blocks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register modular route files so main.py stays clean as more endpoints are added
app.include_router(health.router)
app.include_router(investigations.router)