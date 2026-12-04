from functools import lru_cache  # Caches the Settings object so .env isn't re-read on every request
from pydantic_settings import BaseSettings, SettingsConfigDict  # Validates env vars into typed Python attributes


class Settings(BaseSettings):
    # Basic app identity exposed via the /health endpoint
    app_name: str = "FramingLens"
    app_env: str = "development"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # Database and queue URLs injected from Docker Compose or local .env
    database_url: str = "postgresql+psycopg2://framinglens:framinglens@localhost:5432/framinglens"
    redis_url: str = "redis://localhost:6379/0"

    # External service credentials and pinned model version for auditability
    search_api_key: str = ""
    llm_api_key: str = ""
    llm_model_version: str = "gpt-4o-mini-2024-07-18"

    # 384 matches the output vector size of sentence-transformers/all-MiniLM-L6-v2 (used on Day 4)
    embedding_dim: int = 384

    # Tells Pydantic to read from .env in UTF-8 and ignore unrelated OS environment variables
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache  # Ensures a single shared Settings instance across FastAPI dependency injection
def get_settings() -> Settings:
    return Settings()