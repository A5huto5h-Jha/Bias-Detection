import os
import sys
from logging.config import fileConfig
from alembic import context
from sqlalchemy import engine_from_config, pool

# Add the project root directory to sys.path so Alembic can import 'backend.*' modules cleanly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

# Import your validated Settings and SQLAlchemy Base metadata
from backend.core.config import get_settings
from backend.database.session import Base
# Importing models registers all 13 tables onto Base.metadata so --autogenerate detects them
from backend.database import models  # noqa: F401

# Alembic Config object providing access to values within alembic.ini
config = context.config

# Override the dummy sqlalchemy.url in alembic.ini with the real DATABASE_URL from your .env file
config.set_main_option("sqlalchemy.url", get_settings().database_url)

# Configure Python logging from alembic.ini if present
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Tell Alembic which table definitions to compare against the live database when generating migrations
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Generates raw SQL migration scripts without needing an active database connection."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connects directly to PostgreSQL and applies schema changes inside a transaction."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,  # Avoids holding open pooled connections after migration finishes
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()