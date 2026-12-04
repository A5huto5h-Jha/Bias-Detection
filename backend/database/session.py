from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from backend.core.config import get_settings

settings = get_settings()

# pool_pre_ping tests connections before use so dropped PostgreSQL connections auto-recover
engine = create_engine(settings.database_url, pool_pre_ping=True)

# autocommit=False & autoflush=False give explicit transactional control over multi-table writes
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    # Base class that tracks all ORM table metadata for Alembic autogenerate migrations
    pass


def get_db():
    # FastAPI dependency generator: yields a DB session per request and guarantees cleanup in 'finally'
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()