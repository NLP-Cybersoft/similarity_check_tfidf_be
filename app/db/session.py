from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings


engine_kwargs = {
    "echo": settings.sql_echo,
    "pool_pre_ping": True,
}

if settings.database_url.startswith("postgresql+psycopg"):
    # Supabase's PgBouncer transaction pooler can reuse backend connections with
    # prepared statement names left behind by another client. Disabling psycopg's
    # automatic server-side prepare avoids DuplicatePreparedStatement errors.
    engine_kwargs["connect_args"] = {"prepare_threshold": None}

engine = create_engine(settings.database_url, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
