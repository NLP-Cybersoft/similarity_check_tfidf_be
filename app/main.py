from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import inspect, text

from app.api import router as api_router
from app.core.config import settings
from app.db import Base, engine
from app.db import models as _models


app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {"name": settings.app_name, "docs": "/docs", "api": settings.api_prefix}


@app.on_event("startup")
def create_tables() -> None:
    _ = _models
    Base.metadata.create_all(bind=engine)
    ensure_source_document_columns()


def ensure_source_document_columns() -> None:
    inspector = inspect(engine)
    if "source_documents" not in inspector.get_table_names():
        return

    existing_columns = {column["name"] for column in inspector.get_columns("source_documents")}
    column_definitions = {
        "url": "TEXT",
        "title": "VARCHAR(500)",
        "domain": "VARCHAR(255)",
        "crawl_status": "VARCHAR(50)",
        "relevance_score": "DOUBLE PRECISION",
        "metadata": "JSONB NOT NULL DEFAULT '{}'::jsonb",
    }

    if engine.dialect.name == "sqlite":
        column_definitions["relevance_score"] = "FLOAT"
        column_definitions["metadata"] = "JSON NOT NULL DEFAULT '{}'"

    with engine.begin() as connection:
        for column_name, definition in column_definitions.items():
            if column_name in existing_columns:
                continue
            connection.execute(text(f"ALTER TABLE source_documents ADD COLUMN {column_name} {definition}"))


app.include_router(api_router, prefix=settings.api_prefix)
