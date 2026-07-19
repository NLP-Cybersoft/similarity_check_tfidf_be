from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid4())


class SourceDocument(Base):
    __tablename__ = "source_documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(String(50), default="manual", nullable=False)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    domain: Mapped[str | None] = mapped_column(String(255), nullable=True)
    crawl_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_metadata: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)
    word_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    matches: Mapped[list["ReportMatch"]] = relationship(back_populates="source")


class Submission(Base):
    __tablename__ = "submissions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    word_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    reports: Mapped[list["SimilarityReport"]] = relationship(back_populates="submission", cascade="all, delete-orphan")


class SimilarityReport(Base):
    __tablename__ = "similarity_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    submission_id: Mapped[str] = mapped_column(ForeignKey("submissions.id"), nullable=False)
    similarity_percent: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    matched_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    flagged_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    detector_config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    source_breakdown: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    submission: Mapped[Submission] = relationship(back_populates="reports")
    matches: Mapped[list["ReportMatch"]] = relationship(back_populates="report", cascade="all, delete-orphan")


class ReportMatch(Base):
    __tablename__ = "report_matches"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    report_id: Mapped[str] = mapped_column(ForeignKey("similarity_reports.id"), nullable=False)
    source_id: Mapped[str | None] = mapped_column(ForeignKey("source_documents.id"), nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    source_chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    match_type: Mapped[str] = mapped_column(String(50), nullable=False)
    level: Mapped[str] = mapped_column(String(30), nullable=False)
    exact_score: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    shingle_score: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    tfidf_score: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    embedding_score: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    raw_score: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    final_score: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    citation_discount: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    submission_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    source_excerpt: Mapped[str] = mapped_column(Text, nullable=False)

    report: Mapped[SimilarityReport] = relationship(back_populates="matches")
    source: Mapped[SourceDocument | None] = relationship(back_populates="matches")
