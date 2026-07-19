from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SourceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1)
    kind: str = "manual"
    url: str | None = None
    title: str | None = None
    domain: str | None = None
    relevance_score: float | None = None
    source_metadata: dict = Field(default_factory=dict)


class SourceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    content: str
    kind: str
    url: str | None = None
    title: str | None = None
    domain: str | None = None
    crawl_status: str | None = None
    relevance_score: float | None = None
    source_metadata: dict = Field(default_factory=dict)
    word_count: int
    created_at: datetime


class CrawlRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=12)
    context: str = Field(default="", max_length=5000)
    use_openai_agent: bool = False
    min_relevance_score: float = Field(default=0.18, ge=0, le=1)
    respect_robots_txt: bool = True
    save_rejected: bool = False


class CrawlRejectedItem(BaseModel):
    url: str
    reason: str
    title: str | None = None
    relevance_score: float | None = None


class CrawlResponse(BaseModel):
    saved_sources: list[SourceRead]
    rejected: list[CrawlRejectedItem]
    agent_used: bool
    notes: list[str]


class SearchCandidateRead(BaseModel):
    url: str
    title: str | None = None
    reason: str | None = None


class SearchCrawlAnalyzeRequest(BaseModel):
    title: str = Field(default="Web-assisted submission", max_length=255)
    content: str = Field(default="", max_length=2000000)
    topic: str = Field(default="", max_length=5000)
    max_queries: int = Field(default=4, ge=1, le=10)
    max_urls: int = Field(default=8, ge=1, le=20)
    min_relevance_score: float = Field(default=0.18, ge=0, le=1)
    respect_robots_txt: bool = True
    save_rejected: bool = False
    include_existing_sources: bool = False
    allowed_domains: list[str] = Field(default_factory=list, max_length=100)
    blocked_domains: list[str] = Field(default_factory=list, max_length=100)
    threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    min_chunk_words: int = Field(default=28, ge=8, le=180)
    chunk_mode: str = Field(default="paragraph")
    shingle_size: int = Field(default=5, ge=3, le=10)
    use_citation_filter: bool = True
    use_lsa_embedding: bool = True


class AnalyzeRequest(BaseModel):
    title: str = Field(default="Untitled submission", max_length=255)
    content: str = Field(min_length=1)
    source_ids: list[str] | None = None
    threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    min_chunk_words: int = Field(default=28, ge=8, le=180)
    chunk_mode: str = Field(default="paragraph")
    shingle_size: int = Field(default=5, ge=3, le=10)
    use_citation_filter: bool = True
    use_lsa_embedding: bool = True


class ReportMatchRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    source_id: str | None
    source_name: str | None = None
    source_url: str | None = None
    source_domain: str | None = None
    chunk_index: int
    source_chunk_index: int
    match_type: str
    level: str
    exact_score: float
    shingle_score: float
    tfidf_score: float
    embedding_score: float
    raw_score: float
    final_score: float
    citation_discount: float
    token_count: int
    submission_excerpt: str
    source_excerpt: str


class ReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    submission_id: str
    submission_title: str
    submission_content: str
    similarity_percent: float
    matched_tokens: int
    total_tokens: int
    flagged_chunks: int
    total_chunks: int
    source_count: int
    detector_config: dict
    source_breakdown: list[dict]
    created_at: datetime
    matches: list[ReportMatchRead]


class SearchCrawlAnalyzeResponse(BaseModel):
    queries: list[str]
    candidates: list[SearchCandidateRead]
    crawl: CrawlResponse
    report: ReportRead | None = None
    notes: list[str]


class ReportListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    submission_id: str
    submission_title: str
    similarity_percent: float
    flagged_chunks: int
    total_chunks: int
    source_count: int
    created_at: datetime


class AnalyzeResponse(BaseModel):
    report: ReportRead
