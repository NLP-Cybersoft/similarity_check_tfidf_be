from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.db.models import ReportMatch, SimilarityReport, SourceDocument, Submission
from app.db.session import get_db
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CrawlRejectedItem,
    CrawlRequest,
    CrawlResponse,
    ReportListItem,
    ReportMatchRead,
    ReportRead,
    SearchCandidateRead,
    SearchCrawlAnalyzeRequest,
    SearchCrawlAnalyzeResponse,
    SourceCreate,
    SourceRead,
)
from app.services.analyzer import AnalysisConfig, SourceInput, analyze_submission, count_words
from app.services.file_text import extract_text_from_upload
from app.services.text_safety import safe_metadata, safe_text
from app.services.web_crawler import crawl_url, plan_search_queries, search_candidate_urls


router = APIRouter()

SAMPLE_SOURCES = [
    SourceCreate(
        name="Giáo trình nhập môn AI",
        kind="sample",
        content=(
            "Học máy là một nhánh của trí tuệ nhân tạo. Nó cho phép hệ thống máy tính học từ dữ liệu "
            "và cải thiện hiệu quả theo thời gian mà không cần lập trình cứng từng quy tắc. "
            "Trí tuệ nhân tạo còn bao gồm xử lý ngôn ngữ tự nhiên, thị giác máy tính và hệ chuyên gia."
        ),
    ),
    SourceCreate(
        name="Bài viết về học sâu",
        kind="sample",
        content=(
            "Học sâu là một lĩnh vực của học máy, thường sử dụng mạng nơ ron nhiều tầng. "
            "Các mô hình này được dùng trong nhận diện hình ảnh, xử lý giọng nói, xử lý ngôn ngữ tự nhiên "
            "và dự đoán hành vi người dùng."
        ),
    ),
    SourceCreate(
        name="Ghi chú TF-IDF và truy hồi văn bản",
        kind="sample",
        content=(
            "TF-IDF là phương pháp biểu diễn văn bản thành vector số. Term Frequency đo tần suất xuất hiện "
            "của từ trong tài liệu, còn Inverse Document Frequency giảm trọng số của những từ quá phổ biến. "
            "Khi kết hợp TF-IDF với cosine similarity, hệ thống có thể tìm tài liệu gần nhất với câu hỏi "
            "hoặc phát hiện đoạn văn có nội dung tương đồng."
        ),
    ),
]


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/sources", response_model=SourceRead)
def create_source(payload: SourceCreate, db: Session = Depends(get_db)) -> SourceDocument:
    content = safe_text(payload.content.strip()) or ""
    source = SourceDocument(
        name=safe_text(payload.name.strip()) or "Manual source",
        content=content,
        kind=safe_text(payload.kind.strip()) or "manual",
        url=safe_text(payload.url.strip()) if payload.url else None,
        title=safe_text(payload.title.strip()) if payload.title else None,
        domain=safe_text(payload.domain.strip()) if payload.domain else None,
        relevance_score=payload.relevance_score,
        source_metadata=safe_metadata(payload.source_metadata),
        word_count=count_words(content),
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return source


@router.post("/sources/upload", response_model=SourceRead)
async def upload_source(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> SourceDocument:
    content = (await extract_text_from_upload(file)).strip()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded source has no readable text.")

    source = SourceDocument(
        name=safe_text((name or file.filename or "Uploaded source").strip()) or "Uploaded source",
        content=content,
        kind="upload",
        source_metadata=safe_metadata({"filename": file.filename, "content_type": file.content_type}),
        word_count=count_words(content),
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return source


@router.post("/sources/seed", response_model=list[SourceRead])
def seed_sources(db: Session = Depends(get_db)) -> list[SourceDocument]:
    created: list[SourceDocument] = []
    existing_names = set(db.scalars(select(SourceDocument.name)).all())
    for sample in SAMPLE_SOURCES:
        if sample.name in existing_names:
            continue
        source = SourceDocument(
            name=sample.name,
            content=sample.content,
            kind=sample.kind,
            source_metadata={"seed": True},
            word_count=count_words(sample.content),
        )
        db.add(source)
        created.append(source)

    db.commit()
    for source in created:
        db.refresh(source)
    return created


@router.get("/sources", response_model=list[SourceRead])
def list_sources(db: Session = Depends(get_db)) -> list[SourceDocument]:
    return list(db.scalars(select(SourceDocument).order_by(SourceDocument.created_at.desc())).all())


@router.delete("/sources/{source_id}")
def delete_source(source_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    source = db.get(SourceDocument, source_id)
    if not source:
        raise HTTPException(status_code=404, detail="Source not found.")

    matches = db.scalars(select(ReportMatch).where(ReportMatch.source_id == source_id)).all()
    for match in matches:
        match.source_id = None

    db.delete(source)
    db.commit()
    return {"status": "deleted"}


@router.post("/crawl/urls", response_model=CrawlResponse)
def crawl_urls(payload: CrawlRequest, db: Session = Depends(get_db)) -> CrawlResponse:
    if len(payload.urls) > settings.crawler_max_urls:
        raise HTTPException(status_code=400, detail=f"At most {settings.crawler_max_urls} URLs can be crawled at once.")

    return crawl_and_save_sources(
        db=db,
        urls=payload.urls,
        context=payload.context,
        use_openai_agent=payload.use_openai_agent,
        min_relevance_score=payload.min_relevance_score,
        respect_robots_txt=payload.respect_robots_txt,
        save_rejected=payload.save_rejected,
    )


@router.post("/crawl/search-and-analyze", response_model=SearchCrawlAnalyzeResponse)
def search_crawl_and_analyze(
    payload: SearchCrawlAnalyzeRequest,
    db: Session = Depends(get_db),
) -> SearchCrawlAnalyzeResponse:
    context = "\n\n".join(part for part in [payload.topic.strip(), payload.content.strip()] if part).strip()
    if not context:
        raise HTTPException(status_code=400, detail="Provide a submission content or topic for search-driven crawl.")

    max_queries = min(payload.max_queries, settings.search_agent_max_queries)
    max_urls = min(payload.max_urls, settings.search_agent_max_urls)
    queries, query_notes = plan_search_queries(context, max_queries=max_queries)
    candidates, search_notes = search_candidate_urls(
        queries=queries,
        max_urls=max_urls,
        allowed_domains=payload.allowed_domains,
        blocked_domains=payload.blocked_domains,
    )

    crawl_response = crawl_and_save_sources(
        db=db,
        urls=[candidate.url for candidate in candidates],
        context=context,
        use_openai_agent=True,
        min_relevance_score=payload.min_relevance_score,
        respect_robots_txt=payload.respect_robots_txt,
        save_rejected=payload.save_rejected,
    )

    report: ReportRead | None = None
    if payload.content.strip() and crawl_response.saved_sources:
        sources = list(crawl_response.saved_sources)
        if payload.include_existing_sources:
            source_ids = {source.id for source in sources}
            existing_sources = db.scalars(select(SourceDocument).where(~SourceDocument.id.in_(source_ids))).all()
            sources.extend(existing_sources)

        report = persist_similarity_report(
            db=db,
            title=payload.title,
            content=payload.content,
            sources=sources,
            config=build_analysis_config(
                threshold=payload.threshold,
                min_chunk_words=payload.min_chunk_words,
                chunk_mode=payload.chunk_mode,
                shingle_size=payload.shingle_size,
                use_citation_filter=payload.use_citation_filter,
                use_lsa_embedding=payload.use_lsa_embedding,
            ),
        )

    notes = [
        *query_notes,
        *search_notes,
        *crawl_response.notes,
    ]
    if not candidates:
        notes.append("No candidate URLs were returned by the search agent.")
    if payload.content.strip() and crawl_response.saved_sources and report is None:
        notes.append("Sources were saved, but report generation was skipped.")

    return SearchCrawlAnalyzeResponse(
        queries=queries,
        candidates=[SearchCandidateRead(url=item.url, title=item.title, reason=item.reason) for item in candidates],
        crawl=crawl_response,
        report=report,
        notes=notes,
    )


def crawl_and_save_sources(
    db: Session,
    urls: list[str],
    context: str,
    use_openai_agent: bool,
    min_relevance_score: float,
    respect_robots_txt: bool,
    save_rejected: bool,
) -> CrawlResponse:
    saved_sources: list[SourceDocument] = []
    rejected: list[CrawlRejectedItem] = []
    notes: list[str] = []
    seen_urls: set[str] = set()

    for raw_url in urls:
        url = raw_url.strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        outcome = crawl_url(
            url=url,
            context=context,
            use_openai_agent=use_openai_agent,
            min_relevance_score=min_relevance_score,
            respect_robots_txt=respect_robots_txt,
        )

        if outcome.error or outcome.page is None or outcome.decision is None:
            rejected.append(CrawlRejectedItem(url=url, reason=outcome.error or "Unable to crawl URL"))
            continue

        page = outcome.page
        decision = outcome.decision
        metadata = safe_metadata({
            **page.metadata,
            "relevance_reason": decision.reason,
            "agent_used": decision.agent_used,
        })

        if not decision.accepted and not save_rejected:
            rejected.append(
                CrawlRejectedItem(
                    url=page.final_url,
                    title=page.title,
                    reason=decision.reason,
                    relevance_score=decision.score,
                )
            )
            continue

        source = SourceDocument(
            name=safe_text(page.title[:255]) or page.domain,
            title=safe_text(page.title[:500]),
            content=safe_text(page.content) or "",
            kind="web" if decision.accepted else "web_rejected",
            url=safe_text(page.final_url),
            domain=safe_text(page.domain),
            crawl_status="accepted" if decision.accepted else "rejected_saved",
            relevance_score=decision.score,
            source_metadata=metadata,
            word_count=count_words(safe_text(page.content) or ""),
        )
        db.add(source)
        saved_sources.append(source)

    if use_openai_agent and not any(source.source_metadata.get("agent_used") for source in saved_sources):
        notes.append("OpenAI agent was requested, but heuristic relevance was used when the agent was unavailable.")

    db.commit()
    for source in saved_sources:
        db.refresh(source)

    return CrawlResponse(
        saved_sources=saved_sources,
        rejected=rejected,
        agent_used=any(source.source_metadata.get("agent_used") for source in saved_sources),
        notes=notes,
    )


@router.post("/submissions/upload")
async def upload_submission(file: UploadFile = File(...)) -> dict[str, str]:
    content = (await extract_text_from_upload(file)).strip()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded submission has no readable text.")
    return {"title": file.filename or "Uploaded submission", "content": content}


@router.post("/reports/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest, db: Session = Depends(get_db)) -> AnalyzeResponse:
    source_query = select(SourceDocument)
    if payload.source_ids:
        source_query = source_query.where(SourceDocument.id.in_(payload.source_ids))
    sources = list(db.scalars(source_query).all())
    if not sources:
        raise HTTPException(status_code=400, detail="Create or upload at least one source document first.")

    report = persist_similarity_report(
        db=db,
        title=payload.title,
        content=payload.content,
        sources=sources,
        config=build_analysis_config(
            threshold=payload.threshold,
            min_chunk_words=payload.min_chunk_words,
            chunk_mode=payload.chunk_mode,
            shingle_size=payload.shingle_size,
            use_citation_filter=payload.use_citation_filter,
            use_lsa_embedding=payload.use_lsa_embedding,
        ),
    )
    return AnalyzeResponse(report=report)


def build_analysis_config(
    threshold: float,
    min_chunk_words: int,
    chunk_mode: str,
    shingle_size: int,
    use_citation_filter: bool,
    use_lsa_embedding: bool,
) -> AnalysisConfig:
    return AnalysisConfig(
        threshold=threshold,
        min_chunk_words=min_chunk_words,
        chunk_mode="sentence" if chunk_mode == "sentence" else "paragraph",
        shingle_size=shingle_size,
        use_citation_filter=use_citation_filter,
        use_lsa_embedding=use_lsa_embedding,
    )


def persist_similarity_report(
    db: Session,
    title: str,
    content: str,
    sources: list[SourceDocument],
    config: AnalysisConfig,
) -> ReportRead:
    safe_title = safe_text(title.strip()) or "Untitled submission"
    safe_content = safe_text(content.strip()) or ""
    analysis = analyze_submission(
        title=safe_title,
        content=safe_content,
        sources=[
            SourceInput(
                id=source.id,
                name=safe_text(source.name) or "Source",
                content=safe_text(source.content) or "",
            )
            for source in sources
        ],
        config=config,
    )

    submission = Submission(
        title=safe_title,
        content=safe_content,
        word_count=count_words(safe_content),
    )
    report = SimilarityReport(
        submission=submission,
        similarity_percent=analysis.similarity_percent,
        matched_tokens=analysis.matched_tokens,
        total_tokens=analysis.total_tokens,
        flagged_chunks=analysis.flagged_chunks,
        total_chunks=analysis.total_chunks,
        source_count=analysis.source_count,
        detector_config=analysis.detector_config,
        source_breakdown=analysis.source_breakdown,
    )

    for match in analysis.matches:
        report.matches.append(
            ReportMatch(
                source_id=match.source_id,
                chunk_index=match.chunk_index,
                source_chunk_index=match.source_chunk_index,
                match_type=match.match_type,
                level=match.level,
                exact_score=match.exact_score,
                shingle_score=match.shingle_score,
                tfidf_score=match.tfidf_score,
                embedding_score=match.embedding_score,
                raw_score=match.raw_score,
                final_score=match.final_score,
                citation_discount=match.citation_discount,
                token_count=match.token_count,
                submission_excerpt=safe_text(match.submission_excerpt) or "",
                source_excerpt=safe_text(match.source_excerpt) or "",
            )
        )

    db.add(report)
    db.commit()
    db.refresh(report)
    return read_report(report.id, db)


@router.get("/reports", response_model=list[ReportListItem])
def list_reports(db: Session = Depends(get_db)) -> list[ReportListItem]:
    reports = db.scalars(
        select(SimilarityReport)
        .options(selectinload(SimilarityReport.submission))
        .order_by(SimilarityReport.created_at.desc())
    ).all()
    return [
        ReportListItem(
            id=report.id,
            submission_id=report.submission_id,
            submission_title=report.submission.title,
            similarity_percent=report.similarity_percent,
            flagged_chunks=report.flagged_chunks,
            total_chunks=report.total_chunks,
            source_count=report.source_count,
            created_at=report.created_at,
        )
        for report in reports
    ]


@router.get("/reports/{report_id}", response_model=ReportRead)
def read_report(report_id: str, db: Session = Depends(get_db)) -> ReportRead:
    report = db.scalar(
        select(SimilarityReport)
        .where(SimilarityReport.id == report_id)
        .options(
            selectinload(SimilarityReport.submission),
            selectinload(SimilarityReport.matches).selectinload(ReportMatch.source),
        )
    )
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")

    return ReportRead(
        id=report.id,
        submission_id=report.submission_id,
        submission_title=report.submission.title,
        submission_content=report.submission.content,
        similarity_percent=report.similarity_percent,
        matched_tokens=report.matched_tokens,
        total_tokens=report.total_tokens,
        flagged_chunks=report.flagged_chunks,
        total_chunks=report.total_chunks,
        source_count=report.source_count,
        detector_config=report.detector_config,
        source_breakdown=report.source_breakdown,
        created_at=report.created_at,
        matches=[
            ReportMatchRead(
                id=match.id,
                source_id=match.source_id,
                source_name=match.source.name if match.source else None,
                source_url=match.source.url if match.source else None,
                source_domain=match.source.domain if match.source else None,
                chunk_index=match.chunk_index,
                source_chunk_index=match.source_chunk_index,
                match_type=match.match_type,
                level=match.level,
                exact_score=match.exact_score,
                shingle_score=match.shingle_score,
                tfidf_score=match.tfidf_score,
                embedding_score=match.embedding_score,
                raw_score=match.raw_score,
                final_score=match.final_score,
                citation_discount=match.citation_discount,
                token_count=match.token_count,
                submission_excerpt=match.submission_excerpt,
                source_excerpt=match.source_excerpt,
            )
            for match in sorted(report.matches, key=lambda item: item.final_score, reverse=True)
        ],
    )
