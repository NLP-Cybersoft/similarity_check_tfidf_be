from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer


TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+|\n+")
PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
REFERENCE_HEADING_RE = re.compile(r"\b(tài liệu tham khảo|nguồn tham khảo|references|bibliography|works cited)\b", re.I)
CITATION_RE = re.compile(
    r"(\[[0-9,\s;-]{1,30}\])|(\([A-ZÀ-Ỹ][^()]{1,90},\s*(?:19|20)\d{2}[a-z]?\))",
    re.UNICODE,
)
QUOTE_RE = re.compile(r'("[^"]{20,}")|(“[^”]{20,}”)|(\'[^\']{20,}\')', re.UNICODE)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "with",
    "bị",
    "bởi",
    "các",
    "cái",
    "cần",
    "cho",
    "có",
    "của",
    "cũng",
    "đã",
    "đang",
    "để",
    "đến",
    "được",
    "do",
    "đó",
    "hay",
    "khi",
    "không",
    "là",
    "lại",
    "mà",
    "một",
    "này",
    "nên",
    "như",
    "những",
    "ở",
    "ra",
    "rằng",
    "sẽ",
    "sự",
    "thì",
    "trong",
    "và",
    "vào",
    "với",
}


@dataclass(frozen=True)
class SourceInput:
    id: str
    name: str
    content: str


@dataclass(frozen=True)
class Chunk:
    document_id: str
    document_name: str
    index: int
    text: str
    tokens: tuple[str, ...]

    @property
    def token_count(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class AnalysisConfig:
    threshold: float = 0.35
    min_chunk_words: int = 28
    chunk_mode: Literal["paragraph", "sentence"] = "paragraph"
    shingle_size: int = 5
    use_citation_filter: bool = True
    use_lsa_embedding: bool = True


@dataclass(frozen=True)
class Match:
    source_id: str
    source_name: str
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


@dataclass(frozen=True)
class AnalysisResult:
    similarity_percent: float
    matched_tokens: int
    total_tokens: int
    flagged_chunks: int
    total_chunks: int
    source_count: int
    source_breakdown: list[dict]
    matches: list[Match]
    detector_config: dict


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    tokens = TOKEN_RE.findall(normalize_text(text))
    if remove_stopwords:
        return [token for token in tokens if token not in STOPWORDS]
    return tokens


def count_words(text: str) -> int:
    return len(tokenize(text))


def split_units(text: str, mode: str) -> list[str]:
    if mode == "paragraph":
        paragraphs = [part.strip() for part in PARAGRAPH_SPLIT_RE.split(text) if part.strip()]
        if len(paragraphs) > 1:
            return paragraphs

    return [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]


def chunk_document(document_id: str, document_name: str, text: str, mode: str, min_words: int) -> list[Chunk]:
    units = split_units(text, mode)
    chunks: list[Chunk] = []
    buffer: list[str] = []
    buffer_words = 0

    for unit in units:
        words = tokenize(unit)
        if not words:
            continue
        buffer.append(unit)
        buffer_words += len(words)
        if buffer_words >= min_words:
            chunk_text = " ".join(buffer).strip()
            chunks.append(
                Chunk(
                    document_id=document_id,
                    document_name=document_name,
                    index=len(chunks),
                    text=chunk_text,
                    tokens=tuple(tokenize(chunk_text)),
                )
            )
            buffer = []
            buffer_words = 0

    if buffer:
        chunk_text = " ".join(buffer).strip()
        chunks.append(
            Chunk(
                document_id=document_id,
                document_name=document_name,
                index=len(chunks),
                text=chunk_text,
                tokens=tuple(tokenize(chunk_text)),
            )
        )

    return chunks


def preprocess_for_vectorizer(text: str) -> str:
    return " ".join(tokenize(text, remove_stopwords=True))


def longest_common_token_run(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    if not left or not right:
        return 0

    previous = [0] * (len(right) + 1)
    best = 0
    for left_token in left:
        current = [0] * (len(right) + 1)
        for j, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current[j] = previous[j - 1] + 1
                if current[j] > best:
                    best = current[j]
        previous = current
    return best


def exact_match_score(left: Chunk, right: Chunk) -> float:
    if not left.tokens or not right.tokens:
        return 0.0
    if left.tokens == right.tokens:
        return 1.0

    shorter = max(1, min(left.token_count, right.token_count))
    common_run = longest_common_token_run(left.tokens, right.tokens)
    return round(common_run / shorter, 4)


def shingles(tokens: tuple[str, ...], size: int) -> set[str]:
    if not tokens:
        return set()
    if len(tokens) < size:
        return {" ".join(tokens)}
    return {" ".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def shingle_score(left: Chunk, right: Chunk, size: int) -> float:
    left_shingles = shingles(left.tokens, size)
    right_shingles = shingles(right.tokens, size)
    if not left_shingles or not right_shingles:
        return 0.0
    return round(len(left_shingles & right_shingles) / len(left_shingles | right_shingles), 4)


def citation_discount(text: str) -> float:
    normalized = normalize_text(text)
    if not normalized:
        return 0.0

    if REFERENCE_HEADING_RE.search(text):
        return 0.85

    quote_chars = sum(len(match.group(0)) for match in QUOTE_RE.finditer(text))
    quote_ratio = quote_chars / max(1, len(text))
    citation_hits = len(CITATION_RE.findall(text))
    signal = min(1.0, quote_ratio + citation_hits * 0.12)
    if signal >= 0.6:
        return 0.65
    if signal >= 0.35:
        return 0.45
    if signal >= 0.15:
        return 0.25
    return 0.0


def build_tfidf_scores(submission_chunks: list[Chunk], source_chunks: list[Chunk]) -> np.ndarray:
    documents = [preprocess_for_vectorizer(chunk.text) for chunk in source_chunks + submission_chunks]
    if not " ".join(documents).strip():
        return np.zeros((len(submission_chunks), len(source_chunks)))

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=1)
    matrix = vectorizer.fit_transform(documents)
    source_matrix = matrix[: len(source_chunks)]
    submission_matrix = matrix[len(source_chunks) :]
    return cosine_similarity(submission_matrix, source_matrix)


def build_lsa_scores(submission_chunks: list[Chunk], source_chunks: list[Chunk]) -> np.ndarray:
    documents = [preprocess_for_vectorizer(chunk.text) for chunk in source_chunks + submission_chunks]
    if not " ".join(documents).strip():
        return np.zeros((len(submission_chunks), len(source_chunks)))

    vectorizer = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b", min_df=1, max_features=8000)
    tfidf_matrix = vectorizer.fit_transform(documents)
    rows, features = tfidf_matrix.shape
    n_components = min(64, rows - 1, features - 1)
    if n_components < 2:
        source_matrix = tfidf_matrix[: len(source_chunks)]
        submission_matrix = tfidf_matrix[len(source_chunks) :]
        return cosine_similarity(submission_matrix, source_matrix)

    try:
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        normalizer = Normalizer(copy=False)
        embedded = normalizer.fit_transform(svd.fit_transform(tfidf_matrix))
    except ValueError:
        source_matrix = tfidf_matrix[: len(source_chunks)]
        submission_matrix = tfidf_matrix[len(source_chunks) :]
        return cosine_similarity(submission_matrix, source_matrix)

    source_embeddings = embedded[: len(source_chunks)]
    submission_embeddings = embedded[len(source_chunks) :]
    return cosine_similarity(submission_embeddings, source_embeddings)


def level_for_score(score: float, threshold: float) -> str:
    if score >= 0.78:
        return "high"
    if score >= threshold:
        return "review"
    return "low"


def choose_match_type(scores: dict[str, float]) -> tuple[str, float]:
    weighted = {
        "exact_match": scores["exact_score"],
        "shingling": scores["shingle_score"] * 1.05,
        "tfidf_cosine": scores["tfidf_score"] * 0.92,
        "semantic_lsa": scores["embedding_score"] * 0.82,
    }
    match_type, weighted_score = max(weighted.items(), key=lambda item: item[1])
    return match_type, round(min(1.0, weighted_score), 4)


def analyze_submission(
    title: str,
    content: str,
    sources: list[SourceInput],
    config: AnalysisConfig,
) -> AnalysisResult:
    del title

    submission_chunks = chunk_document("submission", "Submission", content, config.chunk_mode, config.min_chunk_words)
    source_chunks: list[Chunk] = []
    for source in sources:
        source_chunks.extend(
            chunk_document(source.id, source.name, source.content, "paragraph", config.min_chunk_words)
        )

    total_tokens = sum(chunk.token_count for chunk in submission_chunks)
    if not submission_chunks or not source_chunks:
        return AnalysisResult(
            similarity_percent=0,
            matched_tokens=0,
            total_tokens=total_tokens,
            flagged_chunks=0,
            total_chunks=len(submission_chunks),
            source_count=len(sources),
            source_breakdown=[],
            matches=[],
            detector_config=config_to_dict(config),
        )

    tfidf_scores = build_tfidf_scores(submission_chunks, source_chunks)
    embedding_scores = (
        build_lsa_scores(submission_chunks, source_chunks)
        if config.use_lsa_embedding
        else np.zeros((len(submission_chunks), len(source_chunks)))
    )

    matches: list[Match] = []
    matched_tokens = 0
    source_token_counts: dict[str, int] = {}

    for submission_index, submission_chunk in enumerate(submission_chunks):
        best_match: Match | None = None
        for source_index, source_chunk in enumerate(source_chunks):
            exact = exact_match_score(submission_chunk, source_chunk)
            shingle = shingle_score(submission_chunk, source_chunk, config.shingle_size)
            tfidf = float(tfidf_scores[submission_index, source_index])
            embedding = float(embedding_scores[submission_index, source_index])
            detector_scores = {
                "exact_score": exact,
                "shingle_score": shingle,
                "tfidf_score": tfidf,
                "embedding_score": embedding,
            }
            match_type, raw_score = choose_match_type(detector_scores)
            discount = citation_discount(submission_chunk.text) if config.use_citation_filter else 0.0
            final_score = round(raw_score * (1 - discount), 4)
            candidate = Match(
                source_id=source_chunk.document_id,
                source_name=source_chunk.document_name,
                chunk_index=submission_chunk.index,
                source_chunk_index=source_chunk.index,
                match_type=match_type,
                level=level_for_score(final_score, config.threshold),
                exact_score=round(exact, 4),
                shingle_score=round(shingle, 4),
                tfidf_score=round(tfidf, 4),
                embedding_score=round(embedding, 4),
                raw_score=round(raw_score, 4),
                final_score=final_score,
                citation_discount=round(discount, 4),
                token_count=submission_chunk.token_count,
                submission_excerpt=submission_chunk.text,
                source_excerpt=source_chunk.text,
            )
            if best_match is None or candidate.final_score > best_match.final_score:
                best_match = candidate

        if best_match is not None:
            matches.append(best_match)
            if best_match.final_score >= config.threshold:
                matched_tokens += best_match.token_count
                source_token_counts[best_match.source_name] = (
                    source_token_counts.get(best_match.source_name, 0) + best_match.token_count
                )

    flagged_chunks = sum(1 for match in matches if match.final_score >= config.threshold)
    source_breakdown = [
        {
            "source_name": source_name,
            "matched_tokens": tokens,
            "percent_of_submission": round(tokens / max(1, total_tokens) * 100, 1),
        }
        for source_name, tokens in sorted(source_token_counts.items(), key=lambda item: item[1], reverse=True)
    ]

    return AnalysisResult(
        similarity_percent=round(matched_tokens / max(1, total_tokens) * 100, 1),
        matched_tokens=matched_tokens,
        total_tokens=total_tokens,
        flagged_chunks=flagged_chunks,
        total_chunks=len(submission_chunks),
        source_count=len(sources),
        source_breakdown=source_breakdown,
        matches=sorted(matches, key=lambda match: match.final_score, reverse=True),
        detector_config=config_to_dict(config),
    )


def config_to_dict(config: AnalysisConfig) -> dict:
    return {
        "threshold": config.threshold,
        "min_chunk_words": config.min_chunk_words,
        "chunk_mode": config.chunk_mode,
        "shingle_size": config.shingle_size,
        "use_citation_filter": config.use_citation_filter,
        "use_lsa_embedding": config.use_lsa_embedding,
        "embedding_note": "LSA embedding via TF-IDF + TruncatedSVD; replaceable with transformer embeddings later.",
    }
