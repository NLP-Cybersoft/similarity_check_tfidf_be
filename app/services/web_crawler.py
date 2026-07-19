from __future__ import annotations

import ipaddress
import json
import re
import socket
from dataclasses import dataclass, field
from io import BytesIO
from urllib.parse import parse_qs, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from app.core.config import settings
from app.services.analyzer import count_words, tokenize
from app.services.text_safety import strip_nul_bytes


PRIVATE_HOSTS = {"localhost", "localhost.localdomain"}
TEXT_MIME_HINTS = ("text/html", "text/plain", "application/xhtml+xml", "application/pdf")


@dataclass(frozen=True)
class CrawledPage:
    url: str
    final_url: str
    domain: str
    title: str
    content: str
    content_type: str
    status_code: int
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RelevanceDecision:
    accepted: bool
    score: float
    reason: str
    agent_used: bool


@dataclass(frozen=True)
class CrawlOutcome:
    page: CrawledPage | None
    decision: RelevanceDecision | None
    error: str | None = None


@dataclass(frozen=True)
class SearchCandidate:
    url: str
    title: str | None = None
    reason: str | None = None


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Only absolute http/https URLs are supported.")

    hostname = parsed.hostname or ""
    if hostname.lower() in PRIVATE_HOSTS:
        raise ValueError("Local/private hosts are not allowed.")

    if _is_private_hostname(hostname):
        raise ValueError("Private or loopback IP targets are not allowed.")

    return urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", parsed.query, ""))


def _is_private_hostname(hostname: str) -> bool:
    try:
        ip = ipaddress.ip_address(hostname)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
    except ValueError:
        pass

    try:
        resolved = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return False

    for item in resolved:
        address = item[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast:
            return True
    return False


def robots_allows(url: str) -> tuple[bool, str | None]:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    try:
        response = httpx.get(
            robots_url,
            timeout=settings.crawler_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": settings.crawler_user_agent},
        )
    except httpx.HTTPError as exc:
        return True, f"robots.txt unavailable: {exc.__class__.__name__}"

    if response.status_code >= 400:
        return True, f"robots.txt returned {response.status_code}"

    parser = RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(response.text.splitlines())
    allowed = parser.can_fetch(settings.crawler_user_agent, url)
    return allowed, None if allowed else "Blocked by robots.txt"


def fetch_page(url: str, respect_robots_txt: bool) -> tuple[CrawledPage | None, str | None]:
    try:
        normalized_url = normalize_url(url)
    except ValueError as exc:
        return None, str(exc)

    if respect_robots_txt and settings.crawler_enforce_robots:
        allowed, robots_note = robots_allows(normalized_url)
        if not allowed:
            return None, robots_note or "Blocked by robots.txt"

    try:
        with httpx.Client(
            timeout=settings.crawler_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": settings.crawler_user_agent},
        ) as client:
            response = client.get(normalized_url)
    except httpx.HTTPError as exc:
        return None, f"Fetch failed: {exc.__class__.__name__}"

    content_length = response.headers.get("content-length")
    if content_length and int(content_length) > settings.crawler_max_bytes:
        return None, "Document is larger than crawler limit."

    raw = response.content[: settings.crawler_max_bytes + 1]
    if len(raw) > settings.crawler_max_bytes:
        return None, "Document is larger than crawler limit."

    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type and not any(content_type.startswith(hint) for hint in TEXT_MIME_HINTS):
        return None, f"Unsupported content type: {content_type}"

    final_url = str(response.url)
    parsed = urlparse(final_url)
    domain = parsed.netloc.lower()

    if content_type == "application/pdf" or final_url.lower().endswith(".pdf"):
        title, text = extract_pdf_text(raw, final_url)
    elif content_type == "text/plain":
        title, text = derive_title_from_url(final_url), decode_bytes(raw)
    else:
        title, text = extract_html_text(raw, final_url)

    text = clean_text(text)
    if count_words(text) < 80:
        return None, "Not enough readable text after extraction."

    return (
        CrawledPage(
            url=normalized_url,
            final_url=final_url,
            domain=domain,
            title=title or derive_title_from_url(final_url),
            content=text,
            content_type=content_type or "unknown",
            status_code=response.status_code,
            metadata={
                "requested_url": normalized_url,
                "final_url": final_url,
                "content_type": content_type or "unknown",
                "status_code": response.status_code,
                "crawler_user_agent": settings.crawler_user_agent,
            },
        ),
        None,
    )


def decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1258", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_html_text(raw: bytes, final_url: str) -> tuple[str, str]:
    html = decode_bytes(raw)
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for tag in soup(["script", "style", "noscript", "svg", "canvas", "form", "nav", "footer", "header", "aside"]):
        tag.decompose()

    root = soup.find("article") or soup.find("main") or soup.body or soup
    blocks = []
    for element in root.find_all(["h1", "h2", "h3", "p", "li", "blockquote"], recursive=True):
        text = element.get_text(" ", strip=True)
        if len(text) >= 30:
            blocks.append(text)

    if not blocks:
        blocks = [root.get_text(" ", strip=True)]

    return title or derive_title_from_url(final_url), "\n\n".join(blocks)


def extract_pdf_text(raw: bytes, final_url: str) -> tuple[str, str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return derive_title_from_url(final_url), ""

    reader = PdfReader(BytesIO(raw))
    pages = [page.extract_text() or "" for page in reader.pages[:40]]
    return derive_title_from_url(final_url), "\n\n".join(page.strip() for page in pages if page.strip())


def clean_text(text: str) -> str:
    text = strip_nul_bytes(text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def derive_title_from_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/").split("/")[-1] or parsed.netloc
    return re.sub(r"[-_]+", " ", path).strip()[:180] or parsed.netloc


def heuristic_relevance(page: CrawledPage, context: str) -> RelevanceDecision:
    if not context.strip():
        return RelevanceDecision(True, 0.5, "No context provided; accepted readable source.", False)

    context_tokens = set(tokenize(context, remove_stopwords=True))
    page_tokens = set(tokenize(f"{page.title}\n{page.content[:8000]}", remove_stopwords=True))
    if not context_tokens or not page_tokens:
        return RelevanceDecision(True, 0.3, "Not enough terms for relevance scoring; accepted by fallback.", False)

    overlap = len(context_tokens & page_tokens)
    score = min(1.0, overlap / max(8, len(context_tokens)) * 1.4)
    accepted = score >= 0.18
    reason = "Keyword overlap relevance" if accepted else "Low keyword overlap with submission/topic"
    return RelevanceDecision(accepted, round(score, 4), reason, False)


def openai_relevance(page: CrawledPage, context: str) -> RelevanceDecision | None:
    if not settings.openai_api_key:
        return None

    try:
        from openai import OpenAI
    except ImportError:
        return None

    client = OpenAI(api_key=settings.openai_api_key)
    prompt = f"""
You are a source acquisition reviewer for a plagiarism/similarity checking system.
Decide whether the crawled page should be added as a comparison source.
Return strict JSON with keys: accepted boolean, relevance_score number 0..1, reason string.

Important:
- We need raw source text for exact match, shingling, TF-IDF, and embedding comparison.
- Do not summarize the page.
- Accept sources that are plausibly relevant to the submission/topic.
- Reject navigation pages, ads, login pages, spam, unrelated content, and pages with too little substantive content.

Submission/topic context:
{context[:4000]}

Page title: {page.title}
Page URL: {page.final_url}
Page text excerpt:
{page.content[:6000]}
""".strip()

    try:
        response = client.responses.create(
            model=settings.openai_crawler_model,
            input=prompt,
        )
        raw = response.output_text.strip()
        payload = json.loads(extract_json_object(raw))
    except Exception:
        return None

    try:
        score = float(payload.get("relevance_score", 0))
    except (TypeError, ValueError):
        score = 0

    return RelevanceDecision(
        accepted=bool(payload.get("accepted", False)),
        score=max(0.0, min(1.0, round(score, 4))),
        reason=str(payload.get("reason", "OpenAI relevance review")),
        agent_used=True,
    )


def plan_search_queries(context: str, max_queries: int) -> tuple[list[str], list[str]]:
    notes: list[str] = []
    fallback_query = build_fallback_query(context)

    if not settings.openai_api_key:
        notes.append("OPENAI_API_KEY is not configured; using one heuristic query and skipping OpenAI query planning.")
        return [fallback_query], notes

    try:
        from openai import OpenAI
    except ImportError:
        notes.append("OpenAI SDK is not installed; using heuristic query planning.")
        return [fallback_query], notes

    client = OpenAI(api_key=settings.openai_api_key)
    prompt = f"""
You are planning web searches for a plagiarism/similarity checking system.
Create diverse search queries that can find original source documents related to the supplied submission/topic.
Return strict JSON:
{{"queries": ["query 1", "query 2"]}}

Rules:
- Do not summarize the submission.
- Prefer distinctive phrases, technical terms, and likely source-document wording.
- Include Vietnamese queries when the source context is Vietnamese.
- Avoid queries with private personal data.
- Return at most {max_queries} queries.

Submission/topic:
{context[:5000]}
""".strip()

    try:
        response = client.responses.create(model=settings.openai_crawler_model, input=prompt)
        payload = json.loads(extract_json_object(response.output_text.strip()))
        queries = [str(item).strip() for item in payload.get("queries", []) if str(item).strip()]
    except Exception as exc:
        notes.append(f"OpenAI query planning failed; using heuristic query. Reason: {exc.__class__.__name__}")
        queries = []

    if not queries:
        queries = [fallback_query]

    return dedupe_strings(queries)[:max_queries], notes


def build_fallback_query(context: str) -> str:
    tokens = tokenize(context, remove_stopwords=True)
    seen: set[str] = set()
    distinctive: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        if len(token) >= 4:
            distinctive.append(token)
        if len(distinctive) >= 12:
            break

    return " ".join(distinctive) or context[:160].strip() or "document similarity source"


def dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        normalized = item.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(item.strip())
    return output


def search_candidate_urls(
    queries: list[str],
    max_urls: int,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
) -> tuple[list[SearchCandidate], list[str]]:
    notes: list[str] = []
    candidates: list[SearchCandidate] = []
    seen_urls: set[str] = set()

    if not settings.openai_api_key:
        notes.append("OPENAI_API_KEY is not configured; using public search fallback.")
        fallback_candidates, fallback_notes = search_candidate_urls_public(
            queries=queries,
            max_urls=max_urls,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
        return fallback_candidates, [*notes, *fallback_notes]

    try:
        from openai import OpenAI
    except ImportError:
        notes.append("OpenAI SDK is not installed; using public search fallback.")
        fallback_candidates, fallback_notes = search_candidate_urls_public(
            queries=queries,
            max_urls=max_urls,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
        return fallback_candidates, [*notes, *fallback_notes]

    client = OpenAI(api_key=settings.openai_api_key)

    web_search_tool: dict = {
        "type": "web_search",
        "search_context_size": "low",
    }
    filters: dict[str, list[str]] = {}
    if allowed_domains:
        filters["allowed_domains"] = [domain.strip() for domain in allowed_domains if domain.strip()]
    if blocked_domains:
        filters["blocked_domains"] = [domain.strip() for domain in blocked_domains if domain.strip()]
    if filters:
        web_search_tool["filters"] = filters

    for query in queries:
        if len(candidates) >= max_urls:
            break

        prompt = f"""
Search the web for source pages that could be used as comparison sources in a plagiarism/similarity checker.
Return strict JSON:
{{"candidate_urls": [{{"url": "https://...", "title": "page title", "reason": "why this is a plausible source"}}]}}

Query: {query}
Need: source documents with substantive raw text, not navigation pages or search result pages.
Limit to {max(1, max_urls - len(candidates))} candidate URLs.
""".strip()

        try:
            response = client.responses.create(
                model=settings.openai_search_model,
                tools=[web_search_tool],
                tool_choice="auto",
                include=["web_search_call.action.sources"],
                input=prompt,
            )
        except Exception as exc:
            notes.append(f"Search failed for query {query!r}: {exc.__class__.__name__}")
            continue

        for candidate in parse_candidate_urls_from_response(response):
            if candidate.url in seen_urls:
                continue
            seen_urls.add(candidate.url)
            candidates.append(candidate)
            if len(candidates) >= max_urls:
                break

    if len(candidates) < max_urls:
        fallback_candidates, fallback_notes = search_candidate_urls_public(
            queries=queries,
            max_urls=max_urls - len(candidates),
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
        notes.extend(fallback_notes)
        for candidate in fallback_candidates:
            if candidate.url in seen_urls:
                continue
            seen_urls.add(candidate.url)
            candidates.append(candidate)
            if len(candidates) >= max_urls:
                break

    return candidates, notes


def search_candidate_urls_public(
    queries: list[str],
    max_urls: int,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
) -> tuple[list[SearchCandidate], list[str]]:
    notes: list[str] = []
    candidates: list[SearchCandidate] = []
    seen_urls: set[str] = set()

    with httpx.Client(
        timeout=settings.crawler_timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": settings.crawler_user_agent},
    ) as client:
        for query in queries:
            if len(candidates) >= max_urls:
                break

            try:
                response = client.get("https://duckduckgo.com/html/", params={"q": query})
            except httpx.HTTPError as exc:
                notes.append(f"Public search failed for query {query!r}: {exc.__class__.__name__}")
                continue

            if response.status_code >= 400:
                notes.append(f"Public search returned {response.status_code} for query {query!r}.")
                continue

            soup = BeautifulSoup(response.text, "html.parser")
            links = soup.select("a.result__a") or soup.find_all("a", href=True)
            for link in links:
                raw_url = str(link.get("href") or "").strip()
                url = unwrap_search_result_url(raw_url)
                if not url.startswith(("http://", "https://")):
                    continue

                parsed = urlparse(url)
                domain = parsed.netloc.lower()
                if "duckduckgo.com" in domain:
                    continue
                if not domain_allowed(domain, allowed_domains, blocked_domains):
                    continue

                normalized = url.split("#", 1)[0].rstrip("/")
                if normalized in seen_urls:
                    continue
                seen_urls.add(normalized)

                title = link.get_text(" ", strip=True) or None
                candidates.append(
                    SearchCandidate(
                        url=normalized,
                        title=title,
                        reason="Public search fallback",
                    )
                )
                if len(candidates) >= max_urls:
                    break

    return dedupe_candidates(candidates)[:max_urls], notes


def unwrap_search_result_url(url: str) -> str:
    if url.startswith("//"):
        url = f"https:{url}"

    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    for key in ("uddg", "u"):
        values = query.get(key)
        if values and values[0].startswith(("http://", "https://")):
            return values[0]
    return url


def domain_allowed(
    domain: str,
    allowed_domains: list[str] | None,
    blocked_domains: list[str] | None,
) -> bool:
    normalized_domain = normalize_domain_filter(domain)
    allowed = [normalize_domain_filter(item) for item in allowed_domains or [] if item.strip()]
    blocked = [normalize_domain_filter(item) for item in blocked_domains or [] if item.strip()]

    if any(domain_matches(normalized_domain, item) for item in blocked):
        return False
    if allowed and not any(domain_matches(normalized_domain, item) for item in allowed):
        return False
    return True


def normalize_domain_filter(value: str) -> str:
    parsed = urlparse(value.strip() if "://" in value else f"https://{value.strip()}")
    return (parsed.netloc or parsed.path).lower().strip("/")


def domain_matches(domain: str, pattern: str) -> bool:
    return domain == pattern or domain.endswith(f".{pattern}")


def parse_candidate_urls_from_response(response) -> list[SearchCandidate]:
    candidates: list[SearchCandidate] = []

    output_text = getattr(response, "output_text", "") or ""
    if output_text:
        try:
            payload = json.loads(extract_json_object(output_text))
            for item in payload.get("candidate_urls", []):
                url = str(item.get("url", "")).strip()
                if url.startswith(("http://", "https://")):
                    candidates.append(
                        SearchCandidate(
                            url=url,
                            title=str(item.get("title") or "").strip() or None,
                            reason=str(item.get("reason") or "").strip() or None,
                        )
                    )
        except Exception:
            pass

    try:
        response_dict = response.model_dump()
    except AttributeError:
        response_dict = {}

    for url, title in collect_urls(response_dict):
        candidates.append(SearchCandidate(url=url, title=title, reason="OpenAI web_search source"))

    return dedupe_candidates(candidates)


def collect_urls(value) -> list[tuple[str, str | None]]:
    found: list[tuple[str, str | None]] = []
    if isinstance(value, dict):
        url_value = value.get("url") or value.get("source_website_url")
        if isinstance(url_value, str) and url_value.startswith(("http://", "https://")):
            title = value.get("title") or value.get("name")
            found.append((url_value, str(title).strip() if title else None))
        for nested in value.values():
            found.extend(collect_urls(nested))
    elif isinstance(value, list):
        for item in value:
            found.extend(collect_urls(item))
    return found


def dedupe_candidates(candidates: list[SearchCandidate]) -> list[SearchCandidate]:
    seen: set[str] = set()
    output: list[SearchCandidate] = []
    for candidate in candidates:
        normalized = candidate.url.split("#", 1)[0].rstrip("/")
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(SearchCandidate(url=normalized, title=candidate.title, reason=candidate.reason))
    return output


def extract_json_object(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found")
    return raw[start : end + 1]


def crawl_url(url: str, context: str, use_openai_agent: bool, min_relevance_score: float, respect_robots_txt: bool) -> CrawlOutcome:
    page, error = fetch_page(url, respect_robots_txt)
    if error or page is None:
        return CrawlOutcome(page=None, decision=None, error=error or "Unable to fetch page")

    decision = openai_relevance(page, context) if use_openai_agent else None
    if decision is None:
        decision = heuristic_relevance(page, context)

    if decision.score < min_relevance_score:
        decision = RelevanceDecision(
            accepted=False,
            score=decision.score,
            reason=f"{decision.reason}; below min relevance {min_relevance_score:.2f}",
            agent_used=decision.agent_used,
        )

    return CrawlOutcome(page=page, decision=decision)
