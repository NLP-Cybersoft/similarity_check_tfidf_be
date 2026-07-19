from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://127.0.0.1:3000,http://localhost:3000")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _database_url() -> str:
    explicit_url = os.getenv("DATABASE_URL")
    if explicit_url:
        return explicit_url.strip()

    host = os.getenv("DB_HOST", "127.0.0.1")
    port = os.getenv("DB_PORT", "5432")
    user = os.getenv("DB_USER", "postgres")
    password = os.getenv("DB_PASSWORD", "postgres")
    database = os.getenv("DATABASE", "originality_guard")

    return (
        f"postgresql+psycopg://{quote_plus(user)}:{quote_plus(password)}@"
        f"{host}:{port}/{quote_plus(database)}"
    )


@dataclass(frozen=True)
class Settings:
    app_name: str = "Originality Guard API"
    api_prefix: str = "/api"
    cors_origins: list[str] = None  # type: ignore[assignment]
    database_url: str = ""
    sql_echo: bool = False
    openai_api_key: str = ""
    openai_crawler_model: str = "gpt-5-mini"
    openai_search_model: str = "gpt-5-mini"
    crawler_user_agent: str = "OriginalityGuardBot/0.1"
    crawler_timeout_seconds: int = 12
    crawler_max_bytes: int = 2_000_000
    crawler_enforce_robots: bool = True
    crawler_max_urls: int = 8
    search_agent_max_queries: int = 5
    search_agent_max_urls: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(self, "cors_origins", _cors_origins())
        object.__setattr__(self, "database_url", _database_url())
        object.__setattr__(
            self,
            "sql_echo",
            os.getenv("SQL_ECHO", "false").strip().lower() in {"1", "true", "yes", "on"},
        )
        object.__setattr__(self, "openai_api_key", os.getenv("OPENAI_API_KEY", "").strip())
        object.__setattr__(
            self,
            "openai_crawler_model",
            os.getenv("OPENAI_CRAWLER_MODEL", "gpt-5-mini").strip() or "gpt-5-mini",
        )
        object.__setattr__(
            self,
            "openai_search_model",
            os.getenv("OPENAI_SEARCH_MODEL", "gpt-5-mini").strip() or "gpt-5-mini",
        )
        object.__setattr__(
            self,
            "crawler_user_agent",
            os.getenv("CRAWLER_USER_AGENT", "OriginalityGuardBot/0.1").strip()
            or "OriginalityGuardBot/0.1",
        )
        object.__setattr__(
            self,
            "crawler_timeout_seconds",
            int(os.getenv("CRAWLER_TIMEOUT_SECONDS", "12")),
        )
        object.__setattr__(
            self,
            "crawler_max_bytes",
            int(os.getenv("CRAWLER_MAX_BYTES", str(2_000_000))),
        )
        object.__setattr__(
            self,
            "crawler_enforce_robots",
            os.getenv("CRAWLER_ENFORCE_ROBOTS", "true").strip().lower() in {"1", "true", "yes", "on"},
        )
        object.__setattr__(
            self,
            "crawler_max_urls",
            int(os.getenv("CRAWLER_MAX_URLS", "8")),
        )
        object.__setattr__(
            self,
            "search_agent_max_queries",
            int(os.getenv("SEARCH_AGENT_MAX_QUERIES", "5")),
        )
        object.__setattr__(
            self,
            "search_agent_max_urls",
            int(os.getenv("SEARCH_AGENT_MAX_URLS", "10")),
        )


settings = Settings()
