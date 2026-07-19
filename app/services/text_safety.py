from __future__ import annotations

from typing import Any


def strip_nul_bytes(text: str) -> str:
    return text.replace("\x00", "")


def safe_text(value: str | None) -> str | None:
    if value is None:
        return None
    return strip_nul_bytes(value)


def safe_metadata(value: Any) -> Any:
    if isinstance(value, str):
        return strip_nul_bytes(value)
    if isinstance(value, dict):
        return {safe_metadata(key): safe_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_metadata(item) for item in value]
    return value
