from __future__ import annotations

from io import BytesIO

from fastapi import HTTPException, UploadFile

from app.services.text_safety import strip_nul_bytes


async def extract_text_from_upload(file: UploadFile) -> str:
    raw = await file.read()
    filename = (file.filename or "").lower()

    if filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise HTTPException(status_code=400, detail="PDF support is not installed.") from exc

        reader = PdfReader(BytesIO(raw))
        pages = [page.extract_text() or "" for page in reader.pages]
        return strip_nul_bytes("\n\n".join(page.strip() for page in pages if page.strip()))

    if filename.endswith(".docx"):
        try:
            from docx import Document
        except ImportError as exc:
            raise HTTPException(status_code=400, detail="DOCX support is not installed.") from exc

        document = Document(BytesIO(raw))
        return strip_nul_bytes("\n\n".join(paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()))

    for encoding in ("utf-8", "utf-8-sig", "cp1258", "latin-1"):
        try:
            return strip_nul_bytes(raw.decode(encoding))
        except UnicodeDecodeError:
            continue

    return strip_nul_bytes(raw.decode("utf-8", errors="ignore"))
