"""Parse an uploaded file to Markdown (headings and tables survive for the Phase 3 chunker).

PDF → pymupdf4llm; DOCX/PPTX/XLSX/HTML → markitdown; text formats → decoded as-is.
Parsing is CPU-bound and synchronous: call `parse_file` via `asyncio.to_thread`.
"""

from __future__ import annotations

from pathlib import Path

from app.ingest.normalize import decode_bytes, normalize_text

TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".log"}
MARKITDOWN_EXTS = {".docx", ".pptx", ".xlsx", ".html", ".htm"}
PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = TEXT_EXTS | MARKITDOWN_EXTS | PDF_EXTS


class ParseError(Exception):
    """`code` is a stable error code stored on the document; `hint` is shown to the user."""

    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _parse_pdf(path: Path) -> str:
    import pymupdf
    import pymupdf4llm

    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ParseError(
                "PARSE_ENCRYPTED_PDF", "The PDF is password-protected.", "Remove the password and upload again."
            )
        if doc.page_count == 0:
            raise ParseError("EMPTY_TEXT", "The PDF has no pages.")
    return pymupdf4llm.to_markdown(str(path), show_progress=False)


def _parse_markitdown(path: Path) -> str:
    from markitdown import MarkItDown

    return MarkItDown(enable_plugins=False).convert(str(path)).text_content or ""


def parse_file(path: str | Path, filename: str | None = None) -> str:
    path = Path(path)
    ext = Path(filename or path.name).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ParseError(
            "UNSUPPORTED_TYPE",
            f"File type '{ext or '(none)'}' is not supported.",
            f"Supported: {', '.join(sorted(SUPPORTED_EXTS))}.",
        )
    try:
        if ext in PDF_EXTS:
            raw = _parse_pdf(path)
        elif ext in MARKITDOWN_EXTS:
            raw = _parse_markitdown(path)
        else:
            raw = decode_bytes(path.read_bytes())
    except ParseError:
        raise
    except Exception as e:  # noqa: BLE001 — every parser failure becomes a typed error
        raise ParseError("PARSE_FAILED", f"Could not parse the file: {e!r}"[:500], "Check the file opens locally; re-save or export it to PDF/DOCX.") from e
    text = normalize_text(raw)
    if not text:
        hint = "If this is a scanned PDF, it needs OCR (not supported yet)." if ext in PDF_EXTS else ""
        raise ParseError("EMPTY_TEXT", "No text could be extracted from the file.", hint)
    return text
