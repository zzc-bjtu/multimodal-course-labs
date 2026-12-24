"""PDF text extraction and page-aware chunking."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

# pypdf can emit hundreds of fontTools debug warnings for ordinary journal PDFs.
logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass
class PdfDocument:
    page_texts: list[str] = field(default_factory=list)
    metadata_title: str = ""
    num_pages: int = 0


def normalize_pdf_text(text: str) -> str:
    """Clean common PDF extraction artifacts while preserving paragraph breaks."""
    text = text.replace("\x00", "").replace("\ufeff", "").replace("\u00ad", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", text)  # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: str | Path) -> PdfDocument:
    """Return the extracted text of every page; page number is the 1-based index."""
    path = Path(path)
    reader = PdfReader(str(path), strict=False)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # pypdf raises several exception types
            raise ValueError(f"encrypted PDF cannot be read: {path}") from exc
    page_texts: list[str] = []
    for page in reader.pages:
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        page_texts.append(normalize_pdf_text(raw))
    metadata = reader.metadata
    title = str(getattr(metadata, "title", "") or "") if metadata else ""
    return PdfDocument(page_texts=page_texts, metadata_title=title.strip(), num_pages=len(page_texts))


def split_text(text: str, chunk_chars: int = 700, overlap_chars: int = 120) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    if overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be smaller than chunk_chars")

    chunks: list[str] = []
    n = len(text)
    start = 0
    boundaries = ("\n\n", "\n", ". ", "! ", "? ", "; ", "。", "！", "？", "；")
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            floor = start + max(1, int(chunk_chars * 0.60))
            cut: int | None = None
            for sep in boundaries:
                pos = text.rfind(sep, floor, end)
                if pos != -1:
                    candidate = pos + len(sep.strip())
                    cut = candidate if cut is None else max(cut, candidate)
            if cut is None:
                whitespace = text.rfind(" ", floor, end)
                if whitespace != -1:
                    cut = whitespace + 1
            if cut is not None and cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        # Prefer starting the overlap at a word boundary for readable excerpts.
        space = text.find(" ", next_start, min(end, next_start + 40))
        if space != -1 and space + 1 < end:
            next_start = space + 1
        start = next_start
    return chunks


def build_page_chunks(
    page_texts: list[str], chunk_chars: int = 700, overlap_chars: int = 120
) -> list[tuple[int, int, str]]:
    """Return (page_number, chunk_index_on_page, text) tuples."""
    result: list[tuple[int, int, str]] = []
    for page_number, text in enumerate(page_texts, start=1):
        for chunk_index, chunk in enumerate(split_text(text, chunk_chars, overlap_chars)):
            result.append((page_number, chunk_index, chunk))
    return result


def infer_title(
    path: str | Path,
    *,
    metadata_title: str = "",
    first_page_text: str = "",
    known_titles: dict[str, str] | None = None,
) -> str:
    """Use a pinned dataset title if available, then PDF metadata, then the first page."""
    stem = Path(path).stem
    normalized_stem = re.sub(r"v\d+$", "", stem, flags=re.IGNORECASE)
    known = known_titles or {}
    if known.get(stem) or known.get(normalized_stem):
        return known.get(stem) or known[normalized_stem]

    metadata_title = " ".join((metadata_title or "").split())
    if len(metadata_title) >= 4 and metadata_title.lower() not in {"untitled", "title"}:
        return metadata_title[:300]

    lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
    for line in lines[:12]:
        if len(line) >= 8 and not line.lower().startswith("arxiv"):
            return " ".join(line.split())[:300]
    return stem.replace("_", " ")


def is_pdf_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".pdf"
