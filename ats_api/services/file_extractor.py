"""Plain-text, DOCX (stdlib), and PDF (optional pypdf/pymupdf) resume file extractor."""

from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple


def extract_text_from_docx(path: Path) -> str:
    """Extract paragraph text from a .docx archive using Python standard library."""
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid DOCX file (missing word/document.xml): {path}")
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = []
    for p in root.findall(".//w:p", ns):
        texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
        if texts:
            paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def extract_text_from_pdf(path: Path) -> Tuple[str, int]:
    """Extract text and actual page count from a .pdf file using pypdf or pymupdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages), len(reader.pages)
    except ImportError:
        pass

    try:
        import fitz  # pymupdf
        doc = fitz.open(str(path))
        return "\n".join(page.get_text("text") for page in doc), len(doc)
    except ImportError:
        pass

    raise RuntimeError(
        "PDF extraction requires 'pypdf' or 'pymupdf'. Install one (e.g. `pip install pypdf`) or pass plain text."
    )


def extract_text_from_file(file_path: str | Path) -> Tuple[str, Optional[int]]:
    """Read text and optional actual page count (for PDFs) from .txt, .md, .docx, or .pdf."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return extract_text_from_docx(path), None
    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace"), None
