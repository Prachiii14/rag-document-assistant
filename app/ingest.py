"""Text extraction from uploaded documents (PDF, DOCX, TXT, Markdown)."""
from dataclasses import dataclass
from pathlib import Path


class UnsupportedFileType(ValueError):
    """Raised when a file extension is not supported."""


@dataclass
class Page:
    number: int
    text: str


def extract_pages(path: Path) -> list[Page]:
    """Return the readable pages of a document.

    PDFs keep their real page numbers (so answers can cite them). DOCX, TXT and
    Markdown files have no fixed pages, so their text is returned as page 1.
    Pages with no extractable text (for example scanned images) are skipped.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Page(number, text))
        return pages

    if suffix == ".docx":
        from docx import Document

        document = Document(str(path))
        text = "\n".join(p.text for p in document.paragraphs).strip()
        return [Page(1, text)] if text else []

    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return [Page(1, text)] if text else []

    raise UnsupportedFileType(f"Unsupported file type: {suffix or '(none)'}")
