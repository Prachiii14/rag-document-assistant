"""Split document pages into overlapping word-based chunks."""
from dataclasses import dataclass

from .ingest import Page


@dataclass
class Chunk:
    index: int
    page: int
    text: str


def chunk_pages(pages: list[Page], chunk_size: int = 180, overlap: int = 40) -> list[Chunk]:
    """Slide a window of `chunk_size` words over each page.

    Chunks never cross a page boundary, so every chunk has an exact page number
    that can be shown as a source. Consecutive chunks share `overlap` words so a
    sentence cut at the edge still appears whole in one of them.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for page in pages:
        words = page.text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            window = words[start : start + chunk_size]
            chunks.append(Chunk(index=len(chunks), page=page.number, text=" ".join(window)))
            if start + chunk_size >= len(words):
                break
            start += step
    return chunks
