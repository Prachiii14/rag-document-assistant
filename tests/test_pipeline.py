"""Offline tests: a fake embedder and fake LLM stand in for the Gemini API."""
import hashlib
import re

import numpy as np
import pytest

from app.chunking import chunk_pages
from app.ingest import Page, UnsupportedFileType, extract_pages
from app.rag import NO_DOCUMENTS_MESSAGE, EmptyDocumentError, RAGService
from app.vectorstore import InMemoryStore


class FakeEmbedder:
    """Hashes words into a fixed-size vector, so texts sharing words are similar."""

    DIM = 256

    def _vec(self, text):
        v = np.zeros(self.DIM)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1
        return v.tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def __init__(self):
        self.last_prompt = ""

    def generate(self, prompt):
        self.last_prompt = prompt
        return "stub answer [1]"


@pytest.fixture
def service():
    return RAGService(FakeEmbedder(), InMemoryStore(), FakeLLM(), chunk_size=20, chunk_overlap=5, top_k=2)


# ---------- chunking ----------

def test_chunks_respect_size_and_overlap():
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_pages([Page(1, " ".join(words))], chunk_size=20, overlap=5)
    assert [len(c.text.split()) for c in chunks] == [20, 20, 20]
    assert chunks[0].text.split()[-5:] == chunks[1].text.split()[:5]
    assert [c.index for c in chunks] == [0, 1, 2]


def test_every_word_is_covered():
    words = [f"w{i}" for i in range(47)]
    chunks = chunk_pages([Page(1, " ".join(words))], chunk_size=20, overlap=5)
    covered = set()
    for c in chunks:
        covered.update(c.text.split())
    assert covered == set(words)


def test_chunks_do_not_cross_pages():
    chunks = chunk_pages([Page(1, "a b c"), Page(2, "d e f")], chunk_size=20, overlap=5)
    assert [(c.page, c.text) for c in chunks] == [(1, "a b c"), (2, "d e f")]


def test_short_page_gives_one_chunk_and_empty_page_none():
    assert len(chunk_pages([Page(1, "just a few words")], 20, 5)) == 1
    assert chunk_pages([Page(1, "   ")], 20, 5) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_chunk_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "a b c")], size, overlap)


# ---------- extraction ----------

def test_extract_text_and_markdown(tmp_path):
    for name in ("note.txt", "note.md"):
        f = tmp_path / name
        f.write_text("hello world", encoding="utf-8")
        assert extract_pages(f) == [Page(1, "hello world")]


def test_unsupported_type_raises(tmp_path):
    f = tmp_path / "image.png"
    f.write_bytes(b"x")
    with pytest.raises(UnsupportedFileType):
        extract_pages(f)


def test_pdf_keeps_page_numbers(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = tmp_path / "two_pages.pdf"
    c = canvas.Canvas(str(path))
    c.drawString(72, 700, "First page about apples")
    c.showPage()
    c.drawString(72, 700, "Second page about oranges")
    c.showPage()
    c.save()
    pages = extract_pages(path)
    assert [p.number for p in pages] == [1, 2]
    assert "apples" in pages[0].text and "oranges" in pages[1].text


def test_docx_extraction(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "a.docx"
    d = docx.Document()
    d.add_paragraph("Quarterly revenue grew")
    d.save(str(path))
    assert "Quarterly revenue grew" in extract_pages(path)[0].text


# ---------- RAG pipeline ----------

def test_ask_with_no_documents(service):
    answer = service.ask("anything?")
    assert answer.answer == NO_DOCUMENTS_MESSAGE
    assert answer.sources == []


def test_ingest_then_retrieve_right_document(service, tmp_path):
    a = tmp_path / "cats.txt"
    a.write_text("cats purr and sleep all day long on the warm sofa", encoding="utf-8")
    b = tmp_path / "rockets.txt"
    b.write_text("rockets burn liquid fuel to reach orbit around the earth", encoding="utf-8")
    service.ingest(a)
    service.ingest(b)

    result = service.ask("how do rockets reach orbit", top_k=1)
    assert result.sources[0].filename == "rockets.txt"
    assert result.answer == "stub answer [1]"


def test_prompt_contains_sources_and_question(service, tmp_path):
    f = tmp_path / "policy.txt"
    f.write_text("employees get twenty five days of leave per year", encoding="utf-8")
    service.ingest(f)
    service.ask("how many days of leave")
    prompt = service.llm.last_prompt
    assert "[1] (policy.txt, page 1)" in prompt
    assert "Question: how many days of leave" in prompt
    assert "ONLY the context" in prompt


def test_empty_question_rejected(service):
    with pytest.raises(ValueError):
        service.ask("   ")


def test_empty_document_rejected(service, tmp_path):
    f = tmp_path / "blank.txt"
    f.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        service.ingest(f)


def test_delete_removes_document(service, tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("some searchable content here", encoding="utf-8")
    result = service.ingest(f)
    assert len(service.documents()) == 1
    service.delete(result.doc_id)
    assert service.documents() == []
    assert service.ask("content").sources == []
