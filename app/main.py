"""FastAPI application: upload documents and ask questions about them."""
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .embeddings import GeminiEmbedder
from .ingest import UnsupportedFileType
from .llm import GeminiLLM
from .rag import EmptyDocumentError, RAGService
from .vectorstore import ChromaStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Document Intelligence & RAG Assistant")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


_service: RAGService | None = None
_service_lock = threading.Lock()


def get_service() -> RAGService:
    """Create the RAGService once. The lock matters: the page fires several requests at the
    same time on load, and ChromaDB breaks if two threads create its client simultaneously."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
                _service = RAGService(
                    embedder=GeminiEmbedder(config.GEMINI_API_KEY, config.EMBED_MODEL),
                    store=ChromaStore(str(config.CHROMA_DIR)),
                    llm=GeminiLLM(config.GEMINI_API_KEY, config.LLM_MODEL),
                    chunk_size=config.CHUNK_SIZE,
                    chunk_overlap=config.CHUNK_OVERLAP,
                    top_k=config.TOP_K,
                )
    return _service


def service() -> RAGService:
    try:
        return get_service()
    except RuntimeError as exc:  # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(exc))


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/documents")
def list_documents():
    return service().documents()


@app.post("/documents")
def upload_document(file: UploadFile = File(...)):
    rag = service()
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in config.ALLOWED_SUFFIXES:
        allowed = ", ".join(sorted(config.ALLOWED_SUFFIXES))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {allowed}")

    data = file.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {config.MAX_UPLOAD_MB} MB")

    doc_id = uuid.uuid4().hex
    saved = config.UPLOAD_DIR / f"{doc_id}{suffix}"
    saved.write_bytes(data)
    try:
        result = rag.ingest(saved, filename=name, doc_id=doc_id)
    except (UnsupportedFileType, EmptyDocumentError) as exc:
        saved.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        saved.unlink(missing_ok=True)
        raise
    return {"doc_id": result.doc_id, "filename": result.filename, "pages": result.pages, "chunks": result.chunks}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    rag = service()
    rag.delete(doc_id)
    for path in config.UPLOAD_DIR.glob(f"{doc_id}.*"):
        path.unlink(missing_ok=True)
    return {"deleted": doc_id}


@app.post("/ask")
def ask(request: AskRequest):
    result = service().ask(request.question, request.top_k)
    return {
        "answer": result.answer,
        "sources": [
            {
                "number": i,
                "filename": hit.filename,
                "page": hit.page,
                "score": round(hit.score, 3),
                "snippet": hit.text[:300],
            }
            for i, hit in enumerate(result.sources, start=1)
        ],
    }
