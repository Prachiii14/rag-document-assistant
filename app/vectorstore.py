"""Vector stores: ChromaDB for real use, an in-memory store for tests."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .chunking import Chunk


@dataclass
class Hit:
    doc_id: str
    filename: str
    page: int
    text: str
    score: float  # cosine similarity, higher is closer


class VectorStore(Protocol):
    def add(self, doc_id: str, filename: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    def query(self, embedding: list[float], top_k: int) -> list[Hit]: ...

    def delete(self, doc_id: str) -> None: ...

    def list_documents(self) -> list[dict]: ...


class ChromaStore:
    """Persistent vector database backed by ChromaDB (cosine distance)."""

    def __init__(self, path: str, collection: str = "documents"):
        import chromadb

        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, doc_id, filename, chunks, embeddings):
        self._col.add(
            ids=[f"{doc_id}:{c.index}" for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[{"doc_id": doc_id, "filename": filename, "page": c.page} for c in chunks],
        )

    def query(self, embedding, top_k):
        total = self._col.count()
        if total == 0:
            return []
        result = self._col.query(
            query_embeddings=[embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                Hit(
                    doc_id=meta["doc_id"],
                    filename=meta["filename"],
                    page=int(meta["page"]),
                    text=text,
                    score=1.0 - float(distance),
                )
            )
        return hits

    def delete(self, doc_id):
        self._col.delete(where={"doc_id": doc_id})

    def list_documents(self):
        data = self._col.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for meta in data["metadatas"]:
            entry = docs.setdefault(
                meta["doc_id"], {"doc_id": meta["doc_id"], "filename": meta["filename"], "chunks": 0}
            )
            entry["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["filename"].lower())


class InMemoryStore:
    """Small numpy cosine-similarity store. Used in tests, not for persistence."""

    def __init__(self):
        self._rows: list[tuple[str, str, int, str, np.ndarray]] = []

    def add(self, doc_id, filename, chunks, embeddings):
        for chunk, vector in zip(chunks, embeddings):
            self._rows.append((doc_id, filename, chunk.page, chunk.text, np.asarray(vector, dtype=float)))

    def query(self, embedding, top_k):
        if not self._rows:
            return []
        q = np.asarray(embedding, dtype=float)
        q_norm = np.linalg.norm(q) or 1.0
        scored = []
        for doc_id, filename, page, text, vec in self._rows:
            denom = (np.linalg.norm(vec) or 1.0) * q_norm
            scored.append(Hit(doc_id, filename, page, text, float(vec @ q / denom)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def delete(self, doc_id):
        self._rows = [r for r in self._rows if r[0] != doc_id]

    def list_documents(self):
        docs: dict[str, dict] = {}
        for doc_id, filename, *_ in self._rows:
            entry = docs.setdefault(doc_id, {"doc_id": doc_id, "filename": filename, "chunks": 0})
            entry["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["filename"].lower())
