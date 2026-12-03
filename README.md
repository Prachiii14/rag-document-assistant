# Document Intelligence & RAG Assistant

Upload PDF, DOCX, TXT or Markdown files and ask questions about them. Answers are generated with Retrieval-Augmented Generation (RAG) and cite the document and page they came from.

## How it works

1. **Ingest:** text is extracted from each file (PDFs keep their page numbers).
2. **Chunk:** each page is split into overlapping word windows (default 180 words, 40 overlap).
3. **Embed and store:** chunks are embedded with the Gemini embedding model and stored in ChromaDB.
4. **Retrieve:** the question is embedded and the closest chunks (cosine similarity) are fetched.
5. **Generate:** Gemini answers using only those chunks and cites them as [1], [2]. If the documents do not contain the answer, it says so.

## Tech stack

Python, FastAPI, ChromaDB (vector database), Gemini API (embeddings and LLM), pypdf, python-docx.

## Run locally

```
python -m venv venv
venv\Scripts\activate          # Windows (use: source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
copy .env.example .env         # then put your GEMINI_API_KEY in .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, upload a document and ask a question.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/documents` | List uploaded documents |
| POST | `/documents` | Upload a document (multipart field `file`) |
| DELETE | `/documents/{doc_id}` | Remove a document |
| POST | `/ask` | `{"question": "...", "top_k": 4}` returns answer and sources |

Interactive docs are at `/docs`.

## Tests

```
pytest
```

The tests run offline with a fake embedder and fake LLM, so no API key is needed. They cover chunking, text extraction, retrieval and the prompt.

## Limitations

- Scanned PDFs (images only) are not supported because there is no OCR.
- Retrieval is vector search only, with no re-ranking.
- There is no login, so run it locally rather than exposing it publicly.
