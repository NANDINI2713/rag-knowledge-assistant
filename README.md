# RAG-Powered Knowledge Assistant

A production-ready Retrieval-Augmented Generation (RAG) API built with LangChain, Azure OpenAI, FastAPI & PostgreSQL (pgvector).

## Stack
- **LangChain** — QA chain & retrieval orchestration
- **Azure OpenAI** — Embeddings (ada-002) & Chat (GPT-4)
- **FastAPI** — REST API layer
- **PostgreSQL + pgvector** — Vector store
- **Docker** — Containerized deployment

## Quickstart
```bash
cp .env.example .env   # fill in your Azure keys
docker-compose up -d
uvicorn main:app --reload
```

## Endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/v1/index | Trigger document indexing |
| POST | /api/v1/query | Ask a question |
