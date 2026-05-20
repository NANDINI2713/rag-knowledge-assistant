from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="RAG Knowledge Assistant")
app.include_router(router, prefix="/api/v1")