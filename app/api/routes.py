from fastapi import APIRouter, HTTPException
from app.models.schemas import QueryRequest, QueryResponse
from app.core.retriever import query_knowledge_base
from app.core.indexer import index_documents

router = APIRouter()

@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    try:
        result = query_knowledge_base(request.question)
        return QueryResponse(answer=result["answer"], sources=result["sources"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/index")
async def trigger_index():
    count = index_documents()
    return {"message": f"Indexed {count} chunks successfully"}