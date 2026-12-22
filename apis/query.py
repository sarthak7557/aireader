from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from database import get_db
from rag import get_rag_response

router = APIRouter(tags=["Query"])


@router.get("/query/")
def query(query: str, top_k: int = Query(5, ge=1, le=100),
          top_p: float = Query(0.9, gt=0, le=1),
          file_name: str | None = None,
          db: Session = Depends(get_db)):
    results = get_rag_response(db, query, top_k, top_p, file_name)
    return {"query": query, "count": len(results), "results": results}