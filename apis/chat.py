from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from llm import ask_llm
from prompt import build_messages
from rag import get_rag_response

router = APIRouter(tags=["Chat"])


@router.post("/chat/")
def chat(question: str, file_name: str | None = None, db: Session = Depends(get_db)):
    chunks = get_rag_response(db, question, top_k=3, file_name=file_name)
    if not chunks:
        return {"question": question, "answer": "I could not find this in the documents.", "sources": []}

    try:
        answer = ask_llm(build_messages(question, chunks))
    except Exception as e:
        print("LLM error:", e)                           # the real reason, for the terminal
        raise HTTPException(503, "The LLM is not available. Is Ollama running?")

    
    answer = [line.lstrip("*- ").strip() for line in answer.splitlines() if line.strip()]   # remove bullet points and whitespace
    sources = sorted({c["file"] for c in chunks})
    return {"question": question, "answer": answer, "sources": sources}