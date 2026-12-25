from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from image import find_photos
from llm import ask_llm
from prompt import build_messages, build_rewrite
from rag import get_rag_response

router = APIRouter(tags=["Chat"])


def call_llm(messages, photos=()):
    # Ask the LLM, and turn any failure into a clear 503 error
    try:
        return ask_llm(messages, photos)
    except Exception as e:
        print("LLM error:", e)                           # the real reason, for the terminal
        raise HTTPException(503, "The LLM is not available. Check the terminal for the reason.")


@router.post("/chat/")
def chat(question: str, file_name: str | None = None, history: list[str] = Body(default=[]),
         db: Session = Depends(get_db)):
    # A follow-up like "and for interns?" becomes a complete question first
    full_question = call_llm(build_rewrite(history, question)).strip() if history else question

    chunks = get_rag_response(db, full_question, top_k=3, file_name=file_name)
    photos = find_photos(db, full_question, file_name=file_name)
    if not chunks and not photos:
        return {"question": full_question, "answer": ["I could not find this in the documents."],
                "sources": [], "photos": []}

    answer = call_llm(build_messages(full_question, chunks), photos)
    answer = answer.split("\n\nSource:")[0]              # remove the source line if the model adds one
    answer = [line.lstrip("*- ").strip() for line in answer.splitlines() if line.strip()]
    sources = sorted({c["file"] for c in chunks + photos})
    return {"question": full_question, "answer": answer, "sources": sources, "photos": photos}