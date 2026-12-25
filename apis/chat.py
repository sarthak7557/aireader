import re

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from image import find_photos
from llm import ask_llm
from prompt import build_messages
from rag import get_rag_response

router = APIRouter(tags=["Chat"])

# Questions like "and for interns?" or "what about it?" need the question before them
FOLLOW_UP = re.compile(r"^(and|also|what about|how about)\b|\b(it|its|that|they|them|those)\b", re.I)


def complete_question(question, history):
    # Join a follow-up with the last complete question of the user
    if FOLLOW_UP.search(question):
        for line in reversed(history):
            old = line.removeprefix("user: ")
            if old != line and not FOLLOW_UP.search(old):
                return f"{old} {question}"
    return question


@router.post("/chat/")
def chat(question: str, file_name: str | None = None, history: list[str] = Body(default=[]),
         db: Session = Depends(get_db)):
    question = complete_question(question, history)
    chunks = get_rag_response(db, question, top_k=3, file_name=file_name)
    chunks = [c for c in chunks if c["score"] >= chunks[0]["score"] - 0.1]      # keep only the strong matches
    if not chunks:
        return {"question": question, "answer": ["I could not find this in the documents."],
                "sources": [], "photos": []}

    photos = find_photos(db, chunks)                     # photos whose captions were found
    try:
        answer = ask_llm(build_messages(question, chunks))
    except Exception as e:
        print("LLM error:", e)                           # the real reason, for the terminal
        raise HTTPException(503, "The LLM is not available. Check the terminal for the reason.")

    answer = answer.split("\n\nSource:")[0]              # remove the source line if the model adds one
    answer = [line.lstrip("*- ").strip() for line in answer.splitlines() if line.strip()]
    sources = sorted({c["file"] for c in chunks})
    return {"question": question, "answer": answer, "sources": sources, "photos": photos}