import re

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from apis.common import UPLOADS
from database import get_db
from llm import ask_llm
from rag import EXACT, search
from reader import get_picture

router = APIRouter(tags=["Chat"])

# Questions with these words need the model to look at the page
LOOK = re.compile(r"\b(photo|picture|image|figure|graph|chart|map|diagram|drawing|plan|table|show|see)s?\b", re.I)
FOLLOW_UP = re.compile(r"^(and|also|what about|how about)\b|\b(it|its|that|they|them|those)\b", re.I)


@router.post("/chat/")
def chat(question: str, file_name: str | None = None, last_question: str = "", db: Session = Depends(get_db)):
    if FOLLOW_UP.search(question):         # "and for interns?" needs the question before it
        question = f"{last_question} {question}".strip()
    found = search(db, question, file_name)
    if not found:
        return {"answer": "There are no files to search. Upload one first.", "sources": [], "picture": None}

    best, name = found[0]
    look = LOOK.search(question) or EXACT.search(question) or best.text.startswith("Picture:")
    text = "\n\n".join(f"[{n}, page {c.page}]\n{c.text}" for c, n in found)
    try:
        answer = ask_llm(f"{text}\n\nQuestion: {question}", get_picture(UPLOADS / name, best.page) if look else None)
    except Exception as e:
        raise HTTPException(503, f"The model is not available: {e}")
    sources = list(dict.fromkeys(f"{n}, page {c.page}" for c, n in found))
    return {"answer": answer, "sources": sources, "picture": f"/files/{best.doc_id}/pages/{best.page}" if look else None}