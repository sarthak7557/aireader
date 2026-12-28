from pathlib import Path

from fastapi import HTTPException

from model import Document

UPLOADS = Path("uploads")
UPLOADS.mkdir(exist_ok=True)


def find_doc(db, doc_id):
    # Get one file by its id, or reply with 404
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "File not found")
    return doc