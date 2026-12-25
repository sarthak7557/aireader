from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy.orm import Session

from apis.check_file import check_file
from database import get_db
from image import set_up_photos
from model import UploadedDoc
from rag import set_up_rag

router = APIRouter(tags=["Update"])


@router.put("/update/{doc_id}")
def update(doc_id: int, file: UploadFile, db: Session = Depends(get_db)):
    doc = db.get(UploadedDoc, doc_id)                    # find the row by its id
    if not doc:
        raise HTTPException(404, "Document not found")

    name, data, text = check_file(file)
    if Path(name).suffix.lower() != Path(doc.filename).suffix.lower():
        raise HTTPException(400, "The new file must be the same type as the old one")

    count = set_up_rag(db, text, doc.filename)           # deletes old chunks, adds new ones
    photos = set_up_photos(db, data, doc.filename)       # deletes old photos, adds new ones
    doc.chunk_count = count
    doc.updated_at = datetime.now(timezone.utc)
    db.commit()                                          # save before replying to the user
    Path(doc.filepath).write_bytes(data)                 # overwrite the saved copy
    return {"id": doc.id, "filename": doc.filename, "chunks": count, "photos": photos,
            "message": "Document updated"}