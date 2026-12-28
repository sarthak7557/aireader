from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy.orm import Session

from apis.common import UPLOADS
from database import get_db
from model import Document
from rag import save_pages

router = APIRouter(tags=["Upload"])


@router.post("/files/")
def upload(file: UploadFile, db: Session = Depends(get_db)):
    old, n = Path(file.filename), 0
    path = UPLOADS / old.name
    while path.exists():                   # sample.pdf -> sample_1.pdf -> sample_2.pdf
        n += 1
        path = UPLOADS / f"{old.stem}_{n}{old.suffix}"
    path.write_bytes(file.file.read())
    try:
        doc = Document(name=path.name)
        db.add(doc)
        db.flush()                         # gives the new row its id
        chunks = save_pages(db, doc, path)
        if not chunks:
            raise ValueError("it is empty")
        db.commit()
    except Exception as e:
        db.rollback()
        path.unlink()                      # do not keep a file that cannot be read
        raise HTTPException(400, f"Could not read the file: {e}")
    return {"id": doc.id, "name": doc.name, "chunks": chunks}