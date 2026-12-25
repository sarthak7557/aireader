from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from image import delete_photos
from model import Chunk, UploadedDoc

router = APIRouter(tags=["Files"])


@router.get("/files/")
def list_files(db: Session = Depends(get_db)):
    docs = db.query(UploadedDoc).order_by(UploadedDoc.id).all()
    return [{"id": d.id, "filename": d.filename, "chunks": d.chunk_count, "updated_at": d.updated_at}
            for d in docs]


@router.delete("/files/{doc_id}")
def delete_file(doc_id: int, db: Session = Depends(get_db)):
    doc = db.get(UploadedDoc, doc_id)
    if not doc:
        raise HTTPException(404, "File not found")

    name, path = doc.filename, Path(doc.filepath)
    db.query(Chunk).filter(Chunk.file_name == name).delete()     # remove its chunks
    delete_photos(db, name)                                      # remove its photos
    db.delete(doc)                                               # remove its row
    db.commit()                                                  # save all the changes
    path.unlink(missing_ok=True)                                 # remove the saved file
    return {"message": f"{name} deleted"}