from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

import model
from database import Base, engine, get_db
from rag import get_rag_response, read_text, set_up_rag

app = FastAPI()
Base.metadata.create_all(bind=engine)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_SIZE = 3 * 1024 * 1024                  
ALLOWED = (".txt", ".pdf", ".docx")


def check_file(file: UploadFile):
    # Shared checks for upload and update; returns the name, bytes and text
    name = Path(file.filename).name
    if not name.lower().endswith(ALLOWED):
        raise HTTPException(400, "Only .txt, .pdf and .docx files are allowed")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_SIZE:
        raise HTTPException(413, "File is larger than 3 MB")
    try:
        text = read_text(name.lower(), data)
    except Exception:
        raise HTTPException(400, "Could not read the file")
    if not text.strip():
        raise HTTPException(400, "No text found in the file")
    return name, data, text


@app.post("/upload/", status_code=201)
def upload(file: UploadFile, db: Session = Depends(get_db)):
    name, data, text = check_file(file)
    if db.query(model.UploadedDoc).filter_by(filename=name).first():
        raise HTTPException(409, "A file with this name exists, use /update/ instead")

    count = set_up_rag(db, text, name)
    path = UPLOAD_DIR / name
    path.write_bytes(data)
    doc = model.UploadedDoc(filename=name, filepath=str(path), chunk_count=count)
    db.add(doc)
    db.flush()                                       # gives the new row its id
    return {"id": doc.id, "filename": name, "chunks": count}


@app.put("/update/{doc_id}")
def update(doc_id: int, file: UploadFile, db: Session = Depends(get_db)):
    doc = db.get(model.UploadedDoc, doc_id)          # find the row by its id
    if not doc:
        raise HTTPException(404, "Document not found")

    _, data, text = check_file(file)
    count = set_up_rag(db, text, doc.filename)       # deletes old chunks, adds new ones
    Path(doc.filepath).write_bytes(data)             # overwrite the saved copy
    doc.chunk_count = count                          # update the existing row
    doc.updated_at = datetime.now(timezone.utc)
    return {"id": doc.id, "filename": doc.filename, "chunks": count, "message": "Document updated"}


@app.get("/query/")
def query(query: str, top_k: int = Query(5, ge=1, le=100),
          top_p: float = Query(0.9, gt=0, le=1),
          db: Session = Depends(get_db)):
    results = get_rag_response(db, query, top_k, top_p)
    return {"query": query, "count": len(results), "results": results}