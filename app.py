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
MAX_SIZE = 3 * 1024 * 1024                  # 2 MB
ALLOWED = (".txt", ".pdf", ".docx")


@app.post("/upload/", status_code=201)
def upload(file: UploadFile, db: Session = Depends(get_db)):
    name = Path(file.filename).name         # keeps only the file name, blocks "../" paths
    if not name.lower().endswith(ALLOWED):
        raise HTTPException(400, "Only .txt, .pdf and .docx files are allowed")

    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_SIZE:
        raise HTTPException(413, "File is larger than 2 MB")

    try:
        text = read_text(name.lower(), data)
    except Exception:
        raise HTTPException(400, "Could not read the file")
    if not text.strip():
        raise HTTPException(400, "No text found in the file")

    count = set_up_rag(db, text, name)            
    path = UPLOAD_DIR / name
    path.write_bytes(data)
    db.add(model.UploadedDoc(filename=name, filepath=str(path), chunk_count=count))
    return {"filename": name, "chunks": count}


@app.get("/query/")
def query(query: str, top_k: int = Query(5, ge=1, le=20), top_p: float = Query(0.9, gt=0, le=1),
          db: Session = Depends(get_db)):
    results = get_rag_response(db, query, top_k, top_p)
    return {"query": query, "count": len(results), "results": results}