from pathlib import Path
from threading import Lock

from fastapi import APIRouter, Depends, UploadFile
from sqlalchemy.orm import Session

from apis.check_file import check_file
from database import get_db
from image import set_up_photos
from model import UploadedDoc
from rag import set_up_rag

router = APIRouter(tags=["Upload"])
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
upload_lock = Lock()                        # only one upload runs at a time


def next_name(db, name):
    # If the name is taken, add a number: sample.pdf -> sample_1.pdf -> sample_2.pdf
    stem, ext = Path(name).stem, Path(name).suffix
    new_name, n = name, 1
    while db.query(UploadedDoc).filter_by(filename=new_name).first():
        new_name = f"{stem}_{n}{ext}"
        n += 1
    return new_name


@router.post("/upload/", status_code=201)
def upload(file: UploadFile, db: Session = Depends(get_db)):
    name, data, text = check_file(file)
    with upload_lock:                                    # wait for any running upload to finish
        name = next_name(db, name)
        count = set_up_rag(db, text, name)
        photos = set_up_photos(db, data, name)           # save the photos of the PDF
        path = UPLOAD_DIR / name
        doc = UploadedDoc(filename=name, filepath=str(path), chunk_count=count)
        db.add(doc)
        db.commit()                                      # save before replying to the user
        path.write_bytes(data)
        return {"id": doc.id, "filename": name, "chunks": count, "photos": photos}