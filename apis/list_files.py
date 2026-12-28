from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from database import get_db
from model import Document

router = APIRouter(tags=["List files"])


@router.get("/files/")
def list_files(db: Session = Depends(get_db)):
    return [{"id": d.id, "name": d.name} for d in db.query(Document).order_by(Document.id.desc())]