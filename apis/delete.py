from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from apis.common import UPLOADS, find_doc
from database import get_db

router = APIRouter(tags=["Delete"])


@router.delete("/files/{doc_id}")
def delete_file(doc_id: int, db: Session = Depends(get_db)):
    doc = find_doc(db, doc_id)
    (UPLOADS / doc.name).unlink(missing_ok=True)
    db.delete(doc)                         # its chunks are deleted with it
    return {"message": f"{doc.name} deleted"}