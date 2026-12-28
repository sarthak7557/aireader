from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from apis.common import UPLOADS, find_doc
from database import get_db
from reader import get_picture

router = APIRouter(tags=["Page picture"])


@router.get("/files/{doc_id}/pages/{page}")
def page_picture(doc_id: int, page: int, db: Session = Depends(get_db)):
    return Response(get_picture(UPLOADS / find_doc(db, doc_id).name, page), media_type="image/jpeg")