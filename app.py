from fastapi import APIRouter, FastAPI, HTTPException, status, UploadFile, File, Depends
from pathlib import Path
from rag import get_rag_response , set_up_rag
import asyncio
import model
from sqlalchemy.orm import Session
from database import Base , engine , get_db



app = FastAPI()
router= APIRouter()

app.include_router(router)

Base.metadata.create_all(bind=engine)

upload_folder = Path("uploads")
upload_folder.mkdir(exist_ok=True)

max_file_size=  2 * 1024 * 1024  # 2MP
alowed_extensions = [".txt", ".pdf", ".docx"]
allowed_content_types = ["text/plain", "application/pdf", ]

max_file_size=  2 * 1024 * 1024  # 2MP
alowed_extensions = [".txt", ".pdf", ".docx"]
allowed_content_types = ["text/plain"]

def write_file(target_path: Path, data: bytes) -> None:
    target_path.write_bytes(data)


@router.post("/upload/",status_code=status.HTTP_201_CREATED)
async def upload_text_file(db : Session = Depends(get_db),file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, 
                            detail="Invalid file type. Only .txt, .pdf, and .docx files are allowed.")

    if file.content_type not in allowed_content_types:
        raise HTTPException(status_code=400,
                            detail="Invalid content type. Only text/plain and application/pdf are allowed.")
    
    file_size = await file.read()


    if len(file_size) == 0:
        raise HTTPException(status_code=400, 
                            detail="Empty file uploaded.")
    if len(file_size) > max_file_size:
        raise HTTPException(status_code=413,
                            detail="File size exceeds the maximum limit of 2MB.")

    file_name = Path(file.filename).name
    target_path = (upload_folder/file_name).resolve()

    if target_path.parent!=upload_folder.resolve():
        raise HTTPException(status_code=400,
                            detail="File already exists.")

    try:
        text_context = file_size.decode("utf-8")
        await set_up_rag(text_context, file_name)
        await asyncio.to_thread(write_file, target_path, file_size)

        db_docs = model.Uploaded_doc(
        filename = file.filename,
        filepath = str(target_path)
        )
        db.add(db_docs)
        return{"filename": file_name, "message": "File uploaded and processed successfully."}
    except UnicodeDecodeError:
        raise HTTPException(status_code=400,
                            detail="Failed to decode the file. Ensure it is a valid text file.")

@router.get("/query")
async def query_rag_system(query: str):
    try:
        response = await get_rag_response(query)
        return {"query": query, "response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
