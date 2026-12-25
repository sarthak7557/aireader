from pathlib import Path

from fastapi import HTTPException, UploadFile

from rag import read_text

MAX_SIZE = 3 * 1024 * 1024                  # 3 MB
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
    if not text.strip() and not name.lower().endswith(".pdf"):
        raise HTTPException(400, "No text found in the file")
    return name, data, text