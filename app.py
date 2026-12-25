from fastapi import FastAPI

from apis import chat, files, query, update, upload     
from database import Base, engine

Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI Reader")

app.include_router(upload.router)
app.include_router(update.router)
app.include_router(query.router)
app.include_router(chat.router)
app.include_router(files.router)
