from fastapi import FastAPI

from apis import chat, delete, list_files, page, upload
from database import Base, engine

Base.metadata.create_all(engine)
app = FastAPI(title="AI Reader")

for button in (upload, list_files, page, delete, chat):
    app.include_router(button.router)