from database import get_db
from model import Chunk
from rag import get_rag_response

db = next(get_db())

print("PHOTO CAPTIONS")
for name, text in db.query(Chunk.file_name, Chunk.text).filter(Chunk.text.like("Photo on page%")).limit(20):
    print("  ", name, "|", text)

for question in ("show me an insect", "show me a building", "show me a cat",
                 "How many paid leaves does an employee get per year?"):
    print("\n" + question)
    for r in get_rag_response(db, question, top_k=5, top_p=1):
        print("  ", r["score"], r["file"], "|", r["text"][:80].replace("\n", " "))
db.close()