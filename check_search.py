from database import get_db
from image import clip
from model import Chunk, Photo
from rag import get_rag_response

db = next(get_db())

print("PHOTO SCORES")
for question in ("show me an insect", "a photo of an insect"):
    distance = Photo.embedding.cosine_distance(clip.encode(question))
    print("\n" + question)
    for name, page, d in db.query(Photo.file_name, Photo.page, distance).order_by(distance).limit(10):
        print("  ", round(1 - d, 3), name, "page", page)

print("\nPHOTO CAPTIONS")
for name, text in db.query(Chunk.file_name, Chunk.text).filter(Chunk.text.like("Photo on page%")).limit(10):
    print("  ", name, "|", text)

print("\nTEXT SCORES")
for r in get_rag_response(db, "How many paid leaves does an employee get per year?", top_k=5, top_p=1):
    print("  ", r["score"], r["file"], "|", r["text"][:80].replace("\n", " "))
db.close()