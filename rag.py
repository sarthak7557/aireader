import io
import re

import docx
import pymupdf
from sentence_transformers import SentenceTransformer

from model import Chunk

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def read_text(name, data):
    # Turn the uploaded bytes into plain text based on the file type
    if name.endswith(".pdf"):
        text = "\n".join(page.get_text() for page in pymupdf.open(stream=data, filetype="pdf"))
    elif name.endswith(".docx"):
        text = "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    else:
        text = data.decode("utf-8")
    return text.replace("\x00", "")        # PostgreSQL cannot store NUL characters


def make_chunks(txt:str, overlap:int=50) -> list[str]:
    paragraphs = [p.strip() for p in txt.split("\n\n") if p.strip()]
    if not paragraphs:
        return[]

    passage = [paragraphs[0]]
    for idx in range(1, len(paragraphs)):
        prev_trail = paragraphs[idx - 1][-overlap:] 
        passage.append(prev_trail + "\n\n" + paragraphs[idx])
    return passage



def set_up_rag(db, text, file_name):
    chunks = make_chunks(text)
    vectors = embedder.encode(chunks)
    db.query(Chunk).filter(Chunk.file_name == file_name).delete()     # remove old chunks if re-uploaded
    db.add_all([Chunk(file_name=file_name, chunk_index=i, text=c, embedding=v)
                for i, (c, v) in enumerate(zip(chunks, vectors))])
    return len(chunks)


def get_rag_response(db, query, top_k=5, top_p=0.9, file_name=None):
    # Top-k: get the k closest chunks (from one file only, if file_name is given)
    distance = Chunk.embedding.cosine_distance(embedder.encode(query))
    q = db.query(Chunk.file_name, Chunk.text, distance.label("distance"))
    if file_name:
        q = q.filter(Chunk.file_name == file_name)
    rows = q.order_by(distance).limit(top_k).all()

    # Top-p: add chunks until their share of the total similarity reaches p
    total_sim = sum(max(1 - r.distance, 0) for r in rows) or 1
    result, share = [], 0
    for r in rows:
        sim = 1 - r.distance
        result.append({"file": r.file_name, "score": round(sim, 3), "text": r.text})
        share += max(sim, 0) / total_sim
        if share >= top_p:
            break
    return result