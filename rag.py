import io
import math
import re
import docx
import pymupdf
from sentence_transformers import SentenceTransformer

from model import Chunk

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def read_text(name, data):
    # Turn the uploaded bytes into plain text based on the file type
    if name.endswith(".pdf"):
        return "\n".join(page.get_text() for page in pymupdf.open(stream=data, filetype="pdf"))
    if name.endswith(".docx"):
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8")


def make_chunks(text, size=200, overlap=50):
     
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]

def make_chunks(text, size=200, overlap=50):
    chunks, cur = [], []
    for s in re.split(r'\n\s*\n|(?<=[.!?])\s+', text.strip()):
        words = s.split()
        if len(cur) + len(words) > size and cur:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:]
        cur.extend(words)
    if cur:
        chunks.append(" ".join(cur))
    return chunks



def set_up_rag(db, text, file_name):
    chunks = make_chunks(text)
    vectors = embedder.encode(chunks)
    db.query(Chunk).filter(Chunk.file_name == file_name).delete()     # remove old chunks if re-uploaded
    db.add_all([Chunk(file_name=file_name, chunk_index=i, text=c, embedding=v)
                for i, (c, v) in enumerate(zip(chunks, vectors))])
    return len(chunks)


def get_rag_response(db, query, top_k=5, top_p=0.9):
    # Top-k: the k chunks with the smallest cosine distance to the question
    distance = Chunk.embedding.cosine_distance(embedder.encode(query))
    rows = db.query(Chunk.file_name, Chunk.text, distance.label("distance")) \
             .order_by(distance).limit(top_k).all()
    if not rows:
        return []

    # Top-p: turn similarities into probabilities and keep chunks until the total reaches p
    sims = [1 - r.distance for r in rows]
    weights = [math.exp(s / 0.1) for s in sims]
    total_weight = sum(weights)
    picked, total = [], 0
    for row, sim, w in zip(rows, sims, weights):
        picked.append({"file": row.file_name, "score": round(sim, 3), "text": row.text})
        total += w / total_weight
        if total >= top_p:
            break
    return picked