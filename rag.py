import re

from sentence_transformers import SentenceTransformer

from model import Document, PageChunk
from reader import read_pages

SIZE = 150                                 # words in one chunk
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Finds "Figure A.2", "Table B.9" or "page 16" in a question
EXACT = re.compile(r"\b(figure|table|page)\s+([a-z]?\.?\d[\d.]*)", re.I)


def save_pages(db, doc, path):
    # Cut every page into chunks and save them with their numbers
    parts = []
    for page, text in read_pages(path):
        words = text.split()
        parts += [(page, " ".join(words[i:i + SIZE])) for i in range(0, len(words), SIZE)]
    vectors = embedder.encode([text for _, text in parts])
    db.add_all(PageChunk(doc_id=doc.id, page=p, text=t, embedding=v) for (p, t), v in zip(parts, vectors))
    return len(parts)


def search(db, question, file_name=None, limit=4):
    # Return the best chunks, as (chunk, file name)
    rows = db.query(PageChunk, Document.name).join(Document, PageChunk.doc_id == Document.id)
    if file_name:
        rows = rows.filter(Document.name == file_name)
    rows = rows.order_by(PageChunk.embedding.cosine_distance(embedder.encode(question)))

    exact = EXACT.search(question)
    if exact:
        kind, number = exact[1].title(), exact[2].strip(".").upper()
        if kind == "Page":
            found = rows.filter(PageChunk.page == int(number)).limit(limit).all() if number.isdigit() else []
        else:                              # its title first, then any page that mentions it
            name = f"{kind} {re.escape(number)}"
            found = (rows.filter(PageChunk.text.op("~")(name + " [A-Z]")).limit(limit).all()
                     or rows.filter(PageChunk.text.op("~")(name + r"(?!\.?\d)")).limit(limit).all())
        if found:
            return found
    return rows.limit(limit).all()