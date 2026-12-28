from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, ForeignKey, Integer, String, Text

from database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True)


class PageChunk(Base):
    __tablename__ = "page_chunks"

    id = Column(Integer, primary_key=True)
    doc_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page = Column(Integer)
    text = Column(Text)
    embedding = Column(Vector(384))        # all-MiniLM-L6-v2 gives 384 numbers