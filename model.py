from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, Integer, String, Text

from database import Base


class UploadedDoc(Base):
    __tablename__ = "uploaded_doc"

    id = Column(Integer, primary_key=True)
    filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)
    chunk_count = Column(Integer)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc)) 

class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True)
    file_name = Column(String, index=True)
    chunk_index = Column(Integer)
    text = Column(Text)
    embedding = Column(Vector(384))        # all-MiniLM-L6-v2 gives 384 numbers

    