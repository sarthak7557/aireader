from database import Base
from datetime import datetime, timezone
from sqlalchemy import Column , DateTime, String, Integer

class Uploaded_doc(Base):
    __tablename__= "Uploaded_doc" 

    id = Column(Integer, primary_key=True, index= True)
    filename= Column(String, nullable = False)
    filepath = Column(String, nullable = False)
    chunk_count = Column(String, nullable = True)
    created_at = Column(DateTime , default= lambda : datetime.now(timezone.utc))
