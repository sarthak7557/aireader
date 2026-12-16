from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb

# Correct
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


client=chromadb.PersistentClient()
collection=client.get_or_create_collection(name="my_collection")


async def set_up_rag(content:str, file_name:str):
        chunks= []
        metadata= []
        embedding= []
        ids = []

        for i in range (0, len(content), 300):
                chunk=content[i:i+300]
                chunks.append(chunk)
                embedding.append(model.encode(chunk))

        for idx , chunk in enumerate(chunks):
                meta={
                "file_name":str(file_name),
                "text":chunk,
                "size": len(chunk),
                "added_at":datetime.now().isoformat()
        }
                metadata.append(meta)
                ids.append(f"{idx}")

        collection.upsert(
                ids= ids,
                embeddings= embedding,
                metadatas= metadata,
                documents=chunks
        )

async def get_rag_response(query:str):
        query_embedded=model.encode(query)
        res= collection.query (
               query_embeddings = [query_embedded.tolist()],
                n_results= 3,
                include= ["metadatas","documents"],

        )["documents"][0]
        return res 