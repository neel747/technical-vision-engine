import chromadb
from chromadb.config import Settings
import uuid

class VectorDB:
    def __init__(self, collection_name="visual_search"):
        self.client = chromadb.Client(Settings(is_persistent=True, persist_directory="./chroma_db"))
        # Delete existing collection if it exists to start fresh for demo
        try:
            self.client.delete_collection(name=collection_name)
        except:
            pass
        self.collection = self.client.create_collection(name=collection_name)
        print(f"Initialized ChromaDB collection: {collection_name}")

    def add_images(self, image_paths, embeddings, metadatas=None):
        ids = [str(uuid.uuid4()) for _ in range(len(image_paths))]
        if metadatas is None:
            metadatas = [{"path": path} for path in image_paths]
        
        self.collection.add(
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Added {len(image_paths)} images to database.")

    def search(self, query_embedding, k=5):
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        return results

if __name__ == "__main__":
    db = VectorDB()
    print("Database initialized.")
