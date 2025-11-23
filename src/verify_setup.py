import sys
import os
import glob

# Add src to path
sys.path.append(os.path.abspath('src'))

from embeddings import EmbeddingEngine
from database import VectorDB
from captioning import CaptionEngine
from metrics import calculate_bleu

def verify():
    print("Verifying setup...")
    
    # 1. Check data
    images = glob.glob('data/*.jpg')
    if not images:
        print("ERROR: No images found in data/")
        return
    print(f"Found {len(images)} images.")
    
    # 2. Load engines
    try:
        embedder = EmbeddingEngine()
        db = VectorDB(collection_name="test_collection")
        captioner = CaptionEngine()
    except Exception as e:
        print(f"ERROR loading engines: {e}")
        return

    # 3. Process one image
    test_img = images[0]
    print(f"Processing {test_img}...")
    
    try:
        emb = embedder.get_image_embedding(test_img)
        cap = captioner.generate_caption(test_img)
        print(f"Generated caption: {cap}")
        
        db.add_images([test_img], [emb])
        
        # 4. Search
        query = "test"
        q_emb = embedder.get_text_embedding(query)
        res = db.search(q_emb, k=1)
        print("Search result:", res)
        
    except Exception as e:
        print(f"ERROR during processing: {e}")
        return

    print("Verification SUCCESS!")

if __name__ == "__main__":
    verify()
