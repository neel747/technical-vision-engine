import os
import requests
from PIL import Image
from io import BytesIO

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# Sample images: Architecture and Technical diagrams to match the "Specialized" theme
IMAGE_URLS = {
    "blueprint_1.jpg": "https://images.unsplash.com/photo-1503387762-592deb58ef4e?q=80&w=2831&auto=format&fit=crop", # Architecture
    "blueprint_2.jpg": "https://images.unsplash.com/photo-1581094794329-cd1096d7a43f?q=80&w=2668&auto=format&fit=crop", # Technical/Lab
    "circuit_board.jpg": "https://images.unsplash.com/photo-1518770660439-4636190af475?q=80&w=2670&auto=format&fit=crop", # Circuit
    "modern_building.jpg": "https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?q=80&w=2670&auto=format&fit=crop", # Building
    "cat.jpg": "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?q=80&w=2643&auto=format&fit=crop" # Control image (generic)
}

def download_images():
    print(f"Downloading {len(IMAGE_URLS)} images to {DATA_DIR}...")
    for name, url in IMAGE_URLS.items():
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            print(f"Skipping {name}, already exists.")
            continue
        
        try:
            response = requests.get(url)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content))
            img.save(path)
            print(f"Downloaded {name}")
        except Exception as e:
            print(f"Failed to download {name}: {e}")

if __name__ == "__main__":
    download_images()
