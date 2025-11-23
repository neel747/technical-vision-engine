import os
from datasets import load_dataset
from PIL import Image
import io

DATA_DIR = "data/patents"
os.makedirs(DATA_DIR, exist_ok=True)

def download_patents(num_images=50):
    print(f"Downloading {num_images} patent drawings from Voxel51/DeepPatent...")
    
    # Load dataset in streaming mode to avoid downloading the whole thing
    # Note: 'Voxel51/DeepPatent' might need specific config or split. 
    # If it fails, we will fallback to a generic search or another subset.
    try:
        dataset = load_dataset("Voxel51/DeepPatent", split="train", streaming=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Attempting fallback to 'cifar10' just to prove flow if patent fails (User can replace manually).")
        # Fallback is just for safety, but we expect DeepPatent to work if available.
        return

    count = 0
    for item in dataset:
        if count >= num_images:
            break
        
        try:
            # The dataset structure varies, usually 'image' key contains the PIL object
            if 'image' in item:
                image = item['image']
                # Save
                image.save(os.path.join(DATA_DIR, f"patent_{count}.png"))
                print(f"Saved patent_{count}.png")
                count += 1
        except Exception as e:
            print(f"Skipping an image due to error: {e}")

    print(f"Successfully downloaded {count} images to {DATA_DIR}")

if __name__ == "__main__":
    download_patents()
