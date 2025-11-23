import sys
import os
import glob
from PIL import Image

sys.path.append(os.path.abspath('src'))
from captioning import CaptionEngine

def verify_advanced_captioning():
    print("Verifying Advanced Captioning...")
    
    # 1. Load Engine
    try:
        captioner = CaptionEngine()
    except Exception as e:
        print(f"ERROR loading engine: {e}")
        return

    # 2. Get a patent image
    images = glob.glob('data/patents/*.png')
    if not images:
        print("ERROR: No patent images found.")
        return
    test_img = images[0]
    print(f"Testing on: {test_img}")

    # 3. Test Standard
    std = captioner.generate_caption(test_img)
    print(f"[Standard]: {std}")

    # 4. Test Technical Prompt
    prompt = "a technical patent drawing of"
    tech = captioner.generate_caption(test_img, prompt=prompt)
    print(f"[Technical]: {tech}")

    # 5. Check if prompt was used
    if prompt in tech or len(tech) > len(std):
        print("SUCCESS: Technical caption generated.")
    else:
        print("WARNING: Technical caption might not have used the prompt effectively.")

if __name__ == "__main__":
    verify_advanced_captioning()
