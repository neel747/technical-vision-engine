import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

class CaptionEngine:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading BLIP model ({model_name}) on {self.device}...")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def generate_caption(self, image_path, prompt=None):
        """
        Generates a caption for the image.
        If 'prompt' is provided, it uses conditional generation (starts with the prompt).
        """
        image = Image.open(image_path).convert('RGB')
        
        if prompt:
            # Conditional generation
            inputs = self.processor(image, text=prompt, return_tensors="pt").to(self.device)
        else:
            # Unconditional generation
            inputs = self.processor(image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=50)
        
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption

if __name__ == "__main__":
    cap = CaptionEngine()
    print("Caption engine loaded.")
