import torch, os
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

prompt = "indian textile fabric pattern"
images_dir = "/home/user1/indian-dataset-model/generated_images"

scores = []

for f in os.listdir(images_dir):
    if f.lower().endswith((".png", ".jpg", ".jpeg")):
        img = Image.open(os.path.join(images_dir, f)).convert("RGB")
        inputs = processor(text=[prompt], images=img, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            score = model(**inputs).logits_per_image.item()

        scores.append(score)
        print(f"{f} → CLIP score: {score:.4f}")

mean_score = sum(scores) / len(scores)

print("\n========== CLIP SCORE SUMMARY ==========")
print(f"Images evaluated : {len(scores)}")
print(f"Mean CLIP score  : {mean_score:.4f}")
print("=======================================")
