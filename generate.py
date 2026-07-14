import torch
import os
from diffusers import StableDiffusionPipeline, UNet2DConditionModel

device = "cuda" if torch.cuda.is_available() else "cpu"

base_model = "runwayml/stable-diffusion-v1-5"
unet_path = "/home/user1/indian-dataset-model/sd_finetuned_checkpoints/checkpoint_epoch_5"

output_dir = "/home/user1/indian-dataset-model/generated_images"
os.makedirs(output_dir, exist_ok=True)

print("Loading Stable Diffusion pipeline (float32)...")

pipe = StableDiffusionPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float32   # 🔥 force float32 everywhere
).to(device)

print("Loading fine-tuned UNet...")
pipe.unet = UNet2DConditionModel.from_pretrained(
    unet_path,
    torch_dtype=torch.float32   # 🔥 match dtype
).to(device)

# VERY IMPORTANT: ensure whole pipeline is float32
pipe.to(dtype=torch.float32)

prompt = "indian traditional textile fabric pattern, floral and paisley motifs, seamless design"

print("Generating images...")

images = pipe(
    prompt,
    num_images_per_prompt=4,
    num_inference_steps=30,
    guidance_scale=7.5
).images

for i, img in enumerate(images):
    img.save(os.path.join(output_dir, f"textile_pattern_{i+1}.png"))

print("✅ Image generation completed successfully.")
