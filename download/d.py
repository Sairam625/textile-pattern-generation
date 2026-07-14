import os
import requests
import pandas as pd
from datasets import load_dataset
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# =========================
# CONFIGURATION
# =========================
DATASET_NAME = "TheFatBallerina/flipkart-data-indian"
OUTPUT_DIR = "flipkart_dataset"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
CSV_PATH = os.path.join(OUTPUT_DIR, "metadata.csv")

os.makedirs(IMAGE_DIR, exist_ok=True)

# =========================
# LOAD DATASET
# =========================
print("Loading dataset from Hugging Face...")
ds = load_dataset(DATASET_NAME)

# If dataset has only one split
if isinstance(ds, dict) and "train" in ds:
    dataset = ds["train"]
else:
    dataset = ds

print("Dataset loaded successfully!")
print("Columns:", dataset.column_names)

# =========================
# DOWNLOAD IMAGES
# =========================
rows = []
failed = 0

for idx, example in tqdm(enumerate(dataset), total=len(dataset)):
    try:
        image_url = example.get("image_url") or example.get("image_path")

        if image_url is None:
            failed += 1
            continue

        # Download image
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()

        img = Image.open(BytesIO(response.content)).convert("RGB")

        image_filename = f"{idx}.jpg"
        image_save_path = os.path.join(IMAGE_DIR, image_filename)
        img.save(image_save_path)

        # Save metadata
        row = example.copy()
        row["local_image_path"] = image_save_path
        rows.append(row)

    except Exception as e:
        failed += 1
        continue

print(f"Image download completed. Failed: {failed}")

# =========================
# SAVE METADATA
# =========================
df = pd.DataFrame(rows)
df.to_csv(CSV_PATH, index=False)

print("Metadata saved to:", CSV_PATH)
print("All done ✅")
