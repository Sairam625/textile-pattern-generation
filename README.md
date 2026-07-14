# Textile Pattern Generation & Evaluation

An end-to-end pipeline for generating and evaluating traditional Indian textile fabric patterns (such as floral and paisley motifs) using a fine-tuned Stable Diffusion model.

---

## 📌 Overview

This project focuses on the generation of high-quality, seamless, and culturally authentic Indian textile patterns. It includes utilities to download training datasets, generate new pattern variations using a fine-tuned UNet coupled with Stable Diffusion v1-5, perform CLIP-based semantic evaluations, and run tiling verification tests.

---

## 📂 Project Structure

```text
textile-pattern-generation/
├── download/
│   └── d.py                  # Script to download Hugging Face dataset & metadata
├── flipkart_dataset/         # Downloaded dataset directory (images & CSV metadata)
├── eval.py                   # Evaluates CLIP scores of generated patterns
├── generate.py               # Generates images using fine-tuned SD UNet
├── requirements.txt          # Python package dependencies
└── seamless_test.py          # Creates a 3x3 grid tiling test to check seamless patterns
```

### File Details:
*   [download/d.py](file:///Users/apple/Desktop/indian_dataset-model/textile-pattern-generation/download/d.py): Downloads the [TheFatBallerina/flipkart-data-indian](https://huggingface.co/datasets/TheFatBallerina/flipkart-data-indian) dataset from Hugging Face, saves images locally, and compiles metadata into a CSV format.
*   [generate.py](file:///Users/apple/Desktop/indian_dataset-model/textile-pattern-generation/generate.py): Loads the base `runwayml/stable-diffusion-v1-5` model along with a custom fine-tuned UNet checkpoint to generate candidate patterns.
*   [eval.py](file:///Users/apple/Desktop/indian_dataset-model/textile-pattern-generation/eval.py): Evaluates the semantic alignment of generated images against text prompts using `openai/clip-vit-base-patch32`.
*   [seamless_test.py](file:///Users/apple/Desktop/indian_dataset-model/textile-pattern-generation/seamless_test.py): Helper script to tile a generated image in a 3x3 grid to verify visually if the pattern seams together correctly.

---

## ⚙️ Installation & Setup

### 1. Clone & Navigate to Project Directory
```bash
git clone <repository-url>
cd textile-pattern-generation
```

### 2. Set Up Virtual Environment
It is highly recommended to use a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
Install all required libraries using:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

> [!IMPORTANT]
> **Path Configuration:** The scripts contain absolute paths pointing to `/home/user1/indian-dataset-model/...`. Before running the generation, evaluation, or seamless testing scripts, you must update these paths in the code to match your workspace directory (e.g., `/Users/apple/Desktop/indian_dataset-model/...`).

### 1. Download Dataset
To fetch the Flipkart Indian textile dataset:
```bash
python download/d.py
```
This downloads the images and creates `flipkart_dataset/metadata.csv`.

### 2. Generate Patterns
To generate 4 new traditional Indian textile patterns using the fine-tuned UNet model checkpoint:
```bash
python generate.py
```
*   **Prompt:** `"indian traditional textile fabric pattern, floral and paisley motifs, seamless design"`
*   **Outputs:** Saved in the `generated_images/` directory.

### 3. Evaluate Results (CLIP Score)
To calculate the mean CLIP score of the generated patterns against the prompt `"indian textile fabric pattern"`:
```bash
python eval.py
```

### 4. Verify Seamless Tiling
To verify if a pattern is truly seamless, run the tiling test:
```bash
python seamless_test.py
```
This generates a 3x3 repeating grid image (`seamless_test_3x3.png`) to help visually inspect pattern borders and seams.

---

## 🎨 Model Details & Settings
*   **Base Model:** `runwayml/stable-diffusion-v1-5`
*   **Precision:** Enforced to `float32` in `generate.py` to preserve numerical precision and stability.
*   **Evaluation Model:** `openai/clip-vit-base-patch32` for CLIP scores.
