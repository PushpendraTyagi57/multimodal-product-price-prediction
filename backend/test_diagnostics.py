
import json
from pathlib import Path
from PIL import Image
from predictor import predict_price

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "parity_sample.json", "r", encoding="utf-8") as f:
    sample = json.load(f)

image = Image.open(BASE_DIR / "parity_sample.jpg").convert("RGB")

full_text = sample["text"]
short_text = "Unpretentious Whole Wheat Flour, 1 Gallon"

tests = [
    ("A: Full text + image", full_text, image),
    ("B: Short text + image", short_text, image),
    ("C: Full text + no image", full_text, None),
    ("D: Short text + no image", short_text, None),
]

print("\n========== V3 DIAGNOSTICS ==========")
print("Product:", sample["id"])
print("Actual dataset price: $", sample["actual_price"])
print()

for name, text, img in tests:
    result = predict_price(text, img)
    print(f"{name}: ${result['predicted_price']:.2f}")

print("\nColab reference prediction: $", sample["colab_prediction"])
