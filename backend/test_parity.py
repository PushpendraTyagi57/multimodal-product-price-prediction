
import json
from pathlib import Path
from PIL import Image
from predictor import predict_price

BASE_DIR = Path(__file__).resolve().parent

# Load original Colab sample
with open(BASE_DIR / "parity_sample.json", "r", encoding="utf-8") as f:
    sample = json.load(f)

# Load exact same image
image = Image.open(BASE_DIR / "parity_sample.jpg").convert("RGB")

# Run local prediction
result = predict_price(sample["text"], image)

colab_prediction = float(sample["colab_prediction"])
local_prediction = result["predicted_price"]

print("\n========== PARITY TEST ==========")
print("Product:", sample["id"])
print("Actual price:       $", sample["actual_price"])
print("Colab prediction:   $", round(colab_prediction, 4))
print("Local prediction:   $", round(local_prediction, 4))
print("Absolute difference: $", round(abs(colab_prediction - local_prediction), 4))
