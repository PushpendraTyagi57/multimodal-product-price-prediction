
import numpy as np
from predictor import model

gain = model.feature_importance(importance_type="gain")
split = model.feature_importance(importance_type="split")

groups = {
    "TF-IDF + SVD": (0, 256),
    "MiniLM": (256, 640),
    "EfficientNetB0": (640, 1920),
}

total_gain = gain.sum()
total_split = split.sum()

print("\n========== FEATURE IMPORTANCE BY MODALITY ==========")

for name, (start, end) in groups.items():
    group_gain = gain[start:end].sum()
    group_split = split[start:end].sum()

    print(f"\n{name}")
    print(f"Gain: {group_gain:.2f}")
    print(f"Gain share: {group_gain / total_gain * 100:.2f}%")
    print(f"Split count: {group_split}")
    print(f"Split share: {group_split / total_split * 100:.2f}%")
