
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms


# =========================================================
# 1. PATHS AND DEVICE
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

DEVICE = "cpu"


# =========================================================
# 2. LOAD SAVED V3 ARTIFACTS
# =========================================================

print("Loading V3 artifacts...")

tfidf = joblib.load(ARTIFACT_DIR / "tfidf_v3.joblib")
svd = joblib.load(ARTIFACT_DIR / "svd_v3.joblib")

model = lgb.Booster(
    model_file=str(ARTIFACT_DIR / "lgbm_final_v3.txt")
)

print("LightGBM features:", model.num_feature())


# =========================================================
# 3. LOAD MINILM
# =========================================================

print("Loading MiniLM...")

st = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device=DEVICE
)

st.max_seq_length = 128


# =========================================================
# 4. LOAD EFFICIENTNETB0
# =========================================================

print("Loading EfficientNetB0...")

weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1

effb0 = models.efficientnet_b0(weights=weights)
effb0.classifier = nn.Identity()
effb0.eval()
effb0.to(DEVICE)


# Same image preprocessing used during training
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 5. FEATURE EXTRACTION
# =========================================================

def extract_features(text: str, image: Image.Image | None = None):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Product text cannot be empty.")

    # ---------- TF-IDF + SVD (256 features) ----------

    tfidf_features = tfidf.transform([text])
    svd_features = svd.transform(tfidf_features)

    # ---------- MiniLM (384 features) ----------

    minilm_features = st.encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # ---------- EfficientNetB0 (1280 features) ----------

    if image is None:
        # Same black placeholder strategy as the training pipeline
        image = Image.new("RGB", (224, 224), color="black")

    image = image.convert("RGB")

    image_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        image_features = effb0(image_tensor)

    image_features = image_features.cpu().numpy()

    # ---------- Concatenate in training order ----------

    combined = np.concatenate(
        [
            svd_features,
            minilm_features,
            image_features
        ],
        axis=1
    ).astype(np.float32)

    if combined.shape != (1, 1920):
        raise ValueError(
            f"Expected (1, 1920) features, got {combined.shape}"
        )

    return combined


# =========================================================
# 6. PRICE PREDICTION
# =========================================================

def predict_price(text: str, image: Image.Image | None = None):

    features = extract_features(text, image)

    log_prediction = model.predict(features)

    predicted_price = float(np.expm1(log_prediction[0]))

    # Prevent negative predictions from being displayed
    predicted_price = max(0.0, predicted_price)

    return {
        "predicted_price": round(predicted_price, 2),
        "currency": "USD",
        "model_version": "v3",
        "feature_count": int(features.shape[1])
    }


print("V3 prediction engine loaded successfully!")
