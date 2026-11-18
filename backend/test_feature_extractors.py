
import torch
import torch.nn as nn

from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms

print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")

# --------------------------------
# 1. Load MiniLM
# --------------------------------

print("\nLoading MiniLM...")

st = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

st.max_seq_length = 128

sample_text = (
    "Premium organic coffee beans, medium roast, "
    "12 ounce package."
)

text_features = st.encode(
    [sample_text],
    normalize_embeddings=True
)

print("MiniLM feature shape:", text_features.shape)

assert text_features.shape == (1, 384)


# --------------------------------
# 2. Load EfficientNetB0
# --------------------------------

print("\nLoading EfficientNetB0...")

weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1

effb0 = models.efficientnet_b0(weights=weights)
effb0.classifier = nn.Identity()
effb0.eval()

tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Dummy image for testing only
image = Image.new("RGB", (224, 224), color="black")
image_tensor = tfm(image).unsqueeze(0)

with torch.no_grad():
    image_features = effb0(image_tensor)

print("EfficientNet feature shape:", image_features.shape)

assert image_features.shape == (1, 1280)


# --------------------------------
# 3. Verify combined dimensions
# --------------------------------

total_features = (
    256 +
    text_features.shape[1] +
    image_features.shape[1]
)

print("\nTotal expected features:", total_features)

assert total_features == 1920

print("\nSUCCESS: Both feature extractors loaded!")
