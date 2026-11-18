
from pathlib import Path
import joblib
import lightgbm as lgb

# Artifact directory
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Load saved artifacts
print("Loading TF-IDF...")
tfidf = joblib.load(ARTIFACT_DIR / "tfidf_v3.joblib")

print("Loading SVD...")
svd = joblib.load(ARTIFACT_DIR / "svd_v3.joblib")

print("Loading LightGBM...")
model = lgb.Booster(
    model_file=str(ARTIFACT_DIR / "lgbm_final_v3.txt")
)

# Verify dimensions
print("\n========== MODEL DETAILS ==========")

print("TF-IDF vocabulary size:", len(tfidf.vocabulary_))
print("SVD output dimensions:", svd.n_components)
print("LightGBM expected features:", model.num_feature())
print("LightGBM best iteration:", model.best_iteration)

assert svd.n_components == 256
assert model.num_feature() == 1920

print("\nSUCCESS: All V3 artifacts loaded correctly!")
