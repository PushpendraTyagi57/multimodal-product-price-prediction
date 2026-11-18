# Multimodal Product Price Prediction

A machine learning project that predicts product prices using textual descriptions and product images.

The system combines traditional text features, semantic embeddings, and visual features to estimate product prices using a LightGBM regression model.

## Features

- Product description-based price prediction
- Optional product image input
- TF-IDF and MiniLM text representations
- EfficientNetB0 image feature extraction
- LightGBM regression model
- FastAPI backend
- React frontend
- USD and approximate INR price display

## Model Architecture

The system uses three feature extraction components:

| Component | Method | Features |
|---|---|---:|
| Text representation | TF-IDF + Truncated SVD | 256 |
| Semantic representation | Sentence Transformers (MiniLM) | 384 |
| Image representation | EfficientNetB0 | 1,280 |
| **Total** | **Feature concatenation** | **1,920** |

The concatenated feature vector is passed to a LightGBM regression model.

The target variable is transformed using `log1p` during training and converted back using `expm1` during prediction.

## Technology Stack

**Machine Learning**
- Python
- Scikit-learn
- LightGBM
- PyTorch
- Sentence Transformers
- EfficientNetB0

**Backend**
- FastAPI
- Uvicorn

**Frontend**
- React
- Vite
- Tailwind CSS

## Dataset

The project uses the Amazon Reviews'23 Grocery & Gourmet Food dataset.

The processed dataset contains approximately 179,620 usable product records.

The data includes product descriptions, images, and prices.

The original dataset is not included in this repository.

## Model Evaluation

The V3 model achieved the following validation results:

| Metric | Result |
|---|---:|
| MAE | $11.45 |
| RMSE | $27.37 |
| R² | 0.2158 |
| SMAPE | 41.56% |

These results indicate that price prediction remains challenging, particularly for higher-priced products.

## Project Structure

```text
Multimodal-Price-Predictor/
├── backend/
│   ├── artifacts/
│   ├── main.py
│   ├── predictor.py
│   └── requirements.txt
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
├── .gitignore
└── README.md
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/PushpendraTyagi57/multimodal-product-price-prediction.git
cd multimodal-product-price-prediction
```

### 2. Start the backend

```bash
cd backend
python -m venv venv
```

Activate the virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

Start FastAPI:

```bash
python -m uvicorn main:app --reload
```

Backend API documentation:

http://127.0.0.1:8000/docs

### 3. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite, usually:

http://localhost:5173

## Limitations

- Predictions depend on the quality and completeness of product descriptions and images.
- The model's performance varies across product categories and price ranges.
- INR values are approximate conversions using a fixed demonstration exchange rate.
- Predictions are estimates, not live Amazon prices.

## Model Version

Current model: **V3**

