
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from predictor import predict_price


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("V3 prediction engine is ready.")
    yield
    print("Backend shutting down.")


app = FastAPI(
    title="Multimodal Product Price Prediction API",
    description="Predict grocery product prices using text and image features.",
    version="1.0.0",
    lifespan=lifespan
)


# Allow the React development server to access this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "Multimodal Product Price Prediction API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "v3"
    }


@app.post("/predict")
async def predict(
    text: str = Form(...),
    image: UploadFile | None = File(default=None)
):
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Product description cannot be empty."
        )

    pil_image = None

    if image is not None:
        try:
            contents = await image.read()

            if len(contents) > 10 * 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail="Image must be smaller than 10 MB."
                )

            pil_image = Image.open(
                BytesIO(contents)
            ).convert("RGB")

        except UnidentifiedImageError:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid image."
            )

        except HTTPException:
            raise

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Could not process uploaded image."
            )

    try:
        result = predict_price(text, pil_image)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        print("Prediction error:", repr(e))
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check backend logs."
        )
