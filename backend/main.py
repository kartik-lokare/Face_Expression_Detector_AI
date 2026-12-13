
import io
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import tensorflow as tf
from typing import Annotated
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_PATH = Path(__file__).parent / "emotion_model_72.keras"
CLASSES = ["angry", "happy", "neutral", "sad", "surprise"]  
IMG_SIZE = (96, 96)                                          
MAX_UPLOAD_BYTES = 10 * 1024 * 1024                          

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = tf.keras.models.load_model(MODEL_PATH, compile=False)
    yield
    state.clear()


app = FastAPI(title="Face Expression Detector AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def preprocess(image_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)  # respect phone-camera rotation
        img = img.convert("L").resize(IMG_SIZE, Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid image.")
    arr = np.asarray(img, dtype="float32") / 255.0
    return arr.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 1)


@app.get("/")
def root():
    return {"message": "Face Expression API is running. See /docs."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state, "classes": CLASSES}


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File()]):    data = await file.read()
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")

    batch = preprocess(data)
    probs = state["model"].predict(batch, verbose=0)[0]
    top = int(np.argmax(probs))

    return {
        "prediction": CLASSES[top],
        "confidence": round(float(probs[top]) * 100, 2),
        "probabilities": {c: round(float(p) * 100, 2) for c, p in zip(CLASSES, probs)},
    }
