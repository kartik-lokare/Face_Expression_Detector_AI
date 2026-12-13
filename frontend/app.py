"""
Frontend: Streamlit UI that talks to the FastAPI backend (main.py).

Run (in a second terminal, after starting the backend):
    streamlit run app.py
"""
import io
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps


def _normalize(url: str) -> str:
    """Render's private-network value is 'host:port' without a scheme."""
    url = url.strip().rstrip("/")
    return url if url.startswith(("http://", "https://")) else f"http://{url}"


# Docker / Render set API_URL; running locally falls back to localhost.
API_URL_DEFAULT = _normalize(os.getenv("API_URL") or "http://127.0.0.1:8000")
EXAMPLES_DIR = Path(__file__).parent / "examples"
EMOJI = {"angry": "😠", "happy": "😄", "neutral": "😐", "sad": "😢", "surprise": "😲"}

st.set_page_config(page_title="Face Expression Detector", page_icon="🎭", layout="centered")

# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    api_url = _normalize(st.text_input("Backend URL", API_URL_DEFAULT))
    try:
        ok = requests.get(f"{api_url}/health", timeout=10).json().get("model_loaded")
    except requests.RequestException:
        ok = False
    if ok:
        st.success("Backend connected")
    else:
        st.error(
            f"Backend not reachable at {api_url}.\n\n"
            "Locally: start it with `uvicorn main:app --port 8000`.\n\n"
            "On Render: set the `API_URL` environment variable of this service "
            "to the backend's public URL (https://....onrender.com) and redeploy."
        )
    st.caption("Model: CNN, 96×96 grayscale · classes: angry, happy, neutral, sad, surprise")

st.title("🎭 Face Expression Detector")
st.write("Pick an example image or upload your own. The model sees it in **black & white**.")


def classify(image_bytes: bytes, filename: str):
    """Send the image to the FastAPI backend and show the result."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
    gray = img.convert("L")

    c1, c2 = st.columns(2)
    c1.image(img, caption="Your image", width="stretch")
    c2.image(gray.resize((96, 96)), caption="What the model sees (96×96, B&W)",
             width="stretch", clamp=True)

    with st.spinner("Predicting..."):
        try:
            # long timeout: the first request is slow if the backend is waking up
            r = requests.post(
                f"{api_url}/predict", files={"file": (filename, image_bytes)}, timeout=90
            )
        except requests.RequestException as e:
            st.error(f"Could not reach the backend at {api_url}.\n\n{e}")
            return
    if r.status_code != 200:
        st.error(f"Backend error ({r.status_code}): {r.json().get('detail', r.text)}")
        return

    res = r.json()
    label = res["prediction"]
    st.subheader(f"{EMOJI.get(label, '')} {label.capitalize()}")
    st.metric("Confidence", f"{res['confidence']:.1f}%")
    df = pd.DataFrame({"Probability (%)": res["probabilities"]})
    st.bar_chart(df)


tab_examples, tab_upload = st.tabs(["🖼️ Example images", "⬆️ Upload / camera"])

# ---------- examples ----------
with tab_examples:
    files = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not files:
        st.info("Put some images in the `examples/` folder and they will show up here.")
    else:
        cols = st.columns(len(files))
        for col, f in zip(cols, files):
            col.image(Image.open(f).convert("L"), caption=f.stem.capitalize(), width="stretch")
        choice = st.radio("Choose an example", [f.name for f in files], horizontal=True,
                          format_func=lambda n: Path(n).stem.capitalize())
        if st.button("Predict example", type="primary"):
            classify((EXAMPLES_DIR / choice).read_bytes(), choice)

# ---------- upload ----------
with tab_upload:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    cam = st.camera_input("...or take a photo")
    src = up or cam
    if src is not None:
        classify(src.getvalue(), src.name)