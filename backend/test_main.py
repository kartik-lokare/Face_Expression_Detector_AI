import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main

CLASSES = ["angry", "happy", "neutral", "sad", "surprise"]


def make_image(mode="RGB", size=(120, 90), fmt="PNG") -> bytes:
    rng = np.random.default_rng(0)
    channels = 3 if mode == "RGB" else 1
    arr = rng.integers(0, 256, (size[1], size[0], channels), dtype="uint8")
    img = Image.fromarray(arr.squeeze(), mode=mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "running" in r.json()["message"]


def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["classes"] == CLASSES


@pytest.mark.parametrize("mode,fmt", [("RGB", "PNG"), ("L", "PNG"), ("RGB", "JPEG")])
def test_predict_valid_images(client, mode, fmt):
    data = make_image(mode=mode, fmt=fmt)
    r = client.post("/predict", files={"file": ("img", data, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in CLASSES
    assert 0 <= body["confidence"] <= 100
    assert set(body["probabilities"]) == set(CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(100, abs=0.5)
    # the reported top class must be the one with the highest probability
    assert body["prediction"] == max(body["probabilities"], key=body["probabilities"].get)


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "valid image" in r.json()["detail"]


def test_predict_rejects_empty_file(client):
    r = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_rejects_oversized_file(client):
    big = b"0" * (main.MAX_UPLOAD_BYTES + 1)
    r = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_predict_requires_file(client):
    assert client.post("/predict").status_code == 422


def test_preprocess_shape_and_range():
    arr = main.preprocess(make_image(size=(200, 150)))
    assert arr.shape == (1, 96, 96, 1)
    assert arr.dtype == np.float32
    assert 0.0 <= arr.min() and arr.max() <= 1.0