<div align="center">

# 🎭 Face Expression Detector AI Application

### End-to-end Deep Learning project — from CNN training to a containerized, cloud-deployed web app

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://YOUR-FRONTEND-NAME.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![CI](https://github.com/katik-lokare/Face_Expression_Detector_AI/actions/workflows/ci.yml/badge.svg)](https://github.com/katik-lokare/Face_Expression_Detector_AI/actions)

**[🚀 Try the Live App](https://face-expression-detector-ai-2.onrender.com/)**

</div>

---

## 📌 Overview

This project recognizes a **facial expression** from a single photo. You upload an image (or pick an example), and the app tells you which of five emotions it shows — **angry, happy, neutral, sad or surprise** — along with the model's confidence for every class.

It covers the **complete ML lifecycle**, not just model training:

1. **Data loading** of ~38,000 labelled grayscale face images
2. **Preprocessing & augmentation** (rescaling, flips, rotation, zoom)
3. **Training a Convolutional Neural Network (CNN)** with Keras
4. **Serialization** of the trained model as `emotion_model_72.keras`
5. **REST API** built with FastAPI to serve predictions
6. **Interactive web UI** built with Streamlit
7. **Containerization** with Docker & Docker Compose
8. **Automated tests & CI** with pytest, Ruff and GitHub Actions
9. **Cloud deployment** on Render as two independent services (frontend + backend)

> ⏳ **Note:** If the app is hosted on Render's free tier, the first request after a period of inactivity can take about a minute while the services wake up.

---

## ✨ Features

- 🔮 Instant emotion prediction with a **confidence score and a probability chart** for all 5 classes
- 🖼️ **Example images** built into the UI, plus **image upload** and **camera capture**
- 👀 Shows **what the model actually sees** (the 96×96 black-and-white version of your photo)
- ⚡ Decoupled **microservice-style architecture** (UI ↔ REST API)
- ✅ Input validation: non-images are rejected (`400`), files over 10 MB are rejected (`413`)
- 📱 Respects phone-camera rotation (EXIF orientation) before predicting
- 🩺 Health-check endpoint (`GET /health`) for monitoring and Docker health checks
- 📖 Auto-generated, interactive API docs (Swagger UI at `/docs`)
- 🐳 One-command local setup using Docker Compose
- 🧪 Automated tests and a **GitHub Actions** pipeline (lint + tests + Docker build)
- ☁️ Push to GitHub → Render builds & deploys

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 User]) -->|Browser| F[Streamlit Frontend<br/>:8501]
    F -->|POST /predict<br/>image file| B[FastAPI Backend<br/>:8000]
    B -->|loads at startup| M[(CNN model<br/>emotion_model_72.keras)]
    B -->|emotion, confidence,<br/>probabilities| F
    F -->|Displays result| U
```

| Service      | Tech                          | Responsibility                                                         |
| ------------ | ----------------------------- | ---------------------------------------------------------------------- |
| **Frontend** | Streamlit, Requests, Pandas   | Collects the image, calls the API, shows the prediction and the chart  |
| **Backend**  | FastAPI, Uvicorn, Pillow      | Validates the file, converts it to 96×96 grayscale, runs the model     |
| **Model**    | Keras CNN (TensorFlow)        | 4 convolution blocks → Dense(128) → Dense(5, softmax)                  |

---

## 🧠 Machine Learning Workflow

**Dataset:** ~**37,939** labelled facial-expression images, loaded as **96×96 grayscale** and split **80% / 20%** into training (30,352) and validation (7,587) sets. The full notebook is in [`notebooks/`](notebooks/CNN_Face_Expression.ipynb). The dataset itself is large (~200 MB) and is **not** committed to this repository.

**Classes (5):** `angry`, `happy`, `neutral`, `sad`, `surprise`

### 1. Preprocessing
- Images loaded in **grayscale** (1 channel) and resized to **96×96**
- Pixel values rescaled from `0–255` to `0–1`
- The API applies exactly the same steps to every uploaded image

### 2. Data Augmentation (training only)
- Random horizontal flip
- Random rotation (±10%)
- Random zoom (±10%)

### 3. Model

A **Convolutional Neural Network** built with Keras (~1.57 M parameters):

```
Input (96×96×1)
 → [Conv2D(32)  → BatchNorm → ReLU → MaxPool → Dropout(0.2)]
 → [Conv2D(64)  → BatchNorm → ReLU → MaxPool → Dropout(0.2)]
 → [Conv2D(128) → BatchNorm → ReLU → MaxPool → Dropout(0.3)]
 → [Conv2D(256) → BatchNorm → ReLU → MaxPool → Dropout(0.3)]
 → Flatten
 → Dense(128) → BatchNorm → ReLU → Dropout(0.5)
 → Dense(5, Softmax)
```

Optimizer: Adam with exponential learning-rate decay (start `1e-3`) · Loss: sparse categorical cross-entropy · Batch size: 32 · Epochs: 37

### 4. Final Performance

| Metric                  | Value                    |
| ----------------------- | ------------------------ |
| **Validation accuracy** | ~73%                     |
| Training accuracy       | ~82%                     |
| Train / Validation      | 30,352 / 7,587 images    |

> 💡 With **5 classes**, random guessing would score about 20%, so ~73% is a solid result for a from-scratch CNN. The gap between training (~82%) and validation (~73%) shows some overfitting, which augmentation and dropout only partly reduce. Some expressions (for example *sad* vs. *neutral*) look similar and are harder to separate than *happy* or *surprise*.

> ⚠️ **Limitations:** The model was trained on **grayscale, closely-cropped faces**. It works best on a clear, front-facing close-up of a face. Photos of other subjects (for example animals), tiny faces in large scenes, or very dark images may give unreliable results.

### 5. How a prediction is made

1. The uploaded image is opened and its camera rotation is corrected
2. It is converted to **grayscale** and resized to **96×96**
3. Pixels are scaled to the `0–1` range and shaped as `(1, 96, 96, 1)`
4. The CNN outputs 5 probabilities (they sum to 100%)
5. The class with the highest probability is returned as the prediction, together with its confidence

---

## 🛠️ Tech Stack

| Category        | Tools                                                    |
| --------------- | -------------------------------------------------------- |
| **Language**    | Python 3.12                                              |
| **Deep Learning** | TensorFlow / Keras, NumPy, Pillow                      |
| **Backend**     | FastAPI, Uvicorn, python-multipart                       |
| **Frontend**    | Streamlit, Requests, Pandas                              |
| **Testing/CI**  | pytest, HTTPX, Ruff, GitHub Actions                      |
| **DevOps**      | Docker, Docker Compose, Git & GitHub                     |
| **Cloud**       | Render                                                   |

---

## 📂 Project Structure

```
face-expression-detector/
│
├── backend/
│   ├── main.py                       # FastAPI application
│   ├── test_main.py                  # pytest tests for the API
│   ├── emotion_model_72.keras        # Trained CNN
│   ├── requirements.txt
│   ├── requirements-dev.txt          # + pytest, httpx, ruff
│   ├── Dockerfile
│   └── .dockerignore
│
├── frontend/
│   ├── app.py                        # Streamlit UI
│   ├── examples/                     # Example images shown in the UI
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .dockerignore
│
├── notebooks/
│   └── CNN_Face_Expression.ipynb     # Data loading, training & evaluation
│
├── screenshots/                      # Images used in this README
│
├── .github/workflows/ci.yml          # Lint + tests + Docker build on every push
├── docker-compose.yml                # Run both services locally
├── render.yaml                       # Render Blueprint (deploys both services)
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Option 1 — Docker Compose (recommended)

**Prerequisites:** [Docker](https://docs.docker.com/get-docker/) & Docker Compose

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/REPO_NAME.git
cd REPO_NAME

# 2. Build and start both services
docker compose up --build
```

| Service        | URL                          |
| -------------- | ---------------------------- |
| Streamlit app  | http://localhost:8501        |
| API            | http://localhost:8000        |
| API docs       | http://localhost:8000/docs   |

Stop everything with `docker compose down`.

### Option 2 — Run without Docker

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

```bash
# Frontend (in a new terminal)
cd frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The frontend reads the API address from the `API_URL` environment variable (default: `http://127.0.0.1:8000` when run locally). You can also change it in the app's sidebar.

### Run the tests

```bash
cd backend
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

---

## 🔌 API Reference

### `GET /health`
Checks that the service is up and the model is loaded.

```json
{
  "status": "ok",
  "model_loaded": true,
  "classes": ["angry", "happy", "neutral", "sad", "surprise"]
}
```

### `POST /predict`
Takes an image file (`multipart/form-data`, field name `file`) and returns the predicted emotion.

**Response** (illustrative values)

```json
{
  "prediction": "happy",
  "confidence": 97.42,
  "probabilities": {
    "angry": 0.31,
    "happy": 97.42,
    "neutral": 1.85,
    "sad": 0.4,
    "surprise": 0.02
  }
}
```

| Field           | Description                                           |
| --------------- | ----------------------------------------------------- |
| `prediction`    | The most likely emotion                               |
| `confidence`    | Probability of that emotion, in percent               |
| `probabilities` | Probability of every class, in percent (sums to ~100) |

**Error responses**

| Status | When                                       |
| ------ | ------------------------------------------ |
| `400`  | The file is empty or is not a valid image  |
| `413`  | The image is larger than 10 MB             |
| `422`  | The `file` field is missing                |

**cURL example**

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@frontend/examples/happy.jpg"
```

> Interactive documentation is available at `/docs` (Swagger UI) when the API is running.

---

## 🧪 Testing & CI

Every push and pull request runs the **GitHub Actions** workflow (`.github/workflows/ci.yml`):

| Job                  | What it does                                                          |
| -------------------- | --------------------------------------------------------------------- |
| **Lint & test backend** | Runs `ruff` and the `pytest` suite against the real trained model  |
| **Lint frontend**    | Runs `ruff` on the Streamlit app                                      |
| **Build Docker images** | Builds both the backend and frontend images                        |

The 10 tests check the root and health endpoints, predictions for RGB, grayscale and JPEG images (valid class, confidence range, probabilities summing to ~100%), the preprocessing output (shape `(1, 96, 96, 1)`, values in `0–1`), and that non-images, empty files, oversized files and missing files are rejected.

---

## ☁️ Deployment (Render)

The project is deployed as **two separate Docker web services** on [Render](https://render.com), both built directly from this GitHub repository (the included `render.yaml` Blueprint describes both):

| Service      | Docker context | Key Environment Variable                 |
| ------------ | -------------- | ---------------------------------------- |
| **Backend**  | `backend`      | `PORT` (provided by Render)              |
| **Frontend** | `frontend`     | `API_URL` = public URL of the backend    |

**Steps**

1. Push the repository to GitHub
2. On Render choose **New → Blueprint** and select the repository
3. Wait for `emotion-backend` to deploy and copy its public URL
4. On `emotion-frontend` set `API_URL` to that URL and redeploy

With `autoDeployTrigger: checksPass`, Render only redeploys after the GitHub CI is green.

> ⚠️ **Memory:** the backend runs TensorFlow and needs roughly **700 MB of RAM**. Render's free plan (512 MB) may be too small, so choose a plan with at least 1 GB for the backend if it crashes with an out-of-memory error.

🔗 **Live app:** https://face-expression-detector-ai-2.onrender.com

---

## 📸 Screenshots

<p align="center">
  <img src="screenshots/app-home.png" width="45%" alt="Home page with example images">
  <img src="screenshots/app-prediction.png" width="45%" alt="Prediction result">
</p>

---

## 🔮 Future Improvements

- [ ] Add a **face detector** step (e.g. crop the face automatically) so full photos work better
- [ ] Reduce overfitting with more augmentation, early stopping or transfer learning (MobileNet / EfficientNet)
- [ ] Report a full **confusion matrix** and per-class precision / recall
- [ ] Add more classes (fear, disgust) and more varied training data
- [ ] Convert the model to **ONNX / TFLite** for a much smaller, faster, lower-memory backend
- [ ] Explain predictions with **Grad-CAM** heatmaps in the UI
- [ ] Real-time webcam stream in the browser

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome! Feel free to open an [issue](../../issues) or submit a pull request.

---

## 👤 Author

**Kartik Lokare**

- 💼 LinkedIn: [linkedin.com/in/kartik-lokare](https://www.linkedin.com/in/kartik-lokare)
- 🐙 GitHub: [@kartik-lokare](https://github.com/kartik-lokare)
- 📧 Email: kartiklokare8@gmail.com

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
