<div align="center">

# Federated Edge Console

**A federated-learning and inference prototype: simulated edge devices train locally, a cloud server aggregates their weights, drift is monitored, and the resulting TorchScript model is served through FastAPI with a built-in web console.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Render](https://img.shields.io/badge/Deployed_on-Render-46E3B7?logo=render&logoColor=black)

[**Live demo**](https://privacy-preserving-ml.onrender.com) &nbsp;·&nbsp; [API docs](https://privacy-preserving-ml.onrender.com/docs) &nbsp;·&nbsp; [Source](https://github.com/animshamura/Federated-Edge-Console)

<img src="docs/screenshots/01-console-light.png" alt="Federated Edge Console" width="900">

</div>

> **Note on the live demo.** It runs on Render's free plan, which spins down after 15 minutes without traffic. The first request after a pause can take about a minute while the service wakes up.

---

## Table of contents

1. [Overview](#1-overview)
2. [Features](#2-features)
3. [Web console](#3-web-console)
4. [Architecture](#4-architecture)
5. [How it works](#5-how-it-works)
6. [API reference](#6-api-reference)
7. [Quick start](#7-quick-start)
8. [Deploy to Render](#8-deploy-to-render)
9. [Project structure](#9-project-structure)
10. [Testing](#10-testing)
11. [Privacy model and limitations](#11-privacy-model-and-limitations)
12. [Troubleshooting](#12-troubleshooting)
13. [Roadmap](#13-roadmap)
14. [License](#14-license)

---

## 1. Overview

This project shows how the pieces of a privacy-aware machine-learning system fit together, end to end:

- **Edge nodes** train a model on their own private data and share only model weights.
- A **cloud federation server** averages those weights (FedAvg) into a global model and watches prediction error for concept drift.
- The final model is exported as a **TorchScript** artifact and served by a **FastAPI** application.
- Components communicate through a small **asyncio event bus**, so training, aggregation, monitoring and inference stay decoupled.
- A **web console**, served by the same application, lets you generate test signals, call the model and watch predictions and drift in the browser.

The data is synthetic (multi-channel sine waves), so the project is a working reference for the architecture, not a production model.

---

## 2. Features

**Federated training**
- Three simulated edge nodes with isolated, private signal data
- FedAvg aggregation over five rounds, driven by events
- Injected concept drift (a 3.5x amplitude node) and a rolling-error drift detector
- Custom loss: log-cosh blended with a correlation regulariser
- Export to TorchScript, with a finite-output check that fails the build if the model is broken

**Inference service**
- `POST /v1/predict` accepts a 100 x 64 matrix and returns a scalar prediction
- Requests are routed through the same event bus used in training
- `GET /health` probe for orchestration, interactive Swagger docs at `/docs`
- Strict input validation with clear JSON errors

**Web console**
- Signal generator with presets (Normal, Drifted, Pure noise) and amplitude and noise controls
- Heatmap of the exact matrix being sent, plus a mean-signal chart
- Single prediction or a live stream, with latency per call
- History charts for predicted vs. actual values and absolute error
- Drift monitor that mirrors the server's rule (window of 15, minimum 10 samples, threshold 1.2)
- Light and dark themes, responsive layout, keyboard-accessible controls

---

## 3. Web console

Open the root URL of the running service (`http://127.0.0.1:8000/` locally). Pick a preset or adjust the sliders, then press **Predict** or **Start stream**.

<table>
  <tr>
    <td width="62%"><img src="docs/screenshots/02-console-dark.png" alt="Dark theme with the Drifted preset"><br><b>Dark theme.</b> The Drifted (3.5x) preset raises the signal amplitude to mimic concept drift.</td>
    <td width="38%"><img src="docs/screenshots/03-console-mobile.png" alt="Mobile layout"><br><b>Mobile.</b> The layout is responsive down to phone widths.</td>
  </tr>
</table>

<!--
After deploying, add a screenshot of the console after a few predictions:
save it as docs/screenshots/04-results.png and uncomment the next line.

![Prediction history and drift monitor](docs/screenshots/04-results.png)
-->

The console shows, from top to bottom: the input signal (heatmap and mean curve), the latest prediction with latency, the drift monitor, and a history of predicted vs. actual values with absolute error. "Actual" is the noiseless next-step mean of the generated signal, computed in the browser. The drift monitor runs client-side and is for display only.

---

## 4. Architecture

**Training pipeline** (`src/train_federated.py`)

```mermaid
flowchart LR
    subgraph Edge["Edge nodes (simulated, private data)"]
        N0["Edge_Device_0"]
        N1["Edge_Device_1"]
        N2["Edge_Device_2"]
    end
    BUS(("Event bus"))
    CS["Cloud federation server<br/>FedAvg + drift monitor"]
    PT[("optimized_mixer_tcn.pt<br/>TorchScript")]

    N0 -->|LocalUpdateEvent| BUS
    N1 -->|LocalUpdateEvent| BUS
    N2 -->|LocalUpdateEvent| BUS
    BUS --> CS
    CS -->|GlobalModelUpdated| BUS
    BUS -->|sync weights| N0 & N1 & N2
    CS -->|trace and save| PT
```

**Serving a prediction** (`src/server.py`)

```mermaid
sequenceDiagram
    participant C as Web console / client
    participant S as FastAPI app
    participant B as EventBus
    participant M as TorchScript model

    C->>S: POST /v1/predict {"matrix": 100x64}
    S->>S: validate shape [100, 64]
    S->>B: publish PredictionRequest(tensor, future)
    B->>M: handler runs inference
    M-->>S: scalar result (via future)
    S-->>C: {"prediction": ...}
```

### Event bus

`src/event_bus.py` is a minimal async publish/subscribe bus. Handlers are registered per event class and awaited concurrently.

| Event | Published by | Meaning |
| --- | --- | --- |
| `LocalUpdateEvent` | Edge node | Local training finished; carries the node's weights |
| `GlobalModelUpdated` | Federation server | Aggregation finished; carries the new global weights |
| `DriftDetected` | Federation server | Rolling error exceeded the threshold |
| `ModelSerialized` | Training runner | The TorchScript file was written |
| `PredictionRequest` | Inference API | One inference call, with a future for the result |

---

## 5. How it works

### Model

`EndToEndPredictiveEngine` takes a tensor of shape `(batch, 100, 64)` (100 feature channels over 64 time steps) and predicts one scalar.

1. Two `TemporalMixerBlock`s: causal dilated 1-D convolution (weight-normalised) with chomp, ReLU and dropout, a residual connection, a linear mixing layer and layer normalisation.
2. A regressor head: flatten, `Linear(32*64, 128)`, ReLU, `Linear(128, 1)`.

### Training

| Setting | Value |
| --- | --- |
| Edge nodes | 3 (`Edge_Device_0` to `2`) |
| Federated rounds | 5, with 2 local optimiser steps per round |
| Optimiser | AdamW, learning rate 0.002 |
| Loss | `0.7 * log-cosh + 0.3 * (1 - correlation)` |
| Data | Synthetic: `sin(t + 0.1*i)` per channel plus Gaussian noise; target is the next-step mean across channels |
| Aggregation | Coordinate-wise FedAvg of floating-point tensors |
| Drift detector | Rolling mean of the last 15 absolute errors; fires once at least 10 samples are collected and the mean exceeds 1.2 |

The loss uses a numerically stable log-cosh and keeps `eps` inside the square roots, so single-sample batches do not produce NaN gradients.

After the rounds, a drifted node (3.5x amplitude) streams updates until the detector fires. The adaptation step is currently a logging hook, not a recalibration.

### Export

The global model is traced with a `(1, 100, 64)` input, checked for finite output, and saved as `optimized_mixer_tcn.pt`. The server loads this file at startup and refuses to start without it.

---

## 6. API reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Web console |
| `GET` | `/health` | Liveness probe: `{"status": "ok"}` |
| `GET` | `/docs` | Interactive Swagger UI |
| `POST` | `/v1/predict` | Run the model on one 100 x 64 matrix |

**Request**

```json
{ "matrix": [[0.1, 0.2, "... 64 values per row ..."], "... 100 rows ..."] }
```

**Response**

```json
{ "prediction": 0.0123 }
```

**Errors** are JSON with a `detail` message: `400` for a wrong shape (for example `Dimension mismatch. Expected matrix shape [100, 64]`), `422` for a malformed body, `500` if inference fails or returns a non-finite value.

**Example**

```bash
python -c "import json,random; print(json.dumps({'matrix':[[random.gauss(0,1) for _ in range(64)] for _ in range(100)]}))" \
  | curl -s -X POST http://127.0.0.1:8000/v1/predict \
         -H "Content-Type: application/json" -d @-
```

`python src/test_client.py` does the same from Python against `localhost:8000`.

---

## 7. Quick start

**Prerequisites:** Python 3.12 (the pinned PyTorch build targets Python 3.12 and earlier).

```bash
git clone https://github.com/animshamura/Federated-Edge-Console.git
cd Federated-Edge-Console

python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/train_federated.py       # trains and writes optimized_mixer_tcn.pt
uvicorn server:app --app-dir src --reload
```

Open <http://127.0.0.1:8000>. Interactive API docs are at <http://127.0.0.1:8000/docs>.

> **Why `--app-dir src`?** The modules use flat imports (`from event_bus import ...`), so `src/` must be on the import path. Start the server with the command above rather than `uvicorn src.server:app`.

> **macOS:** `requirements.txt` pins the Linux and Windows CPU build of PyTorch (`torch==2.5.1+cpu`). On macOS, run `pip install torch numpy fastapi uvicorn pydantic` instead.

> **Windows:** if importing PyTorch fails with a `c10.dll` error, install the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) and reinstall `torch`.

---

## 8. Deploy to Render

The repository includes a Render Blueprint (`render.yaml`).

1. Push the repository to GitHub.
2. In Render, choose **New, then Blueprint**, select the repository and click **Apply**.
3. Wait for the build, then open the service URL.

What the Blueprint configures:

| Setting | Value |
| --- | --- |
| Runtime | Python, pinned with `PYTHON_VERSION=3.12.11` |
| Build command | `pip install -r requirements.txt && python src/train_federated.py` |
| Start command | `uvicorn server:app --app-dir src --host 0.0.0.0 --port $PORT` |
| Health check | `/health` |
| Plan | Free (512 MB RAM); switch to `starter` if the service runs out of memory |

**The model is trained during the build.** `*.pt` files are git-ignored, so each deploy trains a fresh model from synthetic data and the result differs slightly between deploys. To ship a fixed model instead, train locally, remove `*.pt` from `.gitignore`, commit `optimized_mixer_tcn.pt` with `git add -f`, and drop the training step from the build command.

If a manually created service builds with the wrong Python version, add `PYTHON_VERSION` = `3.12.11` under **Environment** in the Render dashboard.

---

## 9. Project structure

```text
.
├── README.md
├── render.yaml              # Render Blueprint
├── requirements.txt         # CPU-only PyTorch, FastAPI, uvicorn, numpy, pydantic
├── src/
│   ├── event_bus.py         # Async event bus and event types
│   ├── train_federated.py   # Model, loss, edge nodes, federation server, TorchScript export
│   ├── server.py            # FastAPI app: /, /health, /v1/predict
│   ├── test_client.py       # Minimal HTTP client for /v1/predict
│   └── static/
│       └── index.html       # Web console (single file, no build step)
├── tests/
│   ├── test_event_bus.py
│   └── test_train_federated.py
├── docs/screenshots/        # Images used in this README
├── bootstrap.sh / .bat      # Convenience setup scripts
└── run_tests.sh / .bat      # Test runners
```

---

## 10. Testing

```bash
python -m unittest discover -s tests -p "test_*.py"
```

or use `./run_tests.sh` (Linux and macOS) or `run_tests.bat` (Windows). The tests cover event-bus publish/subscribe, the prediction-request event, and aggregation plus global-model publication in the federation server. The HTTP layer in `server.py` is not covered by automated tests yet.

---

## 11. Privacy model and limitations

**What the project demonstrates.** Each edge node keeps its raw training data local. Only model weights leave the node, and the server only ever sees aggregated updates.

**What it does not provide.** Treat this as an architecture prototype, not a hardened privacy system.

- No differential privacy and no secure aggregation, so individual weight updates are visible to the server.
- Edge nodes run inside one Python process; there is no network transport between them and the server, so nothing is encrypted or authenticated.
- The inference API is public and unauthenticated. Add an API key or put it behind an authenticating proxy before exposing it widely.
- The data is synthetic and local training uses single-sample batches, so the model is a demonstration. Its predictions should not be treated as accurate.
- The drift response is a placeholder hook that logs; it does not recalibrate the model.
- The console's drift monitor is a client-side mirror of the server's rule, intended for display only.

---

## 12. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Deployment crash: Serialized tensor asset 'optimized_mixer_tcn.pt' missing` | Run `python src/train_federated.py` from the repository root before starting the server. On Render, check that the build command ran. |
| `ModuleNotFoundError: No module named 'event_bus'` | Start the server with `uvicorn server:app --app-dir src`. |
| Render build: `No matching distribution found for torch==2.5.1+cpu` | The build is using Python 3.14. Set `PYTHON_VERSION=3.12.11`. |
| `/v1/predict` returns `500` with a NaN/inf message | The trained model is invalid. Check the build log for `nan` values and redeploy. |
| Console shows "Waking up / offline" | The free instance is starting after a pause. Wait about a minute. |
| `400 Dimension mismatch` | The matrix must be exactly 100 rows of 64 numbers. |

---

## 13. Roadmap

- [x] Federated aggregation with an event-driven pipeline
- [x] TorchScript export and FastAPI inference service
- [x] Web console with drift monitoring
- [x] One-click deployment on Render
- [ ] Real networked edge clients with authenticated, encrypted transport
- [ ] Secure aggregation and differential privacy
- [ ] API-key authentication for the inference endpoint
- [ ] Automated drift response (recalibration or rollback)
- [ ] Tests for the HTTP layer and a CI workflow
- [ ] Dockerfile and a more realistic dataset

---

## 14. License

No license has been chosen for this project yet. Add a `LICENSE` file to the repository root and reference it here.