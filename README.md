# Privacy Preserving ML System

A prototype repository implementing a privacy-aware federated learning and inference pipeline with an event-driven orchestration layer.

## Overview

This repository demonstrates a lightweight distributed machine learning system where:
- edge devices perform local model updates,
- a cloud federation server aggregates updates,
- drift detection triggers adaptive response,
- a TorchScript model is exported for production inference,
- a FastAPI endpoint handles prediction requests through the same event bus.

This architecture helps keep model training, aggregation, inference, and monitoring decoupled.

## Repository Structure

```
Privacy-preserving-ml-system/
├── README.md
├── bootstrap.sh
├── run_tests.bat
├── setup.py
├── src/
│   ├── __init__.py
│   ├── event_bus.py
│   ├── server.py
│   ├── test_client.py
│   └── train_federated.py
├── tests/
│   ├── test_event_bus.py
│   └── test_train_federated.py
└── venv/
```

### Key folders and files

- `src/` - source code for the system.
- `tests/` - unit tests for core components.
- `run_tests.bat` - Windows helper to execute the test suite.
- `bootstrap.sh` - shell helper for setup/initialization (placeholder).
- `setup.py` - legacy packaging helper and boilerplate.

## Component Breakdown

### `src/event_bus.py`

Implements a small async event bus using `asyncio`.

Events defined:
- `Event` - base type.
- `PredictionRequest` - inference request event for `server.py`.
- `LocalUpdateEvent` - edge node publishes after local training.
- `GlobalModelUpdated` - cloud server publishes after aggregation.
- `DriftDetected` - cloud server publishes when drift is detected.
- `ModelSerialized` - serializing the model triggers this event.

The bus supports:
- subscribing handlers to event classes,
- publishing events to all matching subscribers,
- awaiting async handlers.

### `src/train_federated.py`

Contains the federated training pipeline.

Main classes:
- `Chomp1d`, `TemporalMixerBlock`, `EndToEndPredictiveEngine` - custom network architecture.
- `CorrelationRegularizedLoss` - loss mixing log-cosh loss and correlation regularization.
- `EdgeNode` - simulates an isolated device with local data and training.
- `CloudFederationServer` - aggregates model updates, monitors drift, and publishes events.

Key functionality:
- local edge training using private synthetic time-series data,
- FedAvg-style aggregation of model weights,
- drift detection using rolling error statistics,
- TorchScript serialization of the final global model.

### `src/server.py`

Serves inference requests with FastAPI.

Features:
- loads `optimized_mixer_tcn.pt` from disk,
- validates input shape to `100 x 64`,
- routes requests through `EventBus` using `PredictionRequest`,
- returns prediction as JSON.

### `src/test_client.py`

A simple HTTP client verifying the endpoint:
- creates a random `100 x 64` matrix,
- posts to `/v1/predict`,
- prints the returned prediction.

## Event-Driven Architecture

The system follows event-driven design patterns:

- `EdgeNode` produces local updates that are emitted as events.
- `CloudFederationServer` listens for updates and publishes aggregated model events.
- `server.py` also listens for prediction events, promoting consistent handling.
- `DriftDetected` is emitted from drift logic to allow monitoring or automated adaptation.

This pattern enables loosely coupled modules and easier extension.

## Usage

### Prerequisites

- Python 3.11 or 3.12 on Windows (Python 3.14 is not guaranteed to be compatible with available Windows PyTorch wheels)
- Python 3.14 or newer on Linux/macOS
- `torch`, `numpy`, `fastapi`, `uvicorn`, `pydantic`

> Windows note: If you see an error loading `c10.dll`, install the Microsoft Visual C++ Redistributable x64 from:
> `https://aka.ms/vs/17/release/vc_redist.x64.exe`
>
> Then reactivate your virtual environment and reinstall `torch`.
>
> If you are on Windows and using Python 3.14, this repository is not currently supported by the default PyTorch CPU wheels. Use Python 3.11 or 3.12 instead.

If you do not have dependencies installed, create a virtual environment and install manually.

### Setup example

```powershell
cd c:\Users\Boss\Desktop\Privacy-preserving-ml-system
venv\Scripts\Activate.ps1
python -m pip install torch fastapi uvicorn pydantic
```

### Bootstrap scripts

- On Linux/macOS: `./bootstrap.sh`
- On Windows PowerShell / CMD: `bootstrap.bat`

The scripts will attempt to detect or install Python 3.11/3.12 on Windows and then install the required packages.

### Run federated training

```powershell
python src\train_federated.py
```

Expected behavior:
- prints initialization messages,
- runs multiple federated rounds,
- detects drift if present,
- saves `optimized_mixer_tcn.pt`.

### Run inference server

```powershell
uvicorn src.server:app --reload
```

Send requests to:

```
http://127.0.0.1:8000/v1/predict
```

Example JSON payload:

```json
{
  "matrix": [[0.1, 0.2, ..., 0.3], ..., [0.4, ..., 0.5]]
}
```

### Verify the endpoint

```powershell
python src\test_client.py
```

## Testing

Run the test suite with standard Python unittest:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

Or use the helper:

```powershell
run_tests.bat
```

Or on Linux/macOS:

```bash
./run_tests.sh
```

### Included tests

- `tests/test_event_bus.py` - validates event bus publish/subscribe and prediction request handling.
- `tests/test_train_federated.py` - verifies cloud aggregation and global model event publication.

## Source Layout

The repository is intentionally flattened under `src/` with no nested package directories. This keeps imports simple and the package layout easy to navigate.

## Caveats and Notes

- `optimized_mixer_tcn.pt` must exist before starting the FastAPI server.
- The inference endpoint expects exactly `100 x 64` input tensors.
- The current dataset is synthetic and intended for demo/prototype purposes.
- Drift detection is heuristic and uses a rolling mean over recent errors.

## Future enhancements

- add `requirements.txt` or `pyproject.toml` for dependency management.
- add CI pipeline for tests and linting.
- add coverage for `server.py` and drift-handling workflows.
- add Docker support for containerized deployment.
- add more realistic dataset and secure transport for federated updates.

## Contact

This README is generated as part of the repository restructure and documentation update. If you want to extend this system, focus first on dependency management and model input validation.