import asyncio
import math
import os
try:
    import torch
except Exception as e:
    raise RuntimeError(
        "Failed to import torch in server.py. On Windows, this typically means the Visual C++ Redistributable is missing or the installed Python version is not supported by the available PyTorch wheel. "
        "Use Python 3.11/3.12 on Windows, install the x64 Visual C++ Redistributable, and then reinstall torch. "
        f"Original error: {e}"
    ) from e
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from event_bus import EventBus, Event, PredictionRequest

app = FastAPI(title="Distributed Federated Edge Inference Gateway")
MODEL_PATH = "optimized_mixer_tcn.pt"
INDEX_HTML = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def console():
    """Web console for trying the model in a browser."""
    if not INDEX_HTML.is_file():
        return RedirectResponse("/docs")
    return FileResponse(INDEX_HTML)


if not INDEX_HTML.is_file():
    print(f"WARNING: web console file not found at {INDEX_HTML}; '/' will redirect to /docs. "
          "Make sure src/static/index.html is committed to the repo.")


@app.get("/health")
async def health():
    return {"status": "ok"}

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Deployment crash: Serialized tensor asset '{MODEL_PATH}' missing. Run pipeline first.")

inference_engine = torch.jit.load(MODEL_PATH, map_location=torch.device('cpu'))
inference_engine.eval()

bus = EventBus()

class TensorInferencePayload(BaseModel):
    matrix: list 

async def handle_prediction_request(event: PredictionRequest) -> None:
    try:
        with torch.no_grad():
            prediction = inference_engine(event.input_tensor.unsqueeze(0))
        event.response_future.set_result(float(prediction.item()))
    except Exception as exc:
        event.response_future.set_exception(exc)

bus.subscribe(PredictionRequest, handle_prediction_request)

@app.post("/v1/predict")
async def process_forward_pass(payload: TensorInferencePayload):
    try:
        input_tensor = torch.tensor(payload.matrix, dtype=torch.float32)
        if input_tensor.shape != torch.Size([100, 64]):
            raise HTTPException(
                status_code=400,
                detail=f"Dimension mismatch. Expected matrix shape [100, 64], got {list(input_tensor.shape)}"
            )

        response_future = asyncio.get_event_loop().create_future()
        await bus.publish(PredictionRequest(input_tensor=input_tensor, response_future=response_future))
        prediction = await response_future
        if not math.isfinite(prediction):
            raise HTTPException(status_code=500, detail="Model returned NaN/inf. Retrain the model (see build logs).")
        return {"prediction": prediction}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph Processing Fault: {str(e)}")