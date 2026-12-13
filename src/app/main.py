import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.schemas import PredictionRequest, PredictionResponse
from src.config import DEFAULT_CHECKPOINT, LEGACY_CHECKPOINT
from src.inference import TextDetectionModel

MODEL_NAME = os.getenv("MODEL_NAME")
default_checkpoint = DEFAULT_CHECKPOINT
if not default_checkpoint.is_file() and LEGACY_CHECKPOINT.is_file():
    default_checkpoint = LEGACY_CHECKPOINT
CHECKPOINT_PATH = os.getenv(
    "CHECKPOINT_PATH",
    os.getenv("MODEL_PATH", str(default_checkpoint)),
)
DEVICE = os.getenv("DEVICE")
MAX_LENGTH = os.getenv("MAX_LENGTH")
DROPOUT = os.getenv("DROPOUT")

app = FastAPI(
    title="Machine-Generated Text Detection API",
    description="Inference service for classifying text as human-written or machine-generated.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_model() -> TextDetectionModel:
    return TextDetectionModel(
        model_name=MODEL_NAME,
        checkpoint_path=CHECKPOINT_PATH,
        device=DEVICE,
        max_length=int(MAX_LENGTH) if MAX_LENGTH is not None else None,
        dropout=float(DROPOUT) if DROPOUT is not None else None,
    )


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def readiness_check() -> dict[str, str]:
    try:
        model = get_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ready",
        "model_name": model.model_name,
        "checkpoint_path": str(model.checkpoint_path),
        "device": str(model.device),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    prediction = get_model().predict(request.text)
    return PredictionResponse(
        label=prediction.label,
        probability_human=prediction.probability_human,
        probability_machine=prediction.probability_machine,
    )
