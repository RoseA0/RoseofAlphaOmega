"""
Anomaly Detection + Local LLM Explanation Service

A FastAPI app that:
  1. Ingests numeric time-series metrics.
  2. Detects anomalies with PyOD (IsolationForest by default).
  3. Asks a local LLM (via Ollama) to explain the flagged points in plain language.

Run:
  uvicorn main:app --reload

Open:
  http://127.0.0.1:8000/        ← minimal dashboard
  http://127.0.0.1:8000/docs    ← Swagger UI
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logger = logging.getLogger("anomaly")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# ── Config ─────────────────────────────────────────────────────────────────────
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
API_KEY = os.environ.get("API_KEY")  # if unset, auth is disabled
MODEL_PATH = os.environ.get("MODEL_PATH", "model.joblib")
MIN_POINTS = 10
MAX_LLM_WINDOW = 500


# ── Schemas ────────────────────────────────────────────────────────────────────
class Point(BaseModel):
    timestamp: str
    value: float


class DetectRequest(BaseModel):
    points: list[Point]
    contamination: float = Field(0.05, gt=0, lt=0.5)


class AnalyzeRequest(DetectRequest):
    context: Optional[str] = None


class ScoredPoint(Point):
    is_anomaly: bool
    score: float


class DetectResponse(BaseModel):
    points: list[ScoredPoint]
    anomaly_count: int
    detector: str
    contamination: float


class Anomaly(BaseModel):
    index: int
    timestamp: str
    value: float
    score: float
    explanation: Optional[str] = None


class AnalyzeResponse(BaseModel):
    anomalies: list[Anomaly]
    summary: Optional[str]
    detector: str
    model: str
    warning: Optional[str]


class IngestResponse(BaseModel):
    series_id: str
    appended: int
    total: int


class LastDetection(BaseModel):
    ran_at: str
    anomaly_count: int


class SeriesResponse(BaseModel):
    series_id: str
    points: list[Point]
    last_detection: Optional[LastDetection]


class TrainResponse(BaseModel):
    detector: str
    trained_on: int
    saved_to: str
    model_loaded: bool


# ── Detector ──────────────────────────────────────────────────────────────────
class Detector(Protocol):
    name: str

    def fit(self, values: list[float], contamination: float) -> None: ...
    def predict(self, values: list[float], contamination: float) -> tuple[np.ndarray, np.ndarray]: ...
    def save(self, path: str) -> None: ...
    def load(self, path: str) -> bool: ...
    @property
    def fitted(self) -> bool: ...


class IForestDetector:
    name = "IForest"

    def __init__(self) -> None:
        self._model = None

    @property
    def fitted(self) -> bool:
        return self._model is not None

    def fit(self, values: list[float], contamination: float) -> None:
        from pyod.models.iforest import IForest

        X = np.asarray(values, dtype=float).reshape(-1, 1)
        model = IForest(contamination=contamination, random_state=42)
        model.fit(X)
        self._model = model

    def predict(self, values: list[float], contamination: float) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(values, dtype=float).reshape(-1, 1)
        if self._model is None:
            self.fit(values, contamination)
            return self._model.labels_, self._model.decision_scores_  # type: ignore[union-attr]
        labels = self._model.predict(X)
        scores = self._model.decision_function(X)
        return labels, scores

    def save(self, path: str) -> None:
        import joblib

        if self._model is None:
            raise RuntimeError("Detector is not fitted")
        joblib.dump(self._model, path)

    def load(self, path: str) -> bool:
        import joblib

        if not Path(path).exists():
            return False
        self._model = joblib.load(path)
        return True


# ── Store ─────────────────────────────────────────────────────────────────────
@dataclass
class SeriesRecord:
    points: list[Point] = field(default_factory=list)
    last_detection: Optional[LastDetection] = None


class Store(Protocol):
    def get_series(self, series_id: str) -> Optional[SeriesRecord]: ...
    def put_series(self, series_id: str, record: SeriesRecord) -> None: ...
    def append_points(self, series_id: str, points: list[Point]) -> SeriesRecord: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._series: dict[str, SeriesRecord] = {}

    def get_series(self, series_id: str) -> Optional[SeriesRecord]:
        return self._series.get(series_id)

    def put_series(self, series_id: str, record: SeriesRecord) -> None:
        self._series[series_id] = record

    def append_points(self, series_id: str, points: list[Point]) -> SeriesRecord:
        rec = self._series.setdefault(series_id, SeriesRecord())
        rec.points.extend(points)
        return rec


# ── Explainer (Ollama) ────────────────────────────────────────────────────────
_OLLAMA_UNAVAILABLE = (
    f"Ollama not reachable at {OLLAMA_HOST}. "
    "Install from https://ollama.com, then run: "
    f"`ollama pull {OLLAMA_MODEL} && ollama serve`. Detection still ran."
)

SYSTEM_PROMPT = (
    "You are a time-series anomaly analyst. You receive a numeric series and the indices "
    "flagged as anomalies by a statistical detector. For each flagged index, write a short "
    "(1-3 sentence) explanation describing how the point differs from its neighbours and a "
    "plausible cause given the user's context. Also produce a one-sentence overall summary. "
    'Respond with STRICT JSON of shape: {"summary": str, "explanations": [{"index": int, "explanation": str}]}. '
    "Do not include any text outside the JSON."
)


def explain_anomalies(
    points: list[Point],
    flagged_indices: list[int],
    context: Optional[str],
) -> tuple[Optional[dict[int, str]], Optional[str], Optional[str]]:
    """Return (per_index_explanations, summary, warning)."""
    if not flagged_indices:
        return {}, "No anomalies detected.", None

    try:
        import ollama
    except ImportError:
        return None, None, "The `ollama` Python package is not installed. Run: pip install ollama"

    # Window the series if it's long, keeping the flagged indices in range.
    series = [{"i": i, "t": p.timestamp, "v": p.value} for i, p in enumerate(points)]
    if len(series) > MAX_LLM_WINDOW:
        keep = set()
        for idx in flagged_indices:
            lo = max(0, idx - MAX_LLM_WINDOW // 4)
            hi = min(len(series), idx + MAX_LLM_WINDOW // 4)
            keep.update(range(lo, hi))
        series = [series[i] for i in sorted(keep)]

    user_payload = {
        "context": context or "unspecified metric",
        "flagged_indices": flagged_indices,
        "series": series,
    }

    try:
        client = ollama.Client(host=OLLAMA_HOST)
        resp = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
            format="json",
            options={"temperature": 0.2},
        )
    except Exception as exc:  # connection refused, timeouts, missing model, etc.
        logger.warning("Ollama call failed: %s", exc)
        return None, None, _OLLAMA_UNAVAILABLE

    raw = resp.get("message", {}).get("content", "") if isinstance(resp, dict) else ""
    try:
        parsed = json.loads(raw)
        per_index = {
            int(e["index"]): str(e["explanation"])
            for e in parsed.get("explanations", [])
            if "index" in e and "explanation" in e
        }
        summary = parsed.get("summary")
        return per_index, summary, None
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse LLM JSON: %s", exc)
        return None, raw or None, "LLM response was not valid JSON; returning raw text as summary."


# ── Auth dependency ──────────────────────────────────────────────────────────
def require_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


# ── App + lifespan ───────────────────────────────────────────────────────────
detector: Detector = IForestDetector()
store: Store = InMemoryStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ollama_reachable = _ping_ollama()
    app.state.model_loaded = detector.load(MODEL_PATH)
    logger.info(
        "startup: ollama=%s model_loaded=%s model=%s",
        app.state.ollama_reachable,
        app.state.model_loaded,
        OLLAMA_MODEL,
    )
    yield


def _ping_ollama() -> bool:
    try:
        import ollama

        ollama.Client(host=OLLAMA_HOST, timeout=2.0).list()
        return True
    except Exception:
        return False


app = FastAPI(
    title="Anomaly Detection + Local LLM",
    version="1.0.0",
    lifespan=lifespan,
    dependencies=[Depends(require_api_key)],
)

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(_static_dir), html=True), name="ui")


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def index():
    idx = _static_dir / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return {"message": "Anomaly detection service. See /docs."}


@app.get("/health", tags=["meta"])
def health(request: Request) -> dict:
    # Re-check Ollama on each call so the UI reflects current state.
    reachable = _ping_ollama()
    request.app.state.ollama_reachable = reachable
    return {
        "status": "ok",
        "ollama": "reachable" if reachable else "unavailable",
        "model": OLLAMA_MODEL,
        "model_loaded": bool(getattr(request.app.state, "model_loaded", False)),
    }


def _run_detection(points: list[Point], contamination: float) -> tuple[np.ndarray, np.ndarray]:
    if len(points) < MIN_POINTS:
        raise HTTPException(
            status_code=400,
            detail=f"At least {MIN_POINTS} points are required; got {len(points)}.",
        )
    values = [p.value for p in points]
    return detector.predict(values, contamination)


@app.post("/detect", response_model=DetectResponse, tags=["detect"])
def detect(req: DetectRequest) -> DetectResponse:
    labels, scores = _run_detection(req.points, req.contamination)
    scored = [
        ScoredPoint(
            timestamp=p.timestamp,
            value=p.value,
            is_anomaly=bool(labels[i]),
            score=float(scores[i]),
        )
        for i, p in enumerate(req.points)
    ]
    return DetectResponse(
        points=scored,
        anomaly_count=int(sum(labels)),
        detector=detector.name,
        contamination=req.contamination,
    )


@app.post("/analyze", response_model=AnalyzeResponse, tags=["detect"])
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    labels, scores = _run_detection(req.points, req.contamination)
    flagged = [i for i, lbl in enumerate(labels) if lbl]
    per_index, summary, warning = explain_anomalies(req.points, flagged, req.context)

    anomalies = [
        Anomaly(
            index=i,
            timestamp=req.points[i].timestamp,
            value=req.points[i].value,
            score=float(scores[i]),
            explanation=(per_index or {}).get(i),
        )
        for i in flagged
    ]
    return AnalyzeResponse(
        anomalies=anomalies,
        summary=summary,
        detector=detector.name,
        model=OLLAMA_MODEL,
        warning=warning,
    )


@app.post("/series/{series_id}/ingest", response_model=IngestResponse, tags=["series"])
def ingest(series_id: str, req: DetectRequest) -> IngestResponse:
    rec = store.append_points(series_id, req.points)
    return IngestResponse(series_id=series_id, appended=len(req.points), total=len(rec.points))


@app.get("/series/{series_id}", response_model=SeriesResponse, tags=["series"])
def get_series(series_id: str) -> SeriesResponse:
    rec = store.get_series(series_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Series not found")
    return SeriesResponse(series_id=series_id, points=rec.points, last_detection=rec.last_detection)


@app.post("/train", response_model=TrainResponse, tags=["detect"])
def train(req: DetectRequest, request: Request) -> TrainResponse:
    if len(req.points) < MIN_POINTS:
        raise HTTPException(
            status_code=400,
            detail=f"At least {MIN_POINTS} points are required to train.",
        )
    values = [p.value for p in req.points]
    detector.fit(values, req.contamination)
    detector.save(MODEL_PATH)
    request.app.state.model_loaded = True
    return TrainResponse(
        detector=detector.name,
        trained_on=len(values),
        saved_to=MODEL_PATH,
        model_loaded=True,
    )


@app.get("/series/{series_id}/stream", tags=["series"])
def stream(series_id: str, contamination: float = 0.05) -> StreamingResponse:
    """SSE scaffold: emits one detection event for the stored series, then closes.

    Future expansion: keep the connection open and push events on each ingest.
    """
    rec = store.get_series(series_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Series not found")

    def gen():
        if len(rec.points) < MIN_POINTS:
            payload = {"series_id": series_id, "error": f"need >= {MIN_POINTS} points"}
        else:
            labels, scores = detector.predict([p.value for p in rec.points], contamination)
            flagged = [i for i, lbl in enumerate(labels) if lbl]
            rec.last_detection = LastDetection(
                ran_at=datetime.now(timezone.utc).isoformat(),
                anomaly_count=len(flagged),
            )
            payload = {
                "series_id": series_id,
                "anomaly_count": len(flagged),
                "anomalies": [
                    {
                        "index": i,
                        "timestamp": rec.points[i].timestamp,
                        "value": rec.points[i].value,
                        "score": float(scores[i]),
                    }
                    for i in flagged
                ],
            }
        yield f"event: detection\ndata: {json.dumps(payload)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
