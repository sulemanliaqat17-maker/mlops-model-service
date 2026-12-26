import hashlib
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

from .drift import report

log = logging.getLogger("service")
state = {}


def load(folder):
    card = json.loads((folder / "card.json").read_text())
    raw = (folder / "model.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != card["sha256"]:
        raise RuntimeError("model file does not match its card")
    return joblib.load(folder / "model.joblib"), card


@asynccontextmanager
async def lifespan(_):
    state["model"], state["card"] = load(Path(os.environ.get("MODEL_DIR", "model")))
    state["recent"] = deque(maxlen=1000)
    yield


app = FastAPI(title="Tumour screening model", lifespan=lifespan)


class Case(BaseModel):
    features: list[FiniteFloat] = Field(min_length=30, max_length=30)


@app.get("/health")
def health():
    return {"status": "ok", "model": state["card"]["model"], "version": state["card"]["version"]}


@app.get("/model")
def model_card():
    return {k: state["card"][k] for k in ("model", "version", "trained_at", "threshold", "metrics", "features")}


@app.post("/predict")
def predict(case: Case):
    started, card = time.perf_counter(), state["card"]
    if min(case.features) < 0:
        raise HTTPException(422, "measurements cannot be negative")
    probability = float(state["model"].predict_proba(np.array([case.features]))[0, 1])
    state["recent"].append(case.features)
    outside = [n for n, v, (low, high) in zip(card["features"], case.features, card["ranges"]) if not low <= v <= high]
    log.info("predict version=%s ms=%.1f outside=%d", card["version"], 1000 * (time.perf_counter() - started), len(outside))
    return {"probability": round(probability, 4), "needs_review": probability >= card["threshold"],
            "outside_training_range": outside, "version": card["version"]}


@app.get("/drift")
def drift():
    return report(list(state["recent"]), state["card"])
