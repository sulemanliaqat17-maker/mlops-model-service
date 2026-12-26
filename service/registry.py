"""Loads a saved model, and refuses one that has been changed since it was trained."""
import hashlib
import json

import joblib


def load(folder):
    card = json.loads((folder / "card.json").read_text())
    raw = (folder / "model.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != card["sha256"]:
        raise RuntimeError("model file does not match its card")
    return joblib.load(folder / "model.joblib"), card
