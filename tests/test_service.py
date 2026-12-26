import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from service import app as service
from service.train import data, passes, train


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    assert train(path)["accepted"]
    return path


@pytest.fixture
def client(folder, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(folder))
    with TestClient(service.app) as c:
        yield c


def test_gate_blocks_weak_models():
    good = {"roc_auc": 0.99, "recall": 0.97}
    assert passes(good)
    assert not passes({"roc_auc": 0.99, "recall": 0.80})
    assert not passes({"roc_auc": 0.975, "recall": 0.97}, current=good)


def test_prediction(client):
    X, y, _ = data()
    reply = client.post("/predict", json={"features": X[0].tolist()}).json()
    assert y[0] == 1 and reply["needs_review"] and reply["outside_training_range"] is not None


@pytest.mark.parametrize("features", [[1.0] * 29, ["a"] * 30, [-1.0] * 30])
def test_bad_input_is_rejected(client, features):
    assert client.post("/predict", json={"features": features}).status_code == 422


def test_drift_is_noticed_only_when_inputs_move(client):
    X, _, _ = data()
    rows = X[np.random.default_rng(0).permutation(len(X))]
    assert client.get("/drift").json()["status"] == "collecting"
    for row in rows[:400]:
        client.post("/predict", json={"features": row.tolist()})
    assert client.get("/drift").json()["status"] == "stable"
    for row in rows[:400]:
        client.post("/predict", json={"features": (row * 1.3).tolist()})
    assert client.get("/drift").json()["status"] == "drift"


def test_tampered_model_is_refused(folder, tmp_path):
    (tmp_path / "card.json").write_text(json.dumps(json.loads((folder / "card.json").read_text())))
    (tmp_path / "model.joblib").write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        service.load(tmp_path)
