"""Trains candidates, picks one by cross-validation, and saves it only if it passes the gate."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GATE = {"roc_auc": 0.97, "recall": 0.95}
TARGET_RECALL = 0.98


def data():
    bunch = load_breast_cancer()
    y = (bunch.target == 0).astype(int)  # 1 means malignant
    return bunch.data, y, [n.replace(" ", "_") for n in bunch.feature_names]


def candidates():
    return {"logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "random_forest": RandomForestClassifier(200, min_samples_leaf=2, random_state=0),
            "gradient_boosting": HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, random_state=0)}


def choose_threshold(y, probability):
    """Highest cut-off that still catches the target share of malignant cases."""
    cuts = np.sort(probability[y == 1])
    return float(cuts[int(np.floor((1 - TARGET_RECALL) * len(cuts)))])


def passes(metrics, current=None):
    if any(metrics[name] < floor for name, floor in GATE.items()):
        return False
    return current is None or metrics["roc_auc"] >= current["roc_auc"] - 0.005


def train(folder="model"):
    folder = Path(folder)
    X, y, names = data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    cv = {n: float(cross_val_score(m, X_train, y_train, cv=folds, scoring="roc_auc").mean())
          for n, m in candidates().items()}
    best = max(cv, key=cv.get)
    model = candidates()[best]
    # The cut-off comes from out-of-fold predictions, so the test set stays untouched.
    held_out = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_train, held_out)
    model.fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, p >= threshold).ravel())
    metrics = {"roc_auc": float(roc_auc_score(y_test, p)), "recall": tp / (tp + fn),
               "precision": tp / (tp + fp), "brier": float(brier_score_loss(y_test, p)),
               "missed_malignant": fn, "false_alarms": fp, "test_cases": len(y_test)}

    card = folder / "card.json"
    current = json.loads(card.read_text())["metrics"] if card.exists() else None
    accepted = passes(metrics, current)
    if accepted:
        folder.mkdir(exist_ok=True)
        joblib.dump(model, folder / "model.joblib")
        digest = hashlib.sha256((folder / "model.joblib").read_bytes()).hexdigest()
        card.write_text(json.dumps({
            "model": best, "version": digest[:12], "sha256": digest, "sklearn": sklearn.__version__,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "threshold": threshold,
            "cross_validation_roc_auc": cv, "metrics": metrics, "features": names,
            "ranges": [[float(a), float(b)] for a, b in zip(X_train.min(0), X_train.max(0))],
            "bins": [np.quantile(X_train[:, i], np.linspace(0, 1, 11)[1:-1]).tolist() for i in range(X.shape[1])],
        }, indent=2) + "\n")
    return {"model": best, "accepted": accepted, "cv": cv, "metrics": metrics, "threshold": threshold}


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
