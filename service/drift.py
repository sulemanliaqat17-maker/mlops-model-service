"""Population stability index: how far live inputs have moved from the training data."""
import numpy as np

ALERT = 0.25  # a common rule of thumb; below 0.1 is usually called stable
MINIMUM = 100


def psi(values, edges):
    share = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1) / len(values)
    share, expected = np.clip(share, 1e-3, None), 1 / (len(edges) + 1)
    return float(np.sum((share - expected) * np.log(share / expected)))


def report(rows, card):
    if len(rows) < MINIMUM:
        return {"status": "collecting", "seen": len(rows), "needed": MINIMUM}
    rows = np.asarray(rows)
    scores = {name: round(psi(rows[:, i], card["bins"][i]), 3) for i, name in enumerate(card["features"])}
    moved = {n: s for n, s in scores.items() if s >= ALERT}
    return {"status": "drift" if moved else "stable", "seen": len(rows), "moved": moved}
