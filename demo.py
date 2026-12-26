import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

from service.drift import ALERT, report
from service.registry import load
from service.train import data, train

st.set_page_config(page_title="MLOps Model Service", page_icon="🩺")


@st.cache_resource(show_spinner="Training three models and choosing one...")
def start():
    folder = Path(tempfile.mkdtemp())
    result = train(folder)
    model, card = load(folder)
    return result, model, card


result, model, card = start()
X, y, _ = data()
st.title("A model, and everything around it")
st.write("This trained itself when the page opened, passed a quality gate, and now checks its own inputs.")
st.info("A teaching demo on a public dataset. It is not a medical device.")
check, drift, about = st.tabs(["Check a case", "Watch for drift", "Model card"])

with check:
    case = st.slider("Case from the dataset", 1, len(X), 20)
    factor = st.slider("Make every measurement larger or smaller", 0.5, 2.0, 1.0, 0.05)
    row = X[case - 1] * factor
    p = float(model.predict_proba([row])[0, 1])
    st.metric("Estimated chance of being malignant", f"{p:.1%}")
    if p >= card["threshold"]:
        st.error(f"Needs review. The cut-off is {card['threshold']:.0%}, set low because missing a cancer is worse than a false alarm.")
    else:
        st.success("No review needed.")
    outside = [n.replace("_", " ") for n, v, (low, high) in zip(card["features"], row, card["ranges"]) if not low <= v <= high]
    if outside:
        st.warning(f"{len(outside)} measurements are outside anything seen in training, so be careful with this result: {', '.join(outside[:4])}")
    if factor == 1:
        st.caption(f"Real answer: {'malignant' if y[case - 1] else 'benign'}. The model may have seen this case in training.")

with drift:
    st.write("Imagine a scanner that slowly goes out of calibration. Move the slider and see when the monitor notices.")
    shift = st.slider("Calibration error", 0, 40, 0, format="%d%%")
    rows = X[np.random.default_rng(0).permutation(len(X))[:400]] * (1 + shift / 100)
    state = report(rows, card)
    if state["status"] == "stable":
        st.success("Stable. Live data still looks like the training data.")
    else:
        st.error(f"Drift found in {len(state['moved'])} of 30 measurements.")
        st.bar_chart({n.replace("_", " "): s for n, s in sorted(state["moved"].items(), key=lambda t: -t[1])[:8]},
                     horizontal=True, color="#ffb270", y_label="Stability index")
    st.caption(f"An alert is raised at {ALERT}.")

with about:
    m = result["metrics"]
    a, b, c = st.columns(3)
    a.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    b.metric("Malignant cases missed", m["missed_malignant"])
    c.metric("False alarms", m["false_alarms"])
    st.write(f"Scored on {m['test_cases']} cases kept aside until the end.")
    st.json({k: card[k] for k in ("model", "version", "trained_at", "threshold", "cross_validation_roc_auc")})

st.caption("Built by Muhammad Suleman. [Code and results](https://github.com/sulemanliaqat17-maker/mlops-model-service)")
