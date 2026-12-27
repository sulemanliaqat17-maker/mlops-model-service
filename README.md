# MLOps Model Service

<img src="assets/banner.svg" alt="MLOps Model Service" width="100%">

[![checks](https://github.com/sulemanliaqat17-maker/mlops-model-service/actions/workflows/checks.yml/badge.svg)](https://github.com/sulemanliaqat17-maker/mlops-model-service/actions/workflows/checks.yml)

What happens around a model matters as much as the model. This project trains one, blocks it if it is not good enough, serves it through an API and warns when live data stops looking like the training data.

```mermaid
flowchart LR
  A[Train 3 models] --> B[Choose by cross-validation] --> C{Quality gate}
  C -- fail --> X[Keep the old model]
  C -- pass --> D[Save with a model card] --> E[API] --> F[Drift monitor]
```

**[Try it live](https://sulemanliaqat17-maker-mlops-model-service-demo-oaao5w.streamlit.app)**. If it is asleep, press the button and give it a minute to wake up.

## The model

It flags breast tumours that need review, using 30 measurements from the public Wisconsin dataset that ships with scikit-learn.

Results on 143 cases kept aside until the end:

| Measure | Result |
|---|---|
| ROC-AUC | 0.996 |
| Malignant cases caught | 53 of 53 |
| False alarms | 12 of 90 benign cases |

Missing a cancer is worse than a false alarm, so the cut-off is set to catch at least 98% of malignant cases. It is chosen from training data only. The simplest model, logistic regression, beat both tree-based ones.

## What keeps it safe

- **Quality gate.** A new model must reach a minimum ROC-AUC and recall, and must not be clearly worse than the current one.
- **Model card.** Every model is saved with its version, scores, cut-off and training ranges.
- **Tamper check.** The service refuses to start if the model file does not match its card.
- **Input checks.** Wrong, missing or negative values are rejected, and unusual ones are pointed out.
- **Drift monitor.** Compares the last 1,000 requests with the training data using the population stability index.

## Run it

```bash
pip install -r requirements.txt
python -m service.train
uvicorn service.app:app      # then open http://localhost:8000/docs
streamlit run demo.py        # interactive demo
pytest -q
```

Or with Docker:

```bash
docker build -t model-service . && docker run -p 8000:8000 model-service
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Probability, and whether the case needs review |
| `GET /drift` | Whether live inputs have moved |
| `GET /model` | The model card |
| `GET /health` | Status and version |

## Limits

- **Not a medical device.** This is a small, clean teaching dataset, and real clinical data is much harder.
- Catching 53 of 53 does not mean it never misses. With a sample this small, the true rate could be several points lower.
- Drift is kept in memory, so it resets when the service restarts. The API has no sign-in.

---

Built by [Muhammad Suleman](https://github.com/sulemanliaqat17-maker). [See more of my work](https://muhammad-suleman-ai.vercel.app).
