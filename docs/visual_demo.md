# Visual demo

This repository includes a **self-contained visual demo**. It does not require a separate
frontend package, Node.js, a CDN, an API key, or an internet connection after dependencies
and model artifacts are present.

## Live local app

One command starts FastAPI, opens your browser, and stops the server when you press
<kbd>Ctrl</kbd>+<kbd>C</kbd>:

```bash
make demo
# or, without make:
python scripts/run_demo.py
```

If `models/churn_model.keras` or `models/preprocessor.joblib` is missing, the script
trains first when `data/raw/telco_churn.csv` exists. If the dataset is missing, it prints
exactly what to download. See [`data/README.md`](../data/README.md).

Default URL: <http://127.0.0.1:8000/>

- **Web UI:** `GET /`
- **Swagger API docs:** `GET /docs`
- **Health:** `GET /health`
- **Predict:** `POST /predict`

## Animated visual demo in this repo

![Churn Risk Console visual demo](../reports/figures/frontend_demo.gif)

The GIF is generated from the real app. It shows a high-risk example, prediction, result,
and retention ideas. A static screenshot is also available:
[`reports/figures/frontend.png`](../reports/figures/frontend.png).

## Three-step operation

1. **Start with an example.** Click `High-risk example` or `Low-risk example`, then edit any field.
2. **Review and predict.** Required fields are marked. Hints explain units and valid values. Press
   `Ctrl+Enter` or click `Predict churn risk`.
3. **Read and act.** Review probability vs. threshold, plain English, retention ideas, and copy/download JSON.

## Self-explanatory UI features

- All **19 model inputs** are visible.
- Field-level hints and required markers.
- High-risk and low-risk examples.
- Live form validation and clear API errors.
- `Churn` vs. `No Churn`, probability, threshold, margin, model variant.
- Probability meter with threshold marker.
- Plain-English explanation that avoids claiming causality.
- Rule-based retention suggestions, clearly marked as heuristics.
- Copy result JSON, download result JSON, copy `curl` request.
- `Ctrl+Enter` to predict and `Esc` to clear the result.
- Dark mode.
- Mobile-responsive layout and reduced-motion support.
- Swagger UI remains available at `/docs`.

## Docker live app

```bash
python -m src.train
docker compose up --build
```

Open <http://localhost:8000/>. The Docker image includes the static UI and trained artifacts;
no separate frontend container is needed. Docker was not run in the local verification
environment because Docker is not installed; CI verifies lint and tests.
