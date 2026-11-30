# Customer Churn Prediction with TensorFlow

An end-to-end, leakage-safe churn classifier for the IBM Telco Customer Churn
dataset: scikit-learn preprocessing, a TensorFlow/Keras neural network,
validation-only threshold tuning, a FastAPI inference service with a
dependency-free web UI, Docker, and CI.

[![CI](https://github.com/roshanpharoah/customer-churn-tensorflow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/roshanpharoah/customer-churn-tensorflow/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Problem statement

Customer churn is expensive: replacing a lost customer usually costs more than
retaining one. This project estimates each customer's churn probability so a
retention team can prioritize outreach. The dataset is imbalanced (26.5% churn),
so the model is judged on **ROC-AUC and churn-class F1**, not accuracy alone.
A model that always predicts "no churn" would score 73.5% accuracy while
catching zero churners.

## Results at a glance

Held-out test set: **1,057 customers**, 280 churners (26.49% positive).
The test set was evaluated **once**, after model selection and threshold tuning
on the validation set.

| Metric | Default threshold 0.50 | Tuned threshold 0.575 | Project target | Status |
| --- | ---: | ---: | ---: | :---: |
| Accuracy | 0.7285 | **0.7578** | ≥ 0.85 | ❌ |
| Precision (churn) | 0.4922 | **0.5314** | — | — |
| Recall (churn) | **0.7893** | 0.7250 | — | — |
| F1 (churn) | 0.6063 | **0.6133** | ≥ 0.55 | ✅ |
| ROC-AUC | 0.8403 | **0.8403** | ≥ 0.80 | ✅ |

Confusion matrix at the tuned threshold: **TN 598, FP 179, FN 77, TP 203**.
At the default 0.50 threshold: TN 549, FP 228, FN 59, TP 221. The tuned threshold
trades some recall for precision and accuracy; the default threshold catches more
churners. The full report, including classification reports, is in
[`reports/metrics.json`](reports/metrics.json).

### About the 91% resume claim

The original resume draft claimed **91% accuracy**. The held-out test set does
**not** support that number: the real accuracy is **75.78%**. The claim was
removed and replaced with the verified metrics in
[`reports/resume_bullet.md`](reports/resume_bullet.md):

> Built Customer Churn Model | TensorFlow, Git/GitHub, 0.84 ROC-AUC and 0.61
> churn-class F1 (75.8% accuracy) on a 1,057-customer held-out test set.

Accuracy is below the 0.85 aim. ROC-AUC and churn F1 meet their targets. This is
the honest result for a class-weighted model on this dataset; it is not inflated
by test-set tuning, SMOTE leakage, or fabricated numbers.

## Dataset

The [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset is public and de-identified: **7,043 customers × 21 columns**, 26.54%
churn, and 11 blank `TotalCharges` values.

Raw data is **not committed**. Download it to `data/raw/telco_churn.csv`:

```bash
mkdir -p data/raw
curl -L \
  "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" \
  -o data/raw/telco_churn.csv
```

PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest `
  -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" `
  -OutFile "data/raw/telco_churn.csv"
```

See [`data/README.md`](data/README.md) for the schema, Kaggle link, and SHA-256
checksum. The loader (`src/data.py`) expects the file at that exact path and
never modifies the raw CSV.

## Architecture

```mermaid
flowchart LR
    A[Raw CSV<br/>data/raw/telco_churn.csv] --> B[src/data.py<br/>clean + stratified split]
    B --> C[Train 70%<br/>4,929 rows]
    B --> D[Validation 15%<br/>1,057 rows]
    B --> E[Test 15%<br/>1,057 rows]

    C --> F[Preprocessor fit<br/>median impute + scale + one-hot]
    F --> G[Keras MLP<br/>64 → 32 → 1]
    G --> H[Validation<br/>ROC-AUC + F1]
    H --> I[Best model + threshold<br/>0.575]

    I --> J[Test evaluation<br/>once]
    I --> K[FastAPI<br/>GET /health, POST /predict]
    K --> L[Docker + Uvicorn<br/>port 8000]
    K --> M[Web UI<br/>GET /]

    F -. fitted on train only .-> D
    F -. applied, never refit .-> E
```

**Leakage controls:** the scaler, imputer, and one-hot encoder are fitted on the
training split only. The validation split selects the architecture and decision
threshold. The test split is transformed with the persisted preprocessor and is
evaluated once by `src/evaluate.py`. The persisted split indices make the split
reproducible.

## Screenshots

### Exploratory data analysis

![Churn distribution](reports/figures/churn_distribution.png)

![Churn rate by categorical feature](reports/figures/categorical_churn_rates.png)

More EDA: [numeric distributions](reports/figures/numeric_distributions.png),
[correlation heatmap](reports/figures/correlation_heatmap.png),
[tenure bands](reports/figures/tenure_churn.png). The executed notebook is
[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

### Test-set performance

![ROC curve](reports/figures/roc_curve.png)

![Confusion matrix](reports/figures/confusion_matrix.png)

Also: [training curves](reports/figures/training_curves.png),
[threshold analysis](reports/figures/threshold_analysis.png),
[precision-recall curve](reports/figures/precision_recall_curve.png).

### Web UI

![Churn Risk Console](reports/figures/frontend.png)

`GET /` serves a responsive, dependency-free HTML/CSS/JS form with all 19 model
inputs, high- and low-risk example profiles, a live `/health` status badge, and a
result panel showing the churn probability, thresholded decision, model variant,
and decision threshold. It calls the same `POST /predict` endpoint documented
below; there is no separate frontend service, build step, or CDN dependency.

### Visual demo

![Animated Churn Risk Console demo](reports/figures/frontend_demo.gif)

The animated demo above is generated from the real app. Run it live with one command:

```bash
make demo
# or: python scripts/run_demo.py
```

`make demo` checks for trained artifacts, trains first if `data/raw/telco_churn.csv`
exists, starts FastAPI on `http://127.0.0.1:8000/`, opens your browser, and stops on
<kbd>Ctrl</kbd>+<kbd>C</kbd>. See [`docs/visual_demo.md`](docs/visual_demo.md).

The UI is self-explanatory: three-step quick start, field-level hints, required markers,
examples, live validation, plain-English results, threshold margin, rule-based retention
ideas, copy/download JSON, copy `curl`, keyboard shortcuts (`Ctrl+Enter`, `Esc`), dark
mode, mobile layout, and reduced-motion support.

### API documentation

<img src="reports/figures/api_docs.png" alt="FastAPI Swagger UI showing a live /predict request and response" width="1000">

## Model

| Item | Value |
| --- | --- |
| Selected variant | `regularized` (best validation ROC-AUC, then F1) |
| Architecture | Dense 64 → ReLU → BatchNorm → Dropout 0.35; Dense 32 → ReLU → Dropout 0.25; Dense 1 → Sigmoid |
| Inputs | 19 raw features → 45 encoded features |
| Loss / optimizer | Binary cross-entropy / Adam (5e-4) |
| Imbalance handling | Balanced class weights (No churn 0.681, Churn 1.884) |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |
| Decision threshold | 0.575, tuned for F1 on validation only |
| Training | 30 epochs run, best epoch 20, fixed seed 42 |
| Artifacts | `models/churn_model.keras`, `models/preprocessor.joblib`, `models/model_metadata.json` (gitignored) |

The full model card — intended use, metrics, limitations, and ethical
considerations — is in [`reports/model_card.md`](reports/model_card.md).

## Quickstart

Requirements: Python 3.11+ (CI uses 3.11; the model was also verified on 3.13),
plus the dataset download above. TensorFlow is CPU-only by default.

```bash
git clone https://github.com/roshanpharoah/customer-churn-tensorflow.git
cd customer-churn-tensorflow

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Download data/raw/telco_churn.csv (see Dataset above), then:
python -m src.train       # 3 variants; writes models/ (about 30 seconds on CPU)
python -m src.evaluate    # evaluates the held-out test set once
python -m pytest -q       # 25 tests, no dataset required
python -m ruff check .    # lint
```

If `make` is available, the same workflow is:

```bash
make install
make train
make evaluate
make test
make lint
make demo
```

`make train` writes model artifacts that are intentionally gitignored. To
regenerate everything from scratch, delete `models/` and run `make train` again;
the fixed seed and persisted split reproduce the pipeline.

### EDA notebook

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
# or: make eda
```

Figures are written to `reports/figures/`.

### Run the API locally

```bash
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
# or: make api
```

- Web UI: <http://localhost:8000/>
- Swagger UI: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>
- Prediction: `POST http://localhost:8000/predict`

The service loads the model and preprocessor during FastAPI startup (lifespan)
and returns `503` if they are unavailable. Paths can be overridden with
`MODEL_PATH`, `PREPROCESSOR_PATH`, and `METADATA_PATH`. The web UI is served by
the same process from `src/api/static/`; no Node.js or separate web server is
required.

### Example curl request

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.7,
    "TotalCharges": 151.65
  }' | python -m json.tool
```

Real response:

```json
{
  "predictions": [
    {
      "churn_probability": 0.8772832751274109,
      "predicted_label": "Churn",
      "predicted_churn": true
    }
  ],
  "count": 1,
  "threshold": 0.575,
  "model_variant": "regularized"
}
```

Send a list to score a batch:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @records.json
```

PowerShell:

```powershell
$body = Get-Content records.json -Raw
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType "application/json" -Body $body
```

## Docker

Train first so `models/` contains the artifacts; the Dockerfile copies only the
model, preprocessor, and metadata (not the raw data or notebooks).

```bash
python -m src.train
docker compose up --build
```

Then:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/docs
```

Open <http://localhost:8000/> for the web UI. The image includes the static
frontend files; no additional container is needed.

The image is based on `python:3.11-slim`, runs as a non-root user, exposes port
8000, and defines a `HEALTHCHECK` that calls `/health`. `docker compose` adds a
healthcheck and restart policy. If the artifacts are missing, the build fails
with a clear `COPY` error; run `make train` first.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull
request to `main`:

1. Install pinned dependencies on Python 3.11.
2. Run `python -m ruff check .`.
3. Run `python -m pytest -q` (25 tests).

Tests are self-contained: they use synthetic data and a tiny Keras model for API
tests, so CI does not need the raw dataset or trained artifacts. A separate
end-to-end test against the real artifacts runs automatically when
`make train` has been executed locally and is skipped in CI.

## Project structure

```text
customer-churn-tensorflow/
├── .github/workflows/ci.yml
├── data/
│   ├── README.md                 # download link, schema, checksum
│   └── raw/                      # gitignored; telco_churn.csv
├── models/                       # gitignored; regenerated by `make train`
├── notebooks/
│   └── 01_eda.ipynb              # executed EDA with figures
├── reports/
│   ├── figures/                  # EDA, ROC, confusion, frontend screenshot + demo, API docs
│   ├── metrics.json              # computed test metrics
│   ├── model_card.md
│   └── resume_bullet.md          # verified resume wording (91% removed)
├── src/
│   ├── data.py                   # loading, cleaning, stratified split
│   ├── preprocessing.py          # imputer + scaler + one-hot, class weights
│   ├── model.py                  # Keras model, callbacks, metrics, threshold
│   ├── train.py                  # 3 variants, validation-only selection
│   ├── evaluate.py               # single held-out test evaluation
│   └── api/
│       ├── main.py               # FastAPI app, lifespan, /health, /predict
│       ├── schemas.py            # Pydantic request/response models
│       └── static/               # dependency-free web UI at GET /
│           ├── index.html
│           ├── styles.css
│           ├── app.js
│           └── favicon.svg
├── docs/
│   └── visual_demo.md              # live local demo + visual tour
├── scripts/
│   └── run_demo.py                 # one-command live visual demo
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── Makefile
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducibility and leakage guarantees

- Fixed seed **42** for Python, NumPy, and TensorFlow; op determinism enabled
  where supported.
- Stratified **70/15/15** split; indices persisted to
  `models/split_indices.json`.
- Preprocessor fitted **only on training data**, then serialized with joblib.
- Model selection and threshold tuning use **validation only**.
- Test set evaluated **once** by `src/evaluate.py`; every number in the README
  and model card is read from `reports/metrics.json`.
- No raw data, secrets, virtual environments, or model artifacts are committed.

## Limitations and future work

**Limitations**

- Accuracy is 75.8%, below the 0.85 aim; precision at the tuned threshold is 0.53,
  so many flagged customers will not churn.
- Predicted probabilities are not calibrated; class weighting can distort them.
- One random split, no temporal validation, and a single public dataset.
- Observational features support association, not causal claims about retention.
- No SHAP/reason codes, fairness audit, or drift monitoring yet.
- Only three architecture variants were compared; no gradient-boosted-tree
  benchmark.

**Future work**

- Add Platt/isotonic calibration and report Brier score.
- Benchmark XGBoost/LightGBM and a logistic baseline.
- Repeated stratified cross-validation and a time-based holdout.
- Cost-sensitive threshold selection (false-negative vs false-positive cost).
- SHAP explanations, subgroup fairness metrics, and a model monitoring plan.
- Add a `/batch` async endpoint and request-size limits for production traffic.

## License

Code is released under the [MIT License](LICENSE). The IBM Telco Customer Churn
dataset is subject to IBM/Kaggle terms; see [`data/README.md`](data/README.md).
