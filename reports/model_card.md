# Model Card — Customer Churn Classifier

| Field | Value |
| --- | --- |
| Model version | 1.0.0 |
| Date | 2026-12-01 |
| Owner | customer-churn-tensorflow contributors |
| Model type | Feed-forward binary classifier (TensorFlow/Keras) |
| Task | Predict probability that a telecom customer will churn |
| Dataset | IBM Telco Customer Churn (7,043 customers, 21 raw columns) |
| License | Code: MIT. Data: IBM/Kaggle terms. |

## 1. Intended use

**Primary use:** rank existing customers by churn risk so a retention team can
prioritize human review and proactive outreach. The output is a probability and
a thresholded label, not a causal explanation.

**Intended users:** data scientists and analysts evaluating the model; retention
operations teams using it with human oversight.

**Out of scope:**

- Automated adverse action (denying service, price increases, or collections)
  based solely on a prediction.
- Individual-level decisions without review and an appeals path.
- Customers outside the IBM Telco schema or a different telecom market.
- Causal claims about why a customer churns or whether an intervention works.
- Production use without monitoring, calibration, and a fairness review.

## 2. Dataset

- **Source:** IBM Telco Customer Churn, distributed on
  [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and
  mirrored by IBM. See `data/README.md` for download instructions and checksum.
- **Size:** 7,043 rows × 21 columns. `customerID` is dropped; 19 features remain.
- **Target:** `Churn` (Yes/No), encoded 1/0. Churn rate is **26.54%** (1,869 of
  7,043), so the data is imbalanced.
- **Data quality:** `TotalCharges` is stored as text with 11 blank values. It is
  converted to numeric (blanks → NaN) and median-imputed **inside the training
  pipeline**. The raw CSV is never modified.
- **Features:** 4 numeric (`SeniorCitizen`, `tenure`, `MonthlyCharges`,
  `TotalCharges`) and 15 categorical (demographics, services, contract, billing,
  payment). One-hot encoding produces **45 model inputs**.
- **Split:** stratified 70/15/15, fixed seed 42 → 4,929 train / 1,057 validation
  / 1,057 test. The test split was evaluated once.

The dataset is a single de-identified snapshot. It contains no observation
dates, so a temporal validation (train on older customers, test on newer ones)
was not possible. Results may not transfer to another period or market.

## 3. Model and training

- **Architecture (selected "regularized" variant):**
  - Dense 64 → ReLU → BatchNormalization → Dropout 0.35
  - Dense 32 → ReLU → Dropout 0.25
  - Dense 1 → Sigmoid
- **Regularization:** L2 (1e-4), dropout, early stopping on validation ROC-AUC,
  `ReduceLROnPlateau`, and best-checkpoint saving.
- **Optimizer/loss:** Adam (learning rate 5e-4), binary cross-entropy.
- **Class imbalance:** balanced class weights (`No churn` 0.681, `Churn` 1.884).
- **Training:** 100 epochs maximum, early stopping patience 10; 30 epochs run,
  best epoch 20.
- **Preprocessing:** median imputation + `StandardScaler` for numeric features;
  most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for
  categorical features. The transformer was fitted on the training split only
  and serialized to `models/preprocessor.joblib`.
- **Selection:** three variants were compared on validation ROC-AUC, then
  validation F1 at a tuned threshold. The test set was not used for selection.
- **Decision threshold:** 0.575, chosen by maximizing F1 on the validation split
  (sweep 0.05–0.95, step 0.005, ties toward 0.5).
- **Reproducibility:** fixed seed 42, pinned dependencies, persisted split
  indices and preprocessor. Run `make train && make evaluate`.

### Candidate comparison (validation only)

| Variant | Validation ROC-AUC | Validation F1 @ 0.5 | Validation F1 @ tuned |
| --- | ---: | ---: | ---: |
| baseline (64/32, dropout 0.30/0.20) | 0.8306 | 0.6180 | 0.6265 |
| wide (128/64, dropout 0.40/0.30) | 0.8275 | 0.5982 | 0.6252 |
| **regularized (64/32, dropout 0.35/0.25, L2)** | **0.8307** | **0.6163** | **0.6298** |

## 4. Evaluation

Held-out test set: **1,057 customers**, churn prevalence **26.49%** (280 churners).
All values below are computed by `src/evaluate.py` and stored in
`reports/metrics.json`.

| Metric | Default threshold 0.50 | Tuned threshold 0.575 |
| --- | ---: | ---: |
| Accuracy | 0.7285 | **0.7578** |
| Precision (churn) | 0.4922 | **0.5314** |
| Recall (churn) | **0.7893** | 0.7250 |
| F1 (churn) | 0.6063 | **0.6133** |
| ROC-AUC | 0.8403 | 0.8403 |
| Predicted positive rate | 42.48% | 36.14% |

### Confusion matrices

| Threshold | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| 0.50 | 549 | 228 | 59 | 221 |
| 0.575 | 598 | 179 | 77 | 203 |

- **ROC-AUC 0.8403** meets the project target of ≥ 0.80.
- **Churn-class F1 0.6133** meets the project target of ≥ 0.55.
- **Accuracy 0.7578** does **not** meet the project aim of 0.85. The original
  resume draft claimed 91% accuracy; that claim is **not supported** and was
  removed. Accuracy is also a misleading headline for an imbalanced target:
  always predicting "no churn" would score 73.5% while catching zero churners.
- At the tuned threshold, the model misses 77 of 280 churners (27.5%) and flags
  179 non-churners. The business cost of those errors depends on the retention
  offer and should drive the threshold in a real deployment.

### Figures

- `reports/figures/roc_curve.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/training_curves.png`
- `reports/figures/threshold_analysis.png`
- `reports/figures/precision_recall_curve.png`

## 5. Limitations

1. **Accuracy is modest (75.8%).** The model is useful for ranking and
   recall-oriented review, not for high-stakes automated decisions.
2. **Precision is 0.53 at the tuned threshold.** Roughly half of flagged
   customers do not churn, so outreach budgets must account for wasted contact.
3. **Class weighting can distort probability calibration.** The predicted
   probabilities are trained with balanced weights and are not guaranteed to be
   calibrated. A Platt/isotonic calibration layer on validation data is future
   work.
4. **Single random split.** No repeated cross-validation or temporal holdout was
   performed. Performance may vary on another sample.
5. **Observational data.** Feature associations (contract, fiber optic, support
   add-ons) are not causal. The model cannot estimate the effect of an
   intervention.
6. **Limited tuning.** Three architecture variants were compared; no exhaustive
   hyperparameter search or gradient-boosted-tree benchmark was run.
7. **No explainability layer.** SHAP values or per-customer reason codes are not
   provided, which limits adverse-action review.
8. **No drift monitoring.** A production deployment needs input drift,
   performance, and fairness monitoring with a retraining schedule.

## 6. Ethical considerations

- **Fairness:** `gender` and `SeniorCitizen` are model inputs. The dataset shows
  different churn rates by senior-citizen status (41.7% vs 23.6%), so predictions
  could produce disparate offers or targeting. A fairness audit (demographic
  parity, equal opportunity, calibration by group) is required before
  operational use. Gender is weak but retained for reproducibility; consider
  removing it and re-evaluating.
- **No punitive use:** a churn score must not be used to deny service, raise
  prices, or deprioritize support. It should guide supportive retention offers.
- **Human oversight:** retention agents should review high-risk accounts and
  have a path to override the model.
- **Privacy:** the IBM dataset is de-identified and public, but production data
  would be personal data. Apply data minimization, access control, retention
  limits, and GDPR/CCPA-compliant processes. Do not send raw customer records to
  third parties.
- **Transparency:** communicate that a model contributes to prioritization, and
  provide a mechanism for customers to ask why they received an offer.
- **Feedback loops:** if retention offers change customer behavior, future
  training data becomes confounded by the policy. Monitor and design experiments
  rather than treating observational retraining as causal evidence.

## 7. Reproduction and contact

```bash
python -m pip install -r requirements.txt
# download data/raw/telco_churn.csv (see data/README.md)
make train
make evaluate
make test
```

Artifacts are intentionally gitignored: `models/churn_model.keras`,
`models/preprocessor.joblib`, `models/model_metadata.json`, and
`models/split_indices.json` are regenerated by `make train`. Metrics and figures
in `reports/` are committed.

For questions or issues, open an issue in the repository.
