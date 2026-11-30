# Resume bullet — verified against the held-out test set

## Do not use the original claim

> ~~Built Customer Churn Model | TensorFlow, Git/GitHub, 91% accuracy.~~

The held-out test accuracy is **75.78%**, not 91%. The 91% claim is not supported
by `reports/metrics.json` and must be removed from the resume.

## Verified replacement

> Built Customer Churn Model | TensorFlow, Git/GitHub, 0.84 ROC-AUC and 0.61
> churn-class F1 (75.8% accuracy) on a 1,057-customer held-out test set.

Shorter variant:

> Built Customer Churn Model | TensorFlow, FastAPI, Git/GitHub, 0.84 ROC-AUC,
> 0.61 churn F1.

## Why these numbers

From `reports/metrics.json` (test set, n=1,057):

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.8403 |
| Churn precision | 0.5314 |
| Churn recall | 0.7250 |
| Churn F1 | 0.6133 |
| Accuracy (tuned threshold 0.575) | 0.7578 |
| Accuracy (default threshold 0.50) | 0.7285 |

The project target was 0.85 accuracy with a stretch goal of 0.91. The real
accuracy is 0.7578, so the resume reports the real value and leads with ROC-AUC
and churn F1, which are the appropriate metrics for a 26.5%-positive target.
