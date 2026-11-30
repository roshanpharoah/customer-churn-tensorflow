const form = document.getElementById("churn-form");
const predictButton = document.getElementById("predict-button");
const result = document.getElementById("result");
const resultEmpty = document.getElementById("result-empty");
const errorBox = document.getElementById("error");
const status = document.getElementById("api-status");
const statusText = document.getElementById("status-text");
const probabilityValue = document.getElementById("probability-value");
const resultLabel = document.getElementById("result-label");
const resultThreshold = document.getElementById("result-threshold");
const resultThresholdValue = document.getElementById("result-threshold-value");
const resultDecision = document.getElementById("result-decision");
const resultModel = document.getElementById("result-model");
const resultGuidance = document.getElementById("result-guidance");
const meterFill = document.getElementById("meter-fill");

const EXAMPLES = {
  high: {
    gender: "Female",
    SeniorCitizen: 0,
    Partner: "No",
    Dependents: "No",
    tenure: 2,
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: 70.7,
    TotalCharges: 151.65,
  },
  low: {
    gender: "Female",
    SeniorCitizen: 0,
    Partner: "Yes",
    Dependents: "Yes",
    tenure: 69,
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    TechSupport: "Yes",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    Contract: "Two year",
    PaperlessBilling: "No",
    PaymentMethod: "Credit card (automatic)",
    MonthlyCharges: 113.25,
    TotalCharges: 7895.15,
  },
};

function fillExample(name) {
  const example = EXAMPLES[name];
  if (!example) return;

  for (const [fieldName, value] of Object.entries(example)) {
    const field = form.elements.namedItem(fieldName);
    if (field) {
      field.value = String(value);
    }
  }

  clearResult();
  form.querySelector("select, input")?.focus({ preventScroll: true });
}

function clearResult() {
  result.hidden = true;
  errorBox.hidden = true;
  resultEmpty.hidden = false;
}

function readForm() {
  const data = new FormData(form);
  return {
    gender: data.get("gender"),
    SeniorCitizen: Number(data.get("SeniorCitizen")),
    Partner: data.get("Partner"),
    Dependents: data.get("Dependents"),
    tenure: Number(data.get("tenure")),
    PhoneService: data.get("PhoneService"),
    MultipleLines: data.get("MultipleLines"),
    InternetService: data.get("InternetService"),
    OnlineSecurity: data.get("OnlineSecurity"),
    OnlineBackup: data.get("OnlineBackup"),
    DeviceProtection: data.get("DeviceProtection"),
    TechSupport: data.get("TechSupport"),
    StreamingTV: data.get("StreamingTV"),
    StreamingMovies: data.get("StreamingMovies"),
    Contract: data.get("Contract"),
    PaperlessBilling: data.get("PaperlessBilling"),
    PaymentMethod: data.get("PaymentMethod"),
    MonthlyCharges: Number(data.get("MonthlyCharges")),
    TotalCharges:
      data.get("TotalCharges") === "" ? null : Number(data.get("TotalCharges")),
  };
}

function formatApiError(body) {
  if (Array.isArray(body?.detail)) {
    return body.detail
      .map((item) => `${(item.loc || []).join(".")}: ${item.msg}`)
      .join("; ");
  }
  return body?.detail || "Prediction failed. Check the values and try again.";
}

function showError(message) {
  result.hidden = true;
  resultEmpty.hidden = true;
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function setLoading(isLoading) {
  predictButton.disabled = isLoading;
  predictButton.textContent = isLoading ? "Scoring…" : "Predict churn risk";
  predictButton.setAttribute("aria-busy", String(isLoading));
}

function renderResult(body) {
  const prediction = body.predictions[0];
  const probability = Number(prediction.churn_probability);
  const isRisk = Boolean(prediction.predicted_churn);
  const percent = `${(probability * 100).toFixed(1)}%`;
  const thresholdPercent = `${(Number(body.threshold) * 100).toFixed(1)}%`;

  errorBox.hidden = true;
  resultEmpty.hidden = true;
  result.hidden = false;

  probabilityValue.textContent = percent;
  resultLabel.textContent = isRisk ? "Churn risk" : "Likely retained";
  resultLabel.classList.toggle("is-risk", isRisk);
  resultThreshold.textContent = `Flagged at ≥ ${thresholdPercent}`;
  resultDecision.textContent = prediction.predicted_label;
  resultModel.textContent = body.model_variant;
  resultThresholdValue.textContent = thresholdPercent;
  resultGuidance.textContent = isRisk
    ? "Above the tuned threshold. Consider a retention review or a targeted offer."
    : "Below the tuned threshold. Lower priority for retention outreach.";

  meterFill.style.width = "0%";
  meterFill.classList.toggle("is-safe", !isRisk);
  requestAnimationFrame(() => {
    meterFill.style.width = `${Math.max(2, probability * 100)}%`;
  });

  result.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Health check failed");
    const health = await response.json();
    if (!health.model_loaded) {
      throw new Error("Model is not loaded");
    }
    const threshold = health.threshold == null ? "—" : `${(health.threshold * 100).toFixed(1)}%`;
    status.dataset.state = "ok";
    statusText.textContent = `Model online · ${health.model_variant} · threshold ${threshold}`;
  } catch {
    status.dataset.state = "error";
    statusText.textContent = "API unavailable";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;

  setLoading(true);
  errorBox.hidden = true;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm()),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(formatApiError(body));
    }
    renderResult(body);
  } catch (error) {
    showError(error.message || "Could not reach the prediction service.");
  } finally {
    setLoading(false);
  }
});

form.addEventListener("reset", () => {
  window.setTimeout(clearResult, 0);
});

document.getElementById("high-risk-example").addEventListener("click", () => {
  fillExample("high");
});

document.getElementById("low-risk-example").addEventListener("click", () => {
  fillExample("low");
});

loadHealth();
