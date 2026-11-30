"use strict";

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
const resultExplanation = document.getElementById("result-explanation");
const resultMargin = document.getElementById("result-margin");
const meterFill = document.getElementById("meter-fill");
const meterThreshold = document.getElementById("meter-threshold");
const meterThresholdLabel = document.getElementById("meter-threshold-label");
const retentionList = document.getElementById("retention-list");
const actionFeedback = document.getElementById("action-feedback");
const formStatus = document.getElementById("form-status");
const themeToggle = document.getElementById("theme-toggle");
const resetFormButton = document.getElementById("reset-form");

let lastRequest = null;
let lastResult = null;
let currentThreshold = 0.5;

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
    if (field) field.value = String(value);
  }

  clearResult();
  updateFormStatus();
  form.querySelector("select, input")?.focus({ preventScroll: true });
}

function resetForm() {
  form.reset();
  clearResult();
  updateFormStatus();
}

function clearResult() {
  result.hidden = true;
  errorBox.hidden = true;
  resultEmpty.hidden = false;
  actionFeedback.textContent = "";
  lastRequest = null;
  lastResult = null;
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
    TotalCharges: data.get("TotalCharges") === "" ? null : Number(data.get("TotalCharges")),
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

function updateFormStatus() {
  const fields = [...form.elements].filter((element) => element.required);
  const invalid = fields.filter((element) => !element.checkValidity());

  for (const element of fields) {
    element.classList.toggle("invalid", !element.checkValidity());
  }

  if (invalid.length === 0) {
    formStatus.textContent = "Ready to predict. Review the hints, then press Predict.";
  } else {
    formStatus.textContent = `${invalid.length} required field${invalid.length === 1 ? "" : "s"} need attention.`;
  }
}

function retentionSuggestions(data) {
  const suggestions = [];

  if (data.Contract === "Month-to-month") {
    suggestions.push("Review a one- or two-year contract offer and explain the value clearly.");
  }
  if (data.InternetService !== "No" && data.OnlineSecurity === "No") {
    suggestions.push("Check whether online security is available and help the customer enable it.");
  }
  if (data.InternetService !== "No" && data.OnlineBackup === "No") {
    suggestions.push("Check whether online backup is available; it can reduce service disruption concerns.");
  }
  if (data.InternetService !== "No" && data.TechSupport === "No") {
    suggestions.push("Offer faster tech support or a simple help channel for setup and issues.");
  }
  if (data.PaperlessBilling === "Yes" && data.PaymentMethod === "Electronic check") {
    suggestions.push("Consider making payment automatic to reduce billing friction.");
  }
  if (data.tenure <= 6) {
    suggestions.push("Prioritize onboarding; new customers may not yet see the value.");
  }
  if (data.MonthlyCharges >= 80) {
    suggestions.push("Review value for money and whether the customer is using paid services.");
  }

  if (suggestions.length === 0) {
    suggestions.push("No obvious rule-based flag. Keep monitoring tenure, contract, support, and payment changes.");
  }

  return suggestions;
}

function renderRetentionSuggestions(data) {
  retentionList.replaceChildren(
    ...retentionSuggestions(data).map((suggestion) => {
      const item = document.createElement("li");
      item.textContent = suggestion;
      return item;
    })
  );
}

function renderResult(body, request) {
  const prediction = body.predictions[0];
  const probability = Number(prediction.churn_probability);
  const threshold = Number(body.threshold);
  const isRisk = Boolean(prediction.predicted_churn);
  const percent = `${(probability * 100).toFixed(1)}%`;
  const thresholdPercent = `${(threshold * 100).toFixed(1)}%`;
  const marginPoints = `${((probability - threshold) * 100).toFixed(1)} points`;

  currentThreshold = threshold;
  lastRequest = request;
  lastResult = body;

  errorBox.hidden = true;
  resultEmpty.hidden = true;
  result.hidden = false;

  probabilityValue.textContent = percent;
  resultLabel.textContent = isRisk ? "Churn risk" : "Likely retained";
  resultLabel.classList.toggle("is-risk", isRisk);
  resultThreshold.textContent = `Flagged at ≥ ${thresholdPercent}`;
  resultDecision.textContent = prediction.predicted_label;
  resultModel.textContent = body.model_variant || "unknown";
  resultThresholdValue.textContent = thresholdPercent;
  resultMargin.textContent = `${isRisk ? "+" : ""}${marginPoints}`;
  resultGuidance.textContent = isRisk
    ? "Above the tuned threshold. Consider a retention review or a targeted offer."
    : "Below the tuned threshold. Lower priority for retention outreach.";

  resultExplanation.textContent = isRisk
    ? `${percent} churn probability is above the ${thresholdPercent} threshold, so the model flags Churn. This does not mean churn will definitely happen; it means prioritize review.`
    : `${percent} churn probability is below the ${thresholdPercent} threshold, so the model flags No Churn. This does not guarantee retention; keep monitoring key changes.`;

  meterFill.style.width = "0%";
  meterFill.classList.toggle("is-safe", !isRisk);
  meterThreshold.style.left = `${Math.min(100, Math.max(0, threshold * 100))}%`;
  meterThresholdLabel.textContent = `threshold ${thresholdPercent}`;

  requestAnimationFrame(() => {
    meterFill.style.width = `${Math.max(2, probability * 100)}%`;
  });

  renderRetentionSuggestions(request);
  actionFeedback.textContent = "";
}

async function copyText(text, successMessage) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "absolute";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
    actionFeedback.textContent = successMessage;
  } catch {
    actionFeedback.textContent = "Could not copy automatically. Select the text and copy manually.";
  }
}

function downloadResult() {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "churn-prediction.json";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  actionFeedback.textContent = "Downloaded churn-prediction.json.";
}

function shellQuote(value) {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

function curlCommand() {
  if (!lastRequest) return "";
  const body = JSON.stringify(lastRequest, null, 2);
  return `curl -s -X POST http://localhost:8000/predict \\\n  -H "Content-Type: application/json" \\\n  --data ${shellQuote(body)}`;
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Health check failed");
    const health = await response.json();
    if (!health.model_loaded) throw new Error("Model is not loaded");

    currentThreshold = health.threshold ?? currentThreshold;
    const threshold = health.threshold == null ? "—" : `${(health.threshold * 100).toFixed(1)}%`;
    status.dataset.state = "ok";
    statusText.textContent = `Model online · ${health.model_variant} · threshold ${threshold}`;
  } catch {
    status.dataset.state = "error";
    statusText.textContent = "API unavailable";
  }
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const dark = theme === "dark";
  themeToggle.textContent = dark ? "Light mode" : "Dark mode";
  themeToggle.setAttribute("aria-pressed", String(dark));
  try {
    localStorage.setItem("churn-ui-theme", theme);
  } catch {
    // Theme still applies for this page view.
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  updateFormStatus();
  if (!form.reportValidity()) return;

  setLoading(true);
  errorBox.hidden = true;
  actionFeedback.textContent = "";

  const request = readForm();

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(formatApiError(body));
    renderResult(body, request);
  } catch (error) {
    showError(error.message || "Could not reach the prediction service.");
  } finally {
    setLoading(false);
  }
});

form.addEventListener("input", updateFormStatus);
form.addEventListener("change", updateFormStatus);
form.addEventListener("reset", () => window.setTimeout(() => {
  clearResult();
  updateFormStatus();
}, 0));

form.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") clearResult();
});

document.getElementById("high-risk-example").addEventListener("click", () => fillExample("high"));
document.getElementById("low-risk-example").addEventListener("click", () => fillExample("low"));
resetFormButton.addEventListener("click", resetForm);
document.getElementById("copy-result").addEventListener("click", () => {
  if (lastResult) copyText(JSON.stringify(lastResult, null, 2), "Copied result JSON.");
});
document.getElementById("download-result").addEventListener("click", downloadResult);
document.getElementById("copy-curl").addEventListener("click", () => {
  copyText(curlCommand(), "Copied curl request.");
});
themeToggle.addEventListener("click", () => {
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});

try {
  const savedTheme = localStorage.getItem("churn-ui-theme");
  if (savedTheme === "dark" || savedTheme === "light") setTheme(savedTheme);
} catch {
  // Keep light mode.
}

updateFormStatus();
loadHealth();
