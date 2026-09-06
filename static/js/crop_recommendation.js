const form = document.getElementById("crop-form");
const resultsPanel = document.getElementById("results-panel");
const formErrors = document.getElementById("form-errors");
const sampleBtn = document.getElementById("sample-btn");
const queryBuilderBtn = document.getElementById("query-builder-btn");

let latestPrediction = null;

function showErrors(messages) {
  formErrors.textContent = messages.join(" ");
  formErrors.classList.remove("hidden");
}

function hideErrors() {
  formErrors.classList.add("hidden");
  formErrors.textContent = "";
}

function collectPayload() {
  const payload = {};
  form.querySelectorAll("[data-feature]").forEach((input) => {
    payload[input.dataset.feature] = Number(input.value);
  });
  return payload;
}

function renderResults(data) {
  latestPrediction = data;
  resultsPanel.classList.remove("hidden");

  document.getElementById("recommended-crop").textContent =
    data.recommended_crop.charAt(0).toUpperCase() + data.recommended_crop.slice(1);

  const confidencePct = (data.confidence * 100).toFixed(1);
  document.getElementById("confidence-value").textContent = `${confidencePct}%`;
  document.getElementById("suitability-value").textContent = `${data.suitability_score}%`;
  document.getElementById("model-name").textContent = data.model.name;

  const bar = document.getElementById("suitability-bar");
  bar.style.width = `${Math.min(data.suitability_score, 100)}%`;

  const topList = document.getElementById("top-list");
  topList.innerHTML = "";
  data.top_recommendations.forEach((item, index) => {
    const li = document.createElement("li");
    li.textContent = `${index + 1}. ${item.crop} — ${(item.confidence * 100).toFixed(1)}%`;
    topList.appendChild(li);
  });

  const explanationList = document.getElementById("explanation-list");
  explanationList.innerHTML = "";
  (data.explanation.important_factors || []).forEach((factor) => {
    const li = document.createElement("li");
    li.textContent = `${factor.label} → ${factor.influence} (value: ${factor.input_value})`;
    explanationList.appendChild(li);
  });

  document.getElementById("input-summary").textContent = JSON.stringify(data.input_features, null, 2);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideErrors();

  const payload = collectPayload();
  const button = document.getElementById("predict-btn");
  button.disabled = true;
  button.textContent = "Predicting...";

  try {
    const response = await fetch("/api/crop-recommendation/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      showErrors(result.errors || ["Prediction failed"]);
      return;
    }
    const prediction = {
      ...result.prediction,
      input_features: result.input_features,
      explanation: result.explanation,
      model: result.model,
      query_builder_payload: result.query_builder_payload,
      suitability_score: result.prediction.suitability_score,
      confidence: result.prediction.confidence,
      recommended_crop: result.prediction.recommended_crop,
      top_recommendations: result.prediction.top_recommendations,
    };
    renderResults(prediction);
  } catch (error) {
    showErrors([error.message]);
  } finally {
    button.disabled = false;
    button.textContent = "Predict Crop";
  }
});

sampleBtn.addEventListener("click", () => {
  Object.entries(window.AGRO_SAMPLE).forEach(([key, value]) => {
    const input = form.querySelector(`[data-feature="${key}"]`);
    if (input) input.value = value;
  });
});

queryBuilderBtn.addEventListener("click", () => {
  if (!latestPrediction) return;
  const payload = {
    ...latestPrediction.query_builder_payload,
    context_type: "crop_recommendation",
    recommended_crop: latestPrediction.recommended_crop,
    current_crop: null,
    disease_predictions: [],
    user_question: "Provide practical cultivation and nutrient management guidance.",
  };
  sessionStorage.setItem("agro_ml_payload", JSON.stringify(payload, null, 2));
  window.location.href = "/query-builder";
});
