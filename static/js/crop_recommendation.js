const form = document.getElementById("crop-form");
const resultsPanel = document.getElementById("results-panel");
const formErrors = document.getElementById("form-errors");
const sampleBtn = document.getElementById("sample-btn");
const queryBuilderBtn = document.getElementById("query-builder-btn");
const toggleAdvancedBtn = document.getElementById("crop-toggle-advanced");

let latestPrediction = null;

const FEATURE_RANGES = {
  N: { min: 0, max: 140, label: "Nitrogen", unit: "kg/ha" },
  P: { min: 5, max: 145, label: "Phosphorus", unit: "kg/ha" },
  K: { min: 5, max: 205, label: "Potassium", unit: "kg/ha" },
  ph: { min: 3.5, max: 10.0, label: "Soil pH", unit: "" },
  temperature: { min: 8, max: 44, label: "Temperature", unit: "°C" },
  humidity: { min: 14, max: 100, label: "Humidity", unit: "%" },
  rainfall: { min: 20, max: 300, label: "Rainfall", unit: "mm" },
  soil_moisture_pct: { min: 5, max: 40, label: "Soil Moisture", unit: "%" },
  organic_carbon_g_kg: { min: 3, max: 19, label: "Organic Carbon", unit: "g/kg" },
  electrical_conductivity_dS_m: { min: 0.05, max: 1.1, label: "Electrical Conductivity", unit: "dS/m" },
  soil_temperature_c: { min: 7, max: 44, label: "Soil Temp", unit: "°C" },
  temperature_min_c: { min: 2, max: 40, label: "Min Temp", unit: "°C" },
  temperature_max_c: { min: 12, max: 50, label: "Max Temp", unit: "°C" },
  wind_speed_m_s: { min: 0.3, max: 6.0, label: "Wind Speed", unit: "m/s" },
  solar_radiation_MJ_m2_day: { min: 9, max: 28, label: "Solar Radiation", unit: "MJ/m²" },
  vpd_kPa: { min: 0.01, max: 4.0, label: "VPD", unit: "kPa" },
  reference_et0_mm_day: { min: 2.5, max: 7.6, label: "Reference ET0", unit: "mm/day" },
  total_npk: { min: 17, max: 385, label: "Total NPK", unit: "kg/ha" },
  npk_balance_index: { min: 5, max: 130, label: "NPK Balance Index", unit: "" },
  soil_fertility_index: { min: 0.03, max: 0.67, label: "Soil Fertility Index", unit: "" }
};

function showErrors(messages) {
  formErrors.textContent = messages.join("; ");
  formErrors.classList.remove("hidden");
}

function hideErrors() {
  formErrors.classList.add("hidden");
  formErrors.textContent = "";
}

function recalculateNPK() {
  const nInput = form.querySelector('[data-feature="N"]');
  const pInput = form.querySelector('[data-feature="P"]');
  const kInput = form.querySelector('[data-feature="K"]');
  const totalInput = form.querySelector('[data-feature="total_npk"]');
  const balanceInput = form.querySelector('[data-feature="npk_balance_index"]');

  if (!nInput || !pInput || !kInput) return;

  const n = parseFloat(nInput.value);
  const p = parseFloat(pInput.value);
  const k = parseFloat(kInput.value);

  if (!isNaN(n) && !isNaN(p) && !isNaN(k)) {
    const total = Math.round((n + p + k) * 100) / 100;
    const balance = Math.round(((n + p + k) / 3) * 100) / 100;
    if (totalInput) {
      totalInput.value = total;
      validateField(totalInput);
    }
    if (balanceInput) {
      balanceInput.value = balance;
      validateField(balanceInput);
    }
  }
}

function validateField(input) {
  const feature = input.dataset.feature || input.name;
  const rule = FEATURE_RANGES[feature];
  const errSpan = document.getElementById(`err-${feature}`);
  const parentField = input.closest(".field") || input.parentElement;
  const valStr = input.value.trim();

  if (valStr === "") {
    if (input.required) {
      if (errSpan) {
        errSpan.textContent = `❌ ${rule ? rule.label : feature} is required`;
        errSpan.classList.remove("hidden");
      }
      if (parentField) parentField.classList.add("has-error");
      return false;
    }
    if (errSpan) {
      errSpan.textContent = "";
      errSpan.classList.add("hidden");
    }
    if (parentField) parentField.classList.remove("has-error");
    return true;
  }

  const val = parseFloat(valStr);
  if (isNaN(val)) {
    if (errSpan) {
      errSpan.textContent = "❌ Must be a valid number";
      errSpan.classList.remove("hidden");
    }
    if (parentField) parentField.classList.add("has-error");
    return false;
  }

  if (rule && (val < rule.min || val > rule.max)) {
    const unitStr = rule.unit ? ` ${rule.unit}` : "";
    if (errSpan) {
      errSpan.textContent = `❌ Must be between ${rule.min} and ${rule.max}${unitStr}`;
      errSpan.classList.remove("hidden");
    }
    if (parentField) parentField.classList.add("has-error");
    return false;
  }

  if (errSpan) {
    errSpan.textContent = "";
    errSpan.classList.add("hidden");
  }
  if (parentField) parentField.classList.remove("has-error");
  return true;
}

function validateAllFields() {
  let firstInvalid = null;
  let hasErrors = false;

  form.querySelectorAll("[data-feature]").forEach((input) => {
    const valid = validateField(input);
    if (!valid) {
      hasErrors = true;
      if (!firstInvalid) firstInvalid = input;
    }
  });

  if (hasErrors && firstInvalid) {
    // If the invalid input is inside the advanced accordion, open it
    const accordion = firstInvalid.closest(".accordion-card");
    if (accordion && !accordion.classList.contains("open")) {
      accordion.classList.add("open");
      const btn = accordion.querySelector(".accordion-header");
      if (btn) btn.setAttribute("aria-expanded", "true");
    }
    firstInvalid.scrollIntoView({ behavior: "smooth", block: "center" });
    firstInvalid.focus();
    showErrors(["Please correct the highlighted field values before submitting."]);
    return false;
  }
  return true;
}

function collectPayload() {
  const payload = {};
  form.querySelectorAll("[data-feature]").forEach((input) => {
    if (input.value !== "") {
      payload[input.dataset.feature] = Number(input.value);
    }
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

  const summaryEl = document.getElementById("input-summary");
  if (summaryEl) {
    summaryEl.textContent = JSON.stringify(data.input_features, null, 2);
  }

  resultsPanel.scrollIntoView({ behavior: "smooth" });
}

// Accordion Toggle
if (toggleAdvancedBtn) {
  toggleAdvancedBtn.addEventListener("click", () => {
    const card = toggleAdvancedBtn.closest(".accordion-card");
    if (card) {
      const isOpen = card.classList.toggle("open");
      toggleAdvancedBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    }
  });
}

// Live calculation and field validation listeners
["N", "P", "K"].forEach((feature) => {
  const input = form.querySelector(`[data-feature="${feature}"]`);
  if (input) {
    input.addEventListener("input", () => {
      recalculateNPK();
      validateField(input);
    });
  }
});

form.querySelectorAll("[data-feature]").forEach((input) => {
  input.addEventListener("blur", () => validateField(input));
  input.addEventListener("input", () => {
    if (input.closest(".field")?.classList.contains("has-error")) {
      validateField(input);
    }
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideErrors();

  if (!validateAllFields()) {
    return;
  }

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
      const errorList = result.errors || ["Prediction failed"];
      showErrors(errorList);

      // Highlight specific fields returned by backend
      errorList.forEach((msg) => {
        const match = msg.match(/\(([\w_]+)\)/);
        if (match && match[1]) {
          const fieldInput = form.querySelector(`[data-feature="${match[1]}"]`);
          if (fieldInput) {
            const errSpan = document.getElementById(`err-${match[1]}`);
            if (errSpan) {
              errSpan.textContent = `❌ ${msg}`;
              errSpan.classList.remove("hidden");
            }
            fieldInput.closest(".field")?.classList.add("has-error");
          }
        }
      });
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
  hideErrors();
  form.querySelectorAll(".field").forEach((f) => f.classList.remove("has-error"));
  form.querySelectorAll(".field-error").forEach((e) => e.classList.add("hidden"));

  Object.entries(window.AGRO_SAMPLE).forEach(([key, value]) => {
    const input = form.querySelector(`[data-feature="${key}"]`);
    if (input) input.value = value;
  });
  recalculateNPK();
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
