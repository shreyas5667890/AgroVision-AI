// AgroVision Crop Recommendation Frontend Controller

const form = document.getElementById("crop-form");
const resultsPanel = document.getElementById("results-panel");
const formErrors = document.getElementById("form-errors");
const sampleBtn = document.getElementById("sample-btn");
const queryBuilderBtn = document.getElementById("query-builder-btn");
const toggleAdvancedBtn = document.getElementById("crop-toggle-advanced");

// Soil Upload Elements
const soilUploadZone = document.getElementById("soil-upload-zone");
const soilPdfInput = document.getElementById("soil-pdf-input");
const soilUploadPlaceholder = document.getElementById("soil-upload-placeholder");
const soilFileSelected = document.getElementById("soil-file-selected");
const soilFilename = document.getElementById("soil-filename");
const soilFilesize = document.getElementById("soil-filesize");
const soilRemoveBtn = document.getElementById("soil-remove-btn");
const soilExtractingIndicator = document.getElementById("soil-extracting-indicator");
const extractedSoilPanel = document.getElementById("extracted-soil-panel");
const soilChipsGrid = document.getElementById("soil-chips-grid");
const soilStatusTag = document.getElementById("soil-status-tag");
const soilWarningsBox = document.getElementById("soil-warnings-box");
const extractionMethodBadge = document.getElementById("extraction-method-badge");

// Location & Weather Elements
const btnUseLocation = document.getElementById("btn-use-location");
const locationSearchInput = document.getElementById("location-search-input");
const locationSuggestions = document.getElementById("location-suggestions");
const weatherSummaryCard = document.getElementById("weather-summary-card");
const detectedLocationName = document.getElementById("detected-location-name");
const detectedCoordinates = document.getElementById("detected-coordinates");
const weatherPillsGrid = document.getElementById("weather-pills-grid");
const weatherStatusTag = document.getElementById("weather-status-tag");

// Progress elements
const cropLoadingCard = document.getElementById("crop-loading-card");

// State
let selectedPdfFile = null;
let currentCoordinates = null;
let extractedSoilData = null;
let currentWeatherFeatures = null;
let latestPrediction = null;
let searchDebounceTimer = null;

// ── Soil PDF Upload & Extraction ─────────────────────────────────────────────

if (soilUploadZone && soilPdfInput) {
  soilUploadZone.addEventListener("click", (e) => {
    if (e.target !== soilRemoveBtn) {
      soilPdfInput.click();
    }
  });

  soilUploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    soilUploadZone.style.borderColor = "var(--primary)";
    soilUploadZone.style.background = "var(--primary-light)";
  });

  soilUploadZone.addEventListener("dragleave", () => {
    soilUploadZone.style.borderColor = "var(--border)";
    soilUploadZone.style.background = "#fafdfa";
  });

  soilUploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    soilUploadZone.style.borderColor = "var(--border)";
    soilUploadZone.style.background = "#fafdfa";
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handlePdfSelection(e.dataTransfer.files[0]);
    }
  });

  soilPdfInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handlePdfSelection(e.target.files[0]);
    }
  });
}

if (soilRemoveBtn) {
  soilRemoveBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    resetSoilUpload();
  });
}

function handlePdfSelection(file) {
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    showErrors(["Please select a valid PDF file (.pdf)."]);
    return;
  }
  if (file.size > 15 * 1024 * 1024) {
    showErrors(["PDF file size must be less than 15MB."]);
    return;
  }

  selectedPdfFile = file;
  hideErrors();

  soilUploadPlaceholder.classList.add("hidden");
  soilFileSelected.classList.remove("hidden");
  soilFilename.textContent = file.name;
  soilFilesize.textContent = `${(file.size / 1024).toFixed(1)} KB`;

  extractSoilFromPdf(file);
}

function resetSoilUpload() {
  selectedPdfFile = null;
  extractedSoilData = null;
  soilPdfInput.value = "";
  soilUploadPlaceholder.classList.remove("hidden");
  soilFileSelected.classList.add("hidden");
  extractedSoilPanel.classList.add("hidden");
  soilChipsGrid.innerHTML = "";
  soilStatusTag.textContent = "PDF Required";
  soilStatusTag.style.background = "var(--secondary)";
  soilStatusTag.style.color = "var(--primary-dark)";
}

async function extractSoilFromPdf(file) {
  soilExtractingIndicator.classList.remove("hidden");
  soilStatusTag.textContent = "Extracting...";
  soilStatusTag.style.background = "var(--accent)";
  soilStatusTag.style.color = "#fff";

  const formData = new FormData();
  formData.append("soil_report", file);

  try {
    const res = await fetch("/api/soil-report/extract", {
      method: "POST",
      body: formData,
    });
    const result = await res.json();

    if (!res.ok || !result.success) {
      const errs = result.errors || ["Could not read soil parameters from this PDF."];
      showErrors(errs);
      soilStatusTag.textContent = "Extraction Issue";
      soilStatusTag.style.background = "var(--danger)";
      soilStatusTag.style.color = "#fff";
      return;
    }

    extractedSoilData = result.extracted_soil_data || {};
    renderSoilChips(result);
    populateFormSoilInputs(extractedSoilData);

    if (result.is_valid) {
      soilStatusTag.textContent = "✓ Soil Ready";
      soilStatusTag.style.background = "var(--success)";
      soilStatusTag.style.color = "#fff";
    } else {
      soilStatusTag.textContent = "Partial Data";
      soilStatusTag.style.background = "var(--accent)";
      soilStatusTag.style.color = "#fff";
    }
  } catch (err) {
    showErrors(["Network error during PDF extraction: " + err.message]);
  } finally {
    soilExtractingIndicator.classList.add("hidden");
  }
}

function renderSoilChips(result) {
  extractedSoilPanel.classList.remove("hidden");
  soilChipsGrid.innerHTML = "";

  if (extractionMethodBadge && result.extraction_method) {
    const methodNames = {
      text_pdf: "Digital PDF Text",
      table_and_text_pdf: "Table & Text Parser",
      ocr_scanned_pdf: "OCR Vision Extraction",
    };
    extractionMethodBadge.textContent = methodNames[result.extraction_method] || result.extraction_method;
  }

  const details = result.field_details || {};
  const displayParams = [
    { key: "N", label: "Nitrogen (N)", unit: "kg/ha" },
    { key: "P", label: "Phosphorus (P)", unit: "kg/ha" },
    { key: "K", label: "Potassium (K)", unit: "kg/ha" },
    { key: "ph", label: "Soil pH", unit: "" },
    { key: "organic_carbon_g_kg", label: "Organic Carbon", unit: "g/kg" },
    { key: "electrical_conductivity_dS_m", label: "EC", unit: "dS/m" },
    { key: "soil_moisture_pct", label: "Soil Moisture", unit: "%" },
    { key: "soil_temperature_c", label: "Soil Temp", unit: "°C" },
  ];

  displayParams.forEach((param) => {
    const item = details[param.key];
    const chip = document.createElement("div");
    chip.style.padding = "0.45rem 0.6rem";
    chip.style.borderRadius = "6px";
    chip.style.border = "1px solid var(--border)";
    chip.style.background = "#fff";
    chip.style.fontSize = "0.82rem";

    if (item && item.status === "extracted" && item.normalized_value !== null) {
      chip.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <span style="color: var(--muted); font-size: 0.75rem;">${param.label}</span>
          <span style="color: var(--success); font-weight: bold; font-size: 0.7rem;">✓</span>
        </div>
        <strong style="color: var(--primary-dark); font-size: 0.95rem;">${item.normalized_value} <span style="font-size: 0.75rem; font-weight: normal;">${param.unit}</span></strong>
        ${item.note && item.note.includes("Converted") ? `<div style="font-size: 0.68rem; color: var(--muted); margin-top: 0.1rem;">${item.note}</div>` : ""}
      `;
    } else {
      chip.style.background = "#fffdf7";
      chip.style.borderColor = "#f0dfad";
      chip.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <span style="color: var(--muted); font-size: 0.75rem;">${param.label}</span>
          <span style="color: var(--accent); font-size: 0.7rem;">⚠️</span>
        </div>
        <span style="color: var(--muted); font-style: italic; font-size: 0.8rem;">Auto-baseline</span>
      `;
    }
    soilChipsGrid.appendChild(chip);
  });

  if (result.warnings && result.warnings.length > 0) {
    soilWarningsBox.textContent = result.warnings.join(" ");
    soilWarningsBox.classList.remove("hidden");
  } else {
    soilWarningsBox.classList.add("hidden");
  }
}

function populateFormSoilInputs(soilData) {
  Object.entries(soilData).forEach(([key, val]) => {
    const input = form.querySelector(`[data-feature="${key}"]`);
    if (input && val !== null && val !== undefined) {
      input.value = val;
    }
  });
  recalculateNPK();
}

// ── Location Selector & Open-Meteo Integration ───────────────────────────────

if (btnUseLocation) {
  btnUseLocation.addEventListener("click", () => {
    if (!navigator.geolocation) {
      showErrors(["Geolocation is not supported by your browser."]);
      return;
    }
    btnUseLocation.disabled = true;
    btnUseLocation.textContent = "📍 Detecting Location...";

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        btnUseLocation.disabled = false;
        btnUseLocation.textContent = "🎯 Use My Current Location";
        const lat = pos.coords.latitude;
        const lon = pos.coords.longitude;
        selectLocation(lat, lon, "Current Device Location");
      },
      (err) => {
        btnUseLocation.disabled = false;
        btnUseLocation.textContent = "🎯 Use My Current Location";
        showErrors(["Location permission denied. Please search your city or village in the search box."]);
      },
      { timeout: 10000, enableHighAccuracy: false }
    );
  });
}

if (locationSearchInput) {
  locationSearchInput.addEventListener("input", (e) => {
    const query = e.target.value.trim();
    clearTimeout(searchDebounceTimer);
    if (query.length < 2) {
      locationSuggestions.classList.add("hidden");
      locationSuggestions.innerHTML = "";
      return;
    }
    searchDebounceTimer = setTimeout(() => searchLocation(query), 300);
  });

  document.addEventListener("click", (e) => {
    if (!locationSearchInput.contains(e.target) && !locationSuggestions.contains(e.target)) {
      locationSuggestions.classList.add("hidden");
    }
  });
}

async function searchLocation(query) {
  try {
    const res = await fetch(`/api/location/search?q=${encodeURIComponent(query)}`);
    const data = await res.json();
    const list = data.locations || [];

    locationSuggestions.innerHTML = "";
    if (list.length === 0) {
      locationSuggestions.innerHTML = `<div style="padding: 0.5rem 0.75rem; color: var(--muted); font-size: 0.85rem;">No locations found</div>`;
      locationSuggestions.classList.remove("hidden");
      return;
    }

    list.forEach((loc) => {
      const item = document.createElement("div");
      item.style.padding = "0.5rem 0.75rem";
      item.style.cursor = "pointer";
      item.style.fontSize = "0.88rem";
      item.style.borderBottom = "1px solid #f0f0f0";
      item.innerHTML = `<strong>${loc.name}</strong> <span style="color: var(--muted); font-size: 0.78rem;">${loc.admin1 || ""}, ${loc.country || ""}</span>`;
      item.addEventListener("click", () => {
        locationSearchInput.value = loc.display_name;
        locationSuggestions.classList.add("hidden");
        selectLocation(loc.latitude, loc.longitude, loc.display_name);
      });
      locationSuggestions.appendChild(item);
    });
    locationSuggestions.classList.remove("hidden");
  } catch (err) {
    console.error("Location search error:", err);
  }
}

async function selectLocation(lat, lon, displayName) {
  currentCoordinates = { latitude: lat, longitude: lon, name: displayName };
  detectedLocationName.textContent = `📍 ${displayName}`;
  detectedCoordinates.textContent = `${lat.toFixed(4)}°N, ${lon.toFixed(4)}°E`;
  weatherStatusTag.textContent = "Fetching Weather...";
  weatherStatusTag.style.background = "var(--accent)";
  weatherStatusTag.style.color = "#fff";

  try {
    const res = await fetch("/api/weather/fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ latitude: lat, longitude: lon }),
    });
    const data = await res.json();

    if (!res.ok || !data.success) {
      showErrors([data.errors ? data.errors.join(", ") : "Could not fetch weather data"]);
      weatherStatusTag.textContent = "Weather Error";
      weatherStatusTag.style.background = "var(--danger)";
      weatherStatusTag.style.color = "#fff";
      return;
    }

    currentWeatherFeatures = data.weather_features;
    renderWeatherSummary(data.weather_features);
    populateFormWeatherInputs(data.weather_features);

    weatherStatusTag.textContent = "✓ Climate Loaded";
    weatherStatusTag.style.background = "var(--success)";
    weatherStatusTag.style.color = "#fff";
  } catch (err) {
    showErrors(["Failed to connect to weather service: " + err.message]);
  }
}

function renderWeatherSummary(wf) {
  weatherSummaryCard.classList.remove("hidden");
  weatherPillsGrid.innerHTML = "";

  const pills = [
    { label: "Temp", val: `${wf.temperature} °C`, icon: "🌡️" },
    { label: "Humidity", val: `${wf.humidity} %`, icon: "💧" },
    { label: "Est. Rain", val: `${wf.rainfall} mm`, icon: "🌧️" },
    { label: "Solar Rad", val: `${wf.solar_radiation_MJ_m2_day} MJ/m²`, icon: "☀️" },
    { label: "Wind", val: `${wf.wind_speed_m_s} m/s`, icon: "💨" },
    { label: "Soil Temp", val: `${wf.soil_temperature_c} °C`, icon: "🌱" },
    { label: "Soil Moist", val: `${wf.soil_moisture_pct} %`, icon: "💦" },
    { label: "ET₀", val: `${wf.reference_et0_mm_day} mm/d`, icon: "📊" },
  ];

  pills.forEach((p) => {
    const pill = document.createElement("span");
    pill.style.padding = "0.25rem 0.5rem";
    pill.style.background = "#fff";
    pill.style.border = "1px solid #d8ebd9";
    pill.style.borderRadius = "4px";
    pill.style.fontSize = "0.78rem";
    pill.style.color = "var(--text)";
    pill.innerHTML = `<span style="margin-right: 0.2rem;">${p.icon}</span> <strong>${p.label}:</strong> ${p.val}`;
    weatherPillsGrid.appendChild(pill);
  });
}

function populateFormWeatherInputs(weatherFeatures) {
  Object.entries(weatherFeatures).forEach(([key, val]) => {
    const input = form.querySelector(`[data-feature="${key}"]`);
    if (input && val !== null && val !== undefined) {
      input.value = val;
    }
  });
}

// ── Derived NPK & Validation ─────────────────────────────────────────────────

function recalculateNPK() {
  const nInput = form.querySelector('[data-feature="N"]');
  const pInput = form.querySelector('[data-feature="P"]');
  const kInput = form.querySelector('[data-feature="K"]');
  const totalInput = form.querySelector('[data-feature="total_npk"]');
  const balanceInput = form.querySelector('[data-feature="npk_balance_index"]');
  const fertilityInput = form.querySelector('[data-feature="soil_fertility_index"]');

  if (!nInput || !pInput || !kInput) return;

  const n = parseFloat(nInput.value);
  const p = parseFloat(pInput.value);
  const k = parseFloat(kInput.value);

  if (!isNaN(n) && !isNaN(p) && !isNaN(k)) {
    const total = Math.round((n + p + k) * 100) / 100;
    const balance = Math.round(((n + p + k) / 3) * 100) / 100;
    const fertility = Math.round((0.45 * (n / 140) + 0.25 * (p / 145) + 0.30 * (k / 205)) * 1000) / 1000;

    if (totalInput) totalInput.value = total;
    if (balanceInput) balanceInput.value = balance;
    if (fertilityInput) fertilityInput.value = fertility;
  }
}

function showErrors(messages) {
  formErrors.textContent = messages.join("; ");
  formErrors.classList.remove("hidden");
  formErrors.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideErrors() {
  formErrors.classList.add("hidden");
  formErrors.textContent = "";
}

// ── Form Submission Pipeline ─────────────────────────────────────────────────

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideErrors();

  const button = document.getElementById("predict-btn");
  button.disabled = true;
  button.textContent = "Analyzing Farm...";

  if (cropLoadingCard) cropLoadingCard.classList.remove("hidden");

  // Step 1: Animate progress timeline
  updateProgressStep("step-soil", "active");

  try {
    let response;

    // If PDF file selected, use FormData to send file + coordinates to automated endpoint
    if (selectedPdfFile && currentCoordinates) {
      updateProgressStep("step-soil", "done");
      updateProgressStep("step-weather", "active");

      const fd = new FormData();
      fd.append("soil_report", selectedPdfFile);
      fd.append("latitude", currentCoordinates.latitude);
      fd.append("longitude", currentCoordinates.longitude);

      updateProgressStep("step-weather", "done");
      updateProgressStep("step-features", "active");

      response = await fetch("/api/crop-recommendation/recommend", {
        method: "POST",
        body: fd,
      });
    } else {
      // Direct payload collected from form inputs or location
      const payload = collectPayload();
      if (currentCoordinates) {
        payload.latitude = currentCoordinates.latitude;
        payload.longitude = currentCoordinates.longitude;
      }

      updateProgressStep("step-soil", "done");
      updateProgressStep("step-weather", "done");
      updateProgressStep("step-features", "active");

      response = await fetch("/api/crop-recommendation/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }

    updateProgressStep("step-features", "done");
    updateProgressStep("step-model", "active");

    const result = await response.json();

    if (!response.ok || !result.success) {
      const errorList = result.errors || ["Prediction failed. Please check inputs."];
      showErrors(errorList);
      return;
    }

    updateProgressStep("step-model", "done");

    const prediction = {
      ...result.prediction,
      input_features: result.model_features || result.input_features,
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
    showErrors(["Pipeline error: " + error.message]);
  } finally {
    button.disabled = false;
    button.textContent = "🌱 Analyze Farm & Recommend Crop";
    if (cropLoadingCard) cropLoadingCard.classList.add("hidden");
  }
});

function updateProgressStep(stepId, state) {
  const stepEl = document.getElementById(stepId);
  if (!stepEl) return;
  stepEl.classList.remove("active", "pending", "done");
  stepEl.classList.add(state);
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
  (data.top_recommendations || []).forEach((item, index) => {
    const li = document.createElement("li");
    li.textContent = `${index + 1}. ${item.crop.charAt(0).toUpperCase() + item.crop.slice(1)} — ${(item.confidence * 100).toFixed(1)}%`;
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

// ── Accordion & Sample Data Handlers ─────────────────────────────────────────

if (toggleAdvancedBtn) {
  toggleAdvancedBtn.addEventListener("click", () => {
    const card = toggleAdvancedBtn.closest(".accordion-card");
    if (card) {
      const isOpen = card.classList.toggle("open");
      toggleAdvancedBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    }
  });
}

// Live calculation listeners
["N", "P", "K"].forEach((feature) => {
  const input = form.querySelector(`[data-feature="${feature}"]`);
  if (input) {
    input.addEventListener("input", recalculateNPK);
  }
});

sampleBtn.addEventListener("click", () => {
  hideErrors();
  Object.entries(window.AGRO_SAMPLE).forEach(([key, value]) => {
    const input = form.querySelector(`[data-feature="${key}"]`);
    if (input) input.value = value;
  });
  recalculateNPK();
  selectLocation(18.5204, 73.8567, "Pune, Maharashtra, India");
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
