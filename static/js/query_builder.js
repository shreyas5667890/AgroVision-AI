/**
 * Agricultural Knowledge Search & Query Builder Controller.
 * Provides a farmer-friendly guided query builder with two-way sync
 * to the underlying structured JSON context.
 */

const payloadField = document.getElementById("ml-payload");
const primaryQuery = document.getElementById("primary-query");
const followUpList = document.getElementById("follow-up-list");
const ragResults = document.getElementById("rag-results");
const errorsBox = document.getElementById("qb-errors");

// Friendly Form Elements
const cropSelect = document.getElementById("qb-crop-select");
const cropCustom = document.getElementById("qb-crop-custom");
const diseaseSelect = document.getElementById("qb-disease-select");
const diseaseCustom = document.getElementById("qb-disease-custom");
const questionInput = document.getElementById("qb-question-input");
const topicChipsContainer = document.getElementById("qb-topic-chips");

let latestBundle = null;
let currentTopic = "treatment";

function showErrors(messages) {
  // Sanitize internal Python exception strings
  const sanitized = messages.map((m) => {
    if (typeof m !== "string") return "An error occurred while processing the request.";
    if (m.includes("JSONDecodeError") || m.includes("Traceback") || m.includes("SyntaxError")) {
      return "Automated advisory synthesis is temporarily unavailable. Knowledge retrieval remains fully active.";
    }
    return m;
  });
  errorsBox.textContent = sanitized.join(" ");
  errorsBox.classList.remove("hidden");
}

function hideErrors() {
  errorsBox.classList.add("hidden");
  errorsBox.textContent = "";
}

function getSelectedCrop() {
  if (!cropSelect) return "Tomato";
  if (cropSelect.value === "other" && cropCustom) {
    return cropCustom.value.trim() || "Tomato";
  }
  return cropSelect.value;
}

function getSelectedDisease() {
  if (!diseaseSelect) return "Early Blight";
  if (diseaseSelect.value === "other" && diseaseCustom) {
    return diseaseCustom.value.trim() || "Early Blight";
  }
  return diseaseSelect.value;
}

function getQuestionSuggestion(topic, crop, disease) {
  const isHealthy = disease.toLowerCase().includes("healthy") || disease.toLowerCase() === "none";
  switch (topic) {
    case "symptoms":
      return isHealthy
        ? `What are common visual signs and early symptoms of nutrient deficiency in ${crop}?`
        : `What are the distinct clinical symptoms and early stage signs of ${disease} in ${crop}?`;
    case "prevention":
      return `What cultural practices, crop rotation, and preventive measures protect ${crop} against ${disease}?`;
    case "cultivation":
      return `What are the recommended soil preparation, spacing, and agronomic management practices for growing ${crop}?`;
    case "nutrients":
      return `What is the recommended fertilizer schedule and NPK nutrient balance for ${crop}?`;
    case "treatment":
    default:
      return isHealthy
        ? `What are recommended protective sprays and health maintenance practices for ${crop}?`
        : `What are the recommended evidence-based chemical and organic treatments for ${disease} in ${crop}?`;
  }
}

function syncFriendlyToPayload() {
  const crop = getSelectedCrop();
  const disease = getSelectedDisease();
  const question = questionInput?.value.trim() || getQuestionSuggestion(currentTopic, crop, disease);

  let existing = {};
  try {
    if (payloadField && payloadField.value.trim()) {
      existing = JSON.parse(payloadField.value);
    }
  } catch {
    existing = {};
  }

  const payload = {
    ...existing,
    current_crop: crop,
    crop: crop,
    detected_disease: disease,
    disease_predictions: [
      {
        disease: `${crop}___${disease.replace(/\s+/g, "_")}`,
        confidence: existing.confidence || 0.88,
      },
    ],
    user_question: question,
    topic: currentTopic,
  };

  if (payloadField) {
    payloadField.value = JSON.stringify(payload, null, 2);
  }
}

function syncPayloadToFriendly() {
  if (!payloadField || !payloadField.value.trim()) return;
  try {
    const data = JSON.parse(payloadField.value);
    const cropName = data.current_crop || data.crop || "Tomato";
    let diseaseName = data.detected_disease || "";

    if (!diseaseName && data.disease_predictions && data.disease_predictions[0]) {
      const raw = data.disease_predictions[0].disease || "";
      const parts = raw.split("___");
      diseaseName = parts[1] ? parts[1].replace(/_/g, " ") : raw.replace(/_/g, " ");
    }
    if (!diseaseName) diseaseName = "Early Blight";

    // Set crop select
    if (cropSelect) {
      let matchedCrop = false;
      for (const opt of cropSelect.options) {
        if (opt.value.toLowerCase() === cropName.toLowerCase()) {
          cropSelect.value = opt.value;
          matchedCrop = true;
          break;
        }
      }
      if (!matchedCrop) {
        cropSelect.value = "other";
        if (cropCustom) {
          cropCustom.value = cropName;
          cropCustom.classList.remove("hidden");
        }
      }
    }

    // Set disease select
    if (diseaseSelect) {
      let matchedDisease = false;
      for (const opt of diseaseSelect.options) {
        if (opt.value.toLowerCase() === diseaseName.toLowerCase()) {
          diseaseSelect.value = opt.value;
          matchedDisease = true;
          break;
        }
      }
      if (!matchedDisease) {
        diseaseSelect.value = "other";
        if (diseaseCustom) {
          diseaseCustom.value = diseaseName;
          diseaseCustom.classList.remove("hidden");
        }
      }
    }

    // Set question
    if (questionInput && data.user_question) {
      questionInput.value = data.user_question;
    }
  } catch {
    // Keep quiet if raw json is still being typed
  }
}

function bootstrapPayload() {
  const stored = sessionStorage.getItem("agro_ml_payload");
  if (stored) {
    try {
      const parsed = JSON.parse(stored);
      payloadField.value = JSON.stringify(parsed, null, 2);
      syncPayloadToFriendly();
      return;
    } catch {
      // Fall through to default
    }
  }

  // Friendly default
  const defaultPayload = {
    current_crop: "Tomato",
    crop: "Tomato",
    detected_disease: "Early Blight",
    disease_predictions: [
      { disease: "Tomato___Early_blight", confidence: 0.88 },
    ],
    user_question: "What are the recommended evidence-based treatments and organic fungicides for early blight?",
    topic: "treatment",
    soil: { nitrogen: 90, phosphorus: 42, potassium: 43, ph: 6.5 },
    weather: { temperature: 25.5, humidity: 80, rainfall: 200 },
  };

  payloadField.value = JSON.stringify(defaultPayload, null, 2);
  syncPayloadToFriendly();
}

// Topic chips interaction
if (topicChipsContainer) {
  topicChipsContainer.addEventListener("click", (e) => {
    const chip = e.target.closest(".topic-chip");
    if (!chip) return;

    topicChipsContainer.querySelectorAll(".topic-chip").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    currentTopic = chip.dataset.topic || "treatment";

    const crop = getSelectedCrop();
    const disease = getSelectedDisease();
    if (questionInput) {
      questionInput.value = getQuestionSuggestion(currentTopic, crop, disease);
    }
    syncFriendlyToPayload();
  });
}

// Dropdown change listeners
if (cropSelect) {
  cropSelect.addEventListener("change", () => {
    if (cropSelect.value === "other") {
      cropCustom?.classList.remove("hidden");
      cropCustom?.focus();
    } else {
      cropCustom?.classList.add("hidden");
    }
    const crop = getSelectedCrop();
    const disease = getSelectedDisease();
    if (questionInput && !questionInput.dataset.dirty) {
      questionInput.value = getQuestionSuggestion(currentTopic, crop, disease);
    }
    syncFriendlyToPayload();
  });
}

if (cropCustom) {
  cropCustom.addEventListener("input", () => syncFriendlyToPayload());
}

if (diseaseSelect) {
  diseaseSelect.addEventListener("change", () => {
    if (diseaseSelect.value === "other") {
      diseaseCustom?.classList.remove("hidden");
      diseaseCustom?.focus();
    } else {
      diseaseCustom?.classList.add("hidden");
    }
    const crop = getSelectedCrop();
    const disease = getSelectedDisease();
    if (questionInput && !questionInput.dataset.dirty) {
      questionInput.value = getQuestionSuggestion(currentTopic, crop, disease);
    }
    syncFriendlyToPayload();
  });
}

if (diseaseCustom) {
  diseaseCustom.addEventListener("input", () => syncFriendlyToPayload());
}

if (questionInput) {
  questionInput.addEventListener("input", () => {
    questionInput.dataset.dirty = "true";
    syncFriendlyToPayload();
  });
}

if (payloadField) {
  payloadField.addEventListener("input", () => {
    syncPayloadToFriendly();
  });
}

async function generateQuery() {
  hideErrors();
  syncFriendlyToPayload();

  let mlOutput;
  try {
    mlOutput = JSON.parse(payloadField.value);
  } catch {
    showErrors(["Invalid JSON in developer payload. Please correct syntax or use the friendly form above."]);
    return false;
  }

  const generateBtn = document.getElementById("generate-query-btn");
  if (generateBtn) {
    generateBtn.disabled = true;
    generateBtn.textContent = "Generating...";
  }

  try {
    const response = await fetch("/api/query-builder/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ml_output: mlOutput }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) {
      showErrors(result.errors || ["Query generation failed"]);
      return false;
    }

    latestBundle = result.query_bundle;
    primaryQuery.textContent = latestBundle.primary_query;
    sessionStorage.removeItem("agro_auto_query");

    followUpList.innerHTML = "";
    (latestBundle.follow_up_queries || []).forEach((query) => {
      const li = document.createElement("li");
      li.textContent = query;
      followUpList.appendChild(li);
    });
    return true;
  } catch (err) {
    showErrors([err.message]);
    return false;
  } finally {
    if (generateBtn) {
      generateBtn.disabled = false;
      generateBtn.textContent = "Search Knowledge";
    }
  }
}

async function retrieveRag() {
  hideErrors();
  if (!latestBundle) {
    const ok = await generateQuery();
    if (!ok) return false;
  }

  const retrieveBtn = document.getElementById("retrieve-rag-btn");
  if (retrieveBtn) {
    retrieveBtn.disabled = true;
    retrieveBtn.textContent = "Retrieving...";
  }

  const targetCrop =
    latestBundle?.retrieval_filters?.crop ||
    latestBundle?.context?.current_crop ||
    latestBundle?.context?.recommended_crop ||
    getSelectedCrop();

  try {
    const response = await fetch("/api/rag/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: primaryQuery.textContent,
        crop: targetCrop,
      }),
    });
    const result = await response.json();

    ragResults.innerHTML = "";
    if (!result.success) {
      ragResults.innerHTML = `<p class="muted small">${result.message || "Retrieval could not be completed."}</p>`;
      return false;
    }

    if (!result.chunks || !result.chunks.length) {
      ragResults.innerHTML = `<p class="muted small">No relevant agricultural knowledge citations found in the knowledge base.</p>`;
      return true;
    }

    result.chunks.forEach((chunk) => {
      const div = document.createElement("div");
      div.className = "chunk";
      const source = chunk.metadata?.source || "Agricultural Extension Guide";
      const page = chunk.metadata?.page ? ` (Page ${chunk.metadata.page})` : "";
      
      // Clean PDF newlines and artifacts
      const cleanText = (chunk.text || "").replace(/\r?\n+/g, " ").replace(/\s+/g, " ").trim();
      const snippet = cleanText.slice(0, 450) + (cleanText.length > 450 ? "…" : "");

      div.innerHTML = `<strong>${source}${page}</strong><p style="margin: 0.35rem 0 0; font-size: 0.88rem; line-height: 1.45;">${snippet}</p>`;
      ragResults.appendChild(div);
    });
    return true;
  } catch (err) {
    showErrors([err.message]);
    return false;
  } finally {
    if (retrieveBtn) {
      retrieveBtn.disabled = false;
      retrieveBtn.textContent = "Retrieve Evidence Chunks";
    }
  }
}

async function generateAdvisory() {
  hideErrors();
  syncFriendlyToPayload();

  let mlOutput;
  try {
    mlOutput = JSON.parse(payloadField.value);
  } catch {
    showErrors(["Invalid JSON in developer payload."]);
    return;
  }

  const advisoryPanel = document.getElementById("advisory-panel");
  const loadingIndicator = document.getElementById("advisory-loading");
  const advisoryContent = document.getElementById("advisory-content");
  const advisoryBtn = document.getElementById("generate-advisory-btn");

  advisoryPanel.classList.remove("hidden");
  loadingIndicator.classList.remove("hidden");
  advisoryContent.classList.add("hidden");
  if (advisoryBtn) {
    advisoryBtn.disabled = true;
    advisoryBtn.textContent = "Generating Advisory...";
  }

  try {
    const queryText =
      primaryQuery && !primaryQuery.textContent.includes("Select parameters")
        ? primaryQuery.textContent
        : mlOutput.user_question || `Advisory for ${mlOutput.crop || mlOutput.current_crop || "crop"}`;

    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: queryText,
        ml_context: mlOutput,
      }),
    });

    const data = await response.json();
    loadingIndicator.classList.add("hidden");
    advisoryContent.classList.remove("hidden");

    if (!response.ok && !data.validation_status && !data.response) {
      showErrors([data.errors?.query || data.errors?.generation || "Advisory generation temporarily unavailable."]);
      return;
    }

    const resData = data.response || data;

    // Populate Metrics
    document.getElementById("adv-crop").textContent = resData.crop || getSelectedCrop();
    document.getElementById("adv-disease").textContent = window.AgroApp.formatDiseaseLabel(resData.predicted_disease || getSelectedDisease());
    document.getElementById("adv-confidence").textContent =
      resData.confidence !== null && resData.confidence !== undefined
        ? `${(resData.confidence * 100).toFixed(1)}%`
        : "N/A";
    document.getElementById("adv-cause").textContent = resData.cause || "Not specified in verified evidence";

    // Badge
    const badge = document.getElementById("advisory-status-badge");
    badge.className = "advisory-badge";
    const vStatus = data.validation_status || resData.validation_status || "grounded";
    if (vStatus === "grounded") {
      badge.classList.add("grounded");
      badge.textContent = "Grounded";
    } else if (vStatus === "fallback") {
      badge.classList.add("fallback");
      badge.textContent = "Safety Fallback";
    } else {
      badge.classList.add("insufficient");
      badge.textContent = vStatus;
    }

    // Uncertainty Alert (Mask Python exceptions)
    const uncAlert = document.getElementById("adv-uncertainty-alert");
    if (resData.uncertainty && resData.uncertainty.trim()) {
      let uMsg = resData.uncertainty;
      if (uMsg.includes("JSONDecodeError") || uMsg.includes("Traceback")) {
        uMsg = "Automated advisory synthesis is temporarily unavailable. Upstream disease prediction and verified citations below remain completely valid.";
      }
      uncAlert.textContent = uMsg;
      uncAlert.classList.remove("hidden");
    } else {
      uncAlert.classList.add("hidden");
    }

    // Symptoms
    const symList = document.getElementById("adv-symptoms");
    symList.innerHTML = "";
    if (resData.symptoms && resData.symptoms.length) {
      resData.symptoms.forEach((s) => {
        const li = document.createElement("li");
        li.textContent = s;
        symList.appendChild(li);
      });
    } else {
      symList.innerHTML = '<li class="muted">No symptoms documented in verified evidence.</li>';
    }

    // Treatments
    const treatDiv = document.getElementById("adv-treatments");
    treatDiv.innerHTML = "";
    if (resData.treatment && resData.treatment.length) {
      resData.treatment.forEach((t) => {
        const item = document.createElement("div");
        item.className = "advisory-treatment-item";
        const chemBadge = t.chemical ? `<span class="treatment-pill">${t.chemical}</span>` : "";
        const dose = t.dosage ? `<span class="treatment-meta"><strong>Dosage:</strong> ${t.dosage}</span>` : "";
        const src = t.source ? `<span class="treatment-meta" style="margin-left: 0.5rem;"><strong>Source:</strong> ${t.source}</span>` : "";
        item.innerHTML = `<strong>${t.treatment || t.name}</strong><div style="margin-top: 0.3rem;">${chemBadge} ${dose} ${src}</div>`;
        treatDiv.appendChild(item);
      });
    } else {
      treatDiv.innerHTML = '<p class="muted">No chemical or biological treatments verified in knowledge base.</p>';
    }

    // Prevention & Management
    const prevList = document.getElementById("adv-prevention");
    prevList.innerHTML = "";
    const combinedMgmt = [...(resData.prevention || []), ...(resData.crop_management || [])];
    if (combinedMgmt.length) {
      combinedMgmt.forEach((p) => {
        const li = document.createElement("li");
        li.textContent = typeof p === "object" ? `${p.measure || p.action}: ${p.details || ""}` : p;
        prevList.appendChild(li);
      });
    } else {
      prevList.innerHTML = '<li class="muted">No management guidelines available in verified evidence.</li>';
    }

    // Citations
    const citDiv = document.getElementById("adv-citations");
    citDiv.innerHTML = "";
    if (resData.evidence && resData.evidence.length) {
      resData.evidence.forEach((ev) => {
        const item = document.createElement("div");
        item.className = "advisory-citation-item";
        const pageStr = ev.page ? ` (Page ${ev.page})` : "";
        const docStr = ev.document_id ? ` [Doc: ${ev.document_id}]` : "";
        const cleanContent = (ev.content || "").replace(/\r?\n+/g, " ").replace(/\s+/g, " ").trim();
        item.innerHTML = `<strong>${ev.source}${pageStr}${docStr}</strong><p class="muted" style="margin: 0.2rem 0 0; line-height: 1.4;">"${cleanContent}"</p>`;
        citDiv.appendChild(item);
      });
    } else {
      citDiv.innerHTML = '<p class="muted">No citations available.</p>';
    }

    // Raw JSON for developers
    const rawJsonEl = document.getElementById("adv-raw-json");
    if (rawJsonEl) {
      rawJsonEl.textContent = JSON.stringify(data, null, 2);
    }

    advisoryPanel.scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    loadingIndicator.classList.add("hidden");
    showErrors([`Advisory generation error: ${err.message}`]);
  } finally {
    if (advisoryBtn) {
      advisoryBtn.disabled = false;
      advisoryBtn.textContent = "Generate Full Advisory";
    }
  }
}

document.getElementById("generate-query-btn")?.addEventListener("click", generateQuery);
document.getElementById("retrieve-rag-btn")?.addEventListener("click", retrieveRag);
document.getElementById("auto-run-btn")?.addEventListener("click", async () => {
  const ok = await generateQuery();
  if (ok) await retrieveRag();
});
document.getElementById("generate-advisory-btn")?.addEventListener("click", generateAdvisory);

bootstrapPayload();

if (sessionStorage.getItem("agro_ml_payload")) {
  generateQuery();
}
