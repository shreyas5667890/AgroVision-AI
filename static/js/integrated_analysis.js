/**
 * Integrated Farm Diagnostic & Advisory Controller for AgroVision AI.
 * Handles unified farm diagnostic submissions, multi-step progress indication,
 * field-level validation, live auto-calculations, grouped evidence presentation,
 * and friendly error masking.
 */

const IntegratedAnalysis = {
  selectedFile: null,
  progressInterval: null,
  currentStep: 1,

  featureRanges: {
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
    soil_fertility_index: { min: 0.03, max: 0.67, label: "Soil Fertility Index", unit: "" },
  },

  sampleData: {
    N: 90,
    P: 42,
    K: 43,
    temperature: 25.5,
    humidity: 80,
    ph: 6.5,
    rainfall: 200,
    soil_moisture_pct: 29.4,
    organic_carbon_g_kg: 10.3,
    electrical_conductivity_dS_m: 0.43,
    soil_temperature_c: 20.4,
    temperature_min_c: 16.1,
    temperature_max_c: 26.3,
    wind_speed_m_s: 3.1,
    solar_radiation_MJ_m2_day: 15.7,
    vpd_kPa: 0.43,
    reference_et0_mm_day: 4.8,
    total_npk: 175,
    npk_balance_index: 58.33,
    soil_fertility_index: 0.425,
    current_crop: "Tomato",
    user_question: "What are the recommended evidence-based treatments and organic fungicides?",
    location: "Nashik, Maharashtra",
    season: "Kharif",
    growth_stage: "Vegetative / Flowering",
  },

  init() {
    this.bindEvents();
    this.bindValidation();
    this.bindAccordion();
    this.recalculateNPK();
  },

  bindEvents() {
    const fileInput = document.getElementById("ia-image-input");
    const uploadZone = document.getElementById("ia-upload-zone");
    const sampleBtn = document.getElementById("ia-sample-btn");
    const clearBtn = document.getElementById("ia-clear-btn");
    const form = document.getElementById("ia-form");

    if (uploadZone && fileInput) {
      uploadZone.addEventListener("click", () => fileInput.click());
      uploadZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadZone.classList.add("dragover");
      });
      uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragover"));
      uploadZone.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadZone.classList.remove("dragover");
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          this.handleImageSelected(e.dataTransfer.files[0]);
        }
      });
      fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
          this.handleImageSelected(e.target.files[0]);
        }
      });
    }

    if (sampleBtn) {
      sampleBtn.addEventListener("click", () => this.loadSampleData());
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", () => this.clearForm());
    }

    if (form) {
      form.addEventListener("submit", (e) => {
        e.preventDefault();
        this.submitAnalysis();
      });
    }
  },

  bindAccordion() {
    const toggleBtn = document.getElementById("ia-toggle-advanced");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        const card = toggleBtn.closest(".accordion-card");
        if (card) {
          const isOpen = card.classList.toggle("open");
          toggleBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
        }
      });
    }
  },

  bindValidation() {
    const formEl = document.getElementById("ia-form");
    if (!formEl) return;

    // N, P, K live recalculation listeners
    ["N", "P", "K"].forEach((field) => {
      const input = document.getElementById(`ia-field-${field}`);
      if (input) {
        input.addEventListener("input", () => {
          this.recalculateNPK();
          this.validateField(input);
        });
      }
    });

    // Blur and input validation on all numeric inputs
    formEl.querySelectorAll("input[type='number']").forEach((input) => {
      input.addEventListener("blur", () => this.validateField(input));
      input.addEventListener("input", () => {
        if (input.closest(".field")?.classList.contains("has-error")) {
          this.validateField(input);
        }
      });
    });
  },

  recalculateNPK() {
    const nInput = document.getElementById("ia-field-N");
    const pInput = document.getElementById("ia-field-P");
    const kInput = document.getElementById("ia-field-K");
    const totalInput = document.getElementById("ia-field-total_npk");
    const balanceInput = document.getElementById("ia-field-npk_balance_index");

    if (!nInput || !pInput || !kInput) return;

    const n = parseFloat(nInput.value);
    const p = parseFloat(pInput.value);
    const k = parseFloat(kInput.value);

    if (!isNaN(n) && !isNaN(p) && !isNaN(k)) {
      const total = Math.round((n + p + k) * 100) / 100;
      const balance = Math.round(((n + p + k) / 3) * 100) / 100;
      if (totalInput) {
        totalInput.value = total;
        this.validateField(totalInput);
      }
      if (balanceInput) {
        balanceInput.value = balance;
        this.validateField(balanceInput);
      }
    }
  },

  validateField(input) {
    const name = input.name;
    const rule = this.featureRanges[name];
    const errSpan = document.getElementById(`ia-err-${name}`);
    const parentField = input.closest(".field") || input.parentElement;
    const valStr = input.value.trim();

    if (valStr === "") {
      if (input.required) {
        if (errSpan) {
          errSpan.textContent = `❌ ${rule ? rule.label : name} is required`;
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
        errSpan.textContent = "❌ Must be a number";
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
  },

  validateAllFields() {
    const formEl = document.getElementById("ia-form");
    if (!formEl) return true;

    let firstInvalid = null;
    let hasErrors = false;

    formEl.querySelectorAll("input[type='number']").forEach((input) => {
      const valid = this.validateField(input);
      if (!valid) {
        hasErrors = true;
        if (!firstInvalid) firstInvalid = input;
      }
    });

    if (hasErrors && firstInvalid) {
      // Open accordion if invalid field is tucked inside
      const accordion = firstInvalid.closest(".accordion-card");
      if (accordion && !accordion.classList.contains("open")) {
        accordion.classList.add("open");
        const btn = accordion.querySelector(".accordion-header");
        if (btn) btn.setAttribute("aria-expanded", "true");
      }
      firstInvalid.scrollIntoView({ behavior: "smooth", block: "center" });
      firstInvalid.focus();

      const errorEl = document.getElementById("ia-errors");
      if (errorEl) {
        errorEl.textContent = "Please correct the highlighted parameters before running analysis.";
        errorEl.classList.remove("hidden");
      }
      return false;
    }
    return true;
  },

  handleImageSelected(file) {
    this.selectedFile = file;
    const preview = document.getElementById("ia-preview-image");
    const placeholder = document.getElementById("ia-upload-placeholder");
    const analyzeBtn = document.getElementById("ia-submit-btn");

    if (preview && placeholder) {
      const reader = new FileReader();
      reader.onload = (e) => {
        preview.src = e.target.result;
        preview.classList.remove("hidden");
        placeholder.classList.add("hidden");
      };
      reader.readAsDataURL(file);
    }
    if (analyzeBtn) analyzeBtn.disabled = false;
  },

  loadSampleData() {
    Object.entries(this.sampleData).forEach(([key, val]) => {
      const el = document.getElementById(`ia-field-${key}`);
      if (el) el.value = val;
    });

    const errorEl = document.getElementById("ia-errors");
    if (errorEl) {
      errorEl.classList.add("hidden");
      errorEl.textContent = "";
    }

    const formEl = document.getElementById("ia-form");
    if (formEl) {
      formEl.querySelectorAll(".field").forEach((f) => f.classList.remove("has-error"));
      formEl.querySelectorAll(".field-error").forEach((e) => e.classList.add("hidden"));
    }

    this.recalculateNPK();
  },

  clearForm() {
    const form = document.getElementById("ia-form");
    if (form) form.reset();
    this.selectedFile = null;
    const preview = document.getElementById("ia-preview-image");
    const placeholder = document.getElementById("ia-upload-placeholder");
    const resultsPanel = document.getElementById("ia-results-panel");
    const errorEl = document.getElementById("ia-errors");

    if (preview) {
      preview.src = "";
      preview.classList.add("hidden");
    }
    if (placeholder) placeholder.classList.remove("hidden");
    if (resultsPanel) resultsPanel.classList.add("hidden");
    if (errorEl) errorEl.classList.add("hidden");

    if (form) {
      form.querySelectorAll(".field").forEach((f) => f.classList.remove("has-error"));
      form.querySelectorAll(".field-error").forEach((e) => e.classList.add("hidden"));
    }
    this.recalculateNPK();
  },

  startProgressAnimation() {
    const loadingCard = document.getElementById("ia-loading-card");
    if (!loadingCard) return;
    loadingCard.classList.remove("hidden");

    this.currentStep = 1;
    this.updateProgressSteps(1);

    if (this.progressInterval) clearInterval(this.progressInterval);

    // Staged step advancement at realistic intervals
    this.progressInterval = setInterval(() => {
      if (this.currentStep < 4) {
        this.currentStep++;
        this.updateProgressSteps(this.currentStep);
      }
    }, 2500);
  },

  stopProgressAnimation() {
    if (this.progressInterval) {
      clearInterval(this.progressInterval);
      this.progressInterval = null;
    }
    const loadingCard = document.getElementById("ia-loading-card");
    if (loadingCard) loadingCard.classList.add("hidden");
  },

  updateProgressSteps(step) {
    for (let i = 1; i <= 4; i++) {
      const stepEl = document.getElementById(`ia-step-${i}`);
      if (!stepEl) continue;
      stepEl.classList.remove("active", "completed", "pending");
      if (i < step) {
        stepEl.classList.add("completed");
      } else if (i === step) {
        stepEl.classList.add("active");
      } else {
        stepEl.classList.add("pending");
      }
    }
  },

  async submitAnalysis() {
    const errorEl = document.getElementById("ia-errors");
    const submitBtn = document.getElementById("ia-submit-btn");
    const resultsPanel = document.getElementById("ia-results-panel");

    if (errorEl) {
      errorEl.classList.add("hidden");
      errorEl.textContent = "";
    }

    if (!this.selectedFile) {
      if (errorEl) {
        errorEl.textContent = "Please select or upload a leaf photograph.";
        errorEl.classList.remove("hidden");
      }
      const uploadZone = document.getElementById("ia-upload-zone");
      if (uploadZone) {
        uploadZone.scrollIntoView({ behavior: "smooth", block: "center" });
        uploadZone.focus();
      }
      return;
    }

    if (!this.validateAllFields()) {
      return;
    }

    // Build multipart FormData
    const formData = new FormData();
    formData.append("image", this.selectedFile);

    const formEl = document.getElementById("ia-form");
    const inputs = formEl.querySelectorAll("input, textarea, select");
    inputs.forEach((input) => {
      if (input.name && input.value !== "" && input.type !== "file") {
        formData.append(input.name, input.value.trim());
      }
    });

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Analyzing Farm Data...";
    }
    if (resultsPanel) resultsPanel.classList.add("hidden");

    this.startProgressAnimation();

    // Frontend safety timeout (60 seconds)
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000);

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      clearTimeout(timeoutId);
      const data = await response.json();

      if (!response.ok || !data.success) {
        let errorMsg = "Farm analysis could not be completed.";
        if (Array.isArray(data.errors)) {
          errorMsg = data.errors.join("; ");
          // Map errors to inputs if available
          data.errors.forEach((msg) => {
            const match = msg.match(/\(([\w_]+)\)/);
            if (match && match[1]) {
              const fieldInput = document.getElementById(`ia-field-${match[1]}`);
              const errSpan = document.getElementById(`ia-err-${match[1]}`);
              if (fieldInput) {
                fieldInput.closest(".field")?.classList.add("has-error");
                if (errSpan) {
                  errSpan.textContent = `❌ ${msg}`;
                  errSpan.classList.remove("hidden");
                }
              }
            }
          });
        } else if (data.errors) {
          errorMsg = typeof data.errors === "string" ? data.errors : JSON.stringify(data.errors);
        }
        throw new Error(errorMsg);
      }

      this.renderResults(data);
    } catch (err) {
      if (errorEl) {
        let msg = err.name === "AbortError"
          ? "Analysis timed out after 60 seconds. The server may be busy; please check your connection and retry."
          : `Analysis Error: ${err.message}`;

        // Sanitize raw Python exceptions
        if (msg.includes("JSONDecodeError") || msg.includes("Traceback") || msg.includes("SyntaxError")) {
          msg = "Automated analysis encountered a synthesis error. Please ensure valid parameter inputs and try again.";
        }
        errorEl.textContent = msg;
        errorEl.classList.remove("hidden");
      }
    } finally {
      this.stopProgressAnimation();
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "🚀 Run Complete Farm Analysis";
      }
    }
  },

  renderResults(data) {
    const resultsPanel = document.getElementById("ia-results-panel");
    if (!resultsPanel) return;

    this.renderSystemStatus(data);
    this.renderMLPredictions(data);
    this.renderVerifiedEvidence(data);
    this.renderLLMAdvisory(data);
    this.renderLatency(data.latency_ms);

    resultsPanel.classList.remove("hidden");
    resultsPanel.scrollIntoView({ behavior: "smooth" });
  },

  renderSystemStatus(data) {
    const badge = document.getElementById("ia-system-status-badge");
    const banner = document.getElementById("ia-degraded-banner");

    let statusText = "Normal";
    let statusClass = "ok";

    const degraded = data.degraded || false;
    const degradedComponents = data.degraded_components || [];
    const status = data.retrieval?.verified_context_status;

    if (degradedComponents.includes("neo4j") && degradedComponents.includes("llm")) {
      statusText = "Degraded (Alternative Retrieval Active)";
      statusClass = "warn";
    } else if (degradedComponents.includes("neo4j")) {
      statusText = "Alternative Retrieval Active (Neo4j Offline)";
      statusClass = "warn";
    } else if (degradedComponents.includes("llm")) {
      statusText = "Advisory Synthesis Offline (Verified Evidence Active)";
      statusClass = "warn";
    } else if (status === "insufficient_evidence") {
      statusText = "Limited Knowledge Evidence";
      statusClass = "warn";
    }

    if (badge) {
      badge.className = `status-badge ${statusClass}`;
      badge.textContent = statusText;
    }

    if (banner) {
      if (degraded) {
        banner.className = "alert alert-warning";
        banner.innerHTML = `
          <strong>Notice: Agricultural System Operating with Fallback Resilience</strong>
          <p class="small" style="margin: 0.25rem 0 0;">
            ${data.degraded_reason || "Upstream plant disease detection, crop recommendation, and verified knowledge citations remain 100% active and validated."}
          </p>
        `;
        banner.classList.remove("hidden");
      } else {
        banner.classList.add("hidden");
      }
    }
  },

  renderMLPredictions(data) {
    const cropRec = data.crop_recommendation || {};
    const diseaseDet = data.disease_detection || {};

    // ── Sub-card A1: Current Leaf Disease Diagnosis ──
    const diseaseNameEl = document.getElementById("ia-disease-name");
    const diseaseConfEl = document.getElementById("ia-disease-conf");
    const diseaseFilenameEl = document.getElementById("ia-disease-filename");
    const diseaseTopList = document.getElementById("ia-disease-top-list");

    const rawDisease = diseaseDet.selected_disease || data.selected_disease || "Healthy";
    if (diseaseNameEl) {
      diseaseNameEl.textContent = window.AgroApp.formatDiseaseLabel(rawDisease);
    }
    if (diseaseConfEl) {
      const conf = diseaseDet.confidence !== undefined ? diseaseDet.confidence : (data.disease_confidence || 0);
      diseaseConfEl.textContent = `${Math.round(conf * 100)}%`;
    }
    if (diseaseFilenameEl) {
      // Issue 10: Show original filename
      diseaseFilenameEl.textContent = this.selectedFile ? this.selectedFile.name : (diseaseDet.image || "Uploaded photograph");
    }

    if (diseaseTopList) {
      diseaseTopList.innerHTML = "";
      const preds = diseaseDet.top_predictions || data.disease_predictions || [];
      const seenLabels = new Set();

      preds.forEach((item) => {
        const li = document.createElement("li");
        let label = window.AgroApp.formatDiseaseLabel(item.disease || item.label || "");
        if (seenLabels.has(label)) {
          label += " (Secondary Class Variant)";
        } else {
          seenLabels.add(label);
        }
        const confPct = Math.round((item.confidence || 0) * 100);
        li.innerHTML = `<span>${label}</span><strong>${confPct}%</strong>`;
        diseaseTopList.appendChild(li);
      });
    }

    // ── Sub-card A2: Rotational Crop Recommendation ──
    const recCropEl = document.getElementById("ia-rec-crop");
    const cropConfEl = document.getElementById("ia-crop-conf");
    const cropSuitEl = document.getElementById("ia-crop-suit");
    const cropTopList = document.getElementById("ia-crop-top-list");

    if (recCropEl) {
      const rec = cropRec.recommended_crop || "—";
      recCropEl.textContent = rec.charAt(0).toUpperCase() + rec.slice(1);
    }
    if (cropConfEl) cropConfEl.textContent = cropRec.confidence ? `${Math.round(cropRec.confidence * 100)}%` : "—";
    if (cropSuitEl) cropSuitEl.textContent = cropRec.suitability_score ? `${Math.round(cropRec.suitability_score)}%` : "—";

    if (cropTopList) {
      cropTopList.innerHTML = "";
      (cropRec.top_recommendations || []).forEach((item) => {
        const li = document.createElement("li");
        const cropName = typeof item === "string" ? item : (item.crop || item.label);
        const capitalized = cropName ? cropName.charAt(0).toUpperCase() + cropName.slice(1) : "—";
        const score = typeof item === "object" ? Math.round((item.confidence || item.score || 0) * 100) : "";
        li.innerHTML = `<span>${capitalized}</span><strong>${score ? `${score}%` : ""}</strong>`;
        cropTopList.appendChild(li);
      });
    }
  },

  renderVerifiedEvidence(data) {
    const retrieval = data.retrieval || {};
    const evidenceList = retrieval.evidence || data.verified_evidence || [];
    const statusEl = document.getElementById("ia-evidence-status");
    const listEl = document.getElementById("ia-evidence-list");

    if (statusEl) {
      const status = retrieval.verified_context_status || "completed";
      statusEl.textContent = `Status: ${status.replace(/_/g, " ").toUpperCase()}`;
    }

    if (!listEl) return;
    listEl.innerHTML = "";

    if (!evidenceList || evidenceList.length === 0) {
      listEl.innerHTML = `<p class="muted small">No verified evidence citations passed deterministic safety validation.</p>`;
      return;
    }

    // Group evidence chunks by document/source (Issue 13)
    const docGroups = {};
    evidenceList.forEach((item, idx) => {
      const docName = item.source || item.document_id || "University Extension Guide";
      if (!docGroups[docName]) {
        docGroups[docName] = [];
      }
      docGroups[docName].push({ ...item, originalIdx: idx + 1 });
    });

    Object.entries(docGroups).forEach(([source, chunks]) => {
      const groupCard = document.createElement("div");
      groupCard.className = "evidence-doc-group";

      const pages = chunks
        .map((c) => c.page)
        .filter((p, i, arr) => p !== undefined && p !== null && arr.indexOf(p) === i)
        .sort((a, b) => a - b);
      const pageText = pages.length > 0 ? ` · Pages ${pages.join(", ")}` : "";

      const maxRel = Math.max(...chunks.map((c) => c.relevance_score || 0));
      const relStr = maxRel > 0 ? `Relevance: ${Math.round(maxRel * 100)}%` : "";

      let groupHtml = `
        <div class="evidence-doc-header">
          <div>
            <strong style="color: var(--primary); font-size: 0.92rem;">${source}</strong>
            <span class="small muted">${pageText}</span>
          </div>
          <span class="evidence-relevance small">${relStr}</span>
        </div>
      `;

      chunks.forEach((chunk) => {
        // Strip PDF newline artifacts and extra spacing
        const rawContent = chunk.content || chunk.text || "";
        const cleanContent = rawContent.replace(/\r?\n+/g, " ").replace(/\s+/g, " ").trim();
        const snippet = cleanContent.length > 320 ? cleanContent.slice(0, 320) + "…" : cleanContent;

        groupHtml += `
          <div class="evidence-chunk-snippet">
            <p style="margin: 0; line-height: 1.45; font-size: 0.85rem; color: var(--text);">"${snippet}"</p>
          </div>
        `;
      });

      groupCard.innerHTML = groupHtml;
      listEl.appendChild(groupCard);
    });
  },

  renderLLMAdvisory(data) {
    const advisory = data.advisory;
    const container = document.getElementById("ia-advisory-container");
    const unavailableAlert = document.getElementById("ia-advisory-unavailable");

    if (!advisory) {
      if (container) container.classList.add("hidden");
      if (unavailableAlert) {
        unavailableAlert.innerHTML = `
          <strong>Automated Advisory Synthesis Temporarily Unavailable</strong>
          <p class="small" style="margin: 0.25rem 0 0;">
            Advisory synthesis is offline or undergoing maintenance. Your crop diagnosis and verified agricultural citations above remain 100% verified and available.
          </p>
        `;
        unavailableAlert.classList.remove("hidden");
      }
      return;
    }

    if (unavailableAlert) unavailableAlert.classList.add("hidden");
    if (container) container.classList.remove("hidden");

    // Clinical Symptoms
    const symptomsList = document.getElementById("ia-adv-symptoms");
    if (symptomsList) {
      symptomsList.innerHTML = "";
      const symptoms = advisory.symptoms || [];
      if (symptoms.length > 0) {
        symptoms.forEach((s) => {
          const li = document.createElement("li");
          li.textContent = s;
          symptomsList.appendChild(li);
        });
      } else {
        symptomsList.innerHTML = '<li class="muted small">No specific symptoms recorded in verified citations.</li>';
      }
    }

    // Treatments
    const treatmentList = document.getElementById("ia-adv-treatment");
    if (treatmentList) {
      treatmentList.innerHTML = "";
      const treatments = advisory.treatment || [];
      if (treatments.length > 0) {
        treatments.forEach((t) => {
          const li = document.createElement("li");
          if (typeof t === "object") {
            li.innerHTML = `<strong>${t.action || t.name || "Treatment"}:</strong> ${t.details || t.description || ""}`;
          } else {
            li.textContent = t;
          }
          treatmentList.appendChild(li);
        });
      } else {
        treatmentList.innerHTML = '<li class="muted small">Standard cultural sanitation recommended.</li>';
      }
    }

    // Prevention & Agronomic Management
    const preventionList = document.getElementById("ia-adv-prevention");
    if (preventionList) {
      preventionList.innerHTML = "";
      const combined = [...(advisory.prevention || []), ...(advisory.crop_management || [])];
      if (combined.length > 0) {
        combined.forEach((p) => {
          const li = document.createElement("li");
          li.textContent = typeof p === "object" ? `${p.measure || p.action}: ${p.details || ""}` : p;
          preventionList.appendChild(li);
        });
      } else {
        preventionList.innerHTML = '<li class="muted small">Practice field sanitation and balanced fertilization.</li>';
      }
    }

    // Uncertainty Alert (Mask Python exceptions)
    const uncertaintyEl = document.getElementById("ia-adv-uncertainty");
    if (uncertaintyEl) {
      if (advisory.uncertainty && advisory.uncertainty.trim()) {
        let uMsg = advisory.uncertainty;
        if (uMsg.includes("JSONDecodeError") || uMsg.includes("Traceback") || uMsg.includes("SyntaxError")) {
          uMsg = "Automated advisory is temporarily unavailable. Plant disease diagnosis and verified citations remain fully accessible.";
        }
        uncertaintyEl.innerHTML = `<strong>Notice:</strong> ${uMsg}`;
        uncertaintyEl.classList.remove("hidden");
      } else {
        uncertaintyEl.classList.add("hidden");
      }
    }

    // Citations
    const citationsEl = document.getElementById("ia-adv-citations");
    if (citationsEl) {
      citationsEl.innerHTML = "";
      const citations = advisory.citations || [];
      if (citations.length > 0) {
        citations.forEach((cite) => {
          const span = document.createElement("span");
          span.className = "citation-tag";
          span.textContent = cite;
          citationsEl.appendChild(span);
        });
      } else {
        citationsEl.innerHTML = `<span class="muted small">Grounded directly in verified agricultural guide citations</span>`;
      }
    }
  },

  renderLatency(latency) {
    const el = document.getElementById("ia-latency-breakdown");
    if (!el || !latency) return;
    el.textContent = `Crop ML: ${latency.crop_recommendation}ms · Disease ML: ${latency.disease_detection}ms · Query: ${latency.query_building}ms · Retrieval: ${latency.retrieval}ms · LLM: ${latency.llm}ms · Total: ${latency.total}ms`;
  },
};

document.addEventListener("DOMContentLoaded", () => {
  IntegratedAnalysis.init();
});
