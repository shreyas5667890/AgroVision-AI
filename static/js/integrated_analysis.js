/**
 * Integrated Farm Diagnostic & Advisory Controller for AgroVision AI (Phase 12).
 * Connects the unified frontend form to POST /api/analyze.
 */

const IntegratedAnalysis = {
  selectedFile: null,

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
    npk_balance_index: 58.3,
    soil_fertility_index: 0.425,
    current_crop: "Tomato",
    user_question: "What are the recommended evidence-based treatments and organic fungicides?",
    location: "Nashik, Maharashtra",
    season: "Kharif",
    growth_stage: "Vegetative / Flowering",
  },

  init() {
    this.bindEvents();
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
  },

  async submitAnalysis() {
    const errorEl = document.getElementById("ia-errors");
    const submitBtn = document.getElementById("ia-submit-btn");
    const loadingEl = document.getElementById("ia-loading-indicator");
    const resultsPanel = document.getElementById("ia-results-panel");

    if (errorEl) errorEl.classList.add("hidden");

    if (!this.selectedFile) {
      if (errorEl) {
        errorEl.textContent = "Please select or upload a leaf image.";
        errorEl.classList.remove("hidden");
      }
      return;
    }

    // Build multipart FormData
    const formData = new FormData();
    formData.append("image", this.selectedFile);

    // Read all numeric and context fields
    const formEl = document.getElementById("ia-form");
    const inputs = formEl.querySelectorAll("input, textarea, select");
    inputs.forEach((input) => {
      if (input.name && input.value !== "" && input.type !== "file") {
        formData.append(input.name, input.value.trim());
      }
    });

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Running Analysis...";
    }
    if (loadingEl) loadingEl.classList.remove("hidden");
    if (resultsPanel) resultsPanel.classList.add("hidden");

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        const errorMsg = Array.isArray(data.errors)
          ? data.errors.join("; ")
          : (data.errors ? JSON.stringify(data.errors) : "Analysis failed");
        throw new Error(errorMsg);
      }

      this.renderResults(data);
    } catch (err) {
      if (errorEl) {
        errorEl.textContent = `Error: ${err.message}`;
        errorEl.classList.remove("hidden");
      }
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Run Integrated Analysis";
      }
      if (loadingEl) loadingEl.classList.add("hidden");
    }
  },

  renderResults(data) {
    const resultsPanel = document.getElementById("ia-results-panel");
    if (!resultsPanel) return;

    // ── 1. Render System Status ─────────────────────────────────────────
    this.renderSystemStatus(data);

    // ── 2. Render ML Predictions (Crop + Disease) ───────────────────────
    this.renderMLPredictions(data);

    // ── 3. Render Verified Evidence ─────────────────────────────────────
    this.renderVerifiedEvidence(data);

    // ── 4. Render LLM Advisory ──────────────────────────────────────────
    this.renderLLMAdvisory(data);

    // ── 5. Render Latency Instrumentation ───────────────────────────────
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
      statusText = "Degraded (Neo4j & LLM Offline)";
      statusClass = "warn";
    } else if (degradedComponents.includes("neo4j")) {
      statusText = "Degraded Retrieval (Neo4j Offline — Vector & BM25 Active)";
      statusClass = "warn";
    } else if (degradedComponents.includes("llm")) {
      statusText = "LLM Unavailable (ML & Verified Evidence Active)";
      statusClass = "warn";
    } else if (status === "insufficient_evidence") {
      statusText = "Insufficient Knowledge Base Evidence";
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
          <strong>System Running in Degraded Mode</strong>
          <p class="small">${data.degraded_reason || `Degraded backends: ${degradedComponents.join(", ")}. Primary ML models and alternative retrieval continue to serve verified results.`}</p>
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

    // Crop ML elements
    const recCropEl = document.getElementById("ia-rec-crop");
    const cropConfEl = document.getElementById("ia-crop-conf");
    const cropSuitEl = document.getElementById("ia-crop-suit");
    const cropTopList = document.getElementById("ia-crop-top-list");

    if (recCropEl) recCropEl.textContent = cropRec.recommended_crop || "—";
    if (cropConfEl) cropConfEl.textContent = cropRec.confidence ? `${Math.round(cropRec.confidence * 100)}%` : "—";
    if (cropSuitEl) cropSuitEl.textContent = cropRec.suitability_score ? `${Math.round(cropRec.suitability_score * 100)}%` : "—";

    if (cropTopList) {
      cropTopList.innerHTML = "";
      (cropRec.top_recommendations || []).forEach((item) => {
        const li = document.createElement("li");
        const cropName = typeof item === "string" ? item : (item.crop || item.label);
        const score = typeof item === "object" ? Math.round((item.confidence || item.score || 0) * 100) : "";
        li.innerHTML = `<span>${cropName}</span><strong>${score ? `${score}%` : ""}</strong>`;
        cropTopList.appendChild(li);
      });
    }

    // Disease Detection elements
    const diseaseNameEl = document.getElementById("ia-disease-name");
    const diseaseConfEl = document.getElementById("ia-disease-conf");
    const diseaseTopList = document.getElementById("ia-disease-top-list");

    if (diseaseNameEl) diseaseNameEl.textContent = diseaseDet.selected_disease || data.selected_disease || "—";
    if (diseaseConfEl) {
      const conf = diseaseDet.confidence || data.disease_confidence || 0;
      diseaseConfEl.textContent = `${Math.round(conf * 100)}%`;
    }

    if (diseaseTopList) {
      diseaseTopList.innerHTML = "";
      (diseaseDet.top_predictions || data.disease_predictions || []).forEach((item) => {
        const li = document.createElement("li");
        const diseaseLabel = (item.disease || item.label || "").replace(/___/g, " — ").replace(/_/g, " ");
        const confPct = Math.round((item.confidence || 0) * 100);
        li.innerHTML = `<span>${diseaseLabel}</span><strong>${confPct}%</strong>`;
        diseaseTopList.appendChild(li);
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

    if (listEl) {
      listEl.innerHTML = "";
      if (evidenceList.length === 0) {
        listEl.innerHTML = `<p class="muted">No verified evidence chunks passed deterministic validation.</p>`;
        return;
      }

      evidenceList.forEach((item, idx) => {
        const card = document.createElement("div");
        card.className = "evidence-item-card";
        const src = item.source || item.document_id || "Knowledge Base";
        const page = item.page ? ` · Page ${item.page}` : "";
        const rel = item.relevance_score ? `Relevance: ${Math.round(item.relevance_score * 100)}%` : "";
        const provenance = item.provenance?.graph_relation ? ` · Graph: ${item.provenance.graph_relation}` : "";

        card.innerHTML = `
          <div class="evidence-item-header">
            <span class="evidence-badge">Verified #${idx + 1}</span>
            <span class="evidence-source">${src}${page}${provenance}</span>
            <span class="evidence-relevance">${rel}</span>
          </div>
          <p class="evidence-content">${item.content || item.text || ""}</p>
        `;
        listEl.appendChild(card);
      });
    }
  },

  renderLLMAdvisory(data) {
    const advisory = data.advisory;
    const container = document.getElementById("ia-advisory-container");
    const unavailableAlert = document.getElementById("ia-advisory-unavailable");

    if (!advisory) {
      if (container) container.classList.add("hidden");
      if (unavailableAlert) {
        unavailableAlert.innerHTML = `
          <strong>Grounded LLM Advisory Unavailable</strong>
          <p class="small">The LLM synthesis service is currently offline or degraded. Upstream ML predictions and verified citations above remain 100% valid and verified.</p>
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
      (advisory.symptoms || []).forEach((s) => {
        const li = document.createElement("li");
        li.textContent = s;
        symptomsList.appendChild(li);
      });
    }

    // Treatments
    const treatmentList = document.getElementById("ia-adv-treatment");
    if (treatmentList) {
      treatmentList.innerHTML = "";
      (advisory.treatment || []).forEach((t) => {
        const li = document.createElement("li");
        if (typeof t === "object") {
          li.innerHTML = `<strong>${t.action || t.name || "Treatment"}:</strong> ${t.details || t.description || ""}`;
        } else {
          li.textContent = t;
        }
        treatmentList.appendChild(li);
      });
    }

    // Prevention & Agronomic Management
    const preventionList = document.getElementById("ia-adv-prevention");
    if (preventionList) {
      preventionList.innerHTML = "";
      const combined = [...(advisory.prevention || []), ...(advisory.crop_management || [])];
      combined.forEach((p) => {
        const li = document.createElement("li");
        li.textContent = typeof p === "object" ? `${p.measure || p.action}: ${p.details || ""}` : p;
        preventionList.appendChild(li);
      });
    }

    // Uncertainty Alert
    const uncertaintyEl = document.getElementById("ia-adv-uncertainty");
    if (uncertaintyEl) {
      if (advisory.uncertainty && advisory.uncertainty.trim()) {
        uncertaintyEl.innerHTML = `<strong>Uncertainty / Clinical Notice:</strong> ${advisory.uncertainty}`;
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
        citationsEl.innerHTML = `<span class="muted small">Grounded directly in verified evidence chunks</span>`;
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
