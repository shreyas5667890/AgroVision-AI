const payloadField = document.getElementById("ml-payload");
const primaryQuery = document.getElementById("primary-query");
const followUpList = document.getElementById("follow-up-list");
const ragResults = document.getElementById("rag-results");
const errorsBox = document.getElementById("qb-errors");

let latestBundle = null;

function showErrors(messages) {
  errorsBox.textContent = messages.join(" ");
  errorsBox.classList.remove("hidden");
}

function hideErrors() {
  errorsBox.classList.add("hidden");
}

function bootstrapPayload() {
  const stored = sessionStorage.getItem("agro_ml_payload");
  if (stored) {
    payloadField.value = JSON.stringify(JSON.parse(stored), null, 2);
    return;
  }
  payloadField.value = JSON.stringify(
    {
      crop: "rice",
      confidence: 0.87,
      top_alternatives: ["maize", "cotton"],
      soil: { nitrogen: 90, phosphorus: 42, potassium: 43, ph: 6.5 },
      weather: { temperature: 25.5, humidity: 80, rainfall: 200 },
      important_features: ["rainfall", "N", "ph"],
    },
    null,
    2
  );
}

async function generateQuery() {
  hideErrors();
  let mlOutput;
  try {
    mlOutput = JSON.parse(payloadField.value);
  } catch {
    showErrors(["Invalid JSON payload"]);
    return false;
  }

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
  latestBundle.follow_up_queries.forEach((query) => {
    const li = document.createElement("li");
    li.textContent = query;
    followUpList.appendChild(li);
  });
  return true;
}

async function retrieveRag() {
  hideErrors();
  if (!latestBundle) {
    showErrors(["Generate a query first"]);
    return false;
  }

  const targetCrop = latestBundle.retrieval_filters?.crop
    || latestBundle.context?.current_crop
    || latestBundle.context?.recommended_crop;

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
    ragResults.innerHTML = `<p class="muted">${result.message}</p>`;
    return false;
  }

  if (!result.chunks.length) {
    ragResults.innerHTML = `<p class="muted">No chunks retrieved. Run <code>python embeddings/create_embedding.py</code> to index PDFs.</p>`;
    return true;
  }

  result.chunks.forEach((chunk) => {
    const div = document.createElement("div");
    div.className = "chunk";
    const source = chunk.metadata?.source || "Knowledge chunk";
    div.innerHTML = `<strong>${source}</strong><p>${chunk.text.slice(0, 600)}${chunk.text.length > 600 ? "…" : ""}</p>`;
    ragResults.appendChild(div);
  });
  return true;
}

document.getElementById("generate-query-btn").addEventListener("click", generateQuery);

document.getElementById("retrieve-rag-btn").addEventListener("click", retrieveRag);

document.getElementById("auto-run-btn").addEventListener("click", async () => {
  const ok = await generateQuery();
  if (ok) await retrieveRag();
});

async function generateAdvisory() {
  hideErrors();
  let mlOutput;
  try {
    mlOutput = JSON.parse(payloadField.value);
  } catch {
    showErrors(["Invalid JSON payload"]);
    return;
  }

  const advisoryPanel = document.getElementById("advisory-panel");
  const loadingIndicator = document.getElementById("advisory-loading");
  const advisoryContent = document.getElementById("advisory-content");

  advisoryPanel.classList.remove("hidden");
  loadingIndicator.classList.remove("hidden");
  advisoryContent.classList.add("hidden");

  try {
    const queryText = primaryQuery && primaryQuery.textContent !== "Run the query builder to see output."
      ? primaryQuery.textContent
      : (mlOutput.user_question || `Advisory for ${mlOutput.crop || mlOutput.current_crop || "crop"}`);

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
      showErrors([data.errors?.query || data.errors?.generation || "Advisory generation failed."]);
      return;
    }

    const resData = data.response || data;

    // Populate Metrics
    document.getElementById("adv-crop").textContent = resData.crop || "Unknown";
    document.getElementById("adv-disease").textContent = resData.predicted_disease || "None (General)";
    document.getElementById("adv-confidence").textContent = resData.confidence !== null && resData.confidence !== undefined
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

    // Uncertainty Alert
    const uncAlert = document.getElementById("adv-uncertainty-alert");
    if (resData.uncertainty && resData.uncertainty.trim()) {
      uncAlert.textContent = resData.uncertainty;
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
        item.innerHTML = `<strong>${t.treatment}</strong><div style="margin-top: 0.3rem;">${chemBadge} ${dose} ${src}</div>`;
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
        li.textContent = p;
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
        item.innerHTML = `<strong>${ev.source}${pageStr}${docStr}</strong><p class="muted" style="margin: 0.2rem 0 0;">"${ev.content}"</p>`;
        citDiv.appendChild(item);
      });
    } else {
      citDiv.innerHTML = '<p class="muted">No citations available.</p>';
    }

    // Raw JSON
    document.getElementById("adv-raw-json").textContent = JSON.stringify(data, null, 2);

  } catch (err) {
    loadingIndicator.classList.add("hidden");
    showErrors([`Advisory generation error: ${err.message}`]);
  }
}

const advisoryBtn = document.getElementById("generate-advisory-btn");
if (advisoryBtn) {
  advisoryBtn.addEventListener("click", generateAdvisory);
}

bootstrapPayload();

if (sessionStorage.getItem("agro_ml_payload")) {
  generateQuery();
}
