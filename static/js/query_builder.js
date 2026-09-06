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

  const autoQuery = sessionStorage.getItem("agro_auto_query");
  primaryQuery.textContent = autoQuery || latestBundle.primary_query;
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

  const response = await fetch("/api/rag/retrieve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: primaryQuery.textContent,
      crop: latestBundle.context.recommended_crop,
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

bootstrapPayload();

if (sessionStorage.getItem("agro_ml_payload")) {
  generateQuery();
}
