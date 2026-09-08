const form = document.getElementById("disease-form");
const uploadZone = document.getElementById("upload-zone");
const imageInput = document.getElementById("image-input");
const previewImage = document.getElementById("preview-image");
const uploadPlaceholder = document.getElementById("upload-placeholder");
const detectBtn = document.getElementById("detect-btn");
const clearBtn = document.getElementById("clear-btn");
const resultsPanel = document.getElementById("disease-results");
const errorsBox = document.getElementById("disease-errors");
const queryBtn = document.getElementById("disease-to-query-btn");

let selectedFile = null;
let latestResult = null;

function showErrors(messages) {
  errorsBox.textContent = messages.join(" ");
  errorsBox.classList.remove("hidden");
}

function hideErrors() {
  errorsBox.classList.add("hidden");
  errorsBox.textContent = "";
}

function setFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showErrors(["Please select a valid image file"]);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showErrors(["Image must be under 10 MB"]);
    return;
  }

  hideErrors();
  selectedFile = file;
  detectBtn.disabled = false;

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewImage.classList.remove("hidden");
    uploadPlaceholder.classList.add("hidden");
  };
  reader.readAsDataURL(file);
}

uploadZone.addEventListener("click", () => imageInput.click());

imageInput.addEventListener("change", () => {
  if (imageInput.files[0]) setFile(imageInput.files[0]);
});

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("drag-over");
});

uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("drag-over");
});

uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});

clearBtn.addEventListener("click", () => {
  selectedFile = null;
  latestResult = null;
  imageInput.value = "";
  previewImage.classList.add("hidden");
  uploadPlaceholder.classList.remove("hidden");
  resultsPanel.classList.add("hidden");
  detectBtn.disabled = true;
  hideErrors();
});

function renderResults(data) {
  latestResult = data;
  resultsPanel.classList.remove("hidden");

  const label = window.AgroApp.formatDiseaseLabel(data.predicted_disease);
  document.getElementById("disease-name").textContent = label;

  const confPct = (data.confidence * 100).toFixed(1);
  document.getElementById("disease-confidence").textContent = `${confPct}%`;
  document.getElementById("disease-model").textContent = data.model.name;
  document.getElementById("disease-filename").textContent = selectedFile ? selectedFile.name : data.image;

  document.getElementById("disease-bar").style.width = `${Math.min(data.confidence * 100, 100)}%`;

  const list = document.getElementById("disease-top-list");
  list.innerHTML = "";
  const seenLabels = new Set();
  data.top_predictions.forEach((item, i) => {
    const li = document.createElement("li");
    let formatted = window.AgroApp.formatDiseaseLabel(item.disease);
    if (seenLabels.has(formatted)) {
      formatted += " (Secondary Class Variant)";
    } else {
      seenLabels.add(formatted);
    }
    li.textContent = `${i + 1}. ${formatted} — ${(item.confidence * 100).toFixed(1)}%`;
    list.appendChild(li);
  });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile) return;
  hideErrors();

  detectBtn.disabled = true;
  detectBtn.textContent = "Analyzing...";

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/api/disease-detection/predict", {
      method: "POST",
      body: formData,
    });
    const result = await response.json();

    if (!response.ok || !result.success) {
      showErrors(result.errors || ["Detection failed"]);
      return;
    }
    renderResults(result.prediction);
  } catch (err) {
    showErrors([err.message]);
  } finally {
    detectBtn.disabled = false;
    detectBtn.textContent = "Analyze Image";
  }
});

queryBtn.addEventListener("click", () => {
  if (!latestResult) return;
  const parts = latestResult.predicted_disease.split("___");
  const rawCrop = parts[0] ? parts[0].replace(/__/g, " ").replace(/_/g, " ").trim() : null;
  const rawDis = parts[1] ? parts[1].replace(/_/g, " ").trim() : latestResult.predicted_disease;

  const payload = {
    context_type: "disease_detection",
    current_crop: rawCrop,
    detected_disease: rawDis,
    disease_predictions: latestResult.top_predictions.map((p) => ({
      disease: p.disease,
      confidence: p.confidence,
    })),
    user_question: "What are the causes, symptoms, and treatment options?",
    soil: null,
    weather: null,
    location: null,
    season: null,
    growth_stage: null,
    recommended_crop: null,
  };
  sessionStorage.setItem("agro_ml_payload", JSON.stringify(payload, null, 2));
  window.location.href = "/query-builder";
});
