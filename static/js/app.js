/** Shared frontend utilities for AgroVision AI */

const AgroApp = {
  healthCache: null,

  async fetchHealth() {
    if (this.healthCache) return this.healthCache;
    try {
      const res = await fetch("/api/health");
      this.healthCache = await res.json();
      return this.healthCache;
    } catch {
      return { status: "error", services: {} };
    }
  },

  updateNavStatus(data) {
    const el = document.getElementById("nav-status");
    if (!el) return;

    const services = data?.services || {};
    const available = Object.values(services).filter((s) => s.available).length;
    const total = Object.keys(services).length || 3;

    const dot = el.querySelector(".status-dot");
    const text = el.querySelector(".status-text");

    dot.classList.remove("loading", "ok", "warn", "error");
    if (data.status === "error") {
      dot.classList.add("error");
      text.textContent = "Offline";
    } else if (available === total) {
      dot.classList.add("ok");
      text.textContent = `${available}/${total} online`;
    } else {
      dot.classList.add("warn");
      text.textContent = `${available}/${total} online`;
    }
  },

  renderServiceCards(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    this.fetchHealth().then((data) => {
      this.updateNavStatus(data);
      const services = data.services || {};
      container.innerHTML = "";

      Object.entries(services).forEach(([key, svc]) => {
        const card = document.createElement("div");
        card.className = `status-card ${svc.available ? "online" : "offline"}`;
        card.innerHTML = `
          <span class="status-dot ${svc.available ? "ok" : "error"}"></span>
          <div>
            <strong>${svc.label}</strong>
            <p class="muted">${svc.available ? "Ready" : "Unavailable — check setup"}</p>
          </div>
        `;
        container.appendChild(card);
      });
    });
  },

  highlightNav() {
    const path = window.location.pathname;
    const map = {
      "/": "home",
      "/crop-recommendation": "crop",
      "/disease-detection": "disease",
      "/query-builder": "query",
    };
    const page = map[path];
    if (!page) return;

    document.querySelectorAll(".nav-link").forEach((link) => {
      link.classList.toggle("active", link.dataset.page === page);
    });
  },

  capitalize(str) {
    if (!str) return "";
    return str.charAt(0).toUpperCase() + str.slice(1);
  },

  formatDiseaseLabel(name) {
    if (!name) return "";
    let clean = name.replace(/___/g, " — ");
    clean = clean.replace(/_+/g, " ");
    return clean
      .split(" ")
      .filter((w) => w.length > 0)
      .map((w) => {
        if (w === "—") return "—";
        return w.charAt(0).toUpperCase() + w.slice(1).toLowerCase();
      })
      .join(" ");
  },
};

document.addEventListener("DOMContentLoaded", () => {
  AgroApp.highlightNav();
  AgroApp.fetchHealth().then((data) => AgroApp.updateNavStatus(data));
});

window.AgroApp = AgroApp;
