/* ==========================================================================
   ProjectT / G-FORT-Sigma Interactive Portal Controller
   ========================================================================== */

(function () {
  let currentLang = localStorage.getItem("projectt_lang") || "en";
  let currentLeanFilter = "all";

  function t(key) {
    return (I18N[currentLang] && I18N[currentLang][key]) || I18N.en[key] || key;
  }

  function applyStaticI18n() {
    document.documentElement.lang = currentLang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      const val = t(key);
      if (el.getAttribute("data-i18n-html") === "true") {
        el.innerHTML = val;
      } else {
        el.textContent = val;
      }
    });

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-lang") === currentLang);
    });
  }

  function renderChartsTable() {
    const tbody = document.getElementById("charts-tbody");
    if (!tbody) return;
    tbody.innerHTML = CHARTS_DATA.map((c) => `
      <tr>
        <td class="cell-strong mono">${c.name}</td>
        <td class="mono tabular cell-strong">${c.params}</td>
        <td class="mono">${c.prec}</td>
        <td>${currentLang === "zh" ? c.roleZh : c.roleEn}</td>
        <td style="min-width:130px;">
          <div class="bar-track" aria-label="${c.params}">
            <div class="bar-fill" style="width:${c.pct}%"></div>
          </div>
        </td>
      </tr>
    `).join("");
  }

  function renderVramFloors() {
    const grid = document.getElementById("vram-floor-grid");
    if (!grid) return;
    grid.innerHTML = VRAM_FLOORS.map((f) => `
      <div class="vram-floor-item ${f.highlight ? "highlighted" : ""}">
        <div>
          <div class="vram-floor-tag">${currentLang === "zh" ? f.tagZh : f.tagEn}</div>
          <div class="vram-floor-range tabular">${f.range}</div>
        </div>
        <div class="vram-floor-desc">${currentLang === "zh" ? f.descZh : f.descEn}</div>
      </div>
    `).join("");
  }

  function renderLeanTable() {
    const tbody = document.getElementById("lean-tbody");
    if (!tbody) return;
    const rows = LEAN_MODULES.filter((m) => currentLeanFilter === "all" || m.suite === currentLeanFilter);
    tbody.innerHTML = rows.map((m) => `
      <tr>
        <td class="cell-strong mono">
          <a href="${REPO_BLOB}/${m.path}" target="_blank" rel="noopener noreferrer">${m.file} ↗</a>
        </td>
        <td class="mono">${currentLang === "zh" ? m.suiteZh : m.suiteEn}</td>
        <td class="mono tabular cell-strong">${m.count}</td>
        <td>${currentLang === "zh" ? m.scopeZh : m.scopeEn}</td>
        <td><span class="status-pill verified"><span class="status-dot"></span>0 sorryAx</span></td>
      </tr>
    `).join("");
  }

  function renderFigures() {
    const grid = document.getElementById("figure-grid");
    if (!grid) return;
    grid.innerHTML = FIGURES_DATA.map((fig, idx) => `
      <article class="figure-card" data-fig-idx="${idx}" tabindex="0" role="button" aria-label="${currentLang === "zh" ? fig.titleZh : fig.titleEn}">
        <div class="figure-thumb-wrap">
          <img src="${fig.src}" alt="${currentLang === "zh" ? fig.titleZh : fig.titleEn}" loading="lazy" />
        </div>
        <div class="figure-meta">
          <div class="figure-tag">${currentLang === "zh" ? fig.tagZh : fig.tagEn}</div>
          <h4 class="figure-title">${currentLang === "zh" ? fig.titleZh : fig.titleEn}</h4>
          <p class="figure-caption">${currentLang === "zh" ? fig.capZh : fig.capEn}</p>
        </div>
      </article>
    `).join("");

    grid.querySelectorAll(".figure-card").forEach((card) => {
      const openHandler = () => openLightbox(Number(card.getAttribute("data-fig-idx")));
      card.addEventListener("click", openHandler);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openHandler();
        }
      });
    });
  }

  function renderPublications() {
    const list = document.getElementById("pub-list");
    if (!list) return;
    list.innerHTML = PUBLICATIONS_DATA.map((p) => `
      <div class="pub-row">
        <div class="pub-badge ${p.isMono ? "monograph" : ""}">${currentLang === "zh" ? p.badgeZh : p.badgeEn}</div>
        <div>
          <h3 class="pub-title">${p.title}</h3>
          <p class="pub-desc">${currentLang === "zh" ? p.descZh : p.descEn}</p>
        </div>
        <div class="pub-actions">
          <a class="btn btn-secondary btn-sm" href="${p.pdf}" target="_blank" rel="noopener noreferrer">PDF ↗</a>
          ${p.tex ? `<a class="btn btn-secondary btn-sm" href="${p.tex}" target="_blank" rel="noopener noreferrer">LaTeX ↗</a>` : ""}
        </div>
      </div>
    `).join("");
  }

  function renderCodeBlocks() {
    const bibEl = document.getElementById("bibtex-code");
    if (bibEl) bibEl.textContent = BIBTEX_TEXT;
    const reproEl = document.getElementById("repro-code");
    if (reproEl) reproEl.textContent = REPRO_COMMANDS;
  }

  function renderBenchmarks() {
    const svEl = document.getElementById("tab-selfverif");
    if (svEl) {
      const cfg = BENCHMARK_TABS.selfVerif;
      const hdrs = currentLang === "zh" ? cfg.headersZh : cfg.headersEn;
      svEl.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr>${hdrs.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
            <tbody>
              ${cfg.rows.map((r) => `
                <tr>
                  <td class="cell-strong">${currentLang === "zh" ? r.scopeZh : r.scopeEn}</td>
                  <td class="mono tabular">${currentLang === "zh" ? r.prunedZh : r.prunedEn}</td>
                  <td class="mono tabular"><span class="status-pill verified"><span class="status-dot"></span>${currentLang === "zh" ? r.cleanZh : r.cleanEn}</span></td>
                  <td class="mono tabular cell-strong">${currentLang === "zh" ? r.recallZh : r.recallEn}</td>
                  <td>${currentLang === "zh" ? r.noteZh : r.noteEn}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    }

    const scEl = document.getElementById("tab-scaling");
    if (scEl) {
      const cfg = BENCHMARK_TABS.scaling;
      const hdrs = currentLang === "zh" ? cfg.headersZh : cfg.headersEn;
      scEl.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr>${hdrs.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
            <tbody>
              ${cfg.rows.map((r) => `
                <tr>
                  <td class="cell-strong">${currentLang === "zh" ? r.scopeZh : r.scopeEn}</td>
                  <td class="mono tabular">${r.prog}</td>
                  <td class="mono tabular cell-strong" style="color:var(--accent-primary);">${r.peak}</td>
                  <td>${currentLang === "zh" ? r.mechZh : r.mechEn}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    }

    const wEl = document.getElementById("tab-walls");
    if (wEl) {
      const cfg = BENCHMARK_TABS.walls;
      const hdrs = currentLang === "zh" ? cfg.headersZh : cfg.headersEn;
      wEl.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr>${hdrs.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
            <tbody>
              ${cfg.rows.map((r) => `
                <tr>
                  <td class="cell-strong">${currentLang === "zh" ? r.scopeZh : r.scopeEn}</td>
                  <td class="mono">${r.tested}</td>
                  <td class="mono tabular"><span class="status-pill caution"><span class="status-dot"></span>${r.telemetry}</span></td>
                  <td>${currentLang === "zh" ? r.remedyZh : r.remedyEn}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    }
  }

  function renderEmbodiedTable() {
    const tbody = document.getElementById("embodied-tbody");
    if (!tbody) return;
    tbody.innerHTML = EMBODIED_DATA.map((e) => `
      <tr>
        <td class="cell-strong">${currentLang === "zh" ? e.trackZh : e.trackEn}</td>
        <td class="mono" style="font-size:12px;">${currentLang === "zh" ? e.baseZh : e.baseEn}</td>
        <td class="mono tabular cell-strong" style="color:var(--accent-verified);">${currentLang === "zh" ? e.gfortZh : e.gfortEn}</td>
        <td>${currentLang === "zh" ? e.detailZh : e.detailEn}</td>
      </tr>
    `).join("");
  }

  function renderRoadmap() {
    const grid = document.getElementById("roadmap-grid");
    if (!grid) return;
    grid.innerHTML = ROADMAP_STAGES.map((s) => `
      <div class="roadmap-stage">
        <div class="roadmap-stage-header">
          <span class="stage-code">${currentLang === "zh" ? s.codeZh : s.codeEn}</span>
          <span class="stage-status ${s.active ? "active" : ""}">${currentLang === "zh" ? s.statusZh : s.statusEn}</span>
        </div>
        <h3>${currentLang === "zh" ? s.titleZh : s.titleEn}</h3>
        <p>${currentLang === "zh" ? s.descZh : s.descEn}</p>
        <ul class="stage-models">
          ${s.models.map((m) => `<li>→ ${m}</li>`).join("")}
        </ul>
      </div>
    `).join("");
  }

  function renderAll() {
    applyStaticI18n();
    renderChartsTable();
    renderVramFloors();
    renderLeanTable();
    renderBenchmarks();
    renderFigures();
    renderEmbodiedTable();
    renderPublications();
    renderRoadmap();
    renderCodeBlocks();
  }

  /* Lightbox */
  const modal = document.getElementById("figure-modal");
  const modalImg = document.getElementById("modal-img");
  const modalTitle = document.getElementById("modal-title");
  const modalCaption = document.getElementById("modal-caption");
  const modalClose = document.getElementById("modal-close");

  function openLightbox(index) {
    const fig = FIGURES_DATA[index];
    if (!fig || !modal) return;
    modalImg.src = fig.src;
    modalImg.alt = currentLang === "zh" ? fig.titleZh : fig.titleEn;
    modalTitle.textContent = currentLang === "zh" ? fig.titleZh : fig.titleEn;
    modalCaption.textContent = currentLang === "zh" ? fig.capZh : fig.capEn;
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    if (!modal) return;
    modal.classList.remove("open");
    document.body.style.overflow = "";
  }

  if (modalClose) modalClose.addEventListener("click", closeLightbox);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  /* Language Switching */
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentLang = btn.getAttribute("data-lang");
      localStorage.setItem("projectt_lang", currentLang);
      renderAll();
    });
  });

  /* Lean Module Filter */
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentLeanFilter = btn.getAttribute("data-filter");
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderLeanTable();
    });
  });

  /* Benchmark Tabs */
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-tab");
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const panel = document.getElementById(targetId);
      if (panel) panel.classList.add("active");
    });
  });

  /* Copy Buttons */
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.getAttribute("data-copy-target");
      const el = document.getElementById(targetId);
      if (!el) return;
      try {
        await navigator.clipboard.writeText(el.textContent);
        btn.textContent = t("copiedBtn");
        setTimeout(() => {
          btn.textContent = t("copyBtn");
        }, 1600);
      } catch (_) {
        const range = document.createRange();
        range.selectNodeContents(el);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand("copy");
        sel.removeAllRanges();
        btn.textContent = t("copiedBtn");
        setTimeout(() => {
          btn.textContent = t("copyBtn");
        }, 1600);
      }
    });
  });

  /* Mobile Nav */
  const mobileBtn = document.getElementById("mobile-menu-btn");
  const navLinks = document.getElementById("nav-links");
  if (mobileBtn && navLinks) {
    mobileBtn.addEventListener("click", () => {
      navLinks.classList.toggle("open");
    });
    navLinks.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => navLinks.classList.remove("open"));
    });
  }

  /* Active Section Scrollspy */
  const sections = Array.from(document.querySelectorAll("section[id]"));
  const navAnchors = Array.from(document.querySelectorAll(".nav-links a"));
  window.addEventListener("scroll", () => {
    const pos = window.scrollY + 110;
    let currentId = sections[0] ? sections[0].id : "";
    for (const sec of sections) {
      if (sec.offsetTop <= pos) currentId = sec.id;
    }
    navAnchors.forEach((a) => {
      a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
    });
  }, { passive: true });

  renderAll();
})();
