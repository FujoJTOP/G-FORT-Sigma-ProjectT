/* ==========================================================================
   ProjectT / G-FORT-Sigma Commercial Portal Controller
   ========================================================================== */

(function () {
  const savedLang = localStorage.getItem("projectt_lang");
  let currentLang = savedLang || ((navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en");
  let activeChartIdx = 0;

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

  /* Interactive Hero Telemetry Console */
  function renderHeroConsole() {
    const selector = document.getElementById("chart-selector");
    const readout = document.getElementById("console-readout");
    if (!selector || !readout) return;

    selector.innerHTML = CHARTS_DATA.map((c, idx) => `
      <button type="button" class="chart-chip ${idx === activeChartIdx ? "active" : ""}" data-chart-idx="${idx}">
        <span class="chart-chip-name">${c.short}</span>
        <span class="chart-chip-meta">${c.params} · ${c.prec}</span>
      </button>
    `).join("");

    selector.querySelectorAll(".chart-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeChartIdx = Number(btn.getAttribute("data-chart-idx"));
        renderHeroConsole();
      });
    });

    const c = CHARTS_DATA[activeChartIdx];
    readout.innerHTML = `
      <div class="readout-header">
        <span class="readout-model">${c.name}</span>
        <span class="readout-vram tabular">${c.params} · ${c.prec}</span>
      </div>
      <p class="readout-desc">${currentLang === "zh" ? c.roleZh : c.roleEn}</p>
      <div class="vram-meter-row tabular">
        <span>${t("vramCapLabel")}</span>
        <span style="color:#FFFFFF;font-weight:700;">${c.vramGiB} / 11.00 GiB (${c.vramPct}%)</span>
      </div>
      <div class="vram-track">
        <div class="vram-fill" style="width:${c.vramPct}%"></div>
      </div>
    `;
  }

  /* 4 Enterprise Capability Pillars */
  function renderPillars() {
    const grid = document.getElementById("pillars-grid");
    if (!grid) return;
    grid.innerHTML = PILLARS_DATA.map((p) => `
      <article class="pillar-card">
        <div>
          <div class="pillar-top">
            <span class="pillar-num">${p.num}</span>
            <span class="pillar-stat tabular">${currentLang === "zh" ? p.statZh : p.statEn}</span>
          </div>
          <h3>${currentLang === "zh" ? p.titleZh : p.titleEn}</h3>
          <p>${currentLang === "zh" ? p.descZh : p.descEn}</p>
        </div>
        <div class="pillar-tags">
          ${(currentLang === "zh" ? p.tagsZh : p.tagsEn).map((tg) => `<span class="micro-tag">${tg}</span>`).join("")}
        </div>
      </article>
    `).join("");
  }

  /* Cloud APIs vs ProjectT Comparison Matrix */
  function renderComparison() {
    const tbody = document.getElementById("compare-tbody");
    if (!tbody) return;
    tbody.innerHTML = COMPARE_ROWS.map((r) => `
      <tr>
        <td class="col-dim">${currentLang === "zh" ? r.dimZh : r.dimEn}</td>
        <td class="col-cloud">
          <span class="badge-bad">${currentLang === "zh" ? r.cloudBadgeZh : r.cloudBadgeEn}</span>
          <div>${currentLang === "zh" ? r.cloudZh : r.cloudEn}</div>
        </td>
        <td class="col-projectt">
          <span class="badge-good">${currentLang === "zh" ? r.projBadgeZh : r.projBadgeEn}</span>
          <div>${currentLang === "zh" ? r.projZh : r.projEn}</div>
        </td>
      </tr>
    `).join("");
  }

  /* Benchmark & Formal Tabs */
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
                  <td class="mono tabular cell-strong" style="color:var(--brand);">${currentLang === "zh" ? r.peakZh : r.peakEn}</td>
                  <td>${currentLang === "zh" ? r.mechZh : r.mechEn}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    }

    const fmEl = document.getElementById("tab-formal");
    if (fmEl) {
      const hdrs = currentLang === "zh"
        ? ["Lean 4.36.0 源码模块", "所属套件", "审计定理数", "机器证明核心范围", "公理核验"]
        : ["Lean 4.36.0 Module", "Suite", "Audited Scope", "Proven Mathematical Guarantees", "Axiom Audit"];
      fmEl.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr>${hdrs.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
            <tbody>
              ${LEAN_MODULES.map((m) => `
                <tr>
                  <td class="cell-strong mono"><a href="${REPO_BLOB}/${m.path}" target="_blank" rel="noopener noreferrer">${m.file} ↗</a></td>
                  <td class="mono">${currentLang === "zh" ? m.suiteZh : m.suiteEn}</td>
                  <td class="mono tabular cell-strong">${currentLang === "zh" ? m.countZh : m.countEn}</td>
                  <td>${currentLang === "zh" ? m.scopeZh : m.scopeEn}</td>
                  <td><span class="status-pill verified"><span class="status-dot"></span>0 sorryAx</span></td>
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
                  <td class="mono">${currentLang === "zh" ? r.testedZh : r.testedEn}</td>
                  <td class="mono tabular"><span class="status-pill caution"><span class="status-dot"></span>${currentLang === "zh" ? r.telZh : r.telEn}</span></td>
                  <td>${currentLang === "zh" ? r.remZh : r.remEn}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    }
  }

  function renderVramStrip() {
    const strip = document.getElementById("vram-strip");
    if (!strip) return;
    strip.innerHTML = VRAM_FLOORS.map((f) => `
      <div class="vram-tile ${f.featured ? "featured" : ""}">
        <div class="vram-tag">${currentLang === "zh" ? f.tagZh : f.tagEn}</div>
        <div class="vram-val tabular">${f.range}</div>
        <div class="vram-desc">${currentLang === "zh" ? f.descZh : f.descEn}</div>
      </div>
    `).join("");
  }

  function renderEmbodied() {
    const tbody = document.getElementById("embodied-tbody");
    if (!tbody) return;
    tbody.innerHTML = EMBODIED_DATA.map((e) => `
      <tr>
        <td class="cell-strong">${currentLang === "zh" ? e.trackZh : e.trackEn}</td>
        <td class="mono" style="font-size:12px;">${currentLang === "zh" ? e.baseZh : e.baseEn}</td>
        <td class="mono tabular cell-strong" style="color:var(--verified);">${currentLang === "zh" ? e.gfortZh : e.gfortEn}</td>
        <td>${currentLang === "zh" ? e.detailZh : e.detailEn}</td>
      </tr>
    `).join("");
  }

  function renderPublications() {
    const grid = document.getElementById("pub-grid");
    if (!grid) return;
    grid.innerHTML = PUBLICATIONS_DATA.map((p) => `
      <article class="pub-card ${p.featured ? "featured" : ""}">
        <div>
          <div class="pub-meta" style="margin-bottom:10px;">
            <span class="pub-badge">${currentLang === "zh" ? p.badgeZh : p.badgeEn}</span>
          </div>
          <h3 class="pub-title">${p.title}</h3>
          <p class="pub-desc">${currentLang === "zh" ? p.descZh : p.descEn}</p>
        </div>
        <div class="pub-links">
          <a class="btn ${p.featured ? "btn-white" : "btn-outline"} btn-sm" href="${p.pdf}" target="_blank" rel="noopener noreferrer">${p.pdf2 ? "Paper III PDF ↗" : "PDF ↗"}</a>
          ${p.pdf2 ? `<a class="btn btn-outline btn-sm" href="${p.pdf2}" target="_blank" rel="noopener noreferrer">Paper IV PDF ↗</a>` : ""}
          ${p.tex ? `<a class="btn ${p.featured ? "btn-ghost-white" : "btn-outline"} btn-sm" href="${p.tex}" target="_blank" rel="noopener noreferrer">LaTeX ↗</a>` : ""}
        </div>
      </article>
    `).join("");
  }

  function renderFigures() {
    const grid = document.getElementById("figure-grid");
    if (!grid) return;
    grid.innerHTML = FIGURES_DATA.map((fig, idx) => `
      <article class="figure-card" data-fig-idx="${idx}" tabindex="0" role="button">
        <div class="figure-thumb">
          <img src="${fig.src}" alt="${currentLang === "zh" ? fig.titleZh : fig.titleEn}" loading="lazy" />
        </div>
        <div class="figure-meta">
          <div class="figure-tag">${currentLang === "zh" ? fig.tagZh : fig.tagEn}</div>
          <h4 class="figure-title">${currentLang === "zh" ? fig.titleZh : fig.titleEn}</h4>
          <p class="figure-cap">${currentLang === "zh" ? fig.capZh : fig.capEn}</p>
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

  function renderRoadmap() {
    const grid = document.getElementById("roadmap-grid");
    if (!grid) return;
    grid.innerHTML = ROADMAP_STAGES.map((s) => `
      <article class="roadmap-card">
        <div class="roadmap-top">
          <span class="roadmap-code">${currentLang === "zh" ? s.codeZh : s.codeEn}</span>
          <span class="roadmap-pill ${s.active ? "active" : ""}">${currentLang === "zh" ? s.statusZh : s.statusEn}</span>
        </div>
        <h3>${currentLang === "zh" ? s.titleZh : s.titleEn}</h3>
        <p>${currentLang === "zh" ? s.descZh : s.descEn}</p>
        <ul class="roadmap-specs">
          ${s.specs.map((item) => `<li>→ ${item}</li>`).join("")}
        </ul>
      </article>
    `).join("");
  }

  function renderCode() {
    const bib = document.getElementById("bibtex-code");
    if (bib) bib.textContent = BIBTEX_TEXT;
    const repro = document.getElementById("repro-code");
    if (repro) repro.textContent = REPRO_COMMANDS;
  }

  function renderAll() {
    applyStaticI18n();
    renderHeroConsole();
    renderPillars();
    renderComparison();
    renderBenchmarks();
    renderVramStrip();
    renderEmbodied();
    renderPublications();
    renderFigures();
    renderRoadmap();
    renderCode();
  }

  /* Lightbox */
  const modal = document.getElementById("figure-modal");
  const modalImg = document.getElementById("modal-img");
  const modalTitle = document.getElementById("modal-title");
  const modalCaption = document.getElementById("modal-caption");
  const modalClose = document.getElementById("modal-close");

  function openLightbox(idx) {
    const fig = FIGURES_DATA[idx];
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

  /* Language Toggle */
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentLang = btn.getAttribute("data-lang");
      localStorage.setItem("projectt_lang", currentLang);
      renderAll();
    });
  });

  /* Tabs */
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
      const el = document.getElementById(btn.getAttribute("data-copy-target"));
      if (!el) return;
      try {
        await navigator.clipboard.writeText(el.textContent);
      } catch (_) {
        const range = document.createRange();
        range.selectNodeContents(el);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand("copy");
        sel.removeAllRanges();
      }
      btn.textContent = t("copiedBtn");
      setTimeout(() => { btn.textContent = t("copyBtn"); }, 1600);
    });
  });

  /* Mobile Nav */
  const mobileBtn = document.getElementById("mobile-menu-btn");
  const navLinks = document.getElementById("nav-links");
  if (mobileBtn && navLinks) {
    mobileBtn.addEventListener("click", () => navLinks.classList.toggle("open"));
    navLinks.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => navLinks.classList.remove("open")));
  }

  /* Scrollspy */
  const sections = Array.from(document.querySelectorAll("section[id]"));
  const navAnchors = Array.from(document.querySelectorAll(".nav-links a"));
  window.addEventListener("scroll", () => {
    const pos = window.scrollY + 120;
    let activeId = sections[0] ? sections[0].id : "";
    for (const sec of sections) {
      if (sec.offsetTop <= pos) activeId = sec.id;
    }
    navAnchors.forEach((a) => {
      a.classList.toggle("active", a.getAttribute("href") === `#${activeId}`);
    });
  }, { passive: true });

  renderAll();
})();
