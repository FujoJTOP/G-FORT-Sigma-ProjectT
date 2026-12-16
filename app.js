/* ==========================================================================
   ProjectT Multi-Page Shell, Kinetic Animations & Clean-Route Controller
   Zero .html extensions in any link; works identically on localhost & GitHub Pages
   ========================================================================== */

(function () {
  const BASE = document.body.getAttribute("data-base") || "./";
  const PAGE = document.body.getAttribute("data-page") || "home";
  const savedLang = localStorage.getItem("projectt_lang");
  let lang = savedLang || ((navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en");

  let activeChartIdx = 0;
  let isAutoPaging = true;
  let isEvicting = false;
  let pagingTimer = null;
  let leanFilter = "all";
  let activeVerTab = "self";
  let activeNewsVideoId = "q2_raised";
  let openRoadmapPhases = new Set(["phase-3", "phase-final"]);
  let openAcc = new Set([0]);

  const url = (route) => `${BASE}${route}`;
  const t = (k) => (COPY[lang] && COPY[lang][k]) || COPY.en[k] || k;

  const BRAND_MARK_SVG = `
    <svg class="brand-mark" viewBox="0 0 64 64" fill="none" aria-hidden="true">
      <g stroke="currentColor" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M32 24.8 V12.3 Q32 8.5 35.29 10.4 L41.91 14.2 Q45.2 16.1 45.2 19.9 V24.4"/>
        <path d="M32 24.8 V12.3 Q32 8.5 35.29 10.4 L41.91 14.2 Q45.2 16.1 45.2 19.9 V24.4" transform="rotate(60 32 32)"/>
        <path d="M32 24.8 V12.3 Q32 8.5 35.29 10.4 L41.91 14.2 Q45.2 16.1 45.2 19.9 V24.4" transform="rotate(120 32 32)"/>
        <path d="M32 24.8 V12.3 Q32 8.5 35.29 10.4 L41.91 14.2 Q45.2 16.1 45.2 19.9 V24.4" transform="rotate(180 32 32)"/>
        <path d="M32 24.8 V12.3 Q32 8.5 35.29 10.4 L41.91 14.2 Q45.2 16.1 45.2 19.9 V24.4" transform="rotate(240 32 32)"/>
        <path d="M32 24.8 V12.3 Q32 8.5 35.29 10.4 L41.91 14.2 Q45.2 16.1 45.2 19.9 V24.4" transform="rotate(300 32 32)"/>
      </g>
    </svg>
  `;

  /* Shared Header & Footer Injection */
  function renderShellChrome() {
    const header = document.getElementById("site-header");
    if (header) {
      const navParent = PAGE.startsWith("research") ? "research" : PAGE;
      header.innerHTML = `
        <div class="container nav-inner">
          <a href="${BASE}" class="brand" aria-label="ProjectT Home">
            ${BRAND_MARK_SVG}
            <span class="brand-wordmark">
              <span class="brand-name">ProjectT</span>
              <span class="brand-sigma">${t("brandSub")}</span>
            </span>
          </a>
          <nav id="nav-pills" class="nav-pills" aria-label="Primary Navigation">
            ${SITE_NAV.map((n) => `
              <a href="${url(n.route)}" class="${navParent === n.id ? "active" : ""}">${n.live ? `<span class="nav-live-dot"></span>` : ""}${lang === "zh" ? n.zh : n.en}</a>
            `).join("")}
          </nav>
          <div class="nav-right">
            <div class="lang-pill" role="group" aria-label="Language">
              <button type="button" class="lang-btn ${lang === "en" ? "active" : ""}" data-lang="en">EN</button>
              <button type="button" class="lang-btn ${lang === "zh" ? "active" : ""}" data-lang="zh">中文</button>
            </div>
            <a class="pill-btn pill-dark pill-sm nav-cta-hide" href="${REPO_URL}" target="_blank" rel="noopener noreferrer">
              <span>${t("navCta")}</span><span class="arrow">↗</span>
            </a>
            <button type="button" id="mobile-menu-btn" class="mobile-menu-btn">${t("menuBtn")}</button>
          </div>
        </div>
      `;

      header.querySelectorAll(".lang-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          lang = btn.getAttribute("data-lang");
          localStorage.setItem("projectt_lang", lang);
          renderAll();
        });
      });

      const mb = header.querySelector("#mobile-menu-btn");
      const np = header.querySelector("#nav-pills");
      if (mb && np) mb.addEventListener("click", () => np.classList.toggle("open"));
    }

    const footer = document.getElementById("site-footer");
    if (footer) {
      footer.innerHTML = `
        <div class="container">
          <div class="footer-top">
            <div>
              <a href="${BASE}" class="brand" style="color:var(--ink-on-dark);">
                ${BRAND_MARK_SVG}
                <span class="brand-wordmark">
                  <span class="brand-name">ProjectT</span>
                  <span class="brand-sigma" style="color:var(--ink-on-dark-muted);">${t("brandSub")}</span>
                </span>
              </a>
              <p class="footer-mission">${t("footerMission")}</p>
              <div style="display:flex;gap:10px;flex-wrap:wrap;">
                <a class="pill-btn pill-light pill-sm" href="${REPO_URL}" target="_blank" rel="noopener noreferrer">${t("footerCta1")}</a>
                <a class="pill-btn pill-ghost-dark pill-sm" href="${ZENODO_DOI}" target="_blank" rel="noopener noreferrer">${t("footerCta2")}</a>
              </div>
            </div>
            <div id="footer-accordion" class="footer-accordion">
              ${FOOTER_ACCORDION.map((g, idx) => `
                <div class="acc-item ${openAcc.has(idx) ? "open" : ""}" data-acc="${idx}">
                  <button type="button" class="acc-trigger" aria-expanded="${openAcc.has(idx)}">
                    <span>${lang === "zh" ? g.titleZh : g.titleEn}</span>
                    <span class="acc-icon">+</span>
                  </button>
                  <div class="acc-panel">
                    <ul class="acc-links">
                      ${g.links.map((lk) => `
                        <li><a href="${lk.ext ? lk.href : url(lk.route)}" ${lk.ext ? 'target="_blank" rel="noopener noreferrer"' : ""}>${lang === "zh" ? lk.zh : lk.en}</a></li>
                      `).join("")}
                    </ul>
                  </div>
                </div>
              `).join("")}
            </div>
          </div>
          <div class="footer-bottom">
            <span>${t("footerCopy")}</span>
            <span>${t("footerPi")}</span>
          </div>
        </div>
      `;

      footer.querySelectorAll(".acc-trigger").forEach((btn) => {
        btn.addEventListener("click", () => {
          const item = btn.closest(".acc-item");
          const idx = Number(item.getAttribute("data-acc"));
          if (openAcc.has(idx)) { openAcc.delete(idx); item.classList.remove("open"); btn.setAttribute("aria-expanded", "false"); }
          else { openAcc.add(idx); item.classList.add("open"); btn.setAttribute("aria-expanded", "true"); }
        });
      });
    }
  }

  /* Reusable Kinetic 6-Chart Atlas Manifold */
  function buildAtlasMarkup() {
    return `
      <div class="atlas-stage reveal is-visible">
        <div class="atlas-grid">
          <div class="atlas-copy">
            <div>
              <div class="atlas-meta-row">
                <span class="atlas-badge">${t("atlasBadge")}</span>
                <button type="button" id="atlas-play-btn" class="atlas-play-btn"></button>
              </div>
              <h2 id="atlas-active-title" class="atlas-title"></h2>
              <p id="atlas-active-desc" class="atlas-desc"></p>
            </div>
            <div class="stage-telemetry">
              <div class="vram-bar-meta tabular">
                <span>${t("atlasVramLbl")}</span>
                <strong id="atlas-vram-val"></strong>
              </div>
              <div class="vram-track"><div id="atlas-vram-fill" class="vram-fill"></div></div>
              <div id="atlas-pills" class="stage-pills"></div>
            </div>
          </div>
          <div class="atlas-visual">
            <svg id="manifold-svg" class="manifold-svg" viewBox="0 0 480 380" role="img" aria-label="6-Chart Atlas Paging Manifold"></svg>
            <div class="stage-status-bar tabular">
              <span id="atlas-bus-status"></span>
              <span>41.474B ATLAS</span>
            </div>
          </div>
        </div>
      </div>
    `;
  }

  function updateAtlasStage() {
    const c = CHARTS_DATA[activeChartIdx];
    const titleEl = document.getElementById("atlas-active-title");
    if (!titleEl) return;

    const descEl = document.getElementById("atlas-active-desc");
    const vramValEl = document.getElementById("atlas-vram-val");
    const vramFillEl = document.getElementById("atlas-vram-fill");
    const pillsEl = document.getElementById("atlas-pills");
    const statusEl = document.getElementById("atlas-bus-status");
    const svgEl = document.getElementById("manifold-svg");
    const playBtn = document.getElementById("atlas-play-btn");

    if (playBtn) {
      playBtn.textContent = isAutoPaging ? `❚❚ ${t("atlasPlay")}` : `▶ ${t("atlasPaused")}`;
      playBtn.onclick = () => {
        isAutoPaging = !isAutoPaging;
        if (isAutoPaging) startAutoPaging(); else stopAutoPaging();
        updateAtlasStage();
      };
    }

    titleEl.textContent = c.name;
    if (descEl) descEl.textContent = lang === "zh" ? c.roleZh : c.roleEn;

    const dispGiB = isEvicting ? "0.0079 GiB" : c.vramGiB;
    const dispPct = isEvicting ? 1.5 : c.vramPct;
    if (vramValEl) vramValEl.textContent = `${dispGiB} / 11.00 GiB`;
    if (vramFillEl) {
      vramFillEl.style.width = `${dispPct}%`;
      vramFillEl.classList.toggle("evicting", isEvicting);
    }
    if (statusEl) {
      statusEl.textContent = isEvicting ? t("atlasEvicting") : t("atlasReady");
      statusEl.style.color = isEvicting ? "#34D399" : "";
    }

    if (pillsEl) {
      pillsEl.innerHTML = CHARTS_DATA.map((item, idx) => `
        <button type="button" class="chart-pill ${idx === activeChartIdx ? "active" : ""}" data-idx="${idx}">${item.short} · ${item.params}</button>
      `).join("");
      pillsEl.querySelectorAll(".chart-pill").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-idx"));
          if (idx !== activeChartIdx) { triggerEvictionSwitch(idx); startAutoPaging(); }
        });
      });
    }

    if (svgEl) {
      const cx = 240, cy = 190, coreR = 54, circ = 2 * Math.PI * coreR;
      const dashOffset = circ * (1 - dispPct / 100);
      svgEl.innerHTML = `
        <circle cx="${cx}" cy="${cy}" r="144" class="orbit-ring" />
        <circle cx="${cx}" cy="${cy}" r="88" class="orbit-ring-inner" />
        ${CHARTS_DATA.map((item, idx) => `<line x1="${item.x}" y1="${item.y}" x2="${cx}" y2="${cy}" class="bus-line ${idx === activeChartIdx && !isEvicting ? "active" : ""}" />`).join("")}
        <g>
          <circle cx="${cx}" cy="${cy}" r="${coreR}" fill="#141517" stroke="#2D3139" stroke-width="4" />
          <circle cx="${cx}" cy="${cy}" r="${coreR}" class="core-ring-progress ${isEvicting ? "evicting" : ""}" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${dashOffset.toFixed(1)}" />
          <text x="${cx}" y="${cy - 8}" text-anchor="middle" fill="#FFFFFF" font-family="JetBrains Mono, monospace" font-size="14" font-weight="700">${isEvicting ? "0.008" : c.vramNum.toFixed(2)}</text>
          <text x="${cx}" y="${cy + 9}" text-anchor="middle" fill="#8FC1EE" font-family="JetBrains Mono, monospace" font-size="9.5">GiB VRAM</text>
          <text x="${cx}" y="${cy + 24}" text-anchor="middle" fill="#76746C" font-family="JetBrains Mono, monospace" font-size="8.5">${t("atlasCoreCap")}</text>
        </g>
        ${CHARTS_DATA.map((item, idx) => {
          const act = idx === activeChartIdx;
          return `<g class="manifold-node ${act ? "active" : ""}" data-idx="${idx}" transform="translate(${item.x}, ${item.y})">
            <rect x="-56" y="-23" width="112" height="46" rx="10" class="node-bg" />
            <text x="0" y="-3" text-anchor="middle" fill="${act ? "#FFFFFF" : "#D5D3CA"}" font-size="11" font-weight="600">${item.short}</text>
            <text x="0" y="13" text-anchor="middle" fill="${act ? "#8FC1EE" : "#8B8981"}" font-size="9.5">${item.params} · ${item.prec}</text>
          </g>`;
        }).join("")}
      `;
      svgEl.querySelectorAll(".manifold-node").forEach((node) => {
        node.addEventListener("click", () => {
          const idx = Number(node.getAttribute("data-idx"));
          if (idx !== activeChartIdx) { triggerEvictionSwitch(idx); startAutoPaging(); }
        });
      });
    }
  }

  function triggerEvictionSwitch(nextIdx) {
    isEvicting = true;
    updateAtlasStage();
    setTimeout(() => {
      activeChartIdx = nextIdx;
      isEvicting = false;
      updateAtlasStage();
    }, 340);
  }

  function startAutoPaging() {
    stopAutoPaging();
    if (!isAutoPaging || !document.getElementById("manifold-svg")) return;
    pagingTimer = setInterval(() => triggerEvictionSwitch((activeChartIdx + 1) % CHARTS_DATA.length), 4600);
  }

  function stopAutoPaging() {
    if (pagingTimer) { clearInterval(pagingTimer); pagingTimer = null; }
  }

  function pagerHtml(prev, next) {
    return `
      <div class="container"><div class="hairline-rule"></div></div>
      <section class="chapter-pager">
        <div class="container">
          <div class="pager-grid">
            ${prev ? `<a class="pager-card" href="${url(prev.route)}"><span class="pager-dir">← ${t("prevLabel")}</span><span class="pager-title">${lang === "zh" ? prev.zh : prev.en}</span></a>` : `<div></div>`}
            ${next ? `<a class="pager-card next" href="${url(next.route)}"><span class="pager-dir">${t("nextLabel")} →</span><span class="pager-title">${lang === "zh" ? next.zh : next.en}</span></a>` : `<div></div>`}
          </div>
        </div>
      </section>
    `;
  }

  function crumbHtml(items) {
    return `
      <nav class="breadcrumb" aria-label="Breadcrumb">
        <a href="${BASE}">${t("homeCrumb")}</a>
        ${items.map((it) => `<span class="sep">/</span>${it.route ? `<a href="${url(it.route)}">${it.label}</a>` : `<span>${it.label}</span>`}`).join("")}
      </nav>
    `;
  }

  const PAGE_TITLES = {
    home: { en: "ProjectT · Toward the Future — AGI / ASI Research", zh: "ProjectT · 走向未来 — 致力于 AGI / ASI 的小型科研项目" },
    news: { en: "Latest News & Live Videos · ProjectT", zh: "最新消息与实验实录 · ProjectT" },
    vision: { en: "Vision & Honesty Covenant · ProjectT", zh: "愿景与诚实公约 · ProjectT" },
    architecture: { en: "G-FORT-Σ Architecture · ProjectT", zh: "G-FORT-Σ 系统架构 · ProjectT" },
    proofs: { en: "Pure Lean 4 Proofs · ProjectT", zh: "Lean 4 形式化证明库 · ProjectT" },
    verification: { en: "Autonomous Self-Verification · ProjectT", zh: "零误报自主自验证 · ProjectT" },
    embodied: { en: "Embodied 3D Control · ProjectT", zh: "3D 具身物理控制 · ProjectT" },
    research: { en: "The Limits of Emergence · ProjectT", zh: "《涌现的极限》研究体系 · ProjectT" },
    "research-emergence": { en: "Emergence & Cloud Limits · ProjectT", zh: "涌现相变与云端障碍 · ProjectT" },
    "research-asi": { en: "AGI Existence & ASI Dichotomy · ProjectT", zh: "AGI 存在定理与 ASI 二分法 · ProjectT" },
    roadmap: { en: "Macro AGI Roadmap: Path to Open-World AGI · ProjectT", zh: "宏观演进路线图：通往 AGI（开放世界）诞生 · ProjectT" }
  };

  function buildNewsCarouselMarkup(isHome) {
    return `
      <div class="carousel-viewport" id="news-carousel-viewport">
        <div class="carousel-track">
          ${NEWS_CARDS.map((card, idx) => `
            <article class="gnews-card" tabindex="0" role="button" data-card-idx="${idx}" data-track-id="${card.id}">
              <div class="gnews-media">
                <video muted loop playsinline autoplay preload="metadata">
                  <source src="${url(card.video)}" type="video/mp4" />
                </video>
                <div class="gnews-media-scrim"></div>
                <span class="gnews-media-chip">${card.chip}</span>
              </div>
              <div class="gnews-date tabular">${lang === "zh" ? card.dateZh : card.dateEn}</div>
              <h3 class="gnews-title">${lang === "zh" ? card.titleZh : card.titleEn}</h3>
              <p class="gnews-summary">${lang === "zh" ? card.summaryZh : card.summaryEn}</p>
              <div class="gnews-footer">
                <span class="gnews-cta-pill">${isHome ? (lang === "zh" ? "查看实录" : "Watch") : t("carouselReadBtn")}</span>
              </div>
            </article>
          `).join("")}
        </div>
      </div>
      <div class="carousel-controls">
        <div class="carousel-pill-nav" role="group" aria-label="Carousel Navigation">
          <button type="button" class="carousel-arrow-btn" id="carousel-prev" aria-label="Previous">←</button>
          <button type="button" class="carousel-arrow-btn" id="carousel-next" aria-label="Next">→</button>
        </div>
        ${isHome ? `<a class="pill-btn pill-stone pill-sm" href="${url("news/")}"><span>${t("homeNewsAll")}</span><span class="arrow">→</span></a>` : `<span class="mono" style="font-size:11.5px;color:var(--ink-muted);">${NEWS_CARDS.length} ${lang === "zh" ? "项近期 30fps 实验实录" : "recent 30fps rollouts"}</span>`}
      </div>
    `;
  }

  function bindNewsCarousel(isHome) {
    const vp = document.getElementById("news-carousel-viewport");
    const prevBtn = document.getElementById("carousel-prev");
    const nextBtn = document.getElementById("carousel-next");
    if (!vp) return;

    const STEP = 332; /* 304px card + 28px gap */
    let targetScroll = 0;

    const maxScroll = () => Math.max(0, vp.scrollWidth - vp.clientWidth);
    const updateBtns = () => {
      const mx = maxScroll();
      if (prevBtn) prevBtn.disabled = targetScroll <= 2;
      if (nextBtn) nextBtn.disabled = targetScroll >= mx - 4;
    };

    if (prevBtn) {
      prevBtn.onclick = () => {
        targetScroll = Math.max(0, targetScroll - STEP);
        vp.scrollTo({ left: targetScroll, behavior: "smooth" });
        updateBtns();
      };
    }
    if (nextBtn) {
      nextBtn.onclick = () => {
        targetScroll = Math.min(maxScroll(), targetScroll + STEP);
        vp.scrollTo({ left: targetScroll, behavior: "smooth" });
        updateBtns();
      };
    }

    vp.addEventListener("scroll", () => {
      if (Math.abs(vp.scrollLeft - targetScroll) > STEP * 1.1) {
        targetScroll = vp.scrollLeft;
        updateBtns();
      }
    }, { passive: true });
    updateBtns();

    vp.querySelectorAll(".gnews-card").forEach((card) => {
      const handler = () => {
        const idx = Number(card.getAttribute("data-card-idx"));
        if (isHome) {
          window.location.href = `${url("news/")}#${NEWS_CARDS[idx].id}`;
        } else {
          openDispatchModal(idx);
        }
      };
      card.addEventListener("click", handler);
      card.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); handler(); } });
    });
  }

  function openDispatchModal(cardIdx) {
    const card = NEWS_CARDS[cardIdx];
    const d = NEWS_DISPATCHES[card.dispatchIdx] || NEWS_DISPATCHES[0];
    const modal = ensureModal();
    const body = modal.querySelector("#modal-body-slot");
    modal.querySelector("#modal-title").textContent = lang === "zh" ? d.titleZh : d.titleEn;
    body.className = "dispatch-modal-body";
    body.innerHTML = `
      <video class="dispatch-modal-video" controls autoplay loop muted playsinline>
        <source src="${url(card.video)}" type="video/mp4" />
      </video>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span class="tag-chip prussian" style="margin:0;">${lang === "zh" ? d.tagZh : d.tagEn}</span>
        <span class="mono" style="font-size:12px;color:var(--ink-muted);">${d.date}</span>
      </div>
      <p style="margin:0;font-size:14.5px;color:var(--ink-secondary);line-height:1.65;">${lang === "zh" ? d.leadZh : d.leadEn}</p>
      <ul class="dispatch-bullets" style="margin:0;">
        ${(lang === "zh" ? d.bulletsZh : d.bulletsEn).map((b) => `<li>${b}</li>`).join("")}
      </ul>
      <div class="dispatch-actions">
        <button type="button" class="pill-btn pill-dark pill-sm" id="modal-load-compare">${t("newsHeroCta1")} →</button>
        <a class="pill-btn pill-stone pill-sm" href="${REPO_BLOB}/${d.reportPath}" target="_blank" rel="noopener noreferrer">${t("newsReportBtn")}</a>
      </div>
    `;
    const cmpBtn = body.querySelector("#modal-load-compare");
    if (cmpBtn) {
      cmpBtn.onclick = () => {
        modal.classList.remove("open");
        document.body.style.overflow = "";
        activeNewsVideoId = card.id;
        renderPageMain();
        observeReveals();
        const st = document.getElementById("video-studio");
        if (st) st.scrollIntoView({ behavior: "smooth", block: "start" });
      };
    }
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  /* ========================================================================
     Per-Page Minimalist Content Renderers (Zero Clutter, 1 Focus Per Page)
     ======================================================================== */
  function renderPageMain() {
    const main = document.getElementById("page-main");
    if (!main) return;

    if (PAGE === "home") {
      main.innerHTML = `
        <section class="hero">
          <div class="container">
            <div class="hero-statement-wrap reveal is-visible">
              <a class="news-banner-pill" href="${url("news/")}">
                <span class="news-banner-tag">${t("homeBannerTag")}</span>
                <span>${t("homeBannerText")}</span>
              </a>
              <div class="hero-kicker"><span class="pulse-dot"></span><span>${t("homeKicker")}</span></div>
              <h1 class="hero-headline">${t("homeHeadline")}</h1>
              <div class="hero-actions">
                <a class="pill-btn pill-dark" href="${url("news/")}"><span>${lang === "zh" ? "查看最新进展与视频" : "Latest News & Videos"}</span><span class="arrow">→</span></a>
                <a class="pill-btn pill-stone" href="${url("vision/")}">${t("homeCta1")}</a>
                <a class="pill-btn pill-stone" href="${url("research/")}">${t("homeCta2")}</a>
              </div>
            </div>
            ${buildAtlasMarkup()}
          </div>
        </section>

        <div class="container"><div class="hairline-rule"></div></div>

        <section class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <span class="section-eyebrow">${t("homeNewsEyebrow")}</span>
                <h2 class="section-title">${t("homeNewsTitle")}</h2>
              </div>
            </div>
            ${buildNewsCarouselMarkup(true)}
          </div>
        </section>

        <div class="container"><div class="hairline-rule"></div></div>

        <section class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <span class="section-eyebrow">${t("homeHlEyebrow")}</span>
                <h2 class="section-title">${t("homeHlTitle")}</h2>
              </div>
              <a class="pill-btn pill-stone pill-sm" href="${url("research/")}"><span>${t("homeHlMore")}</span><span class="arrow">→</span></a>
            </div>
            <div class="highlights-grid">
              ${HOME_HIGHLIGHTS.map((h, i) => `
                <article class="highlight-card reveal reveal-delay-${i}">
                  <div>
                    <div class="hl-meta"><span>${lang === "zh" ? h.catZh : h.catEn}</span><span>${h.tag}</span></div>
                    <div class="hl-metric tabular">${h.metric}</div>
                    <h3 class="hl-card-title">${lang === "zh" ? h.titleZh : h.titleEn}</h3>
                    <p class="hl-card-desc">${lang === "zh" ? h.descZh : h.descEn}</p>
                  </div>
                  <a class="hl-link" href="${url(h.route)}"><span>${lang === "zh" ? h.ctaZh : h.ctaEn}</span><span class="arrow">→</span></a>
                </article>
              `).join("")}
            </div>
          </div>
        </section>

        <div class="container"><div class="hairline-rule"></div></div>

        <section class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <span class="section-eyebrow">${t("homeDoorsEyebrow")}</span>
                <h2 class="section-title">${t("homeDoorsTitle")}</h2>
                <p class="section-lead">${t("homeDoorsLead")}</p>
              </div>
            </div>
            <div class="pillars-grid">
              ${HOME_DOORS.map((d, i) => `
                <a class="pillar-tile reveal reveal-delay-${i % 3}" href="${url(d.route)}">
                  <div>
                    <div class="pillar-svg-wrap">${d.svg}</div>
                    <h3>${lang === "zh" ? d.titleZh : d.titleEn}</h3>
                    <p>${lang === "zh" ? d.descZh : d.descEn}</p>
                  </div>
                  <div class="pillar-foot">${lang === "zh" ? d.footZh : d.footEn}</div>
                </a>
              `).join("")}
            </div>
          </div>
        </section>
      `;
    }

    else if (PAGE === "news") {
      if (window.location.hash) {
        const hId = window.location.hash.slice(1);
        if (NEWS_VIDEO_TRACKS.some((tr) => tr.id === hId)) activeNewsVideoId = hId;
      }
      const track = NEWS_VIDEO_TRACKS.find((tr) => tr.id === activeNewsVideoId) || NEWS_VIDEO_TRACKS[0];
      const isPair = track.videos.length > 1;
      main.innerHTML = `
        <section class="subpage-hero" style="padding-bottom:24px;">
          <div class="container">
            ${crumbHtml([{ label: t("newsCrumb") }])}
            <div class="news-hero-stage reveal is-visible">
              <video class="news-hero-video" autoplay loop muted playsinline preload="auto">
                <source src="${url("assets/news/q2_01_full_gfort.mp4")}" type="video/mp4" />
              </video>
              <div class="news-hero-scrim"></div>
              <div class="news-hero-content">
                <div>
                  <div class="news-hero-kicker"><span class="pulse-dot"></span><span>${t("newsHeroKicker")}</span></div>
                  <h1 class="news-hero-title">${t("newsHeroTitle")}</h1>
                  <p class="news-hero-desc">${t("newsHeroDesc")}</p>
                  <div style="display:flex;gap:10px;flex-wrap:wrap;">
                    <a class="pill-btn pill-light pill-sm" href="#video-studio"><span>${t("newsHeroCta1")}</span><span class="arrow">→</span></a>
                    <a class="pill-btn pill-ghost-dark pill-sm" href="#dispatch-log">${t("newsHeroCta2")}</a>
                  </div>
                </div>
                <div class="news-hero-metrics tabular">
                  <div class="news-hero-chip"><div class="news-hero-chip-v">${t("newsK1V")}</div><div class="news-hero-chip-l">${t("newsK1L")}</div></div>
                  <div class="news-hero-chip"><div class="news-hero-chip-v" style="color:#6EE7B7;">${t("newsK2V")}</div><div class="news-hero-chip-l">${t("newsK2L")}</div></div>
                  <div class="news-hero-chip"><div class="news-hero-chip-v" style="color:#8FC1EE;">${t("newsK3V")}</div><div class="news-hero-chip-l">${t("newsK3L")}</div></div>
                  <div class="news-hero-chip"><div class="news-hero-chip-v">${t("newsK4V")}</div><div class="news-hero-chip-l">${t("newsK4L")}</div></div>
                </div>
              </div>
            </div>
          </div>
        </section>

        <!-- Floating Sticky Pill Jump-Nav -->
        <div class="jump-nav-wrap">
          <div class="jump-nav-pill" role="navigation" aria-label="News Sections">
            <a href="#latest-stories" class="active">${t("jumpCarousel")}</a>
            <a href="#video-studio">${t("jumpStudio")}</a>
            <a href="#dispatch-log">${t("jumpLog")}</a>
          </div>
        </div>

        <!-- DeepMind-Inspired Horizontal Peek Video News Carousel -->
        <section id="latest-stories" class="section" style="padding-top:44px;">
          <div class="container">
            <div class="section-header reveal is-visible">
              <div>
                <span class="section-eyebrow">${t("carouselEyebrow")}</span>
                <h2 class="section-title">${t("carouselTitle")}</h2>
              </div>
            </div>
            ${buildNewsCarouselMarkup(false)}
          </div>
        </section>

        <div class="container"><div class="hairline-rule"></div></div>

        <section id="video-studio" class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <span class="section-eyebrow">${t("newsStudioEyebrow")}</span>
                <h2 class="section-title">${t("newsStudioTitle")}</h2>
              </div>
              ${isPair ? `<button type="button" id="sync-play-btn" class="pill-btn pill-dark pill-sm">▶ ${t("newsSyncBtn")}</button>` : ""}
            </div>

            <div class="video-lab reveal">
              <div class="video-lab-bar">
                <div class="video-track-pills">
                  ${NEWS_VIDEO_TRACKS.map((tr) => `
                    <button type="button" class="chart-pill ${tr.id === track.id ? "active" : ""}" data-track-id="${tr.id}">
                      ${lang === "zh" ? tr.pillZh : tr.pillEn}
                    </button>
                  `).join("")}
                </div>
              </div>

              <div class="video-pair-grid ${isPair ? "" : "single-col"}">
                ${track.videos.map((v, i) => `
                  <div class="video-pane">
                    <div class="video-pane-head">
                      <span>${lang === "zh" ? v.badgeZh : v.badgeEn}</span>
                      <span class="tag-chip ${v.badgeClass}" style="margin:0;">30fps · H.264</span>
                    </div>
                    <video id="news-vid-${i}" controls loop muted playsinline preload="auto">
                      <source src="${url(v.src)}" type="video/mp4" />
                    </video>
                    <div class="video-pane-foot">${lang === "zh" ? v.capZh : v.capEn}</div>
                  </div>
                `).join("")}
              </div>

              <div class="video-lab-summary">
                <div>
                  <h3>${lang === "zh" ? track.titleZh : track.titleEn}</h3>
                  <p>${lang === "zh" ? track.descZh : track.descEn}</p>
                </div>
                <div class="video-lab-metrics tabular">
                  ${track.metrics.map((m) => `<div>· ${m}</div>`).join("")}
                </div>
              </div>
            </div>
          </div>
        </section>

        <div class="container"><div class="hairline-rule"></div></div>

        <section id="dispatch-log" class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <span class="section-eyebrow">${t("newsLogEyebrow")}</span>
                <h2 class="section-title">${t("newsLogTitle")}</h2>
              </div>
            </div>

            <div class="dispatch-list">
              ${NEWS_DISPATCHES.map((d) => `
                <article class="dispatch-row reveal">
                  <div class="dispatch-meta tabular">
                    <span>${d.date}</span>
                    <span class="tag-chip prussian" style="align-self:flex-start;margin:0;">${lang === "zh" ? d.tagZh : d.tagEn}</span>
                  </div>
                  <div>
                    <h3 class="dispatch-title">${lang === "zh" ? d.titleZh : d.titleEn}</h3>
                    <p class="dispatch-lead">${lang === "zh" ? d.leadZh : d.leadEn}</p>
                    <ul class="dispatch-bullets">
                      ${(lang === "zh" ? d.bulletsZh : d.bulletsEn).map((b) => `<li>${b}</li>`).join("")}
                    </ul>
                    <div class="dispatch-actions">
                      <button type="button" class="pill-btn pill-dark pill-sm jump-vid-btn" data-track-id="${d.videoId}">${t("newsWatchBtn")}</button>
                      <a class="pill-btn pill-stone pill-sm" href="${REPO_BLOB}/${d.reportPath}" target="_blank" rel="noopener noreferrer">${t("newsReportBtn")}</a>
                    </div>
                  </div>
                </article>
              `).join("")}
            </div>
          </div>
        </section>

        ${pagerHtml({ route: "", en: "Home", zh: "首页" }, { route: "vision/", en: "Vision & Covenant", zh: "愿景与诚实公约" })}
      `;

      main.querySelectorAll(".video-lab [data-track-id], .jump-vid-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeNewsVideoId = btn.getAttribute("data-track-id");
          const isJump = btn.classList.contains("jump-vid-btn");
          renderPageMain();
          observeReveals();
          if (isJump) {
            const studio = document.getElementById("video-studio");
            if (studio) studio.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        });
      });

      const syncBtn = document.getElementById("sync-play-btn");
      if (syncBtn) {
        syncBtn.addEventListener("click", () => {
          const vids = Array.from(main.querySelectorAll(".video-pane video"));
          vids.forEach((v) => { v.currentTime = 0; v.play().catch(() => {}); });
        });
      }

      const jumpLinks = Array.from(main.querySelectorAll(".jump-nav-pill a"));
      jumpLinks.forEach((a) => {
        a.addEventListener("click", () => {
          jumpLinks.forEach((l) => l.classList.remove("active"));
          a.classList.add("active");
        });
      });
    }

    else if (PAGE === "vision") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "愿景" : "Vision" }])}
            <h1 class="subpage-title">${t("visTitle")}</h1>
            <p class="subpage-lead">${t("visLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container essay-grid reveal">
            <div>
              <div class="essay-side-label">${t("visQ1Label")}</div>
              <blockquote class="essay-side-quote">${t("visQ1Quote")}</blockquote>
            </div>
            <div class="essay-prose">
              <p>${t("visP1")}</p>
              <p>${t("visP2")}</p>
            </div>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="essay-grid reveal">
              <div>
                <div class="essay-side-label">${t("visQ2Label")}</div>
                <blockquote class="essay-side-quote">${t("visQ2Quote")}</blockquote>
              </div>
              <div class="essay-prose"><p>${t("visP3")}</p></div>
            </div>
            <div class="covenant-note reveal" style="margin-top:44px;">
              <span class="covenant-label"><span class="covenant-dot"></span><span>${t("covLabel")}</span></span>
              <p class="covenant-body">${t("covBody")}</p>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "", en: "Home", zh: "首页" }, { route: "architecture/", en: "G-FORT-Σ Architecture", zh: "G-FORT-Σ 系统架构" })}
      `;
    }

    else if (PAGE === "architecture") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "系统架构" : "Architecture" }])}
            <h1 class="subpage-title">${t("archTitle")}</h1>
            <p class="subpage-lead">${t("archLead")}</p>
          </div>
        </section>
        <section class="section-tight">
          <div class="container">${buildAtlasMarkup()}</div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <h2 class="section-title">${t("archVramHead")}</h2>
                <p class="section-lead">${t("archVramLead")}</p>
              </div>
            </div>
            <div class="vram-grid reveal">
              ${VRAM_FLOORS.map((f) => `
                <div class="vram-card ${f.featured ? "featured" : ""}">
                  <div class="vram-card-k">${lang === "zh" ? f.tagZh : f.tagEn}</div>
                  <div class="vram-card-v tabular">${f.range}</div>
                  <div class="vram-card-d">${lang === "zh" ? f.descZh : f.descEn}</div>
                </div>
              `).join("")}
            </div>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="section-header reveal">
              <div>
                <h2 class="section-title">${t("archCmpHead")}</h2>
                <p class="section-lead">${t("archCmpLead")}</p>
              </div>
            </div>
            <div class="compare-ledger reveal">
              <div class="compare-head"><span>${t("cmpH1")}</span><span>${t("cmpH2")}</span><span class="proj-col">${t("cmpH3")}</span></div>
              ${COMPARE_ROWS.map((r) => `
                <div class="compare-row">
                  <div class="cmp-dim">${lang === "zh" ? r.dimZh : r.dimEn}</div>
                  <div class="cmp-cell"><span class="tag-chip rust">${lang === "zh" ? r.cTagZh : r.cTagEn}</span><div>${lang === "zh" ? r.cDescZh : r.cDescEn}</div></div>
                  <div class="cmp-cell proj"><span class="tag-chip sage">${lang === "zh" ? r.pTagZh : r.pTagEn}</span><div>${lang === "zh" ? r.pDescZh : r.pDescEn}</div></div>
                </div>
              `).join("")}
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "vision/", en: "Vision & Covenant", zh: "愿景与诚实公约" }, { route: "proofs/", en: "Pure Lean 4 Proofs", zh: "Lean 4 形式化证明" })}
      `;
    }

    else if (PAGE === "proofs") {
      const filtered = LEAN_MODULES.filter((m) => leanFilter === "all" || m.group === leanFilter);
      const hdrs = lang === "zh"
        ? ["Lean 4.36.0 模块", "套件", "规模", "机器证明核心范围", "核验"]
        : ["Lean 4.36.0 Module", "Suite", "Audited Scope", "Mathematical Guarantees", "Audit"];
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "形式化证明" : "Formal Proofs" }])}
            <h1 class="subpage-title">${t("proofTitle")}</h1>
            <p class="subpage-lead">${t("proofLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="filter-bar">
              <button type="button" class="filter-pill ${leanFilter === "all" ? "active" : ""}" data-f="all">${t("fAll")}</button>
              <button type="button" class="filter-pill ${leanFilter === "core" ? "active" : ""}" data-f="core">${t("fCore")}</button>
              <button type="button" class="filter-pill ${leanFilter === "series" ? "active" : ""}" data-f="series">${t("fSeries")}</button>
            </div>
            <div class="table-card reveal is-visible">
              <table class="data-table">
                <thead><tr>${hdrs.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
                <tbody>
                  ${filtered.map((m) => `
                    <tr>
                      <td class="cell-strong mono"><a href="${REPO_BLOB}/${m.path}" target="_blank" rel="noopener noreferrer" style="color:var(--accent-prussian);">${m.file} ↗</a></td>
                      <td class="mono">${lang === "zh" ? m.suiteZh : m.suiteEn}</td>
                      <td class="mono tabular cell-strong">${lang === "zh" ? m.countZh : m.countEn}</td>
                      <td>${lang === "zh" ? m.scopeZh : m.scopeEn}</td>
                      <td><span class="tag-chip sage" style="margin:0;">0 sorryAx</span></td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "architecture/", en: "G-FORT-Σ Architecture", zh: "G-FORT-Σ 系统架构" }, { route: "verification/", en: "Autonomous Verification", zh: "零误报自验证" })}
      `;
      main.querySelectorAll(".filter-pill").forEach((b) => {
        b.addEventListener("click", () => { leanFilter = b.getAttribute("data-f"); renderPageMain(); observeReveals(); });
      });
    }

    else if (PAGE === "verification") {
      const renderVerTable = () => {
        if (activeVerTab === "self") {
          const cfg = BENCHMARK_TABS.selfVerif;
          return `<div class="table-card"><table class="data-table"><thead><tr>${(lang === "zh" ? cfg.headersZh : cfg.headersEn).map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>
            ${cfg.rows.map((r) => `<tr><td class="cell-strong">${lang === "zh" ? r.sZh : r.sEn}</td><td class="mono tabular">${lang === "zh" ? r.pZh : r.pEn}</td><td><span class="tag-chip sage" style="margin:0;">${lang === "zh" ? r.cZh : r.cEn}</span></td><td class="mono tabular cell-strong">${lang === "zh" ? r.rZh : r.rEn}</td><td>${lang === "zh" ? r.nZh : r.nEn}</td></tr>`).join("")}
          </tbody></table></div>`;
        }
        if (activeVerTab === "scale") {
          const cfg = BENCHMARK_TABS.scaling;
          return `<div class="table-card"><table class="data-table"><thead><tr>${(lang === "zh" ? cfg.headersZh : cfg.headersEn).map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>
            ${cfg.rows.map((r) => `<tr><td class="cell-strong">${lang === "zh" ? r.sZh : r.sEn}</td><td class="mono tabular">${r.prog}</td><td class="mono tabular cell-strong" style="color:var(--accent-prussian);">${lang === "zh" ? r.pkZh : r.pkEn}</td><td>${lang === "zh" ? r.mZh : r.mEn}</td></tr>`).join("")}
          </tbody></table></div>`;
        }
        const cfg = BENCHMARK_TABS.walls;
        return `<div class="table-card"><table class="data-table"><thead><tr>${(lang === "zh" ? cfg.headersZh : cfg.headersEn).map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>
          ${cfg.rows.map((r) => `<tr><td class="cell-strong">${lang === "zh" ? r.sZh : r.sEn}</td><td class="mono">${lang === "zh" ? r.tZh : r.tEn}</td><td><span class="tag-chip ochre" style="margin:0;">${lang === "zh" ? r.fZh : r.fEn}</span></td><td>${lang === "zh" ? r.rmZh : r.rmEn}</td></tr>`).join("")}
        </tbody></table></div>`;
      };

      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "自主自验证" : "Verification" }])}
            <h1 class="subpage-title">${t("verTitle")}</h1>
            <p class="subpage-lead">${t("verLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="gate-strip reveal is-visible tabular" style="margin-top:0;margin-bottom:32px;">
              <div class="gate-node"><div class="gate-node-k">${t("gate1K")}</div><div class="gate-node-v">${t("gate1V")}</div></div>
              <svg class="gate-arrow" viewBox="0 0 36 16"><path d="M0 8h32M27 3l5 5-5 5"/></svg>
              <div class="gate-node"><div class="gate-node-k">${t("gate2K")}</div><div class="gate-node-v" style="color:var(--accent-prussian);">${t("gate2V")}</div></div>
              <svg class="gate-arrow" viewBox="0 0 36 16"><path d="M0 8h32M27 3l5 5-5 5"/></svg>
              <div class="gate-node"><div class="gate-node-k">${t("gate3K")}</div><div class="gate-node-v" style="color:var(--accent-sage);">${t("gate3V")}</div></div>
            </div>
            <div class="tab-pills">
              <button type="button" class="tab-btn ${activeVerTab === "self" ? "active" : ""}" data-vt="self">${t("verTab1")}</button>
              <button type="button" class="tab-btn ${activeVerTab === "scale" ? "active" : ""}" data-vt="scale">${t("verTab2")}</button>
              <button type="button" class="tab-btn ${activeVerTab === "walls" ? "active" : ""}" data-vt="walls">${t("verTab3")}</button>
            </div>
            ${renderVerTable()}
            <div class="feature-figure-card reveal">
              <div class="feature-figure-img" data-lightbox-src="${url("assets/fig_u3_milestone_i_cold_ood.png")}" data-lightbox-title="${lang === "zh" ? "里程碑 I–J 冷盲 OOD 泛化审计" : "Milestone I–J Cold Blind OOD Generalization"}">
                <img src="${url("assets/fig_u3_milestone_i_cold_ood.png")}" alt="Cold Blind OOD Figure" />
              </div>
              <div class="feature-figure-cap">
                <span>${lang === "zh" ? "SHA-256 冻结准则迁移至 8 个全新冷盲领域：全程保持 0% 误报，Milestone J 将隐蔽变异体召回率由 37.5% 跃升至 62.5%。" : "SHA-256 frozen rubric transferred blind to 8 unseen domains: 0% FP maintained while Milestone J lifts subtle-mutant recall from 37.5% to 62.5%."}</span>
                <span class="mono" style="white-space:nowrap;">${lang === "zh" ? "点击放大" : "Click to zoom"}</span>
              </div>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "proofs/", en: "Pure Lean 4 Proofs", zh: "Lean 4 形式化证明" }, { route: "embodied/", en: "Embodied 3D Control", zh: "3D 具身物理控制" })}
      `;
      main.querySelectorAll(".tab-btn").forEach((b) => {
        b.addEventListener("click", () => { activeVerTab = b.getAttribute("data-vt"); renderPageMain(); bindLightboxes(); observeReveals(); });
      });
    }

    else if (PAGE === "embodied") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "3D 具身控制" : "Embodied 3D" }])}
            <h1 class="subpage-title">${t("embTitle")}</h1>
            <p class="subpage-lead">${t("embLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="robotics-top reveal is-visible">
              <div class="media-card">
                <div class="media-bar"><span>${t("vidTitle")}</span><span class="tag-chip sage" style="margin:0;">${t("vidBadge")}</span></div>
                <div class="video-wrap">
                  <video controls loop muted playsinline preload="metadata" poster="${url("assets/ep_1006_pre_top_rgb.png")}">
                    <source src="${url("assets/vpp_drift_5x_rollout.mp4")}" type="video/mp4" />
                  </video>
                </div>
              </div>
              <div class="media-card">
                <div class="media-bar"><span>${t("rgbTitle")}</span><span style="color:var(--ink-muted);">ep_1006</span></div>
                <div class="rgb-pair">
                  <div><img src="${url("assets/ep_1006_pre_top_rgb.png")}" alt="Pre RGB" /><div class="rgb-cap">${t("preCap")}</div></div>
                  <div><img src="${url("assets/ep_1006_post_top_rgb.png")}" alt="Post RGB" /><div class="rgb-cap">${t("postCap")}</div></div>
                </div>
                <div class="rgb-kpis tabular">
                  <div class="rgb-kpi"><div class="rgb-kpi-v">1.56 mm</div><div class="rgb-kpi-l">${t("rk1")}</div></div>
                  <div class="rgb-kpi"><div class="rgb-kpi-v">2.81 mm</div><div class="rgb-kpi-l">${t("rk2")}</div></div>
                  <div class="rgb-kpi"><div class="rgb-kpi-v" style="color:var(--accent-sage);">12 / 12</div><div class="rgb-kpi-l">${t("rk3")}</div></div>
                </div>
              </div>
            </div>
            <div class="table-card reveal">
              <table class="data-table">
                <thead><tr><th>${t("embH1")}</th><th>${t("embH2")}</th><th>${t("embH3")}</th><th>${t("embH4")}</th></tr></thead>
                <tbody>
                  ${EMBODIED_DATA.map((e) => `
                    <tr>
                      <td class="cell-strong">${lang === "zh" ? e.tZh : e.tEn}</td>
                      <td class="mono" style="font-size:12px;">${lang === "zh" ? e.bZh : e.bEn}</td>
                      <td class="mono tabular cell-strong" style="color:var(--accent-sage);">${lang === "zh" ? e.gZh : e.gEn}</td>
                      <td>${lang === "zh" ? e.dZh : e.dEn}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "verification/", en: "Autonomous Verification", zh: "零误报自验证" }, { route: "research/", en: "The Limits of Emergence", zh: "《涌现的极限》研究体系" })}
      `;
    }

    else if (PAGE === "research") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "研究体系" : "Research" }])}
            <h1 class="subpage-title">${t("resTitle")}</h1>
            <p class="subpage-lead">${t("resLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="mono-feature reveal is-visible">
              <div>
                <span class="atlas-badge">${t("monoBadge")}</span>
                <h3>${t("monoTitle")}</h3>
                <p>${t("monoDesc")}</p>
              </div>
              <div style="display:flex;gap:10px;flex-wrap:wrap;">
                <a class="pill-btn pill-light" href="${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.pdf" target="_blank" rel="noopener noreferrer">PDF <span class="arrow">↗</span></a>
                <a class="pill-btn pill-ghost-dark" href="${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.tex" target="_blank" rel="noopener noreferrer">LaTeX ↗</a>
              </div>
            </div>

            <h3 style="margin:40px 0 16px;font-size:18px;font-weight:600;color:var(--ink-primary);">${t("roomsHead")}</h3>
            <div class="rooms-grid reveal">
              ${RESEARCH_ROOMS.map((rm) => `
                <a class="room-card" href="${url(rm.route)}">
                  <div>
                    <span class="tag-chip prussian">${lang === "zh" ? rm.tagZh : rm.tagEn}</span>
                    <h3>${lang === "zh" ? rm.titleZh : rm.titleEn}</h3>
                    <p>${lang === "zh" ? rm.descZh : rm.descEn}</p>
                  </div>
                  <div class="hl-link" style="padding-top:14px;"><span>${lang === "zh" ? rm.ctaZh : rm.ctaEn}</span><span class="arrow">→</span></div>
                </a>
              `).join("")}
            </div>

            <h3 style="margin:44px 0 16px;font-size:18px;font-weight:600;color:var(--ink-primary);">${t("papersHead")}</h3>
            <div class="papers-grid reveal">
              ${PAPERS_DATA.map((p) => `
                <article class="paper-card">
                  <div>
                    <span class="tag-chip prussian">${lang === "zh" ? p.tagZh : p.tagEn}</span>
                    <h4>${p.title}</h4>
                    <p>${lang === "zh" ? p.descZh : p.descEn}</p>
                  </div>
                  <div><a class="pill-btn pill-stone pill-sm" href="${p.pdf}" target="_blank" rel="noopener noreferrer">PDF <span class="arrow">↗</span></a></div>
                </article>
              `).join("")}
            </div>

            <div class="code-panel reveal">
              <div class="code-panel-head"><span>${t("bibHead")}</span><button type="button" class="copy-pill" data-copy="bib">${t("copy")}</button></div>
              <pre class="wrap-code"><code id="code-bib"></code></pre>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "embodied/", en: "Embodied 3D Control", zh: "3D 具身物理控制" }, { route: "research/emergence/", en: "Emergence & Cloud Limits", zh: "涌现相变与云端边界" })}
      `;
      const bibEl = document.getElementById("code-bib");
      if (bibEl) bibEl.textContent = BIBTEX_TEXT;
    }

    else if (PAGE === "research-emergence") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "研究体系" : "Research", route: "research/" }, { label: t("emCrumb") }])}
            <h1 class="subpage-title">${t("emTitle")}</h1>
            <p class="subpage-lead">${t("emLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="essay-grid reveal is-visible">
              <div><div class="essay-side-label">${t("emQ1Label")}</div><blockquote class="essay-side-quote">${t("emQ1Quote")}</blockquote></div>
              <div class="essay-prose"><p>${t("emP1")}</p></div>
            </div>
            <div class="feature-figure-card reveal">
              <div class="feature-figure-img" data-lightbox-src="${url("assets/fig_p1_emergence_curves.png")}" data-lightbox-title="Paper I · Compositional Horizon Percolation">
                <img src="${url("assets/fig_p1_emergence_curves.png")}" alt="Emergence Curves" />
              </div>
              <div class="feature-figure-cap">
                <span>${lang === "zh" ? "Paper I 实证曲线：0.5B–671B 公开权重 Gompertz 渗流相变拟合。" : "Paper I empirical curves: 0.5B–671B open-weight Gompertz percolation fits."}</span>
                <a class="pill-btn pill-stone pill-sm" href="${REPO_BLOB}/emergence_limits_series/papers/Paper1_Emergence_Regimes_and_AGI_Birth_Window.pdf" target="_blank" rel="noopener noreferrer">Paper I PDF ↗</a>
              </div>
            </div>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="essay-grid reveal">
              <div><div class="essay-side-label">${t("emQ2Label")}</div><blockquote class="essay-side-quote">${t("emQ2Quote")}</blockquote></div>
              <div class="essay-prose"><p>${t("emP2")}</p></div>
            </div>
            <div class="feature-figure-card reveal">
              <div class="feature-figure-img" data-lightbox-src="${url("assets/fig_p2_cloud_llm_obstructions.png")}" data-lightbox-title="Paper II · Six Cloud LLM Obstructions">
                <img src="${url("assets/fig_p2_cloud_llm_obstructions.png")}" alt="Cloud Obstructions" />
              </div>
              <div class="feature-figure-cap">
                <span>${lang === "zh" ? "Paper II 实测压测：商业云网关 HTTPS 时延与 10,000 次具身 CBF 蒙特卡洛违约对比。" : "Paper II live audit: commercial HTTPS gateway RTT vs. 10,000-trial embodied CBF Monte Carlo."}</span>
                <a class="pill-btn pill-stone pill-sm" href="${REPO_BLOB}/emergence_limits_series/papers/Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.pdf" target="_blank" rel="noopener noreferrer">Paper II PDF ↗</a>
              </div>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "research/", en: "Research Index", zh: "研究体系总览" }, { route: "research/existence-asi/", en: "AGI Existence & ASI Dichotomy", zh: "AGI 存在性与 ASI 二分" })}
      `;
    }

    else if (PAGE === "research-asi") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "研究体系" : "Research", route: "research/" }, { label: t("asiCrumb") }])}
            <h1 class="subpage-title">${t("asiTitle")}</h1>
            <p class="subpage-lead">${t("asiLead")}</p>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="essay-grid reveal is-visible">
              <div><div class="essay-side-label">${t("asiQ1Label")}</div><blockquote class="essay-side-quote">${t("asiQ1Quote")}</blockquote></div>
              <div class="essay-prose"><p>${t("asiP1")}</p></div>
            </div>
            <div class="feature-figure-card reveal">
              <div class="feature-figure-img" data-lightbox-src="${url("assets/fig_p3_agi_existence_architecture.png")}" data-lightbox-title="Paper III · Constructive Regime-IV AGI Existence">
                <img src="${url("assets/fig_p3_agi_existence_architecture.png")}" alt="AGI Existence Architecture" />
              </div>
              <div class="feature-figure-cap">
                <span>${lang === "zh" ? "Paper III：零选择公理 Regime-IV 有限显存 AGI 构造性见证与热力学可行域。" : "Paper III: Classical.choice-free Regime-IV finite-VRAM AGI witness and thermodynamic feasibility."}</span>
                <a class="pill-btn pill-stone pill-sm" href="${REPO_BLOB}/emergence_limits_series/papers/Paper3_AGI_Existence_Theorem.pdf" target="_blank" rel="noopener noreferrer">Paper III PDF ↗</a>
              </div>
            </div>
          </div>
        </section>
        <div class="container"><div class="hairline-rule"></div></div>
        <section class="section">
          <div class="container">
            <div class="essay-grid reveal">
              <div><div class="essay-side-label">${t("asiQ2Label")}</div><blockquote class="essay-side-quote">${t("asiQ2Quote")}</blockquote></div>
              <div class="essay-prose"><p>${t("asiP2")}</p></div>
            </div>
            <div class="feature-figure-card reveal">
              <div class="feature-figure-img" data-lightbox-src="${url("assets/fig_p4_asi_dichotomy_frontiers.png")}" data-lightbox-title="Paper IV · Grand ASI Dichotomy Frontiers">
                <img src="${url("assets/fig_p4_asi_dichotomy_frontiers.png")}" alt="ASI Dichotomy Frontiers" />
              </div>
              <div class="feature-figure-cap">
                <span>${lang === "zh" ? "Paper IV：宏大 ASI 二分边界——I 型有界物理 ASI 可行域 vs 七条 II 型不可能定理。" : "Paper IV: Grand ASI Dichotomy — Type-I bounded physical ASI vs. seven Type-II impossibility bounds."}</span>
                <a class="pill-btn pill-stone pill-sm" href="${REPO_BLOB}/emergence_limits_series/papers/Paper4_ASI_Existence_and_Impossibility_Theorems.pdf" target="_blank" rel="noopener noreferrer">Paper IV PDF ↗</a>
              </div>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "research/emergence/", en: "Emergence & Cloud Limits", zh: "涌现相变与云端边界" }, { route: "roadmap/", en: "2026 Atlas v3 Roadmap", zh: "2026 演进路线" })}
      `;
    }

    else if (PAGE === "roadmap") {
      main.innerHTML = `
        <section class="subpage-hero">
          <div class="container">
            ${crumbHtml([{ label: lang === "zh" ? "宏观路线图" : "Macro Roadmap" }])}
            <h1 class="subpage-title">${t("roadTitle")}</h1>
            <p class="subpage-lead">${t("roadLead")}</p>
          </div>
        </section>
        <section id="dark-band" class="section section-dark">
          <div class="container">
            <div class="mindmap-toolbar reveal is-visible">
              <div class="mindmap-legend">
                <span class="legend-item"><span class="mm-dot done"></span>${t("mmLegDone")}</span>
                <span class="legend-item"><span class="mm-dot active"></span>${t("mmLegActive")}</span>
                <span class="legend-item"><span class="mm-dot planned"></span>${t("mmLegPlanned")}</span>
                <span class="legend-item"><span class="mm-dot ultimate"></span>${t("mmLegGoal")}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <button type="button" id="mm-expand-all" class="pill-btn pill-light pill-sm">${t("mmExpandAll")}</button>
                <button type="button" id="mm-collapse-all" class="pill-btn pill-ghost-dark pill-sm">${t("mmCollapseAll")}</button>
              </div>
            </div>

            <div class="mindmap-tree reveal is-visible">
              ${MACRO_ROADMAP.map((phase) => {
                const isOpen = openRoadmapPhases.has(phase.id);
                return `
                  <div class="mm-phase is-${phase.state} ${isOpen ? "open" : ""}" data-phase-id="${phase.id}">
                    <div class="mm-spine-node"><span class="mm-dot ${phase.state}"></span></div>
                    <article class="mm-macro-card">
                      <button type="button" class="mm-macro-head" aria-expanded="${isOpen}">
                        <div>
                          <div class="mm-macro-meta">
                            <span class="mm-phase-code">${lang === "zh" ? phase.codeZh : phase.codeEn}</span>
                            <span class="mm-status-badge ${phase.state}">${lang === "zh" ? phase.badgeZh : phase.badgeEn}</span>
                          </div>
                          <h2 class="mm-macro-title">${lang === "zh" ? phase.titleZh : phase.titleEn}</h2>
                          <p class="mm-macro-desc">${lang === "zh" ? phase.descZh : phase.descEn}</p>
                        </div>
                        <span class="mm-toggle-chip">
                          <span>${phase.tasks.length} ${t("mmSubtasks")}</span>
                          <span class="mm-toggle-icon">+</span>
                        </span>
                      </button>
                      <div class="mm-branches-wrap">
                        <div class="mm-branches-inner">
                          <div class="mm-branches-list">
                            ${phase.tasks.map((tk) => `
                              <div class="mm-subnode st-${tk.state}">
                                <div class="mm-sub-top">
                                  <h3 class="mm-sub-title">${lang === "zh" ? tk.titleZh : tk.titleEn}</h3>
                                  <span class="mm-sub-tag">${lang === "zh" ? tk.tagZh : tk.tagEn}</span>
                                </div>
                                <p class="mm-sub-desc">${lang === "zh" ? tk.descZh : tk.descEn}</p>
                              </div>
                            `).join("")}
                          </div>
                        </div>
                      </div>
                    </article>
                  </div>
                `;
              }).join("")}
            </div>

            <div class="code-panel reveal" style="margin-top:40px;">
              <div class="code-panel-head"><span>${t("reproHead")}</span><button type="button" class="copy-pill" data-copy="repro">${t("copy")}</button></div>
              <pre><code id="code-repro"></code></pre>
            </div>
          </div>
        </section>
        ${pagerHtml({ route: "research/existence-asi/", en: "AGI Existence & ASI Dichotomy", zh: "AGI 存在性与 ASI 二分" }, { route: "news/", en: "Latest News & Videos", zh: "最新消息与实验视频" })}
      `;
      const repEl = document.getElementById("code-repro");
      if (repEl) repEl.textContent = REPRO_COMMANDS;

      main.querySelectorAll(".mm-macro-head").forEach((btn) => {
        btn.addEventListener("click", () => {
          const ph = btn.closest(".mm-phase");
          const id = ph.getAttribute("data-phase-id");
          const willOpen = !ph.classList.contains("open");
          ph.classList.toggle("open", willOpen);
          btn.setAttribute("aria-expanded", String(willOpen));
          if (willOpen) openRoadmapPhases.add(id);
          else openRoadmapPhases.delete(id);
        });
      });

      const expBtn = document.getElementById("mm-expand-all");
      if (expBtn) {
        expBtn.addEventListener("click", () => {
          MACRO_ROADMAP.forEach((p) => openRoadmapPhases.add(p.id));
          main.querySelectorAll(".mm-phase").forEach((ph) => {
            ph.classList.add("open");
            const hd = ph.querySelector(".mm-macro-head");
            if (hd) hd.setAttribute("aria-expanded", "true");
          });
        });
      }

      const colBtn = document.getElementById("mm-collapse-all");
      if (colBtn) {
        colBtn.addEventListener("click", () => {
          openRoadmapPhases.clear();
          main.querySelectorAll(".mm-phase").forEach((ph) => {
            ph.classList.remove("open");
            const hd = ph.querySelector(".mm-macro-head");
            if (hd) hd.setAttribute("aria-expanded", "false");
          });
        });
      }
    }

    /* Bind copy buttons */
    main.querySelectorAll(".copy-pill").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const key = btn.getAttribute("data-copy");
        const txt = key === "bib" ? BIBTEX_TEXT : REPRO_COMMANDS;
        try { await navigator.clipboard.writeText(txt); } catch (_) {}
        btn.textContent = t("copied");
        setTimeout(() => { btn.textContent = t("copy"); }, 1500);
      });
    });

    updateAtlasStage();
    startAutoPaging();
    bindLightboxes();
    bindNewsCarousel(PAGE === "home");
  }

  /* Lightbox */
  function ensureModal() {
    let modal = document.getElementById("figure-modal");
    if (!modal) {
      modal = document.createElement("div");
      modal.id = "figure-modal";
      modal.className = "modal-overlay";
      modal.innerHTML = `
        <div class="modal-dialog">
          <div class="modal-header">
            <h3 id="modal-title" class="modal-title"></h3>
            <button type="button" id="modal-close" class="pill-btn pill-stone pill-sm">ESC / Close</button>
          </div>
          <div id="modal-body-slot" class="modal-body"><img id="modal-img" src="" alt="" /></div>
        </div>
      `;
      document.body.appendChild(modal);
      const close = () => { modal.classList.remove("open"); document.body.style.overflow = ""; };
      modal.querySelector("#modal-close").addEventListener("click", close);
      modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
      document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
    }
    return modal;
  }

  function bindLightboxes() {
    document.querySelectorAll("[data-lightbox-src]").forEach((el) => {
      el.onclick = () => {
        const modal = ensureModal();
        const body = modal.querySelector("#modal-body-slot");
        body.className = "modal-body";
        body.innerHTML = `<img id="modal-img" src="${el.getAttribute("data-lightbox-src")}" alt="" />`;
        modal.querySelector("#modal-title").textContent = el.getAttribute("data-lightbox-title") || "";
        modal.classList.add("open");
        document.body.style.overflow = "hidden";
      };
    });
  }

  /* Scroll Reveal + Hairlines (Immediately reveal anything above or inside viewport) */
  function observeReveals() {
    const els = document.querySelectorAll(".reveal, .hairline-rule");
    if (!("IntersectionObserver" in window)) {
      els.forEach((e) => e.classList.add("is-visible"));
      return;
    }
    const vh = window.innerHeight || 900;
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) { en.target.classList.add("is-visible"); io.unobserve(en.target); }
      });
    }, { threshold: 0.08 });
    els.forEach((e) => {
      const rect = e.getBoundingClientRect();
      if (rect.top <= vh) {
        e.classList.add("is-visible");
      } else {
        io.observe(e);
      }
    });
  }

  /* Adaptive Header Dark Morphing + News Jump-Nav Scrollspy */
  function onScroll() {
    const header = document.getElementById("site-header");
    if (!header) return;
    header.classList.toggle("is-scrolled", window.scrollY > 24);
    const darkEl = document.getElementById("dark-band") || document.getElementById("site-footer");
    if (darkEl) {
      const rect = darkEl.getBoundingClientRect();
      header.classList.toggle("on-dark", rect.top <= 72 && rect.bottom > 72);
    }
    if (PAGE === "news") {
      const jumpLinks = Array.from(document.querySelectorAll(".jump-nav-pill a"));
      const ids = ["latest-stories", "video-studio", "dispatch-log"];
      let activeId = ids[0];
      ids.forEach((id) => {
        const sec = document.getElementById(id);
        if (sec && sec.getBoundingClientRect().top <= 180) activeId = id;
      });
      jumpLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${activeId}`));
    }
  }

  function renderAll() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    if (PAGE_TITLES[PAGE]) {
      document.title = lang === "zh" ? PAGE_TITLES[PAGE].zh : PAGE_TITLES[PAGE].en;
    }
    renderShellChrome();
    renderPageMain();
    observeReveals();
    onScroll();
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  renderAll();
})();
