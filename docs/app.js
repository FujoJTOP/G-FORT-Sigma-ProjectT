/* ==========================================================================
   ProjectT — Official Product Website Runtime
   Clean Extensionless Multi-Page Architecture · Bilingual (ZH / EN) · Motion Polish
   ========================================================================== */

(function () {
  "use strict";

  const BASE = document.body.dataset.base || "./";
  const PAGE = document.body.dataset.page || "home";
  const ARTICLE_ID = document.body.dataset.article || "";
  const LANG_KEY = "projectt_product_lang";

  let lang = localStorage.getItem(LANG_KEY) || "zh";
  let activeShowcaseId = "think";
  let activeBlogCat = "all";
  let openRoadmapIds = new Set(["stage-3", "stage-final"]);
  let mobileMenuOpen = false;

  const t = (key) => (COPY[lang] && COPY[lang][key] !== undefined ? COPY[lang][key] : key);
  const href = (route) => (route ? `${BASE}${route}` : BASE);
  const asset = (p) => `${BASE}${p}`;

  function logoSvg(size = 30, fill = "currentColor") {
    return `
      <svg class="brand-mark" width="${size}" height="${size}" viewBox="0 0 64 64" fill="none" aria-hidden="true">
        <g transform="translate(32 32) scale(1.06) translate(-32 -32)" fill="${fill}">
          <path d="M 49.36 30.93 A 19.00 19.00 0 1 0 13.95 17.25 A 21.80 21.80 0 0 1 25.74 14.64 A 10.60 10.60 0 0 1 41.68 27.51 A 4.20 4.20 0 0 0 49.36 30.93 Z"/>
          <path d="M 49.36 30.93 A 19.00 19.00 0 1 0 13.95 17.25 A 21.80 21.80 0 0 1 25.74 14.64 A 10.60 10.60 0 0 1 41.68 27.51 A 4.20 4.20 0 0 0 49.36 30.93 Z" transform="rotate(120 32 32)"/>
          <path d="M 49.36 30.93 A 19.00 19.00 0 1 0 13.95 17.25 A 21.80 21.80 0 0 1 25.74 14.64 A 10.60 10.60 0 0 1 41.68 27.51 A 4.20 4.20 0 0 0 49.36 30.93 Z" transform="rotate(240 32 32)"/>
        </g>
      </svg>`;
  }

  /* ------------------------------------------------------------------------
     Header & Footer
     ------------------------------------------------------------------------ */
  function renderHeader() {
    const header = document.getElementById("site-header");
    if (!header) return;
    header.innerHTML = `
      <div class="container nav-inner">
        <a class="brand" href="${href("")}">
          ${logoSvg(30)}
          <span class="brand-name">${SITE.brand}</span>
          <span class="brand-tag">${t("brandTag")}</span>
        </a>
        <nav class="nav-links" aria-label="Main navigation">
          ${NAV_ITEMS.map((item) => `
            <a href="${href(item.route)}" class="${(PAGE === item.id || (PAGE === "article" && item.id === "blog")) ? "active" : ""}">
              ${lang === "zh" ? item.zh : item.en}
            </a>
          `).join("")}
        </nav>
        <div class="nav-actions">
          <div class="lang-switch" role="group" aria-label="Language">
            <button type="button" class="lang-btn ${lang === "en" ? "active" : ""}" data-lang="en">EN</button>
            <button type="button" class="lang-btn ${lang === "zh" ? "active" : ""}" data-lang="zh">中文</button>
          </div>
          <button type="button" class="btn btn-dark btn-sm btn-access" data-open-access>${t("navAccess")}</button>
          <button type="button" class="mobile-menu-btn" id="mobile-menu-btn">${mobileMenuOpen ? t("menuClose") : t("menuOpen")}</button>
        </div>
      </div>
      <div class="mobile-drawer ${mobileMenuOpen ? "open" : ""}" id="mobile-drawer">
        ${NAV_ITEMS.map((item) => `
          <a href="${href(item.route)}">${lang === "zh" ? item.zh : item.en}</a>
        `).join("")}
        <div style="margin-top:24px;">
          <button type="button" class="btn btn-dark" style="width:100%;" data-open-access>${t("navAccess")}</button>
        </div>
      </div>
    `;

    header.querySelectorAll("[data-lang]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.dataset.lang;
        if (next !== lang) {
          lang = next;
          localStorage.setItem(LANG_KEY, lang);
          document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
          renderAll();
        }
      });
    });

    const mBtn = header.querySelector("#mobile-menu-btn");
    if (mBtn) {
      mBtn.addEventListener("click", () => {
        mobileMenuOpen = !mobileMenuOpen;
        renderHeader();
      });
    }

    header.querySelectorAll("[data-open-access]").forEach((el) => {
      el.addEventListener("click", () => {
        mobileMenuOpen = false;
        openAccessModal();
      });
    });
  }

  function renderFooter() {
    const footer = document.getElementById("site-footer");
    if (!footer) return;
    footer.innerHTML = `
      <div class="container">
        <div class="footer-grid">
          <div>
            <a class="brand" href="${href("")}">
              ${logoSvg(28)}
              <span class="brand-name">${SITE.brand}</span>
              <span class="brand-tag">${t("brandTag")}</span>
            </a>
            <p class="footer-desc">${t("footerDesc")}</p>
          </div>
          <div class="footer-col">
            <h4>${t("footerColProduct")}</h4>
            <a href="${href("product/")}">${lang === "zh" ? "产品体系" : "Product Suite"}</a>
            <a href="${href("capabilities/")}">${lang === "zh" ? "核心能力" : "Capabilities"}</a>
            <a href="${href("safety/")}">${lang === "zh" ? "安全与原则" : "Safety"}</a>
          </div>
          <div class="footer-col">
            <h4>${t("footerColCompany")}</h4>
            <a href="${href("roadmap/")}">${lang === "zh" ? "路线图" : "Roadmap"}</a>
            <a href="${href("blog/")}">${lang === "zh" ? "新闻" : "Blog"}</a>
            <a href="${href("about/")}">${lang === "zh" ? "关于我们" : "About"}</a>
          </div>
          <div class="footer-col">
            <h4>${t("footerColConnect")}</h4>
            <a href="javascript:void(0)" data-open-access>${t("navAccess")}</a>
            <a href="${SITE.repoUrl}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
          </div>
        </div>
        <div class="footer-bottom">
          <span>${t("footerRights")}</span>
          <span>${t("footerMotto")}</span>
        </div>
      </div>
    `;
    footer.querySelectorAll("[data-open-access]").forEach((el) => {
      el.addEventListener("click", openAccessModal);
    });
  }

  /* ------------------------------------------------------------------------
     Shared CTA Band
     ------------------------------------------------------------------------ */
  function ctaBandHtml() {
    return `
      <section class="section">
        <div class="container">
          <div class="cta-band reveal is-visible">
            <div>
              <h2>${t("ctaTitle")}</h2>
              <p>${t("ctaLead")}</p>
            </div>
            <div style="display:flex;gap:12px;flex-wrap:wrap;">
              <button type="button" class="btn btn-light" data-open-access>${t("ctaPrimary")} <span class="arr">→</span></button>
              <a class="btn btn-ghost-dark" href="${href("roadmap/")}">${t("ctaSecondary")}</a>
            </div>
          </div>
        </div>
      </section>
    `;
  }

  /* ------------------------------------------------------------------------
     Page 1: HOME (/)
     ------------------------------------------------------------------------ */
  function renderHome() {
    const activeScene = SHOWCASE_SCENES.find((s) => s.id === activeShowcaseId) || SHOWCASE_SCENES[0];
    const recentPosts = BLOG_POSTS.slice(0, 3);

    return `
      <section class="hero">
        <div class="container">
          <div class="hero-top reveal is-visible">
            <a class="eyebrow-pill" href="${href("blog/gri-breakthrough/")}">
              <span class="eyebrow-badge">${t("homeAnnouncementBadge")}</span>
              <span>${t("homeAnnouncementText")}</span>
              <span aria-hidden="true">→</span>
            </a>
            <h1 class="hero-title">${t("homeTitleHtml")}</h1>
            <p class="hero-lead">${t("homeLead")}</p>
            <div class="hero-actions">
              <a class="btn btn-dark" href="${href("product/")}">${t("homeCtaPrimary")} <span class="arr">→</span></a>
              <a class="btn btn-soft" href="${href("blog/")}">${t("homeCtaSecondary")}</a>
            </div>
          </div>

          <div class="cinema-frame reveal is-visible">
            <video id="hero-video" autoplay muted loop playsinline poster="${asset("assets/media/hero_orb.jpg")}">
              <source src="${asset("assets/media/hero_orb.mp4")}" type="video/mp4" />
            </video>
            <div class="cinema-overlay">
              <div class="cinema-caption">
                <div class="cinema-caption-kicker">${t("homeCinemaKicker")}</div>
                <p class="cinema-caption-text">${t("homeCinemaCaption")}</p>
              </div>
              <button type="button" class="cinema-ctrl" id="hero-video-toggle">${t("pauseVideo")}</button>
            </div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("pillarsKicker")}</span>
              <h2 class="section-title">${t("pillarsTitle")}</h2>
              <p class="section-lead">${t("pillarsLead")}</p>
            </div>
          </div>
          <div class="grid-3">
            ${HOME_PILLARS.map((p, idx) => `
              <a class="pillar-card reveal is-visible reveal-d${idx + 1}" href="${href(p.route)}">
                <div>
                  <div class="pillar-icon">${p.icon}</div>
                  <h3>${lang === "zh" ? p.zhTitle : p.enTitle}</h3>
                  <p>${lang === "zh" ? p.zhDesc : p.enDesc}</p>
                </div>
                <span class="card-link">${lang === "zh" ? p.zhLink : p.enLink} <span class="arr">→</span></span>
              </a>
            `).join("")}
          </div>
        </div>
      </section>

      <section class="section section-dark" data-dark-band>
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("showcaseKicker")}</span>
              <h2 class="section-title">${t("showcaseTitle")}</h2>
              <p class="section-lead">${t("showcaseLead")}</p>
            </div>
          </div>
          <div class="showcase-grid">
            <div class="showcase-tabs">
              ${SHOWCASE_SCENES.map((s) => `
                <button type="button" class="showcase-tab ${s.id === activeScene.id ? "active" : ""}" data-scene="${s.id}">
                  <div class="showcase-tab-num">${s.num}</div>
                  <div class="showcase-tab-title">${lang === "zh" ? s.zhTitle : s.enTitle}</div>
                  <div class="showcase-tab-desc">${lang === "zh" ? s.zhDesc : s.enDesc}</div>
                </button>
              `).join("")}
            </div>
            <div class="showcase-stage">
              <video id="showcase-video" autoplay muted loop playsinline poster="${asset(activeScene.poster)}">
                <source src="${asset(activeScene.video)}" type="video/mp4" />
              </video>
              <div class="showcase-stage-tag" id="showcase-tag">${lang === "zh" ? activeScene.zhTag : activeScene.enTag}</div>
            </div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("homeBlogKicker")}</span>
              <h2 class="section-title">${t("homeBlogTitle")}</h2>
            </div>
            <a class="btn btn-soft" href="${href("blog/")}">${t("homeBlogAll")} <span class="arr">→</span></a>
          </div>
          <div class="grid-3">
            ${recentPosts.map((post) => blogCardHtml(post)).join("")}
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 2: PRODUCT (/product/)
     ------------------------------------------------------------------------ */
  function renderProduct() {
    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("prodKicker")}</span>
          <h1 class="page-hero-title">${t("prodTitle")}</h1>
          <p class="page-hero-lead">${t("prodLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          ${PRODUCT_FAMILY.map((item) => `
            <div class="product-band ${item.reverse ? "reverse" : ""} reveal is-visible">
              <div class="product-copy">
                <span class="product-tag">${lang === "zh" ? item.tagZh : item.tagEn}</span>
                <h2>${lang === "zh" ? item.zhTitle : item.enTitle}</h2>
                <p>${lang === "zh" ? item.zhDesc : item.enDesc}</p>
                <ul class="clean-list">
                  ${(lang === "zh" ? item.bulletsZh : item.bulletsEn).map((b) => `<li>${b}</li>`).join("")}
                </ul>
              </div>
              <div class="product-visual">
                <video autoplay muted loop playsinline poster="${asset(item.poster)}">
                  <source src="${asset(item.video)}" type="video/mp4" />
                </video>
              </div>
            </div>
          `).join("")}
        </div>
      </section>

      <section class="section section-soft">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("prodUseKicker")}</span>
              <h2 class="section-title">${t("prodUseTitle")}</h2>
              <p class="section-lead">${t("prodUseLead")}</p>
            </div>
          </div>
          <div class="grid-2">
            ${PRODUCT_USE_CASES.map((u) => `
              <div class="pillar-card reveal is-visible">
                <div>
                  <h3>${lang === "zh" ? u.zhTitle : u.enTitle}</h3>
                  <p>${lang === "zh" ? u.zhDesc : u.enDesc}</p>
                </div>
              </div>
            `).join("")}
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 3: CAPABILITIES (/capabilities/)
     ------------------------------------------------------------------------ */
  function renderCapabilities() {
    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("capKicker")}</span>
          <h1 class="page-hero-title">${t("capTitle")}</h1>
          <p class="page-hero-lead">${t("capLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          <div class="cinema-frame reveal is-visible" style="margin-bottom:56px;">
            <video autoplay muted loop playsinline poster="${asset("assets/media/stone_order.jpg")}">
              <source src="${asset("assets/media/stone_order.mp4")}" type="video/mp4" />
            </video>
          </div>

          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("capCompKicker")}</span>
              <h2 class="section-title">${t("capCompTitle")}</h2>
            </div>
          </div>

          <div class="compare-card reveal is-visible">
            <div class="compare-row head">
              <div>${t("capColDim")}</div>
              <div>${t("capColOld")}</div>
              <div>${t("capColNew")}</div>
            </div>
            ${CAPABILITY_COMPARE.map((r) => `
              <div class="compare-row">
                <div class="compare-dim">${lang === "zh" ? r.zhDim : r.enDim}</div>
                <div class="compare-old">${lang === "zh" ? r.zhOld : r.enOld}</div>
                <div class="compare-new">${lang === "zh" ? r.zhNew : r.enNew}</div>
              </div>
            `).join("")}
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 4: SAFETY (/safety/)
     ------------------------------------------------------------------------ */
  function renderSafety() {
    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("safeKicker")}</span>
          <h1 class="page-hero-title">${t("safeTitle")}</h1>
          <p class="page-hero-lead">${t("safeLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          <div class="grid-2" style="margin-bottom:36px;">
            ${SAFETY_CHARTER.map((c) => `
              <div class="charter-card reveal is-visible">
                <div class="charter-num">${c.num}</div>
                <h3>${lang === "zh" ? c.zhTitle : c.enTitle}</h3>
                <p>${lang === "zh" ? c.zhDesc : c.enDesc}</p>
              </div>
            `).join("")}
          </div>

          <div class="cta-band reveal is-visible" style="background:var(--bg-soft);color:var(--ink);border:1px solid var(--line);">
            <div>
              <h2 style="color:var(--ink);font-size:28px;">${t("safePromiseTitle")}</h2>
              <p style="color:var(--ink-2);max-width:68ch;">${t("safePromiseBody")}</p>
            </div>
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 5: ROADMAP (/roadmap/) — Expandable Macro Product Mind-Map
     ------------------------------------------------------------------------ */
  function renderRoadmap() {
    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("rmKicker")}</span>
          <h1 class="page-hero-title">${t("rmTitle")}</h1>
          <p class="page-hero-lead">${t("rmLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          <div class="rm-toolbar">
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="btn btn-soft btn-sm" id="rm-expand-all">${t("rmExpandAll")}</button>
              <button type="button" class="btn btn-soft btn-sm" id="rm-collapse-all">${t("rmCollapseAll")}</button>
            </div>
          </div>

          <div class="rm-tree">
            ${ROADMAP_PHASES.map((phase) => {
              const isOpen = openRoadmapIds.has(phase.id);
              return `
                <article class="rm-node ${phase.status} ${isOpen ? "open" : ""}" data-rm-id="${phase.id}">
                  <button type="button" class="rm-head" aria-expanded="${isOpen}">
                    <span class="rm-dot" aria-hidden="true"></span>
                    <div>
                      <div class="rm-meta">
                        <span class="rm-stage">${lang === "zh" ? phase.stageZh : phase.stageEn}</span>
                        <span class="rm-badge ${phase.status}">${lang === "zh" ? phase.badgeZh : phase.badgeEn}</span>
                      </div>
                      <h2 class="rm-title">${lang === "zh" ? phase.titleZh : phase.titleEn}</h2>
                      <p class="rm-summary">${lang === "zh" ? phase.summaryZh : phase.summaryEn}</p>
                    </div>
                    <span class="rm-toggle" aria-hidden="true">+</span>
                  </button>
                  <div class="rm-body">
                    <div class="rm-tasks">
                      ${phase.tasks.map((tk) => `
                        <div class="rm-task">
                          <div class="rm-task-title">${lang === "zh" ? tk.zhTitle : tk.enTitle}</div>
                          <div class="rm-task-desc">${lang === "zh" ? tk.zhDesc : tk.enDesc}</div>
                        </div>
                      `).join("")}
                    </div>
                  </div>
                </article>
              `;
            }).join("")}
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 6: BLOG / 新闻 (/blog/)
     ------------------------------------------------------------------------ */
  function blogCardHtml(post) {
    const author = post.authorZh ? `<span>· ${lang === "zh" ? post.authorZh : post.authorEn}</span>` : "";
    const tagAttr = post.permalink ? `data-permalink="${post.permalink}"` : `data-post-id="${post.id}"`;
    return `
      <article class="blog-card reveal is-visible" ${tagAttr}>
        <div class="blog-thumb">
          <img src="${asset(post.cover)}" alt="${lang === "zh" ? post.titleZh : post.titleEn}" loading="lazy" />
        </div>
        <div class="blog-body">
          <div>
            <div class="blog-meta">
              <span class="blog-cat">${lang === "zh" ? post.catZh : post.catEn}</span>
              <span>${lang === "zh" ? post.dateZh : post.dateEn}</span>
              ${author}
            </div>
            <h3>${lang === "zh" ? post.titleZh : post.titleEn}</h3>
            <p>${lang === "zh" ? post.excerptZh : post.excerptEn}</p>
          </div>
          <span class="card-link">${t("blogReadMore")} <span class="arr">→</span></span>
        </div>
      </article>
    `;
  }

  function renderBlog() {
    const featured = BLOG_POSTS[0];
    const cats = [
      { key: "all",          zh: "全部",     en: "All" },
      { key: "breakthrough", zh: "重磅突破", en: "Breakthrough" },
      { key: "product",      zh: "产品",     en: "Product" },
      { key: "safety",       zh: "安全",     en: "Safety" },
      { key: "perspectives", zh: "观点",     en: "Perspectives" },
      { key: "company",      zh: "公司",     en: "Company" },
    ];
    const rest = BLOG_POSTS.filter((p) => activeBlogCat === "all" || p.catKey === activeBlogCat);
    const featAttr = featured.permalink ? `data-permalink="${featured.permalink}"` : `data-post-id="${featured.id}"`;
    const featAuthor = featured.authorZh ? `<span>· ${t("blogByPrefix")}${lang === "zh" ? featured.authorZh : featured.authorEn}</span>` : "";

    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("blogKicker")}</span>
          <h1 class="page-hero-title">${t("blogTitle")}</h1>
          <p class="page-hero-lead">${t("blogLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          <article class="blog-featured reveal is-visible" ${featAttr}>
            <div class="blog-featured-media">
              <video autoplay muted loop playsinline poster="${asset(featured.cover)}">
                <source src="${asset(featured.video)}" type="video/mp4" />
              </video>
            </div>
            <div class="blog-featured-copy">
              <div>
                <div class="blog-meta">
                  <span class="blog-cat">${lang === "zh" ? featured.catZh : featured.catEn}</span>
                  <span>${lang === "zh" ? featured.dateZh : featured.dateEn}</span>
                  ${featAuthor}
                </div>
                <h2>${lang === "zh" ? featured.titleZh : featured.titleEn}</h2>
                <p>${lang === "zh" ? featured.excerptZh : featured.excerptEn}</p>
              </div>
              <span class="card-link" style="border-top:0;padding-top:0;">${t("blogReadMore")} <span class="arr">→</span></span>
            </div>
          </article>

          <div class="filter-row">
            ${cats.map((c) => `
              <button type="button" class="filter-pill ${activeBlogCat === c.key ? "active" : ""}" data-cat="${c.key}">
                ${lang === "zh" ? c.zh : c.en}
              </button>
            `).join("")}
          </div>

          <div class="grid-3">
            ${rest.map((post) => blogCardHtml(post)).join("")}
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 6B: DEDICATED LONG-FORM ARTICLE (/blog/gri-breakthrough/)
     ------------------------------------------------------------------------ */
  function renderArticle() {
    const post = BLOG_POSTS.find((p) => p.id === ARTICLE_ID) || BLOG_POSTS[0];
    const sections = lang === "zh" ? (post.sectionsZh || []) : (post.sectionsEn || []);
    const author = lang === "zh" ? (post.authorZh || "ProjectT项目组") : (post.authorEn || "ProjectT Team");

    return `
      <article class="longform-wrap">
        <div class="container">
          <header class="longform-header reveal is-visible">
            <a class="back-link" href="${href("blog/")}">← ${t("blogBack")}</a>
            <div class="blog-meta">
              <span class="blog-cat">${lang === "zh" ? post.catZh : post.catEn}</span>
              <span>${lang === "zh" ? post.dateZh : post.dateEn}</span>
              <span>· ${lang === "zh" ? post.readZh : post.readEn}</span>
            </div>
            <h1 class="longform-title">${lang === "zh" ? post.titleZh : post.titleEn}</h1>
            <p class="longform-subtitle">${lang === "zh" ? post.excerptZh : post.excerptEn}</p>
            <div class="longform-byline">
              <div class="longform-author">
                ${logoSvg(22)}
                <span>${t("blogByPrefix")}${author}</span>
              </div>
              <span>${lang === "zh" ? "发布日期：" : "Published "}${lang === "zh" ? post.dateZh : post.dateEn}</span>
            </div>
          </header>

          <div class="longform-hero-media reveal is-visible">
            ${post.video
              ? `<video autoplay muted loop playsinline poster="${asset(post.cover)}"><source src="${asset(post.video)}" type="video/mp4" /></video>`
              : `<img src="${asset(post.cover)}" alt="" />`}
          </div>

          ${sections.length ? `
            <nav class="longform-toc reveal is-visible" aria-label="Article contents">
              <div class="longform-toc-label">${t("blogTocLabel")}</div>
              <ul class="longform-toc-list">
                ${sections.map((s) => `<li><a href="#${s.id}">${s.heading}</a></li>`).join("")}
              </ul>
            </nav>
          ` : ""}

          <div class="longform-body">
            ${sections.map((s) => `
              <section class="longform-section reveal is-visible" id="${s.id}">
                <h2>${s.heading}</h2>
                ${(s.paragraphs || []).map((p) => `<p>${p}</p>`).join("")}
                ${s.callout ? `
                  <div class="insight-callout">
                    <div class="insight-callout-title">${s.callout.title}</div>
                    <p>${s.callout.text}</p>
                  </div>
                ` : ""}
                ${s.formula ? `
                  <div class="formula-card">
                    <div class="formula-label">${s.formula.label}</div>
                    <div class="formula-expr">${s.formula.expr}</div>
                    <div class="formula-note">${s.formula.note}</div>
                  </div>
                ` : ""}
                ${(s.paragraphsAfter || []).map((p) => `<p>${p}</p>`).join("")}
                ${s.bullets ? `
                  <ul class="longform-bullets">
                    ${s.bullets.map((b) => `<li><div><strong>${b.lead}</strong> — ${b.body}</div></li>`).join("")}
                  </ul>
                ` : ""}
              </section>
            `).join("")}

            <footer class="longform-signature reveal is-visible">
              <div>
                <div class="sig-team">${t("blogByPrefix")}${author}</div>
                <div class="sig-date">${lang === "zh" ? post.dateZh : post.dateEn} · ProjectT</div>
              </div>
              <a class="btn btn-soft" href="${href("blog/")}">← ${t("blogBack")}</a>
            </footer>
          </div>
        </div>
      </article>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Page 7: ABOUT (/about/)
     ------------------------------------------------------------------------ */
  function renderAbout() {
    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("aboutKicker")}</span>
          <h1 class="page-hero-title">${t("aboutTitle")}</h1>
          <p class="page-hero-lead">${t("aboutLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          <div class="cinema-frame reveal is-visible" style="margin-bottom:64px;">
            <video autoplay muted loop playsinline poster="${asset("assets/media/brand_emblem.jpg")}">
              <source src="${asset("assets/media/brand_emblem.mp4")}" type="video/mp4" />
            </video>
          </div>

          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("aboutBrandKicker")}</span>
              <h2 class="section-title">${t("aboutBrandTitle")}</h2>
              <p class="section-lead">${t("aboutBrandLead")}</p>
            </div>
          </div>

          <div class="brand-specimen-grid reveal is-visible">
            <div class="specimen light">
              <div style="display:flex;align-items:center;gap:14px;">
                ${logoSvg(48, "#141413")}
                <span style="font-size:30px;font-weight:700;letter-spacing:-0.03em;">ProjectT</span>
              </div>
              <div class="specimen-label">${t("aboutSpecLight")}</div>
            </div>
            <div class="specimen dark">
              <div style="display:flex;align-items:center;gap:14px;">
                ${logoSvg(48, "#F6F4EE")}
                <span style="font-size:30px;font-weight:700;letter-spacing:-0.03em;">ProjectT</span>
              </div>
              <div class="specimen-label">${t("aboutSpecDark")}</div>
            </div>
          </div>
        </div>
      </section>

      ${ctaBandHtml()}
    `;
  }

  /* ------------------------------------------------------------------------
     Modals: Full Blog Article Reader & Official Early Access Sheet
     ------------------------------------------------------------------------ */
  function ensureModal() {
    let el = document.getElementById("site-modal");
    if (!el) {
      el = document.createElement("div");
      el.id = "site-modal";
      el.className = "modal-backdrop";
      el.innerHTML = `<div class="modal-sheet" id="site-modal-sheet" role="dialog" aria-modal="true"></div>`;
      document.body.appendChild(el);
      el.addEventListener("click", (e) => {
        if (e.target === el) closeModal();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeModal();
      });
    }
    return el;
  }

  function closeModal() {
    const el = document.getElementById("site-modal");
    if (el) el.classList.remove("open");
    document.body.style.overflow = "";
  }

  function openPostModal(postId) {
    const post = BLOG_POSTS.find((p) => p.id === postId);
    if (!post) return;
    const modal = ensureModal();
    const sheet = modal.querySelector("#site-modal-sheet");
    const paras = lang === "zh" ? post.bodyZh : post.bodyEn;
    sheet.innerHTML = `
      <button type="button" class="modal-close" id="modal-close-btn">${t("closeModal")}</button>
      <div class="blog-meta">
        <span class="blog-cat">${lang === "zh" ? post.catZh : post.catEn}</span>
        <span>${lang === "zh" ? post.dateZh : post.dateEn}</span>
        <span>· ${lang === "zh" ? post.readZh : post.readEn}</span>
      </div>
      <h2 class="article-title">${lang === "zh" ? post.titleZh : post.titleEn}</h2>
      <div class="article-cover">
        ${post.video
          ? `<video autoplay muted loop playsinline poster="${asset(post.cover)}"><source src="${asset(post.video)}" type="video/mp4" /></video>`
          : `<img src="${asset(post.cover)}" alt="" />`}
      </div>
      <div class="article-prose">
        ${paras.map((p) => `<p>${p}</p>`).join("")}
      </div>
    `;
    sheet.querySelector("#modal-close-btn").addEventListener("click", closeModal);
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  function openAccessModal() {
    const modal = ensureModal();
    const sheet = modal.querySelector("#site-modal-sheet");
    const items = t("accessList");
    sheet.innerHTML = `
      <button type="button" class="modal-close" id="modal-close-btn">${t("closeModal")}</button>
      <span class="kicker">${t("accessKicker")}</span>
      <h2 class="article-title">${t("accessTitle")}</h2>
      <div class="article-prose">
        <p>${t("accessBody")}</p>
      </div>
      <ul class="clean-list" style="margin:20px 0 32px;">
        ${items.map((x) => `<li>${x}</li>`).join("")}
      </ul>
      <div style="display:flex;gap:12px;flex-wrap:wrap;">
        <a class="btn btn-dark" href="${SITE.repoUrl}" target="_blank" rel="noopener noreferrer">${t("accessPrimary")} ↗</a>
        <a class="btn btn-soft" href="${href("blog/")}">${t("accessSecondary")}</a>
      </div>
    `;
    sheet.querySelector("#modal-close-btn").addEventListener("click", closeModal);
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  /* ------------------------------------------------------------------------
     Wire Page Interactions & Adaptive Header
     ------------------------------------------------------------------------ */
  function bindPageEvents() {
    const main = document.getElementById("page-main");
    if (!main) return;

    // Hero video pause/play control
    const hv = main.querySelector("#hero-video");
    const hvBtn = main.querySelector("#hero-video-toggle");
    if (hv && hvBtn) {
      hvBtn.addEventListener("click", () => {
        if (hv.paused) {
          hv.play().catch(() => {});
          hvBtn.textContent = t("pauseVideo");
        } else {
          hv.pause();
          hvBtn.textContent = t("playVideo");
        }
      });
    }

    // Showcase scene tabs on Home
    main.querySelectorAll("[data-scene]").forEach((tab) => {
      tab.addEventListener("click", () => {
        const nextId = tab.dataset.scene;
        const scene = SHOWCASE_SCENES.find((s) => s.id === nextId);
        if (!scene) return;
        activeShowcaseId = nextId;
        main.querySelectorAll("[data-scene]").forEach((b) => b.classList.toggle("active", b.dataset.scene === nextId));
        const sv = main.querySelector("#showcase-video");
        const st = main.querySelector("#showcase-tag");
        if (sv) {
          sv.poster = asset(scene.poster);
          sv.innerHTML = `<source src="${asset(scene.video)}" type="video/mp4" />`;
          sv.load();
          sv.play().catch(() => {});
        }
        if (st) st.textContent = lang === "zh" ? scene.zhTag : scene.enTag;
      });
    });

    // Blog cards with dedicated permalink navigate to full article page; others open reader modal
    main.querySelectorAll("[data-permalink]").forEach((card) => {
      card.addEventListener("click", () => {
        window.location.href = href(card.dataset.permalink);
      });
    });
    main.querySelectorAll("[data-post-id]").forEach((card) => {
      card.addEventListener("click", () => openPostModal(card.dataset.postId));
    });

    // Blog category filter
    main.querySelectorAll("[data-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeBlogCat = btn.dataset.cat;
        renderMain();
      });
    });

    // Roadmap expand/collapse
    main.querySelectorAll(".rm-node .rm-head").forEach((head) => {
      head.addEventListener("click", () => {
        const node = head.closest(".rm-node");
        const id = node.dataset.rmId;
        if (openRoadmapIds.has(id)) openRoadmapIds.delete(id);
        else openRoadmapIds.add(id);
        renderMain();
      });
    });
    const expAll = main.querySelector("#rm-expand-all");
    if (expAll) {
      expAll.addEventListener("click", () => {
        openRoadmapIds = new Set(ROADMAP_PHASES.map((p) => p.id));
        renderMain();
      });
    }
    const colAll = main.querySelector("#rm-collapse-all");
    if (colAll) {
      colAll.addEventListener("click", () => {
        openRoadmapIds = new Set();
        renderMain();
      });
    }

    // Early Access buttons inside main
    main.querySelectorAll("[data-open-access]").forEach((el) => {
      el.addEventListener("click", openAccessModal);
    });
  }

  function renderMain() {
    const main = document.getElementById("page-main");
    if (!main) return;
    if (PAGE === "home") main.innerHTML = renderHome();
    else if (PAGE === "product") main.innerHTML = renderProduct();
    else if (PAGE === "capabilities") main.innerHTML = renderCapabilities();
    else if (PAGE === "safety") main.innerHTML = renderSafety();
    else if (PAGE === "roadmap") main.innerHTML = renderRoadmap();
    else if (PAGE === "blog") main.innerHTML = renderBlog();
    else if (PAGE === "article") main.innerHTML = renderArticle();
    else if (PAGE === "about") main.innerHTML = renderAbout();
    bindPageEvents();
    syncHeaderTheme();
  }

  function syncHeaderTheme() {
    const header = document.getElementById("site-header");
    if (!header) return;
    const y = window.scrollY;
    header.classList.toggle("is-scrolled", y > 16);
    const darkBands = document.querySelectorAll("[data-dark-band]");
    let onDark = false;
    const hMid = header.offsetHeight * 0.5;
    darkBands.forEach((band) => {
      const r = band.getBoundingClientRect();
      if (r.top <= hMid && r.bottom >= hMid) onDark = true;
    });
    header.classList.toggle("on-dark", onDark);
  }

  function renderAll() {
    renderHeader();
    renderMain();
    renderFooter();
  }

  window.addEventListener("scroll", syncHeaderTheme, { passive: true });
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  renderAll();
})();
