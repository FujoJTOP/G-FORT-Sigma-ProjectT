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
  let openRoadmapIds = new Set(["stage-4", "stage-final"]);
  let mobileMenuOpen = false;
  let calcState = { vram: 12, ram: 32, ssd: "nvme4", mode: "rec" };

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
            <a href="${href("requirements/")}">${lang === "zh" ? "系统与硬件要求" : "System Requirements"}</a>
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
     Page 4B: SYSTEM REQUIREMENTS (/requirements/)
     ------------------------------------------------------------------------ */
  function evalCalc() {
    const modes = {
      lite: { needVram: 5.2, needRam: 14.0, needSsd: "nvme3", zh: "精简文字推理模式", en: "Lite Reasoning Mode" },
      rec:  { needVram: 10.6, needRam: 26.5, needSsd: "nvme4", zh: "完整本地实时模式", en: "Full Local Real-Time" },
      flag: { needVram: 15.4, needRam: 42.0, needSsd: "nvme4", zh: "高保真 3D 开放世界模式", en: "Flagship 3D Open-World" },
      pro:  { needVram: 28.0, needRam: 72.0, needSsd: "nvme4", zh: "本地持续自进化工作站模式", en: "Local Evolution Workstation" },
    };
    const m = modes[calcState.mode] || modes.rec;
    const vramPct = Math.min(100, Math.round((m.needVram / calcState.vram) * 100));
    const ramPct = Math.min(100, Math.round((m.needRam / calcState.ram) * 100));
    const vramOk = calcState.vram >= m.needVram + 0.8;
    const vramTight = !vramOk && calcState.vram >= m.needVram - 0.6;
    const ramOk = calcState.ram >= m.needRam + 3.0;
    const ssdBad = calcState.ssd === "sata";

    const swapSec = calcState.ssd === "nvme4" ? (calcState.ram >= 64 ? "0.2 – 0.4 s" : "0.6 – 1.2 s")
                  : calcState.ssd === "nvme3" ? "1.4 – 2.5 s" : "6.0 – 14.0 s+";

    let status = "pass";
    let verdictZh = "完美适配 · 推荐流畅运行";
    let verdictEn = "Ready · Smooth Experience";
    let headlineZh = `您的配置可轻松驾驭「${m.zh}」`;
    let headlineEn = `Your PC comfortably runs ${m.en}`;
    let descZh = `显存与系统内存均留有充足余量，模块动态切换延迟约 ${swapSec}，日常可安静、稳定且无爆显存风险地运行。`;
    let descEn = `Both VRAM and system RAM have healthy headroom (estimated swap latency ${swapSec}) for quiet, stable daily operation.`;

    const tipsZh = [];
    const tipsEn = [];

    if (!vramOk || !ramOk || ssdBad) {
      if (calcState.vram < m.needVram - 0.6 || (calcState.ram < m.needRam * 0.72) || (ssdBad && calcState.mode !== "lite")) {
        status = "fail";
        verdictZh = "硬件低于该模式门槛 · 建议升级或切换轻载模式";
        verdictEn = "Below Target Threshold · Upgrade or Use Lite Mode";
        headlineZh = `当前配置在「${m.zh}」下存在明显瓶颈`;
        headlineEn = `Bottleneck detected for ${m.en}`;
        descZh = "为避免爆显存闪退或严重磁盘卡顿，建议先切换至更轻量的运行档位，或按下方建议针对性升级短板部件。";
        descEn = "To avoid out-of-memory crashes or heavy disk swapping, switch to a lighter mode or upgrade the bottleneck below.";
      } else {
        status = "warn";
        verdictZh = "可运行 · 接近安全水位边缘";
        verdictEn = "Runnable · Tight Headroom";
        headlineZh = `可运行「${m.zh}」，建议关闭后台大内存软件`;
        headlineEn = `Runnable in ${m.en} with tight margins`;
        descZh = `硬件容量处于可用边缘（预计模块切换约 ${swapSec}），建议在运行时关闭多标签浏览器与大型游戏以保证稳定。`;
        descEn = `Resources are close to the ceiling (est. swap ${swapSec}); close heavy background apps for best stability.`;
      }
    }

    if (!vramOk) {
      tipsZh.push(`显卡显存偏紧：该模式实估峰值约 ${m.needVram.toFixed(1)} GB，建议升级至 ≥ ${Math.ceil(m.needVram + 1.4)} GB 显存显卡（如 12 GB / 16 GB / 24 GB）。`);
      tipsEn.push(`VRAM constraint: target peaks near ${m.needVram.toFixed(1)} GB; consider a ≥ ${Math.ceil(m.needVram + 1.4)} GB GPU.`);
    }
    if (!ramOk) {
      tipsZh.push(`系统内存偏紧：该模式峰值需约 ${m.needRam.toFixed(0)} GB，建议升级双通道内存至 ≥ ${m.needRam > 32 ? 64 : 32} GB DDR5。`);
      tipsEn.push(`System RAM constraint: target peaks near ${m.needRam.toFixed(0)} GB; upgrade to ≥ ${m.needRam > 32 ? 64 : 32} GB dual-channel DDR5.`);
    }
    if (ssdBad) {
      tipsZh.push("存储瓶颈警告：SATA SSD / 机械硬盘会大幅拖慢冷启动与长期记忆检索，强烈建议更换 PCIe 4.0 NVMe 固态硬盘。");
      tipsEn.push("Storage bottleneck: SATA/HDD severely slows cold loads and memory recall; upgrade to a PCIe 4.0 NVMe SSD.");
    }
    if (!tipsZh.length) {
      tipsZh.push("小贴士：在主板 BIOS 中开启 Resizable BAR，并保持 NVIDIA 驱动 ≥ 560.xx，可进一步释放约 8–12% 的切换效率。");
      tipsEn.push("Tip: Enable Resizable BAR in BIOS and keep GPU drivers ≥ 560.xx for optimal module-switching responsiveness.");
    }

    return {
      m, vramPct, ramPct, swapSec, status,
      vramBarCls: calcState.vram < m.needVram ? "over" : vramOk ? "ok" : "warn",
      ramBarCls: calcState.ram < m.needRam ? "over" : ramOk ? "ok" : "warn",
      verdict: lang === "zh" ? verdictZh : verdictEn,
      headline: lang === "zh" ? headlineZh : headlineEn,
      desc: lang === "zh" ? descZh : descEn,
      tips: lang === "zh" ? tipsZh : tipsEn,
    };
  }

  function renderRequirements() {
    const res = evalCalc();
    const vramOpts = [6, 8, 12, 16, 24, 32];
    const ramOpts = [16, 32, 64, 128];
    const ssdOpts = [
      { id: "sata",  zh: "SATA / 机械硬盘", en: "SATA / HDD" },
      { id: "nvme3", zh: "NVMe PCIe 3.0",  en: "NVMe Gen3" },
      { id: "nvme4", zh: "NVMe PCIe 4.0+", en: "NVMe Gen4/5" },
    ];
    const modeOpts = [
      { id: "lite", zh: "精简文字推理",     en: "Lite Reasoning" },
      { id: "rec",  zh: "完整本地实时版",   en: "Full Real-Time" },
      { id: "flag", zh: "高保真 3D 开放世界", en: "Flagship 3D" },
      { id: "pro",  zh: "自进化工作站",     en: "Workstation" },
    ];

    return `
      <section class="page-hero">
        <div class="container reveal is-visible">
          <span class="kicker">${t("reqKicker")}</span>
          <h1 class="page-hero-title">${t("reqTitle")}</h1>
          <p class="page-hero-lead">${t("reqLead")}</p>
        </div>
      </section>

      <section class="section-tight">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("reqTierKicker")}</span>
              <h2 class="section-title">${t("reqTierTitle")}</h2>
            </div>
          </div>

          <div class="tier-grid">
            ${REQUIREMENTS_TIERS.map((tier) => `
              <article class="tier-card ${tier.recommended ? "recommended" : ""} reveal is-visible">
                <div>
                  <span class="tier-badge">${lang === "zh" ? tier.badgeZh : tier.badgeEn}</span>
                  <h3>${lang === "zh" ? tier.titleZh : tier.titleEn}</h3>
                  <p class="tier-sub">${lang === "zh" ? tier.subZh : tier.subEn}</p>
                </div>
                <div class="tier-specs">
                  ${(lang === "zh" ? tier.specsZh : tier.specsEn).map(([k, v]) => `
                    <div class="tier-kv"><span>${k}</span><span>${v}</span></div>
                  `).join("")}
                </div>
              </article>
            `).join("")}
          </div>
        </div>
      </section>

      <section class="section section-soft">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("reqCalcKicker")}</span>
              <h2 class="section-title">${t("reqCalcTitle")}</h2>
              <p class="section-lead">${t("reqCalcLead")}</p>
            </div>
          </div>

          <div class="calc-panel reveal is-visible">
            <div>
              <div class="calc-group">
                <span class="calc-label">${lang === "zh" ? "1. 您的独立显卡显存（VRAM）" : "1. Your GPU Video Memory (VRAM)"}</span>
                <div class="calc-pills">
                  ${vramOpts.map((v) => `
                    <button type="button" class="calc-pill ${calcState.vram === v ? "active" : ""}" data-calc-k="vram" data-calc-v="${v}">${v >= 32 ? "32 GB+" : `${v} GB`}</button>
                  `).join("")}
                </div>
              </div>

              <div class="calc-group">
                <span class="calc-label">${lang === "zh" ? "2. 您的电脑系统内存（RAM）" : "2. Your System Memory (RAM)"}</span>
                <div class="calc-pills">
                  ${ramOpts.map((r) => `
                    <button type="button" class="calc-pill ${calcState.ram === r ? "active" : ""}" data-calc-k="ram" data-calc-v="${r}">${r >= 128 ? "128 GB+" : `${r} GB`}</button>
                  `).join("")}
                </div>
              </div>

              <div class="calc-group">
                <span class="calc-label">${lang === "zh" ? "3. 您的主硬盘规格" : "3. Primary Storage Drive"}</span>
                <div class="calc-pills">
                  ${ssdOpts.map((s) => `
                    <button type="button" class="calc-pill ${calcState.ssd === s.id ? "active" : ""}" data-calc-k="ssd" data-calc-v="${s.id}">${lang === "zh" ? s.zh : s.en}</button>
                  `).join("")}
                </div>
              </div>

              <div class="calc-group">
                <span class="calc-label">${lang === "zh" ? "4. 期望开启的运行模式" : "4. Target Operating Mode"}</span>
                <div class="calc-pills">
                  ${modeOpts.map((mo) => `
                    <button type="button" class="calc-pill ${calcState.mode === mo.id ? "active" : ""}" data-calc-k="mode" data-calc-v="${mo.id}">${lang === "zh" ? mo.zh : mo.en}</button>
                  `).join("")}
                </div>
              </div>
            </div>

            <div class="calc-result">
              <div class="calc-verdict ${res.status}">${res.verdict}</div>
              <h3>${res.headline}</h3>
              <p>${res.desc}</p>

              <div class="meter-block">
                <div class="meter-head">
                  <span>${lang === "zh" ? "预估峰值显存占用" : "Estimated Peak VRAM"}</span>
                  <span>${res.m.needVram.toFixed(1)} GB / ${calcState.vram} GB</span>
                </div>
                <div class="meter-track"><div class="meter-fill ${res.vramBarCls}" style="width:${res.vramPct}%;"></div></div>
              </div>

              <div class="meter-block">
                <div class="meter-head">
                  <span>${lang === "zh" ? "预估峰值系统内存" : "Estimated Peak System RAM"}</span>
                  <span>${res.m.needRam.toFixed(1)} GB / ${calcState.ram} GB</span>
                </div>
                <div class="meter-track"><div class="meter-fill ${res.ramBarCls}" style="width:${res.ramPct}%;"></div></div>
              </div>

              <div class="meter-head" style="margin-top:12px;">
                <span>${lang === "zh" ? "预估跨模块热切换耗时" : "Est. Dynamic Module Swap"}</span>
                <span>${res.swapSec}</span>
              </div>

              <div class="calc-tips">
                ${res.tips.map((tip) => `<div>• ${tip}</div>`).join("")}
              </div>
            </div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("reqSpecKicker")}</span>
              <h2 class="section-title">${t("reqSpecTitle")}</h2>
              <p class="section-lead">${t("reqSpecLead")}</p>
            </div>
          </div>

          ${REQUIREMENTS_SPEC_SECTIONS.map((sec) => `
            <div class="spec-section-card reveal is-visible">
              <div class="spec-cat-head">
                <h3>${lang === "zh" ? sec.titleZh : sec.titleEn}</h3>
                <span>${lang === "zh" ? sec.subZh : sec.subEn}</span>
              </div>
              <div class="spec-table-wrap">
                <table class="spec-table">
                  <thead>
                    <tr>
                      <th>${t("reqColParam")}</th>
                      <th>${t("reqColMin")}</th>
                      <th>${t("reqColRec")}</th>
                      <th>${t("reqColFlag")}</th>
                      <th>${t("reqColPro")}</th>
                      <th>${t("reqColNote")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${sec.rows.map((r) => `
                      <tr>
                        <td class="param-name">${lang === "zh" ? r.paramZh : r.paramEn}</td>
                        <td>${lang === "zh" ? r.minZh : r.minEn}</td>
                        <td class="rec-col">${lang === "zh" ? r.recZh : r.recEn}</td>
                        <td>${lang === "zh" ? r.flagZh : r.flagEn}</td>
                        <td>${lang === "zh" ? r.proZh : r.proEn}</td>
                        <td class="note-col">${lang === "zh" ? r.noteZh : r.noteEn}</td>
                      </tr>
                    `).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          `).join("")}
        </div>
      </section>

      <section class="section section-soft">
        <div class="container">
          <div class="section-head reveal is-visible">
            <div>
              <span class="kicker">${t("reqFloorKicker")}</span>
              <h2 class="section-title">${t("reqFloorTitle")}</h2>
              <p class="section-lead">${t("reqFloorLead")}</p>
            </div>
          </div>

          <div class="floor-grid">
            ${REQUIREMENTS_FLOORS.map((fl) => `
              <div class="floor-card reveal is-visible">
                <div class="floor-metric">${fl.metric}</div>
                <h4>${lang === "zh" ? fl.titleZh : fl.titleEn}</h4>
                <p>${lang === "zh" ? fl.descZh : fl.descEn}</p>
              </div>
            `).join("")}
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

    // Interactive Hardware Calculator buttons on /requirements/
    main.querySelectorAll("[data-calc-k]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.calcK;
        const v = btn.dataset.calcV;
        calcState[k] = (k === "vram" || k === "ram") ? Number(v) : v;
        renderMain();
      });
    });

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
    else if (PAGE === "requirements") main.innerHTML = renderRequirements();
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
