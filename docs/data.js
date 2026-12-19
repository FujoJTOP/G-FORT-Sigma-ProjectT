/* ==========================================================================
   ProjectT — Official Product Bilingual Content Store (ZH / EN)
   100% Pure Official Product Voice · Zero Technical Jargon · Zero Experiment Data
   Blog is localized as "新闻" in Chinese and "Blog" in English.
   ========================================================================== */

const SITE = {
  brand: "ProjectT",
  repoUrl: "https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT",
  email: "hello@projectt.ai",
  year: "2026",
};

const NAV_ITEMS = [
  { id: "product",      route: "product/",      zh: "产品",     en: "Product" },
  { id: "capabilities", route: "capabilities/", zh: "能力",     en: "Capabilities" },
  { id: "safety",       route: "safety/",       zh: "安全",     en: "Safety" },
  { id: "requirements", route: "requirements/", zh: "配置要求", en: "Requirements" },
  { id: "roadmap",      route: "roadmap/",      zh: "路线图",   en: "Roadmap" },
  { id: "blog",         route: "blog/",         zh: "新闻",     en: "Blog" },
  { id: "about",        route: "about/",        zh: "关于",     en: "About" },
];

const COPY = {
  zh: {
    brandTag: "走向未来",
    navAccess: "抢先体验",
    menuOpen: "菜单",
    menuClose: "关闭",
    closeModal: "关闭",
    pauseVideo: "暂停画面",
    playVideo: "播放画面",

    /* Home */
    homeAnnouncementBadge: "重磅新闻 · 2026-12-18",
    homeAnnouncementText: "对于 GRI 的重大突破与部分技术详解 — ProjectT项目组",
    homeTitleHtml: "面向真实世界的<strong>通用智能</strong>。",
    homeLead: "ProjectT 不止停留在对话框里。它被设计用来清晰思考、主动核验自己的判断，并在现实世界中与人安全、稳定地协同工作。",
    homeCtaPrimary: "探索产品",
    homeCtaSecondary: "阅读新闻",
    homeCinemaKicker: "PROJECT T · 走向未来",
    homeCinemaCaption: "让智能走出屏幕，以清晰、克制与可信的方式融入现实世界。",

    pillarsKicker: "为什么选择 ProjectT",
    pillarsTitle: "从会说话的工具，迈向值得托付的伙伴",
    pillarsLead: "我们从第一性原理出发，重新思考一款面向未来的通用智能产品应当具备的品质。",

    showcaseKicker: "产品体验",
    showcaseTitle: "理解语言，更理解现实世界的因果",
    showcaseLead: "无论是复杂规划、日常决策，还是走进真实物理空间的精细协作，ProjectT 始终保持一致的清醒与稳健。",

    homeBlogKicker: "新闻",
    homeBlogTitle: "来自 ProjectT 的最新声音",
    homeBlogAll: "查看全部新闻",

    ctaTitle: "与我们一起，走向未来。",
    ctaLead: "ProjectT 正逐步面向科研团队、产业伙伴与早期体验者开放。欢迎了解我们的产品进展并预约交流。",
    ctaPrimary: "预约早期体验",
    ctaSecondary: "了解产品路线图",

    /* Product */
    prodKicker: "产品体系",
    prodTitle: "一套面向真实世界的通用智能产品。",
    prodLead: "ProjectT 将清晰推理、现实世界协作与全流程安全融合为统一体验，帮助个人与组织应对真正重要且复杂的任务。",
    prodUseKicker: "应用场景",
    prodUseTitle: "为真实而重要的工作而生",
    prodUseLead: "从探索未知的前沿团队到注重品质的现代工作室，ProjectT 在关键时刻提供冷静、可靠的支持。",

    /* Capabilities */
    capKicker: "核心能力",
    capTitle: "不仅给出答案，更对结果负责。",
    capLead: "传统对话工具擅长流畅表达，却常常在复杂现实面前力不从心。ProjectT 从底层重塑了智能思考、记忆与行动的方式。",
    capCompKicker: "代际跨越",
    capCompTitle: "从对话式助手，走向通用智能产品",
    capColDim: "维度",
    capColOld: "传统对话工具",
    capColNew: "ProjectT",

    /* Safety */
    safeKicker: "安全与原则",
    safeTitle: "可信，是产品成立的前提。",
    safeLead: "真正的通用智能不该让人感到不安。我们将诚实、透明与人类主导写入产品最核心的准则之中。",
    safePromiseTitle: "我们的诚实承诺",
    safePromiseBody: "我们只展示真实可达的产品能力，绝不夸大效果，也不回避尚未解决的边界。每当系统面对超出把握的情境时，主动停下并如实告知，比强行作答更有价值。",

    /* Requirements */
    reqKicker: "系统与硬件规格 · 完整计算说明",
    reqTitle: "运行 ProjectT 所需的最小系统与电脑硬件要求。",
    reqLead: "ProjectT 从底层专为本地个人电脑与工作站高效运行而设计。本页为您详尽测算并列出从“最低准入门槛”到“旗舰开放世界”与“本地自进化工作站”的全部硬件参数——涵盖显卡、显存位宽与带宽、内存容量与通道、处理器、PCIe 总线、固态存储读写、供电散热、操作系统与外设接口。",
    reqTierKicker: "四档配置总览",
    reqTierTitle: "选择适合您使用场景的硬件档位",
    reqCalcKicker: "交互式配置核验",
    reqCalcTitle: "我的电脑能流畅运行 ProjectT 吗？",
    reqCalcLead: "选择您当前的电脑硬件参数与期望开启的产品模式，实时测算显存占用、系统内存水位、切页响应与升级建议。",
    reqSpecKicker: "全维度硬件参数详表",
    reqSpecTitle: "八大硬件与系统子系统完整规格",
    reqSpecLead: "所有数值均基于实测运行包络与物理带宽公式测算，并已为操作系统与后台任务预留安全缓冲空间。",
    reqFloorKicker: "为什么是这些数字？",
    reqFloorTitle: "最小硬件下界的四大物理计算逻辑",
    reqFloorLead: "我们不拍脑袋定配置。每一条最低与推荐指标背后，都对应着真实的显存、总线带宽与长程记忆物理规律。",
    reqColParam: "硬件参数项",
    reqColMin: "最低准入（精简版）",
    reqColRec: "推荐标准（完整本地版）",
    reqColFlag: "旗舰开放世界版",
    reqColPro: "工作站 / 自进化版",
    reqColNote: "计算依据与工程说明",

    /* Roadmap */
    rmKicker: "产品路线图 · 更新至 2026年12月18日",
    rmTitle: "清晰、克制地走向开放世界通用智能。",
    rmLead: "点击下方任意阶段即可展开细项任务。我们已扎实完成前三个基础与实境阶段，正稳步推进无损长程记忆与开放世界自治，直至最终愿景实现。",
    rmExpandAll: "全部展开",
    rmCollapseAll: "全部收起",

    /* Blog (新闻) */
    blogKicker: "新闻",
    blogTitle: "产品发布、技术突破与长期思考。",
    blogLead: "在这里了解 ProjectT 的重大突破、产品进展以及我们对通用智能未来的官方观点。",
    blogReadMore: "阅读全文",
    blogAllCat: "全部",
    blogBack: "返回新闻",
    blogTocLabel: "全文导览",
    blogByPrefix: "署名：",

    /* About */
    aboutKicker: "关于 ProjectT",
    aboutTitle: "走向未来。",
    aboutLead: "ProjectT 是一家专注于打造可信赖通用人工智能产品的独立团队。我们相信，最伟大的技术应当安静、优雅、诚实，并切实拓展人类的创造力与自由。",
    aboutBrandKicker: "品牌标识",
    aboutBrandTitle: "三叶归核，秩序与演进的象征",
    aboutBrandLead: "三道向心汇聚的几何弧线，象征思考、现实行动与安全护栏的平衡统一。",
    aboutSpecLight: "浅色建筑石面标准版",
    aboutSpecDark: "深色曜石展厅标准版",

    /* Early Access Modal */
    accessKicker: "早期体验计划",
    accessTitle: "成为首批体验 ProjectT 的伙伴",
    accessBody: "ProjectT 当前正处于面向受邀合作伙伴与早期体验者的定向打磨阶段。我们坚持在每一项能力达到稳定、安全与易用标准后再逐步扩大开放范围。",
    accessList: [
      "优先体验 ProjectT 核心智能与新一代工作流产品",
      "与产品及设计团队直接沟通真实场景需求",
      "第一时间获取官方新闻与重大版本更新通知",
    ],
    accessPrimary: "访问官方 GitHub 主页",
    accessSecondary: "阅读最新新闻",

    /* Footer */
    footerDesc: "走向未来——致力于打造安全、诚实、面向真实世界的通用人工智能产品。",
    footerColProduct: "产品",
    footerColCompany: "公司",
    footerColConnect: "关注",
    footerRights: "© 2026 ProjectT. 保留所有权利。",
    footerMotto: "以清晰、诚实与克制，构建面向未来的智能产品。",
  },
  en: {
    brandTag: "Toward the Future",
    navAccess: "Early Access",
    menuOpen: "Menu",
    menuClose: "Close",
    closeModal: "Close",
    pauseVideo: "Pause Motion",
    playVideo: "Play Motion",

    /* Home */
    homeAnnouncementBadge: "Breakthrough · 2026-12-18",
    homeAnnouncementText: "A Major Breakthrough in GRI: Selected Technical Insights — ProjectT Team",
    homeTitleHtml: "<strong>General intelligence</strong> for the real world.",
    homeLead: "ProjectT is built to go beyond the chat box. It thinks carefully, checks its own reasoning before acting, and works safely alongside people in physical reality.",
    homeCtaPrimary: "Explore Product",
    homeCtaSecondary: "Read the Blog",
    homeCinemaKicker: "PROJECT T · TOWARD THE FUTURE",
    homeCinemaCaption: "Bringing calm, dependable intelligence off the screen and into everyday reality.",

    pillarsKicker: "Why ProjectT",
    pillarsTitle: "From a conversational tool to a partner you can trust",
    pillarsLead: "Designed from first principles around clarity, physical common sense, and quiet reliability.",

    showcaseKicker: "Product Experience",
    showcaseTitle: "Understands language. Respects reality.",
    showcaseLead: "Whether planning complex decisions or acting with precision in physical spaces, ProjectT brings calm judgment to every step.",

    homeBlogKicker: "Blog",
    homeBlogTitle: "Latest from ProjectT",
    homeBlogAll: "View all posts",

    ctaTitle: "Step toward the future with us.",
    ctaLead: "ProjectT is gradually opening to early partners, builders, and teams shaping tomorrow. Explore our roadmap or request early access.",
    ctaPrimary: "Request Early Access",
    ctaSecondary: "View Roadmap",

    /* Product */
    prodKicker: "Product Suite",
    prodTitle: "One cohesive intelligence built for real work.",
    prodLead: "ProjectT brings clear reasoning, physical-world capability, and built-in safety together into a single, refined product experience.",
    prodUseKicker: "Where It Helps",
    prodUseTitle: "Crafted for work that truly matters",
    prodUseLead: "From discovery teams to modern studios and everyday workflows, ProjectT delivers steady, transparent support.",

    /* Capabilities */
    capKicker: "Capabilities",
    capTitle: "Built not just to answer, but to stand behind its work.",
    capLead: "Conventional chat assistants sound fluent yet struggle when real-world stakes arise. ProjectT rethinks how intelligence remembers, checks itself, and acts.",
    capCompKicker: "A New Generation",
    capCompTitle: "Moving beyond conventional chatbots",
    capColDim: "Dimension",
    capColOld: "Conventional Assistants",
    capColNew: "ProjectT",

    /* Safety */
    safeKicker: "Safety & Principles",
    safeTitle: "Trust is where the product begins.",
    safeLead: "Dependable intelligence should feel calm, transparent, and firmly under human direction. Safety is woven into every decision before an action ever happens.",
    safePromiseTitle: "Our Commitment to Honesty",
    safePromiseBody: "We share only what our product genuinely delivers—never overstating capability or hiding boundaries. When a situation falls outside certainty, pausing honestly is always better than guessing.",

    /* Requirements */
    reqKicker: "System & Hardware Specifications · Detailed Guide",
    reqTitle: "Minimum system and PC hardware requirements for ProjectT.",
    reqLead: "ProjectT is engineered from the ground up to run smoothly on local personal computers and workstations. Below is our exhaustive specification across four deployment tiers—covering GPU VRAM, memory bus & bandwidth, system RAM, CPU cores & instruction sets, PCIe lanes, NVMe throughput, power & cooling, OS drivers, and physical peripherals.",
    reqTierKicker: "Four Hardware Tiers",
    reqTierTitle: "Find the configuration tailored to your workflow",
    reqCalcKicker: "Interactive Compatibility Estimator",
    reqCalcTitle: "Check how your computer runs ProjectT",
    reqCalcLead: "Select your PC hardware and target mode to estimate live VRAM headroom, system RAM footprint, switching latency, and targeted upgrade advice.",
    reqSpecKicker: "Complete Parameter Matrix",
    reqSpecTitle: "Detailed specifications across all 8 hardware subsystems",
    reqSpecLead: "Every figure accounts for real-world runtime envelopes plus comfortable headroom for your operating system and display compositor.",
    reqFloorKicker: "How These Numbers Are Calculated",
    reqFloorTitle: "Four physical principles behind the minimum floors",
    reqFloorLead: "Every minimum and recommended threshold stems directly from memory capacity, bus bandwidth, and long-horizon storage laws.",
    reqColParam: "Specification",
    reqColMin: "Minimum Entry",
    reqColRec: "Recommended Standard",
    reqColFlag: "Flagship Open-World",
    reqColPro: "Workstation / Pro",
    reqColNote: "Engineering Rationale",

    /* Roadmap */
    rmKicker: "Product Roadmap · Updated December 18, 2026",
    rmTitle: "A calm, deliberate path to open-world General Intelligence.",
    rmLead: "Select any stage below to explore its milestones. With our first three stages complete, we are advancing long-horizon memory and open-world autonomy toward our ultimate destination.",
    rmExpandAll: "Expand All",
    rmCollapseAll: "Collapse All",

    /* Blog */
    blogKicker: "Blog",
    blogTitle: "Breakthroughs, product launches, and perspectives.",
    blogLead: "Official announcements and deep dives from the ProjectT team on building calm, trustworthy general intelligence.",
    blogReadMore: "Read article",
    blogAllCat: "All",
    blogBack: "Back to Blog",
    blogTocLabel: "Contents",
    blogByPrefix: "By ",

    /* About */
    aboutKicker: "About ProjectT",
    aboutTitle: "Toward the Future.",
    aboutLead: "ProjectT is an independent team building trustworthy General Intelligence as a real-world product. We believe enduring technology should feel quiet, honest, and deeply human.",
    aboutBrandKicker: "Brand Identity",
    aboutBrandTitle: "Three blades, one balanced core",
    aboutBrandLead: "Our three converging geometric arcs represent the harmony of clear thought, physical action, and built-in safety.",
    aboutSpecLight: "Warm Limestone Light Lockup",
    aboutSpecDark: "Obsidian Gallery Dark Lockup",

    /* Early Access Modal */
    accessKicker: "Early Access Program",
    accessTitle: "Be among the first to work with ProjectT",
    accessBody: "ProjectT is currently onboarding a curated group of early partners as we refine stability, safety, and everyday usability before broader release.",
    accessList: [
      "Early access to ProjectT Core and next-generation workflows",
      "Direct product feedback sessions with our engineering and design team",
      "First notice of major releases and official product milestones",
    ],
    accessPrimary: "Visit Official GitHub",
    accessSecondary: "Read the Blog",

    /* Footer */
    footerDesc: "Toward the Future — Building honest, safe, real-world General Intelligence as a flagship product.",
    footerColProduct: "Product",
    footerColCompany: "Company",
    footerColConnect: "Connect",
    footerRights: "© 2026 ProjectT. All rights reserved.",
    footerMotto: "Built with clarity, honesty, and care.",
  },
};

const HOME_PILLARS = [
  {
    icon: `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 8v4l2.5 2.5"/></svg>`,
    route: "capabilities/",
    zhTitle: "先思考，再作答",
    enTitle: "Thinks Before Answering",
    zhDesc: "面对复杂或从未见过的问题，ProjectT 不会仓促猜测，而是先梳理逻辑、反复自我校验，再交付清晰可靠的结论。",
    enDesc: "Rather than rushing to sound fluent, ProjectT works through complex problems methodically and checks its own conclusions before responding.",
    zhLink: "了解核心能力",
    enLink: "Explore capabilities",
  },
  {
    icon: `<svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="4"/><path d="M9 12h6M12 9v6"/></svg>`,
    route: "product/",
    zhTitle: "走进真实世界",
    enTitle: "Acts in Physical Reality",
    zhDesc: "超越纯文字交互，能够理解空间、光线、物体触感与动作后果，以从容稳健的方式协助完成现实世界中的任务。",
    enDesc: "Goes beyond text to understand space, light, touch, and physical cause-and-effect—bringing steady capability into real environments.",
    zhLink: "探索产品体系",
    enLink: "Explore the product",
  },
  {
    icon: `<svg viewBox="0 0 24 24"><path d="M12 3l7 4v5c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V7l7-4z"/><path d="M9.5 12.2l1.8 1.8 3.6-3.8"/></svg>`,
    route: "safety/",
    zhTitle: "内生安全与诚实",
    enTitle: "Honest & Safe by Design",
    zhDesc: "安全不是事后加装的过滤网，而是融于每一次决策的底线。遇到不确定之处，系统会坦诚说明，而非编造答案。",
    enDesc: "Safety is never an afterthought. Every action respects clear boundaries, and whenever uncertainty arises, ProjectT says so plainly.",
    zhLink: "阅读安全原则",
    enLink: "Read safety charter",
  },
];

const SHOWCASE_SCENES = [
  {
    id: "think",
    num: "01",
    video: "assets/media/stone_order.mp4",
    poster: "assets/media/stone_order.jpg",
    zhTag: "清晰秩序 · 自主推演",
    enTag: "Clarity & Structured Thinking",
    zhTitle: "在纷繁之中，建立清晰秩序",
    enTitle: "Bringing order to complex work",
    zhDesc: "将庞杂的信息与目标拆解为条理清晰的步骤，像经验丰富的专业伙伴一样陪你推演每一种可能。",
    enDesc: "Turns sprawling, ambiguous goals into calm, well-checked plans—thinking alongside you like a seasoned collaborator.",
  },
  {
    id: "act",
    num: "02",
    video: "assets/media/physical_arm.mp4",
    poster: "assets/media/physical_arm.jpg",
    zhTag: "真实触达 · 精细协作",
    enTag: "Real-World Physical Grace",
    zhTitle: "轻柔、精准地触碰现实",
    enTitle: "Gentle, dependable physical action",
    zhDesc: "理解每一次接触与互动的力度和分寸，在陌生环境和真实物体面前同样从容有序。",
    enDesc: "Understands proportion, contact, and real-world surroundings, operating with calm poise even in unfamiliar settings.",
  },
  {
    id: "future",
    num: "03",
    video: "assets/media/horizon_future.mp4",
    poster: "assets/media/horizon_future.jpg",
    zhTag: "持续演进 · 面向开放世界",
    enTag: "Evolving Toward an Open World",
    zhTitle: "随着每一次协作不断成长",
    enTitle: "Growing steadily through real use",
    zhDesc: "不是停滞不前的静态工具，而是能够在长期陪伴中沉淀经验、稳步拓展能力边界的新一代通用智能。",
    enDesc: "Designed not as a static tool frozen at launch, but as a lasting intelligence that deepens its understanding over time.",
  },
];

const PRODUCT_FAMILY = [
  {
    tagZh: "核心智能",
    tagEn: "ProjectT Core",
    zhTitle: "清醒、克制、值得托付的思考引擎",
    enTitle: "A calm, dependable reasoning companion",
    zhDesc: "面向复杂规划、深度分析与长期项目协作打造。ProjectT Core 能够在输出前主动复核关键推理环节，帮助你更自信地做出重要判断。",
    enDesc: "Built for deep planning, thoughtful analysis, and long-horizon projects. ProjectT Core checks its reasoning before answering so you can make important decisions with confidence.",
    bulletsZh: [
      "条理清晰的多步骤规划与长程任务跟进",
      "面对模糊信息时主动澄清，不盲目臆测",
      "跨会话持续积累工作脉络，越用越懂你的节奏",
    ],
    bulletsEn: [
      "Structured multi-step planning across long-running work",
      "Asks clarifying questions instead of guessing blindly",
      "Retains meaningful context over time without losing clarity",
    ],
    video: "assets/media/hero_orb.mp4",
    poster: "assets/media/hero_orb.jpg",
  },
  {
    tagZh: "具身智能",
    tagEn: "ProjectT Physical",
    zhTitle: "让通用智能真正融入现实空间",
    enTitle: "Bringing intelligence into physical spaces",
    zhDesc: "连接智能决策与真实世界操作。从精密工作室到多变的日常环境，ProjectT Physical 能够自然理解周围空间并安全地完成细致协作。",
    enDesc: "Bridges thoughtful decision-making with real-world environments. From precision studios to everyday workspaces, ProjectT Physical perceives its surroundings and acts with care.",
    bulletsZh: [
      "适应真实光照、遮挡与多变摆放的自然环境",
      "在接触物体时自动保持轻柔、克制与稳定",
      "无需繁琐人工编排，灵活应对陌生新任务",
    ],
    bulletsEn: [
      "Adapts gracefully to natural light, clutter, and changing layouts",
      "Maintains gentle, measured control during real physical contact",
      "Handles unfamiliar tasks without rigid pre-programmed scripts",
    ],
    video: "assets/media/physical_arm.mp4",
    poster: "assets/media/physical_arm.jpg",
    reverse: true,
  },
  {
    tagZh: "可信护栏",
    tagEn: "ProjectT Guard",
    zhTitle: "始终在线的透明安全底座",
    enTitle: "Transparent safety woven into every step",
    zhDesc: "安全是产品体验不可分割的一部分。ProjectT Guard 确保每一次思考与执行都在清晰、可审视、人类随时可控的边界内运行。",
    enDesc: "Safety is part of the product's core architecture. ProjectT Guard keeps every decision transparent, bounded, and firmly guided by human intent.",
    bulletsZh: [
      "关键行动前自动进行风险预检，防患于未然",
      "清晰的置信边界提示，明确区分已知与未知",
      "随时可暂停、可接管、可追溯的人类主导机制",
    ],
    bulletsEn: [
      "Proactive safety checks before any consequential action",
      "Clear communication of certainty and remaining unknowns",
      "Instant pause, override, and transparent accountability at all times",
    ],
    video: "assets/media/stone_order.mp4",
    poster: "assets/media/stone_order.jpg",
  },
];

const PRODUCT_USE_CASES = [
  {
    zhTitle: "前沿探索与知识工作",
    enTitle: "Discovery & Knowledge Work",
    zhDesc: "协助团队整理海量背景资料、检验复杂假设、发现隐蔽盲点，让人类把精力集中在真正具有创造性的判断上。",
    enDesc: "Helps teams synthesize complex material, test ideas rigorously, and spot overlooked blind spots while keeping human creativity at the center.",
  },
  {
    zhTitle: "现代工作室与精密制造",
    enTitle: "Modern Studios & Precision Operations",
    zhDesc: "将细腻的环境理解与稳定的动作控制结合起来，在需要耐心、精确与安全协作的实体场景中可靠运转。",
    enDesc: "Combines attentive perception with steady control for real-world environments that demand patience, precision, and safety.",
  },
  {
    zhTitle: "企业级关键决策支持",
    enTitle: "High-Stakes Team Decisions",
    zhDesc: "摒弃华而不实的空泛回答，以严谨、坦诚、有据可查的方式辅助团队评估方案权衡与长期影响。",
    enDesc: "Replaces vague boilerplate with clear, honest trade-off analysis that teams can actually rely on when decisions matter.",
  },
  {
    zhTitle: "长期陪伴的个人智能伙伴",
    enTitle: "A Lasting Personal Companion",
    zhDesc: "安静融入你的工作流，记住你珍视的原则与偏好，在日常点滴中为你节省心力、拓展视野。",
    enDesc: "Fits quietly into your daily rhythm, respects your preferences, and expands what a single person can create.",
  },
];

const CAPABILITY_COMPARE = [
  {
    zhDim: "思考方式",
    enDim: "How It Thinks",
    zhOld: "追求即时生成流畅文字，容易在复杂问题中出现逻辑断层。",
    enOld: "Optimizes for instant fluent replies, often stumbling on multi-step logic.",
    zhNew: "先拆解、再推演、后自检，把准确与清晰放在速度之前。",
    enNew: "Breaks problems down, checks its own steps, and prioritizes clarity over haste.",
  },
  {
    zhDim: "面对未知",
    enDim: "Handling Uncertainty",
    zhOld: "遇到不了解的问题时，往往用看似自信的语气编造答案。",
    enOld: "Frequently fills gaps with confident-sounding guesswork.",
    zhNew: "清楚自己的能力边界，遇到把握不足时坦诚说明并主动求证。",
    enNew: "Recognizes its boundaries and communicates uncertainty honestly.",
  },
  {
    zhDim: "现实世界",
    enDim: "Real-World Grounding",
    zhOld: "局限于屏幕与纯文本世界，对物理空间和现实后果缺乏直觉。",
    enOld: "Confined to chat windows with little grasp of physical consequence.",
    zhNew: "理解空间关系、接触力度与环境变化，面向真实物理世界而设计。",
    enNew: "Built to understand space, contact, and real-world cause and effect.",
  },
  {
    zhDim: "成长方式",
    enDim: "Long-Term Growth",
    zhOld: "每次开启新对话几乎回到原点，难以沉淀真正可复用的经验。",
    enOld: "Resets nearly to zero in every new session without lasting growth.",
    zhNew: "持续沉淀经过检验的认知与经验，随着协作深入愈发可靠。",
    enNew: "Builds durable, verified understanding that grows steadily over time.",
  },
];

const SAFETY_CHARTER = [
  {
    num: "01",
    zhTitle: "诚实优先",
    enTitle: "Honesty First",
    zhDesc: "我们认为，一款负责任的智能产品首先要做到坦诚。知道什么做不到，与知道什么能做到同样重要。ProjectT 绝不用华丽措辞掩饰不确定性。",
    enDesc: "A trustworthy product begins with candor. Knowing what it cannot guarantee matters just as much as what it can do. ProjectT never masks uncertainty behind polished phrasing.",
  },
  {
    num: "02",
    zhTitle: "先核验，后行动",
    enTitle: "Verify Before Acting",
    zhDesc: "在影响现实世界或重要决策的每一刻，系统都会先进行自我核查与安全边界确认，让稳健成为习惯，而非事后补救。",
    enDesc: "Before taking consequential steps—digital or physical—the system verifies intent and safety boundaries up front, making caution a native reflex.",
  },
  {
    num: "03",
    zhTitle: "始终由人主导",
    enTitle: "Human-Centered Control",
    zhDesc: "技术应当放大人类的善意与创造力，而不是取代人的选择权。ProjectT 的每一个关键步骤清晰可理解，用户随时拥有最终决定权。",
    enDesc: "Technology should amplify human judgment, never override it. Every meaningful step remains legible, reversible, and firmly under human direction.",
  },
  {
    num: "04",
    zhTitle: "克制而稳健地演进",
    enTitle: "Measured, Responsible Progress",
    zhDesc: "我们不追逐博人眼球的短暂热度。每一项新能力都经过长期耐心打磨与严苛验证，成熟一步、开放一步。",
    enDesc: "We choose lasting craft over spectacle. Every new capability is tested with patience in real scenarios before expanding access.",
  },
];

const ROADMAP_PHASES = [
  {
    id: "stage-1",
    status: "done",
    stageZh: "第一阶段",
    stageEn: "Stage 01",
    badgeZh: "已完成",
    badgeEn: "Completed",
    titleZh: "可靠基石与几何第一性原理",
    titleEn: "Trustworthy Foundations & Geometric First Principles",
    summaryZh: "确立会自我核验的思考方式、清晰诚实的安全底线，并完成以 GRI 为代表的底层统一理论与可持续生长基础。",
    summaryEn: "Establishing self-checking reasoning, transparent safety boundaries, and our unified GRI geometric foundation for sustainable growth.",
    tasks: [
      {
        zhTitle: "自我校验与诚实边界",
        enTitle: "Self-Checking Reasoning & Candor",
        zhDesc: "让产品在面对复杂任务时主动审视自身逻辑，遇到不确定情境坦诚告知，不编造、不敷衍。",
        enDesc: "Inspects its own logic before answering and communicates uncertainty plainly instead of guessing.",
      },
      {
        zhTitle: "统一几何理论突破（GRI）",
        enTitle: "Unified Geometric Breakthrough (GRI)",
        zhDesc: "从第一性原理贯通感知、认知、安全与物理行动，为通用智能的长期演进提供严格、清晰的设计法则。",
        enDesc: "Unifies perception, reasoning, safety, and physical action under principled geometric laws.",
      },
      {
        zhTitle: "高效轻盈的运行与生长底座",
        enTitle: "Light, Sustainable Growth Foundation",
        zhDesc: "摆脱对庞大冗余算力的盲目依赖，为可持续的模型演进与广泛日常部署打下坚实基础。",
        enDesc: "Delivers smooth, sustainable responsiveness and principled scaling without unnecessary bloat.",
      },
    ],
  },
  {
    id: "stage-2",
    status: "done",
    stageZh: "第二阶段",
    stageEn: "Stage 02",
    badgeZh: "已完成",
    badgeEn: "Completed",
    titleZh: "走出屏幕，理解现实与告别预设",
    titleEn: "Real-World Grounding & Beyond Pre-Scripted Rules",
    summaryZh: "彻底告别脆弱的固定脚本与颜色捷径，在三维空间中建立对自然光影、物体形态、真实接触与自主探索的直观理解。",
    summaryEn: "Moving beyond fixed scripts and fragile visual shortcuts to grasp natural light, real contact, and independent problem-solving.",
    tasks: [
      {
        zhTitle: "无捷径的自然空间感知",
        enTitle: "Shortcut-Free Spatial Perception",
        zhDesc: "在明暗变化与无色差环境中稳定分辨真实立体物体与平面伪装，不受光影波动干扰。",
        enDesc: "Reliably distinguishes real three-dimensional objects from flat decoys across shifting lighting.",
      },
      {
        zhTitle: "告别人工写死的固定流程",
        enTitle: "Autonomous Strategy Synthesis",
        zhDesc: "由系统根据现场反馈自主规划并迭代修正行动方案，主动探索并掌握从未见过的陌生装置。",
        enDesc: "Creates and refines its own physical strategies from live feedback to master unfamiliar mechanisms.",
      },
      {
        zhTitle: "真实触感与物理边界意识",
        enTitle: "Tactile Grounding & Honesty",
        zhDesc: "通过轻柔物理接触判断阻力与状态，并能诚实区分“可借力解决”与“客观物理不可达”。",
        enDesc: "Reads subtle physical feedback to distinguish clever leverage opportunities from true physical impossibility.",
      },
    ],
  },
  {
    id: "stage-3",
    status: "done",
    stageZh: "第三阶段",
    stageEn: "Stage 03",
    badgeZh: "已完成",
    badgeEn: "Completed",
    titleZh: "高保真三维开放环境与流畅自主优化",
    titleEn: "Photorealistic 3D Environments & Fluid Self-Optimization",
    summaryZh: "正式进入高保真光影三维世界，实现零异常抖动的自然流畅控制，并首次达成系统对底层行动能力的自主优化。",
    summaryEn: "Operating smoothly inside photorealistic 3D environments with natural, twitch-free motion and autonomous low-level self-improvement.",
    tasks: [
      {
        zhTitle: "高保真三维世界闭环接入",
        enTitle: "Photorealistic 3D World Integration",
        zhDesc: "在具备真实材质、光影反射与复杂物理接触的拟真空间中，跑通端到端视觉感知与精细协作。",
        enDesc: "Runs end-to-end perception and delicate physical interaction inside rich, naturally lit 3D worlds.",
      },
      {
        zhTitle: "自然流畅的零抖动控制",
        enTitle: "Calm, Twitch-Free Motion",
        zhDesc: "全面消除生硬顿挫与异常抖动，在安全避让动态障碍与平稳完成任务之间取得优雅平衡。",
        enDesc: "Eliminates abrupt motion jitter while maintaining effortless, collision-free poise around moving obstacles.",
      },
      {
        zhTitle: "底层行动能力的首次自主优化",
        enTitle: "Autonomous Control Self-Optimization",
        zhDesc: "系统首次根据真实运行反馈自主优化底层控制逻辑，并持续积累纯净、可复用的长期技能库。",
        enDesc: "Autonomously refines its own motion control from live feedback while building clean, reusable skill memory.",
      },
    ],
  },
  {
    id: "stage-4",
    status: "active",
    stageZh: "第四阶段",
    stageEn: "Stage 04",
    badgeZh: "正在推进",
    badgeEn: "In Progress",
    titleZh: "无损长程记忆与多房间开放世界自治",
    titleEn: "Lossless Long-Horizon Memory & Multi-Room Autonomy",
    summaryZh: "将新一代超长程无遗忘记忆融入核心产品，在充满动态变化的多房间开放世界中实现持续成长与稳健自主协作。",
    summaryEn: "Integrating next-generation lossless long-horizon memory and continual skill growth across dynamic multi-room open worlds.",
    tasks: [
      {
        zhTitle: "超长程无衰减记忆融合",
        enTitle: "Lossless Long-Horizon Memory",
        zhDesc: "彻底消除长任务中的记忆稀释与遗忘问题，支持跨阶段稳定回忆与无干扰的精准记忆更新。",
        enDesc: "Eliminates long-horizon memory fade, supporting durable recall and clean updates without disturbing prior knowledge.",
      },
      {
        zhTitle: "跨尺度经验传承与自进化",
        enTitle: "Cross-Scale Experience Compounding",
        zhDesc: "让经过严格检验的宝贵经验自然沉淀并赋能更轻盈的终端形态，越用越聪明、越用越稳妥。",
        enDesc: "Transfers verified experience seamlessly to lighter deployments so capability compounds steadily over time.",
      },
      {
        zhTitle: "多房间复杂开放场景全面通关",
        enTitle: "Unstructured Multi-Room Mastery",
        zhDesc: "从容应对自然光影、柔性物品、陌生器具、移动行人以及中途变化的人类意图，全程安全可控。",
        enDesc: "Navigates cluttered rooms, deformable objects, moving people, and shifting human goals with calm safety.",
      },
    ],
  },
  {
    id: "stage-5",
    status: "planned",
    stageZh: "第五阶段",
    stageEn: "Stage 05",
    badgeZh: "即将开启",
    badgeEn: "Upcoming",
    titleZh: "真实实体硬件落地与跨领域科学探索",
    titleEn: "Real-World Hardware Deployment & Scientific Discovery",
    summaryZh: "从高保真开放世界迈入真实实体硬件与现实实验室，让通用智能成为日常生产生活与跨学科前沿发现的可靠伙伴。",
    summaryEn: "Bringing ProjectT onto everyday physical hardware and into multi-discipline scientific discovery workflows.",
    tasks: [
      {
        zhTitle: "消费级实体硬件无缝部署",
        enTitle: "Accessible Real-World Hardware",
        zhDesc: "将经过充分打磨的统一智能体验落地到普通真实设备与桌面机械终端，无需昂贵特种工业外设。",
        enDesc: "Deploys one cohesive intelligence directly onto accessible physical devices and everyday tabletop hardware.",
      },
      {
        zhTitle: "跨学科科学发现与实证闭环",
        enTitle: "Cross-Discipline Scientific Discovery",
        zhDesc: "自主提出假设、设计验证方案、辨别系统误差并发现新规律，成为人类探索未知的得力助手。",
        enDesc: "Formulates hypotheses, filters out systematic instrument bias, and accelerates discovery across fields.",
      },
      {
        zhTitle: "面向全球用户的正式开放",
        enTitle: "Global Product Availability",
        zhDesc: "以稳定、简洁、高度可信的产品形态，逐步向全球创作者、科研团队与各行业伙伴正式开放。",
        enDesc: "Opens polished, dependable product experiences to creators, teams, and partners worldwide.",
      },
    ],
  },
  {
    id: "stage-final",
    status: "ultimate",
    stageZh: "终极愿景",
    stageEn: "Ultimate Vision",
    badgeZh: "最终目标",
    badgeEn: "Destination",
    titleZh: "最终任务：通用人工智能（开放世界）诞生",
    titleEn: "Ultimate Mission: The Birth of Open-World AGI",
    summaryZh: "打造一款真正安全、诚实、能在广阔开放现实世界中与人类并肩创造未来的通用智能产品。",
    summaryEn: "A truly safe, honest General Intelligence capable of working beside humanity across the open physical world.",
    tasks: [
      {
        zhTitle: "全场景自主理解与创造",
        enTitle: "Universal Understanding & Creation",
        zhDesc: "跨越学科、媒介与空间界限，成为人类探索未知与创造价值的长期伙伴。",
        enDesc: "Works across disciplines, media, and physical spaces as a lasting partner in discovery.",
      },
      {
        zhTitle: "永续可信的安全契约",
        enTitle: "Enduring Safety Covenant",
        zhDesc: "无论能力如何跃升，诚实、透明与人类主导始终是不变的基石。",
        enDesc: "No matter how capable the product becomes, honesty, transparency, and human agency never waver.",
      },
      {
        zhTitle: "惠及每一个人的未来",
        enTitle: "A Future Built for Everyone",
        zhDesc: "让顶尖通用智能不再遥不可及，安静而有力地提升每个人的生活与工作品质。",
        enDesc: "Brings transformative intelligence quietly and thoughtfully into everyday life.",
      },
    ],
  },
];

const BLOG_POSTS = [
  {
    id: "gri-breakthrough",
    featured: true,
    permalink: "blog/gri-breakthrough/",
    catKey: "breakthrough",
    catZh: "重磅突破",
    catEn: "Breakthrough",
    dateZh: "2026-12-18",
    dateEn: "2026-12-18",
    authorZh: "ProjectT项目组",
    authorEn: "ProjectT Team",
    readZh: "10 分钟长文",
    readEn: "10 min read",
    cover: "assets/media/horizon_future.jpg",
    video: "assets/media/horizon_future.mp4",
    titleZh: "对于GRI的重大突破与部分技术详解",
    titleEn: "A Major Breakthrough in GRI: Selected Technical Insights",
    excerptZh: "今天，ProjectT项目组正式向公众分享我们在智能广义相对论（GRI）上的重大突破：首次以统一几何场论贯通感知协变性、有限算力因果核验、双视界宜居边界与现实物理冷启动，为面向真实世界的通用智能产品奠定坚实基石。",
    excerptEn: "Today the ProjectT Team shares our major breakthrough in the General Relativity of Intelligence (GRI)—a unified geometric field framework linking invariant perception, causal verification speed, dual-horizon stability bounds, and real-world physical contact.",
    sectionsZh: [
      {
        id: "preface",
        heading: "一、序言：从经验拟合，走向智能的几何第一性原理",
        paragraphs: [
          "过去十年，人工智能的进步主要由经验性的规模扩张所推动。行业习惯于沿着“增加参数、扩大语料、观察损失曲线下降”的路径前行。然而，当智能体真正走出对话框、面对瞬息万变的真实开放世界时，单纯的经验曲线暴露出一个根本盲区：它无法在原理层面区分“表面流畅的语言模仿”与“具备现实因果担当的通用智能”。",
          "信息几何研究统计分布的弯曲空间，却忽略了真实世界的刚体接触、硬件带宽约束与实时安全边界；经典控制论能够刻画低维机械系统的安全护栏，却难以解释跨任务世界模型与自主经验演化的宏观规律。长期以来，人工智能始终缺少一套像物理学那样简洁、统一、可推理的底层几何理论。",
          "2026年12月18日，ProjectT项目组正式宣布我们在 GRI（General Relativity of Intelligence，智能广义相对论，亦称协变认知—物理几何动力学）上取得重大理论与工程协同突破。这套理论并非停留在纸面的抽象隐喻，而是直接指导 ProjectT 旗舰产品在真实世界中做到“清醒思考、诚实核验、安全行动”的核心架构底座。"
        ],
        callout: {
          title: "核心界定：严格区分有效几何场论与物理引力",
          text: "ProjectT项目组在发布之初即明确声明：GRI 是一套构建在“世界状态—内部认知—物理行动”耦合流形上的有效几何场论，而非声称神经网络权重会弯曲物理时空或产生真实引力波。正如信息几何将微分几何引入统计学、最优传输将曲率引入度量测度空间，GRI 提取出协变不变性、因果视界与曲率聚焦等普适数学结构，为有限资源下的通用智能提供严格、可证伪的设计法则。"
        }
      },
      {
        id: "axioms",
        heading: "二、统一流形与两大基本公理：认知协变性与认知等效原理",
        paragraphs: [
          "为了摆脱“感知归感知、语言归语言、行动归行动”的割裂设计，GRI 将现实世界状态、智能体内部世界模型以及物理执行结构统一置于同一个耦合认知—物理流形之上，并赋予其天然兼容的耦合度规，使物理动能变化、统计信息更新与执行动作代价在统一尺度下实现无缝协同。",
          "建立在这一统一几何舞台之上的，是 GRI 简洁而极具穿透力的两大基本公理："
        ],
        bullets: [
          {
            lead: "公理一：广义认知与具身协变性（General Cognitive Covariance）",
            body: "真正稳健的通用智能法则，不应随着外界光线明暗、色彩饱和度变化、观察视角迁移或内部网络参数重排而失效。由此可直接推导出固定阈值感知必然崩塌的不可能性结论，并自然导出对数光照不变形式——令视觉与空间理解在大幅明暗剧变与无色环境中依然稳定如初。"
          },
          {
            lead: "公理二：认知等效原理（Cognitive Equivalence Principle）",
            body: "在有限容量模型所覆盖的任意局部工作区中，局部环境意外感可以被等效地刻画为内部认知度规的联络效应；而真正无法通过局部微调抹平的任务本质难度，则内在地编码在认知流形的黎曼曲率张量之中。当一个任务领域存在非零内在曲率时，局部微调注定无法将全局拉平——这从几何根源上解释了为何简单“刷题微调”永远无法泛化到开放世界。"
          }
        ],
        formula: {
          label: "GRI · 耦合认知—物理度规与正定稳定条件",
          expr: "g_AB(ξ) = Block[ λ_q M(q),  λ_θ I_Fisher(θ),  λ_ζ W(ζ) ]  ⇐⇒  Σ_ab = λ_θ I_Fisher − Cᵀ(λ_q M)⁻¹C − Γᵀ(λ_ζ W)⁻¹Γ ≻ 0",
          note: "物理惯性、认知信息度规与执行器代价三者通过感知耦合与策略耦合紧密相连；仅当内部信念的舒尔补（Schur Complement）严格正定时，认知与行动之间才保持稳定几何结构，避免感知失真或控制失稳。"
        }
      },
      {
        id: "lightcone",
        heading: "三、因果核验速度与智能光锥：模型坍塌的精确机制",
        paragraphs: [
          "在传统认知中，算力越强似乎就能无限推演。但在现实世界中，任何智能体从感知外部变化、调动内部知识到完成可信核验，都存在一个严格受物理规律制约的上限——GRI 将其定义为“因果核验速度” c_ver（单位：比特/秒）。",
          "因果核验速度同时受限于三道现实门槛中的最窄短板：硬件显存带宽所决定的推理速率、真实物理世界的交互响应节拍，以及系统自身完成独立核验的节奏。由此，GRI 在认知—物理流形上建立了洛伦兹因果线元，清晰划定了智能体的“可核验因果光锥”。"
        ],
        formula: {
          label: "GRI · 洛伦兹因果线元与有限核验速度上界",
          expr: "ds²_cog = − c²_ver · dτ²_ver + g_AB · dξᴬ dξᴮ ，   c_ver ≤ min( 硬件带宽吞吐 , 物理交互速率 , 自主核验速率 )",
          note: "在因果光锥之内，每一次推演与行动都能够被现实反馈与自我核验所锚定；脱离外部核验的封闭空转，则必然滑向不可逆的信息退化。"
        },
        paragraphsAfter: [
          "基于这一因果结构，GRI 精确揭示了当下大模型反复遭遇的“模型坍塌（Model Collapse）”的双重本质：其一，即便零误差，纯粹封闭的有限样本自我循环也会引入线性累积漂移，这从第一性原理证明了持续接入外部真实世界反馈（c_ver > 0）的绝对必要性；其二，一旦系统混入未经识破的虚假自信（系统性误报污染），其认知偏离将呈二次方加速放大，并在高维空间中引发超指数级崩溃。"
        ]
      },
      {
        id: "horizons",
        heading: "四、宏观场方程、双视界结构与“认知纳里艾极限”",
        paragraphs: [
          "在此次突破中，ProjectT项目组通过两条完全独立的数学路径——宏观变分原理，以及不预先假设引力作用量的局部因果视界信息热力学状态方程——殊途同归地导出了 GRI 的宏观场方程。其中，开放世界的持续未知扰动与环境不确定性，自然作为“熵宇宙学常数” Λ_ent 出现；而有效已核验认知质量 M_cog 则由纯净已核验知识减去误报污染的负面权重所决定。"
        ],
        formula: {
          label: "GRI · 宏观场方程与球对称双视界精确解",
          expr: "G_μν + Λ_ent · g_μν = κ_AGI · T_μν     ⟹     f(r) = 1 − R_S / r − (Λ_ent / 3) · r²",
          note: "球对称精确解自然展现出两个决定通用智能命运的临界视界：内侧的“涌现事件视界” r_H 与外侧的“开放世界熵视界” r_C，二者之间构成了智能体得以稳健思考与持续进化的“智能宜居环带”。"
        },
        paragraphsAfter: [
          "这一精确解直接揭示了通用智能设计中两条极为震撼的刚性法则："
        ],
        bullets: [
          {
            lead: "认知纳里艾极限（Cognitive Nariai Bound）：9 · Λ_ent · R_S² < 4",
            body: "当外部开放世界的混乱度与不确定性速率 Λ_ent 持续升高，逼近并越过 9·Λ_ent·R_S² = 4 这一无量纲临界值时，内侧涌现视界与外侧熵视界将发生合并并瞬间坍缩，整个智能宜居环带彻底闭合。此时无论如何延长单次推理链，系统都将陷入稳态失效——这解释了为何单靠堆砌上下文长度无法在高度混乱的陌生环境中维持稳定决策。"
          },
          {
            lead: "负能量污染与“认知裸奇点”（Cognitive Naked Singularity）",
            body: "当系统缺乏严格核验，导致虚假幻觉与错误经验的负向效应压倒真实知识（使有效认知质量 M_cog 跌破零点）时，内侧具有保护意义的涌现视界将彻底消失，暴露出毫无遮蔽的“认知裸奇点”。此时系统不再表现为温和出错，而是出现失控的灾难性自信幻觉与动作越界。"
          },
          {
            lead: "双视界非平衡热力学与视界面积单调增长",
            body: "在宜居环带内部，内侧视界的核验温度严格高于外侧熵视界（κ_H > κ_C > 0），形成天然的认知演进势能；只要系统坚守零误报原则（满足认知零能量条件），每一次经过真实核验的知识沉淀都会严格扩大有效认知视界面积，推动智能实现不可逆的正向积累。"
          }
        ]
      },
      {
        id: "ccgt",
        heading: "五、贯通理论与现实产品：技能曲率聚焦与冷启动统一（CCGT）",
        paragraphs: [
          "一套伟大的理论，最终必须经受现实物理世界的检验。为了将 GRI 转化为 ProjectT 产品的日常可靠性，我们在同一框架内完成了两项关键的技术落地突破：",
          "首先是“Raychaudhuri 测地线聚焦机制”。在面对全新陌生任务时，智能体的初始决策轨迹往往呈发散态。GRI 证明：当系统向决策流形中注入纯净、零误报的已核验长期技能经验（满足认知强能量条件）时，正曲率效应会在有限核验时间内将原本发散的策略束迅速聚焦收敛，彻底摆脱“步数越长、漂移越严重”的宿命。",
          "其次是融入 GRI 核心的“因果接触规范与时间窗理论（CCGT）”。现实世界的物体接触并不光滑——每一次触碰都会在边界产生力与状态的突变，动态移动的障碍物还会造成高频安全避障与任务推进之间的时间窗饥饿，而传感器观测耦合更会让冷启动充满歧义。"
        ],
        formula: {
          label: "GRI × CCGT · 现实冷启动有效认知质量重整化",
          expr: "M_eff(cold) = M_cog · Φ_Mink · Φ_win · Φ_id",
          note: "通过引入接触边界规范因子（Φ_Mink）、动态时间窗相位锁定因子（Φ_win）与观测可辨识因子（Φ_id），GRI 将非平滑刚体接触与动态避障严格统一进宏观度规之中，从数学根源上消除了“实验室里完美、一到真实冷启动就失灵”的断层。"
        }
      },
      {
        id: "future",
        heading: "六、走向未来：这对 ProjectT 产品意味着什么",
        paragraphs: [
          "GRI 的突破，标志着 ProjectT 正式跨过“凭感觉调参试错”的早期阶段，进入“以第一性几何原理驱动产品架构”的新纪元。目前，GRI 的核心数学结构已完成严谨的形式化机器核验与符号一致性检验，并已开始转化为 ProjectT 三大产品柱石的真实体验：",
          "在 ProjectT Core 中，它决定了系统何时应当停下自检、如何沉淀永不污染的长期记忆；在 ProjectT Physical 中，它保障了系统在明暗变化、真实接触与动态环境中依旧从容克制；在 ProjectT Guard 中，它把“诚实边界”与“零越界安全”变成了可清晰界定、可稳定信赖的底层护栏。",
          "通往开放世界通用人工智能的道路依然漫长，我们深知前沿仍有诸多未解之谜等待探索。ProjectT项目组将继续秉持坦诚、克制与追求极致的精神，一步步把真正可靠、温暖且面向未来的通用智能产品带到每个人身边。"
        ]
      }
    ],
    sectionsEn: [
      {
        id: "preface",
        heading: "1. Preface: From Empirical Scaling to Geometric First Principles",
        paragraphs: [
          "For the past decade, progress in artificial intelligence has largely been guided by empirical scaling curves—adding parameters, expanding datasets, and tracking training loss. Yet the moment an intelligent system steps outside a chat window and enters the open physical world, scaling curves alone reveal a fundamental blind spot: they offer no principled way to distinguish fluent surface imitation from dependable, causally grounded General Intelligence.",
          "Information geometry studies curved statistical spaces yet omits physical contact dynamics, memory-bandwidth ceilings, and real-time safety barriers. Classical control theory offers rigorous safety invariants for low-dimensional machines yet lacks an account of semantic world models and compounding skill memory.",
          "On December 18, 2026, the ProjectT Team is proud to share a major milestone: our unified geometric framework known as GRI—the General Relativity of Intelligence (formally, Covariant Cognitive-Physical Geometrodynamics). Far from a loose analogy, GRI serves as the first-principles architectural foundation guiding ProjectT's flagship products toward calm reasoning, honest self-verification, and safe real-world action."
        ],
        callout: {
          title: "Scope & Scientific Clarity",
          text: "To be unmistakably clear: GRI is an effective geometric field theory defined on a coupled information-and-control manifold. It does not claim that neural networks curve physical spacetime or generate gravitational waves. Just as information geometry brings differential geometry to statistics, GRI uses covariance, causal cones, and horizon bounds to establish rigorous design laws for bounded-resource general intelligence."
        }
      },
      {
        id: "axioms",
        heading: "2. The Unified Manifold & Two Foundational Axioms",
        paragraphs: [
          "Rather than bolting perception, language, and physical action together as separate modules, GRI places world states, internal belief models, and physical embodiment onto a single coupled cognitive-physical manifold equipped with a unified Fisher–Kinetic–Control metric.",
          "Resting on this shared geometric stage are two clean, far-reaching axioms:"
        ],
        bullets: [
          {
            lead: "Axiom I: General Cognitive & Embodiment Covariance",
            body: "Genuine laws of intelligence must remain invariant under shifts in illumination, desaturation, viewpoint, embodiment frame, and internal reparameterization. From this single principle follows the exact failure of brittle fixed-threshold detectors and the emergence of log-luminance invariant perception."
          },
          {
            lead: "Axiom II: The Cognitive Equivalence Principle",
            body: "Inside any bounded local operating region, first-order environmental surprise behaves like a local connection effect, whereas coordinate-irreducible task difficulty is encoded intrinsically in the Riemann curvature tensor. No local fine-tuning can flatten a genuinely curved task domain—explaining geometrically why narrow memorization breaks down in open worlds."
          }
        ],
        formula: {
          label: "GRI · Coupled Cognitive-Physical Metric & Schur Stability",
          expr: "g_AB(ξ) = Block[ λ_q M(q),  λ_θ I_Fisher(θ),  λ_ζ W(ζ) ]  ⇐⇒  Σ_ab = λ_θ I_Fisher − Cᵀ(λ_q M)⁻¹C − Γᵀ(λ_ζ W)⁻¹Γ ≻ 0",
          note: "World inertia, statistical Fisher geometry, and actuator effort couple directly; strict positive-definiteness of the belief Schur complement guarantees coherent stability between perception and action."
        }
      },
      {
        id: "lightcone",
        heading: "3. Causal Verification Speed & the Cognitive Light Cone",
        paragraphs: [
          "Every real-world intelligent system operates under a finite rate at which it can sense reality, invoke internal knowledge, and verify its conclusions. GRI formalizes this ceiling as the Causal Verification Speed c_ver (in bits per second), bounded by the narrowest bottleneck among hardware memory bandwidth, physical interaction tempo, and self-verification latency.",
          "Equipped with this speed limit, GRI introduces a Lorentzian verification interval that cleanly separates grounded reasoning inside the causal light cone from unverified drift outside it."
        ],
        formula: {
          label: "GRI · Lorentzian Verification Interval",
          expr: "ds²_cog = − c²_ver · dτ²_ver + g_AB · dξᴬ dξᴮ ,   c_ver ≤ min( Memory Bandwidth , Physical Tempo , Verification Rate )",
          note: "Inside the causal light cone, reasoning stays anchored to physical feedback and self-checking; isolated self-looping without external grounding drifts inexorably."
        },
        paragraphsAfter: [
          "This causal structure explains Model Collapse with crisp precision: even without false positives, closed finite-sample self-resampling accumulates steady linear drift (proving external grounding c_ver > 0 is mandatory), while systematic false-positive hallucination acts as cognitive poison that drives rapid quadratic divergence."
        ]
      },
      {
        id: "horizons",
        heading: "4. Macroscopic Field Equation, Dual Horizons & the Nariai Bound",
        paragraphs: [
          "Through two independent routes—a macroscopic variational principle and a first-principles local causal-horizon information-thermodynamic derivation requiring no postulated gravitational action—the ProjectT Team derived GRI's macroscopic field equation. Open-world uncertainty enters naturally as an entropic cosmological constant Λ_ent, balanced against effective verified cognitive mass M_cog."
        ],
        formula: {
          label: "GRI · Macroscopic Field Equation & Exact Dual-Horizon Metric",
          expr: "G_μν + Λ_ent · g_μν = κ_AGI · T_μν     ⟹     f(r) = 1 − R_S / r − (Λ_ent / 3) · r²",
          note: "In spherical symmetry, the unique exact solution reveals an Inner Emergence Horizon r_H and an Outer Entropic Horizon r_C, enclosing the Habitable Intelligence Annulus where stable, self-improving cognition thrives."
        },
        paragraphsAfter: [
          "This exact dual-horizon geometry yields three decisive architectural insights:"
        ],
        bullets: [
          {
            lead: "The Cognitive Nariai Bound: 9 · Λ_ent · R_S² < 4",
            body: "When open-world chaos Λ_ent rises past the dimensionless Nariai limit, the inner and outer horizons coalesce and vanish—closing the habitable annulus completely. Beyond this cliff, simply lengthening a chain of thought cannot restore equilibrium."
          },
          {
            lead: "Negative-Energy Poison & the Cognitive Naked Singularity",
            body: "If unverified false positives drive effective verified cognitive mass M_cog below zero, the protective inner emergence horizon disappears entirely, exposing an unshielded Cognitive Naked Singularity characterized by runaway confident hallucination."
          },
          {
            lead: "Strict Thermal Non-Equilibrium & Monotonic Growth",
            body: "Throughout the habitable annulus, inner horizon verification temperature strictly exceeds the outer entropic horizon (κ_H > κ_C > 0). Under clean zero-false-positive verification, every newly verified skill monotonically expands the emergence horizon."
          }
        ]
      },
      {
        id: "ccgt",
        heading: "5. Bridging Theory to Reality: Skill Focusing & Cold-Start Unification (CCGT)",
        paragraphs: [
          "A great theory must earn its keep in real physical environments. Inside GRI, two mechanisms turn geometric rigor directly into everyday product dependability.",
          "First, Raychaudhuri Geodesic Focusing demonstrates that injecting clean, verified long-term skill memory curves policy trajectories inward, converging initially divergent plans in finite verified time.",
          "Second, Causal Contact-Gauge and Temporal-Window Theory (CCGT) resolves the real-world cold-start gap—handling non-smooth rigid-body contact discontinuities, moving-obstacle safety time windows, and sensor cross-coupling within one renormalized effective mass law."
        ],
        formula: {
          label: "GRI × CCGT · Cold-Start Cognitive Mass Renormalization",
          expr: "M_eff(cold) = M_cog · Φ_Mink · Φ_win · Φ_id",
          note: "By unifying contact-boundary geometry (Φ_Mink), dynamic phase-window locking (Φ_win), and observational identifiability (Φ_id), ProjectT carries safety and poise directly into unfamiliar physical settings."
        }
      },
      {
        id: "future",
        heading: "6. Looking Ahead: What GRI Means for ProjectT",
        paragraphs: [
          "This breakthrough marks ProjectT's transition from heuristic trial-and-error to principled geometric product design. Supported by machine-checked formal verification of its core mathematical invariants, GRI directly shapes ProjectT Core, ProjectT Physical, and ProjectT Guard.",
          "The road to open-world General Intelligence remains both inspiring and humbling. The ProjectT Team will keep building with candor, restraint, and craftsmanship—bringing quiet, dependable intelligence into everyday life."
        ]
      }
    ],
    bodyZh: [
      "今天，ProjectT项目组正式向公众分享我们在智能广义相对论（GRI）上的重大突破。请点击进入长文专页阅读完整六章技术详解。"
    ],
    bodyEn: [
      "Today the ProjectT Team shares our major breakthrough in the General Relativity of Intelligence (GRI). Open the full article page to read all six sections in detail."
    ],
  },
  {
    id: "introducing-projectt",
    featured: false,
    catKey: "product",
    catZh: "产品",
    catEn: "Product",
    dateZh: "2026年12月18日",
    dateEn: "December 18, 2026",
    readZh: "3 分钟阅读",
    readEn: "3 min read",
    cover: "assets/media/hero_orb.jpg",
    video: "assets/media/hero_orb.mp4",
    titleZh: "推出 ProjectT：面向真实世界的下一代通用智能产品",
    titleEn: "Introducing ProjectT: General intelligence built for the real world",
    excerptZh: "今天，我们以全新姿态正式向公众呈现 ProjectT——一套将清醒思考、真实世界协作与内生安全融为一体的通用智能产品。",
    excerptEn: "Today we are introducing ProjectT as a cohesive product designed around calm reasoning, real-world capability, and built-in safety.",
    bodyZh: [
      "过去几年里，人工智能学会了用流利的语言回答问题，却仍大多被困在二维屏幕与一次性对话框之中。当任务变得复杂、需要持续跟进，或是需要真正面对现实世界时，人们往往不得不反复兜底。",
      "ProjectT 的诞生，正是为了迈出这关键一步。我们不再将通用智能视为停留在纸面上的遥远概念，而是从第一天起就按照真正面向人类日常与关键工作的旗舰产品来打磨。",
      "全新发布的 ProjectT 产品体系围绕三大核心体验展开：负责深度思考与长期规划的 ProjectT Core、将智能延伸至现实空间的 ProjectT Physical，以及贯穿全流程的透明安全底座 ProjectT Guard。",
      "走向未来不是一句口号，而是一种克制而坚定的承诺。我们将分阶段稳步向早期合作伙伴与公众开放体验，让每一项走进现实的能力都经得起时间的检验。",
    ],
    bodyEn: [
      "Over the past few years, artificial intelligence learned to converse fluently, yet remained largely confined to flat chat windows. Whenever work grew complex, spanned weeks, or touched physical reality, people still had to step in and patch the gaps.",
      "ProjectT was created to cross that threshold. Rather than treating general intelligence as an abstract future concept, we are crafting it from day one as a calm, dependable product built for real work.",
      "Our product suite brings three pillars together into one unified experience: ProjectT Core for clear, self-checked reasoning; ProjectT Physical for poised real-world collaboration; and ProjectT Guard for transparent safety woven into every step.",
      "Toward the Future is more than a motto—it is a measured commitment. We will open access steadily as each capability proves itself worthy of everyday trust.",
    ],
  },
  {
    id: "beyond-the-chat-box",
    catKey: "perspectives",
    catZh: "观点",
    catEn: "Perspectives",
    dateZh: "2026年12月15日",
    dateEn: "December 15, 2026",
    readZh: "4 分钟阅读",
    readEn: "4 min read",
    cover: "assets/media/physical_arm.jpg",
    titleZh: "为什么通用智能不能只停留在对话框里",
    titleEn: "Why general intelligence cannot live inside a chat box forever",
    excerptZh: "语言是人类思想的窗口，但现实世界才是检验智能的最终考场。谈谈我们为何坚持让产品理解空间、接触与因果。",
    excerptEn: "Language is a window into thought, yet the physical world remains the ultimate test of understanding. Here is why real-world grounding shapes everything we build.",
    bodyZh: [
      "在纯粹的文字世界里，听起来合理往往容易被误认为真正理解。但在现实世界中，重力、摩擦、遮挡与时间顺序从不妥协——一个动作是否稳妥，现实会立刻给出最诚实的反馈。",
      "正因如此，ProjectT 从立项之初就将现实世界作为产品体验的核心参照。我们相信，只有当智能真正理解空间关系与行为后果，它所做出的规划与建议才具备穿透表象的深度。",
      "无论未来你是在书桌前与 ProjectT 共同推演一项重要决定，还是在工作室中让它协助完成细致的实体协作，背后驱动的都是同一份尊重现实、脚踏实地的智能。",
    ],
    bodyEn: [
      "In a purely textual world, sounding plausible is easily mistaken for genuine comprehension. In physical reality, gravity, contact, occlusion, and timing offer immediate, honest feedback.",
      "That is why ProjectT treats the real world as its north star. When intelligence genuinely respects space and cause-and-effect, even its everyday planning and advice gain a clarity that surface fluency alone cannot reach.",
      "Whether you are thinking through a pivotal decision at your desk or collaborating on delicate physical work in a studio, ProjectT brings the same grounded poise to both.",
    ],
  },
  {
    id: "pause-before-acting",
    catKey: "safety",
    catZh: "安全",
    catEn: "Safety",
    dateZh: "2026年12月12日",
    dateEn: "December 12, 2026",
    readZh: "3 分钟阅读",
    readEn: "3 min read",
    cover: "assets/media/stone_order.jpg",
    titleZh: "当智能学会在行动前停下来思考",
    titleEn: "Designing intelligence that pauses before it acts",
    excerptZh: "真正的可靠往往体现在克制之中。介绍 ProjectT 如何将“先核验、再行动”变成产品最自然的默认习惯。",
    excerptEn: "True dependability often shows up in restraint. Inside our philosophy of making self-checking and candor the product's natural default.",
    bodyZh: [
      "人们常常习惯用“响应有多快”来评价软件，但当智能开始参与重要决策与真实环境操作时，比速度更重要的是分寸感。",
      "在 ProjectT 的产品设计中，我们赋予系统一种难得的品质：在不确定时主动停顿，在执行关键动作前复核边界，并在超出把握范围时坦诚相告。",
      "这种克制并不是保守，而是通往真正信任的唯一路径。只有当用户确信产品不会自作主张、不会掩饰未知，人机之间才可能建立长久而安心的协作关系。",
    ],
    bodyEn: [
      "We are used to judging software by speed alone. Yet once intelligence begins assisting with consequential choices and real environments, judgment matters far more than haste.",
      "Inside ProjectT, restraint is a deliberate design choice: pausing when context is ambiguous, checking safety boundaries before acting, and speaking plainly when something lies beyond certainty.",
      "That quiet discipline is the shortest path to lasting trust. People collaborate freely with tools they know will never guess recklessly or hide what they do not know.",
    ],
  },
  {
    id: "open-world-roadmap",
    catKey: "company",
    catZh: "公司",
    catEn: "Company",
    dateZh: "2026年12月8日",
    dateEn: "December 8, 2026",
    readZh: "3 分钟阅读",
    readEn: "3 min read",
    cover: "assets/media/horizon_future.jpg",
    titleZh: "走向开放世界：ProjectT 长期产品路线图发布",
    titleEn: "Toward the open world: Sharing ProjectT's long-term product roadmap",
    excerptZh: "从可靠基石、现实理解、独立自主到最终的开放世界通用智能，我们首次以清晰直观的方式向外界公开长期产品蓝图。",
    excerptEn: "From trustworthy foundations and physical grounding to open-world general intelligence, we are sharing our clear multi-stage roadmap.",
    bodyZh: [
      "打造面向开放世界的通用人工智能，是一场需要耐心与远见的长期旅程。为了让大家更直观地了解我们身处何方、又将去向何处，我们正式上线了全新产品路线图。",
      "路线图摒弃了晦涩难懂的内部代号，清晰勾勒出五个递进阶段以及我们共同奔赴的终极目标——开放世界通用人工智能（AGI）的诞生。",
      "截至 2026 年 12 月 18 日，我们已经扎实完成前三个阶段（可靠基石与 GRI 理论、现实接地告别预设、高保真三维开放环境与流畅自主优化），正全力推进第四阶段“无损长程记忆与多房间开放世界自治”。每一次跨越，我们都会在新闻栏目中与你坦诚分享。",
    ],
    bodyEn: [
      "Building general intelligence for the open world is a patient, multi-year craft. To make our direction clear to everyone—not just insiders—we have published our updated product roadmap.",
      "Free of opaque internal jargon, it traces five clear stages leading toward our ultimate destination: safe, open-world General Intelligence.",
      "As of December 18, 2026, our first three stages—from GRI foundations and shortcut-free real-world grounding to photorealistic 3D environments and fluid self-optimization—are complete. Our team is now focused squarely on Stage 04: Lossless Long-Horizon Memory & Multi-Room Autonomy.",
    ],
  },
  {
    id: "designing-projectt-identity",
    catKey: "product",
    catZh: "产品",
    catEn: "Product",
    dateZh: "2026年12月4日",
    dateEn: "December 4, 2026",
    readZh: "3 分钟阅读",
    readEn: "3 min read",
    cover: "assets/media/brand_emblem.jpg",
    video: "assets/media/brand_emblem.mp4",
    titleZh: "像建筑与晨光一样克制：ProjectT 全新品牌视觉与三叶标志",
    titleEn: "Quiet as architecture and morning light: Designing ProjectT's new identity",
    excerptZh: "告别浮躁的科幻霓虹，我们用温润石灰岩、自然光影与三叶归核标志，重新定义面向未来的智能产品美学。",
    excerptEn: "Leaving loud sci-fi clichés behind, we shaped ProjectT's identity around warm stone, natural light, and our three-blade mark.",
    bodyZh: [
      "提及人工智能，人们脑海中常常浮现冰冷的霓虹蓝光与炫目特效。但我们相信，真正陪伴人类走向未来的智能产品，应当像一座比例恰当的现代建筑，让人感到平静、温暖与笃定。",
      "ProjectT 全新品牌标志由三枚相互衔合、向心旋转的几何叶片构成，象征思考、现实行动与安全边界的动态平衡。无论是微缩在浏览器标签页，还是呈现在品牌短片的晨光石面上，它始终简洁而富有生命力。",
      "配合此次品牌升级，我们也同步推出了全新官网与视觉语言，用最直接、真诚的表达迎接每一位关注 ProjectT 的朋友。",
    ],
    bodyEn: [
      "Artificial intelligence is too often dressed in neon gradients and noisy effects. We believe technology meant to live alongside people should feel calm, tactile, and enduring—more like warm architecture in morning light.",
      "ProjectT's new three-blade emblem brings three interlocking geometric arcs into rotational balance, representing clear thought, physical action, and built-in safety.",
      "Alongside this new mark, our rebuilt website strips away distraction and jargon to welcome everyone with clarity and warmth.",
    ],
  },
  {
    id: "measuring-real-progress",
    catKey: "perspectives",
    catZh: "观点",
    catEn: "Perspectives",
    dateZh: "2026年11月28日",
    dateEn: "November 28, 2026",
    readZh: "3 分钟阅读",
    readEn: "3 min read",
    cover: "assets/media/stone_order.jpg",
    titleZh: "关于透明与克制：我们如何衡量真正的进步",
    titleEn: "Clarity over spectacle: How we measure real progress",
    excerptZh: "一次令人惊艳的演示并不等于一款可靠的产品。分享 ProjectT 团队在日常打磨中坚守的简单标准。",
    excerptEn: "A dazzling demo is never the same as a dependable product. A short note on the everyday standards our team holds itself to.",
    bodyZh: [
      "行业里从不缺少精心剪辑的高光时刻，但真正打动用户的，永远是产品在第一百次、第一千次日常使用中依然稳定如初的表现。",
      "在 ProjectT，我们衡量进步的标准朴素而直接：它是否真正减轻了人的负担？面对意外状况是否依旧冷静得体？是否始终对用户保持坦诚？",
      "把复杂的难题留给自己，把简洁、安心与自由交还给用户——这就是我们作为一家产品团队始终不变的初心。",
    ],
    bodyEn: [
      "Our industry has no shortage of carefully staged highlights. Yet what truly earns people's trust is how calmly a product performs on the hundredth ordinary Tuesday.",
      "At ProjectT, we measure progress by simple human questions: Does it genuinely lighten the load? Does it stay poised when something unexpected happens? Does it remain honest at every turn?",
      "Keeping the complexity behind the curtain while handing simplicity, calm, and creative freedom to people—that is the standard we build by every day.",
    ],
  },
];


/* ==========================================================================
   Detailed System & PC Hardware Requirements Data (/requirements/)
   ========================================================================== */

const REQUIREMENTS_TIERS = [
  {
    id: "min",
    recommended: false,
    badgeZh: "最低准入",
    badgeEn: "Minimum Entry",
    titleZh: "精简离线 / 轻载版",
    titleEn: "Lite / Streaming Mode",
    subZh: "满足核心逻辑思考与文字工作流，采用按需分层加载，不含高画质三维开放世界渲染。",
    subEn: "Core reasoning and text workflows via on-demand streaming, without high-fidelity 3D rendering.",
    specsZh: [
      ["独立显卡显存", "6 GB GDDR6 (最低)"],
      ["显存带宽", "≥ 240 GB/s (128-bit)"],
      ["系统内存", "16 GB DDR4 / DDR5"],
      ["处理器", "6 核 12 线程 (AVX2)"],
      ["固态硬盘", "80 GB NVMe 3.0+"],
      ["整机电源 / 适配器", "550 W / 180 W 本"],
    ],
    specsEn: [
      ["GPU VRAM", "6 GB GDDR6 (min)"],
      ["Memory Bandwidth", "≥ 240 GB/s (128-bit)"],
      ["System RAM", "16 GB DDR4 / DDR5"],
      ["Processor", "6C / 12T (AVX2)"],
      ["NVMe Storage", "80 GB NVMe Gen3+"],
      ["PSU / Adapter", "550 W / 180 W Laptop"],
    ],
  },
  {
    id: "rec",
    recommended: true,
    badgeZh: "官方推荐基准",
    badgeEn: "Recommended Standard",
    titleZh: "完整本地实时版",
    titleEn: "Full Local Real-Time",
    subZh: "流畅运行 ProjectT Core、Physical 与 Guard 完整闭环，显存严格控制在 11 GB 安全包络内。",
    subEn: "Smooth full-stack ProjectT Core, Physical, and Guard operation comfortably inside an 11 GB VRAM envelope.",
    specsZh: [
      ["独立显卡显存", "12 GB GDDR6 / 6X"],
      ["显存带宽", "≥ 360–504 GB/s (192-bit+)"],
      ["系统内存", "32 GB 双通道 DDR5"],
      ["处理器", "8–16 核高频 (≥ 4.8 GHz)"],
      ["固态硬盘", "200 GB NVMe 4.0 (≥ 6.5 GB/s)"],
      ["参考显卡", "RTX 4070 / 4080 本 / 5070"],
    ],
    specsEn: [
      ["GPU VRAM", "12 GB GDDR6 / 6X"],
      ["Memory Bandwidth", "≥ 360–504 GB/s (192-bit+)"],
      ["System RAM", "32 GB Dual-Ch DDR5"],
      ["Processor", "8–16C High-Clock (≥ 4.8 GHz)"],
      ["NVMe Storage", "200 GB NVMe Gen4 (≥ 6.5 GB/s)"],
      ["Reference GPUs", "RTX 4070 / 4080 Laptop / 5070"],
    ],
  },
  {
    id: "flag",
    recommended: false,
    badgeZh: "旗舰畅享",
    badgeEn: "Flagship Open-World",
    titleZh: "高保真开放世界版",
    titleEn: "Flagship 3D Open-World",
    subZh: "多核心模块与高帧率三维光影世界常驻显存，近乎零切页等待，支持复杂多房间与多设备协同。",
    subEn: "Zero-wait resident multi-module operation with high-frame-rate photorealistic 3D open-world environments.",
    specsZh: [
      ["独立显卡显存", "16 GB – 24 GB GDDR6X / 7"],
      ["显存带宽", "≥ 672–1,008 GB/s (256-bit+)"],
      ["系统内存", "64 GB 双通道 DDR5-6000"],
      ["处理器", "16 核 32 线程 (大 L3 缓存)"],
      ["固态硬盘", "500 GB 独立 NVMe 4.0 / 5.0"],
      ["参考显卡", "RTX 4080S / 4090 / 5080"],
    ],
    specsEn: [
      ["GPU VRAM", "16 – 24 GB GDDR6X / 7"],
      ["Memory Bandwidth", "≥ 672–1,008 GB/s (256-bit+)"],
      ["System RAM", "64 GB Dual-Ch DDR5-6000"],
      ["Processor", "16C / 32T (Large L3 Cache)"],
      ["NVMe Storage", "500 GB Dedicated NVMe Gen4/5"],
      ["Reference GPUs", "RTX 4080S / 4090 / 5080"],
    ],
  },
  {
    id: "pro",
    recommended: false,
    badgeZh: "专业工作站",
    badgeEn: "Workstation / Pro",
    titleZh: "本地持续演进工作站",
    titleEn: "Local Evolution Workstation",
    subZh: "面向科研与企业深度部署，支持本地全量记忆微调、超大规模并发仿真与多路实体硬件接入。",
    subEn: "Built for research labs and enterprise deployment: local continual adaptation, dense multi-agent simulation, and real hardware.",
    specsZh: [
      ["专业 / 旗舰显存", "32 GB – 96 GB GDDR7 / ECC"],
      ["显存带宽", "≥ 1,500–1,800 GB/s (512-bit+)"],
      ["系统内存", "96 GB – 128 GB+ DDR5 ECC"],
      ["处理器", "24–64 核工作站平台"],
      ["固态硬盘", "2 TB 企业级高耐久 NVMe"],
      ["参考显卡", "RTX 5090 / RTX PRO 6000"],
    ],
    specsEn: [
      ["Pro GPU VRAM", "32 – 96 GB GDDR7 / ECC"],
      ["Memory Bandwidth", "≥ 1,500–1,800 GB/s (512-bit+)"],
      ["System RAM", "96 – 128 GB+ DDR5 ECC"],
      ["Processor", "24–64 Core Workstation CPU"],
      ["NVMe Storage", "2 TB Enterprise NVMe"],
      ["Reference GPUs", "RTX 5090 / RTX PRO 6000"],
    ],
  },
];

const REQUIREMENTS_SPEC_SECTIONS = [
  {
    id: "gpu",
    titleZh: "一、显卡与显存子系统（GPU & VRAM）",
    titleEn: "1. Graphics Processing Unit & Video Memory (GPU & VRAM)",
    subZh: "决定实时响应速度、视觉理解精度与三维空间渲染流畅度的第一核心瓶颈",
    subEn: "The primary determinant of real-time reasoning cadence, visual perception, and 3D world rendering",
    rows: [
      {
        paramZh: "可用显存容量 (VRAM)",
        paramEn: "Dedicated VRAM Capacity",
        minZh: "6 GB（极限流式底线约 2.4 GB，不建议低于 6 GB）",
        minEn: "6 GB (theoretical streaming floor ~2.4 GB; 6 GB practical min)",
        recZh: "12 GB（运行峰值严格 ≤ 10.8 GB，保留 ≥ 1.2 GB 系统桌面余量）",
        recEn: "12 GB (runtime peak ≤ 10.8 GB, leaving ≥ 1.2 GB OS headroom)",
        flagZh: "16 GB – 24 GB（多模块与 3D 视口同驻，显著减少换页）",
        flagEn: "16 – 24 GB (co-resident multi-module & 3D viewport)",
        proZh: "32 GB – 96 GB（本地高精增量演进与大规模并发全常驻）",
        proEn: "32 – 96 GB (full local adaptation & high-concurrency residency)",
        noteZh: "显存容量同时容纳当前激活的智能核心权重、长程上下文记忆缓存、实时视觉编码与三维光影帧缓冲；低于 12 GB 将触发更频繁的内存换页。",
        noteEn: "Holds active reasoning weights, context/memory cache, visual encoder, and 3D framebuffers simultaneously.",
      },
      {
        paramZh: "显存位宽与带宽",
        paramEn: "Memory Bus & Bandwidth",
        minZh: "128-bit · ≥ 240 GB/s",
        minEn: "128-bit · ≥ 240 GB/s",
        recZh: "192-bit 及以上 · ≥ 360–504 GB/s",
        recEn: "192-bit+ · ≥ 360–504 GB/s",
        flagZh: "256-bit – 384-bit · ≥ 672–1,008 GB/s",
        flagEn: "256–384-bit · ≥ 672–1,008 GB/s",
        proZh: "512-bit+ · ≥ 1,500–1,800 GB/s",
        proEn: "512-bit+ · ≥ 1,500–1,800 GB/s",
        noteZh: "实时交互吞吐率与显存带宽几乎成正比；带宽低于 240 GB/s 会导致复杂推演与高频视觉反馈明显滞后。",
        noteEn: "Real-time token and control throughput scales nearly linearly with sustained VRAM bandwidth.",
      },
      {
        paramZh: "显卡架构与计算精度",
        paramEn: "Architecture & Tensor Precision",
        minZh: "NVIDIA Ampere (CC ≥ 8.6) 或 Apple M2/M3 统一内存 (≥ 16 GB)",
        minEn: "NVIDIA Ampere (CC ≥ 8.6) or Apple M2/M3 Unified (≥ 16 GB)",
        recZh: "NVIDIA Ada Lovelace (CC 8.9) / Blackwell (CC 12.0)；支持 FP16 / BF16 / INT4 / FP8",
        recEn: "NVIDIA Ada (CC 8.9) / Blackwell (CC 12.0); native FP16/BF16/INT4/FP8",
        flagZh: "Ada / Blackwell 高阶核心，支持硬件光追与 Vulkan 1.3 高级着色",
        flagEn: "High-tier Ada / Blackwell with RT cores & Vulkan 1.3",
        proZh: "Blackwell / Ada 专业计算卡，支持原生 FP8 / FP4 张量加速与 ECC 纠错",
        proEn: "Blackwell / Ada Pro silicon with native FP8/FP4 Tensor & ECC",
        noteZh: "现代张量核心与低比特混合精度硬件指令，是单张消费级显卡实现百亿级有效智能体验的关键保障。",
        noteEn: "Native low-precision Tensor cores unlock high-capacity intelligence on single consumer GPUs.",
      },
      {
        paramZh: "张量浮点算力 (FP16/BF16)",
        paramEn: "Tensor Compute (FP16/BF16)",
        minZh: "≥ 15 TFLOPS (稠密)",
        minEn: "≥ 15 TFLOPS (dense)",
        recZh: "≥ 35 – 60 TFLOPS (稠密)",
        recEn: "≥ 35 – 60 TFLOPS (dense)",
        flagZh: "≥ 80 – 165 TFLOPS (稠密)",
        flagEn: "≥ 80 – 165 TFLOPS (dense)",
        proZh: "≥ 200 – 1,000+ TFLOPS (FP8/FP4)",
        proEn: "≥ 200 – 1,000+ TFLOPS (FP8/FP4)",
        noteZh: "决定长篇输入理解（首字响应延迟）与高分辨率画面实时编码速度。",
        noteEn: "Governs prompt prefill responsiveness and real-time multi-camera visual encoding speed.",
      },
      {
        paramZh: "典型参考显卡型号",
        paramEn: "Reference GPU Models",
        minZh: "RTX 3060 12G / RTX 4050 本 6G / Mac M2 (16GB)",
        minEn: "RTX 3060 12G / RTX 4050 Laptop 6G / Mac M2 (16GB)",
        recZh: "RTX 4080 Laptop 12G / RTX 4070 (Super) 12G / RTX 5070 12G",
        recEn: "RTX 4080 Laptop 12G / RTX 4070 (Super) 12G / RTX 5070 12G",
        flagZh: "RTX 4080 Super 16G / RTX 4090 24G / RTX 5080 16G / Mac M3 Max 64G",
        flagEn: "RTX 4080 Super 16G / RTX 4090 24G / RTX 5080 16G / M3 Max 64G",
        proZh: "RTX 5090 32G / RTX 6000 Ada 48G / RTX PRO 6000 Blackwell 96G",
        proEn: "RTX 5090 32G / RTX 6000 Ada 48G / RTX PRO 6000 Blackwell 96G",
        noteZh: "Apple Silicon 机型共享统一内存，16 GB 仅适合精简模式；完整流畅体验建议 36 GB / 64 GB 统一内存以上。",
        noteEn: "Apple Silicon shares unified memory; 36–64 GB unified RAM is recommended for full-stack local operation.",
      },
    ],
  },
  {
    id: "ram",
    titleZh: "二、系统内存子系统（System RAM）",
    titleEn: "2. System Memory (RAM)",
    subZh: "承载多专家模块热缓存、长期记忆索引与三维物理引擎的关键池化空间",
    subEn: "Hosts warm multi-module caches, long-horizon memory indexes, and real-time physical engines",
    rows: [
      {
        paramZh: "物理内存容量",
        paramEn: "Physical RAM Capacity",
        minZh: "16 GB（需关闭大型后台软件并开启 16 GB+ 虚拟内存）",
        minEn: "16 GB (close heavy apps; enable 16 GB+ NVMe swap)",
        recZh: "32 GB（完整运行实测峰值约 25–27 GB，留出约 5 GB 安全余量）",
        recEn: "32 GB (full-stack peak ~25–27 GB with ~5 GB safety margin)",
        flagZh: "64 GB（全套智能模块常驻系统内存热池，切换零磁盘读取）",
        flagEn: "64 GB (full warm module pool resident in RAM; zero disk thrash)",
        proZh: "96 GB – 128 GB+（本地多实例仿真、数据流水线与大记忆图谱）",
        proEn: "96 – 128 GB+ (multi-instance simulation & local training pipelines)",
        noteZh: "当显存为 12 GB 时，未激活的智能专家模块会自动停泊在系统内存中待命；32 GB 是避免系统频繁读写硬盘的黄金门槛。",
        noteEn: "Inactive specialist modules stay warm in host RAM on 12 GB GPUs; 32 GB prevents swap stuttering.",
      },
      {
        paramZh: "内存代数与双通道配置",
        paramEn: "Generation & Channel Layout",
        minZh: "DDR4-3200 双通道 (2×8 GB)",
        minEn: "DDR4-3200 Dual-Channel (2×8 GB)",
        recZh: "DDR5-5200 / 5600 双通道 (2×16 GB)",
        recEn: "DDR5-5200 / 5600 Dual-Channel (2×16 GB)",
        flagZh: "DDR5-6000+ 双通道低时序 CL30–36 (2×32 GB)",
        flagEn: "DDR5-6000+ Low-Latency Dual-Channel (2×32 GB)",
        proZh: "DDR5-5600+ 四/八通道 ECC 纠错内存",
        proEn: "DDR5-5600+ Quad/Octa-Channel ECC",
        noteZh: "严禁单条单通道内存！单通道会使内存带宽腰斩，直接拖慢模块切换与混合层协作速度。",
        noteEn: "Always use dual-channel (or higher) kits; single-channel halves bandwidth and stalls module swaps.",
      },
      {
        paramZh: "有效内存带宽",
        paramEn: "Sustained RAM Bandwidth",
        minZh: "≥ 45 – 50 GB/s",
        minEn: "≥ 45 – 50 GB/s",
        recZh: "≥ 80 – 90 GB/s",
        recEn: "≥ 80 – 90 GB/s",
        flagZh: "≥ 95 – 110 GB/s（Apple Max/Ultra ≥ 400 GB/s）",
        flagEn: "≥ 95 – 110 GB/s (Apple Max/Ultra ≥ 400 GB/s)",
        proZh: "≥ 180 – 350 GB/s",
        proEn: "≥ 180 – 350 GB/s",
        noteZh: "更高的内存带宽直接缩短 CPU 侧热权重流式喂入显卡的等待窗口。",
        noteEn: "Higher host bandwidth minimizes wait times when streaming warm weights to the GPU.",
      },
      {
        paramZh: "虚拟内存 / 交换空间",
        paramEn: "Pagefile / Swap Space",
        minZh: "≥ 24 GB（必须位于 NVMe 固态盘）",
        minEn: "≥ 24 GB (must reside on NVMe SSD)",
        recZh: "≥ 16 – 32 GB（位于 NVMe 4.0 固态盘作为峰值兜底）",
        recEn: "≥ 16 – 32 GB on NVMe Gen4 SSD as spike insurance",
        flagZh: "系统托管（16 GB 起）",
        flagEn: "OS-managed (16 GB+)",
        proZh: "32 GB NVMe Swap",
        proEn: "32 GB NVMe Swap",
        noteZh: "防止多任务极端并发瞬时突破物理内存上限导致进程异常中断。",
        noteEn: "Protects against sudden transient allocation spikes during heavy multi-task bursts.",
      },
    ],
  },
  {
    id: "cpu",
    titleZh: "三、中央处理器（CPU）",
    titleEn: "3. Central Processing Unit (CPU)",
    subZh: "承担高频物理动力学求解、实时安全边界核验与多模块调度中枢",
    subEn: "Drives high-frequency physical dynamics, safety verification sandboxes, and system orchestration",
    rows: [
      {
        paramZh: "物理核心与线程数",
        paramEn: "Cores & Threads",
        minZh: "6 核 12 线程",
        minEn: "6 Cores / 12 Threads",
        recZh: "8 – 16 核 / 16 – 32 线程",
        recEn: "8 – 16 Cores / 16 – 32 Threads",
        flagZh: "16 核 32 线程",
        flagEn: "16 Cores / 32 Threads",
        proZh: "24 – 64 核工作站级处理器",
        proEn: "24 – 64 Core Workstation CPU",
        noteZh: "后台需要同时运行高频物理闭环、安全沙箱隔离校验、视觉帧预处理与记忆数据库检索，多核并发可消除主线程抖动。",
        noteEn: "Parallel cores isolate high-rate physical loops, safety sandboxes, and vision preprocessing.",
      },
      {
        paramZh: "单核睿频频率",
        paramEn: "Single-Core Boost Clock",
        minZh: "≥ 4.0 GHz",
        minEn: "≥ 4.0 GHz",
        recZh: "≥ 4.8 – 5.4 GHz",
        recEn: "≥ 4.8 – 5.4 GHz",
        flagZh: "≥ 5.4 – 5.8 GHz",
        flagEn: "≥ 5.4 – 5.8 GHz",
        proZh: "≥ 5.0 GHz（高全核持续频率）",
        proEn: "≥ 5.0 GHz (high sustained all-core clock)",
        noteZh: "实时物理接触与平滑动作控制对毫秒级单核响应延迟极为敏感。",
        noteEn: "Real-time contact control loops benefit directly from crisp single-thread responsiveness.",
      },
      {
        paramZh: "三级缓存 (L3 Cache)",
        paramEn: "L3 Cache Size",
        minZh: "≥ 16 MB",
        minEn: "≥ 16 MB",
        recZh: "≥ 32 MB – 64 MB",
        recEn: "≥ 32 – 64 MB",
        flagZh: "≥ 64 MB – 128 MB (如 X3D 堆叠缓存)",
        flagEn: "≥ 64 – 128 MB (e.g., 3D V-Cache)",
        proZh: "≥ 128 MB – 256 MB",
        proEn: "≥ 128 – 256 MB",
        noteZh: "大容量 L3 缓存能显著加速实时三维物理碰撞求解与记忆图谱检索。",
        noteEn: "Large L3 cache substantially accelerates collision geometry queries and memory lookups.",
      },
      {
        paramZh: "指令集与虚拟化扩展",
        paramEn: "Instruction Sets & Virtualization",
        minZh: "x86-64 / ARM64 · 必须支持 AVX2 + FMA3 + F16C",
        minEn: "x86-64 / ARM64 · Mandatory AVX2 + FMA3 + F16C",
        recZh: "AVX2 + FMA3 + VT-x / AMD-V（推荐支持 AVX-512 或 ARM NEON/AMX）",
        recEn: "AVX2 + FMA3 + VT-x/AMD-V (AVX-512 or ARM NEON/AMX recommended)",
        flagZh: "AVX-512 + 硬件虚拟化全开",
        flagEn: "AVX-512 + Hardware Virtualization",
        proZh: "AVX-512 / AMX + SR-IOV 硬件隔离",
        proEn: "AVX-512 / AMX + SR-IOV Isolation",
        noteZh: "AVX-512 可大幅提升 CPU 端辅助层推理吞吐；硬件虚拟化供内置安全隔离环境调用。",
        noteEn: "AVX-512 accelerates host-side layers; hardware virtualization strengthens safety sandboxes.",
      },
      {
        paramZh: "参考处理器型号",
        paramEn: "Reference CPUs",
        minZh: "Core i5-12400 / Ryzen 5 5600 / Apple M2",
        minEn: "Core i5-12400 / Ryzen 5 5600 / Apple M2",
        recZh: "Ryzen 9 7945HX / Ryzen 7 7800X3D / Core Ultra 7 265K / i7-14700K",
        recEn: "Ryzen 9 7945HX / Ryzen 7 7800X3D / Core Ultra 7 265K / i7-14700K",
        flagZh: "Ryzen 9 9950X / Core Ultra 9 285K / Apple M3 Max",
        flagEn: "Ryzen 9 9950X / Core Ultra 9 285K / Apple M3 Max",
        proZh: "AMD Threadripper PRO 7000/9000 / Intel Xeon W-3500",
        proEn: "AMD Threadripper PRO 7000/9000 / Intel Xeon W-3500",
        noteZh: "高性能移动端 16 核处理器（如 Ryzen 9 7945HX）已验证可完整胜任推荐档位全部负载。",
        noteEn: "High-TDP 16-core laptop CPUs (such as Ryzen 9 7945HX) are proven capable of full recommended workloads.",
      },
    ],
  },
  {
    id: "pcie",
    titleZh: "四、主板总线与高速互联（PCIe & Interconnect）",
    titleEn: "4. Motherboard Bus & PCIe Interconnect",
    subZh: "决定多专家模块动态换入显存时能否“无感切换”的关键通道",
    subEn: "Governs seamless dynamic paging between host memory and GPU VRAM",
    rows: [
      {
        paramZh: "显卡 PCIe 通道规格",
        paramEn: "GPU PCIe Link",
        minZh: "PCIe 3.0 x16（有效吞吐 ~12 GB/s）",
        minEn: "PCIe 3.0 x16 (~12 GB/s effective)",
        recZh: "PCIe 4.0 x16（有效吞吐 ≥ 24 GB/s）",
        recEn: "PCIe 4.0 x16 (≥ 24 GB/s effective)",
        flagZh: "PCIe 4.0 x16 / PCIe 5.0 x16（≥ 25 – 50 GB/s）",
        flagEn: "PCIe 4.0 / 5.0 x16 (≥ 25 – 50 GB/s)",
        proZh: "PCIe 5.0 x16 满血直连 CPU（≥ 52 GB/s）",
        proEn: "PCIe 5.0 x16 Direct CPU Lanes (≥ 52 GB/s)",
        noteZh: "避免使用仅走 x4 通道的外接显卡坞（如老旧雷电 3/4，仅 ~2.8 GB/s），否则动态切换速度将下降 8 倍以上。",
        noteEn: "Avoid legacy Thunderbolt 3/4 eGPU docks (~2.8 GB/s) which severely bottleneck dynamic weight paging.",
      },
      {
        paramZh: "Resizable BAR / SAM",
        paramEn: "Resizable BAR / Smart Access",
        minZh: "建议开启",
        minEn: "Recommended",
        recZh: "强烈建议在 BIOS 中开启",
        recEn: "Strongly recommended in BIOS",
        flagZh: "必须开启",
        flagEn: "Enabled",
        proZh: "必须开启（配合 Above 4G Decoding）",
        proEn: "Enabled with Above 4G Decoding",
        noteZh: "允许处理器直接访问整块显存地址空间，降低批量张量传输的调度碎片延迟。",
        noteEn: "Lets the CPU map the entire VRAM aperture directly, cutting transfer overhead.",
      },
    ],
  },
  {
    id: "storage",
    titleZh: "五、固态存储子系统（NVMe SSD）",
    titleEn: "5. Solid-State Storage (NVMe SSD)",
    subZh: "存放产品智能核心包、高保真三维场景资产与长期持续增长记忆库",
    subEn: "Stores product intelligence packages, photorealistic 3D assets, and growing long-term memory",
    rows: [
      {
        paramZh: "可用剩余磁盘空间",
        paramEn: "Free Disk Space",
        minZh: "≥ 80 GB 可用空间",
        minEn: "≥ 80 GB free",
        recZh: "≥ 200 GB – 250 GB 可用空间",
        recEn: "≥ 200 – 250 GB free",
        flagZh: "≥ 500 GB 独立高速盘空间",
        flagEn: "≥ 500 GB dedicated SSD space",
        proZh: "≥ 2 TB 高耐久企业级空间",
        proEn: "≥ 2 TB high-endurance enterprise space",
        noteZh: "完整多专家产品包约占 55–65 GB，加上三维资产、长期记忆库与虚拟内存留白，建议保持至少 20% 剩余空间以防 SSD 缓外掉速。",
        noteEn: "Full multi-specialist packages use ~55–65 GB plus 3D assets, memory vaults, and swap headroom.",
      },
      {
        paramZh: "接口类型与顺序读写速度",
        paramEn: "Interface & Sequential Speed",
        minZh: "NVMe PCIe 3.0 x4 · 读 ≥ 3,000 MB/s（严禁 HDD 机械盘）",
        minEn: "NVMe Gen3 x4 · Read ≥ 3,000 MB/s (No HDD)",
        recZh: "NVMe PCIe 4.0 x4 · 读 ≥ 6,500 MB/s · 写 ≥ 5,000 MB/s",
        recEn: "NVMe Gen4 x4 · Read ≥ 6,500 MB/s · Write ≥ 5,000 MB/s",
        flagZh: "NVMe PCIe 4.0 旗舰盘 / PCIe 5.0 · 读 ≥ 7,200 – 12,000 MB/s",
        flagEn: "Flagship NVMe Gen4 / Gen5 · Read ≥ 7,200 – 12,000 MB/s",
        proZh: "NVMe PCIe 5.0 x4 企业级（支持高队列深度无降速）",
        proEn: "Enterprise NVMe Gen5 x4 (sustained high queue depth)",
        noteZh: "高速 NVMe 固态盘决定冷启动加载时长与大容量记忆数据库检索速度；机械硬盘与普通 SATA SSD 会造成严重卡顿。",
        noteEn: "Fast NVMe drives make cold starts and memory retrieval feel instantaneous; HDDs and SATA SSDs are unsupported.",
      },
      {
        paramZh: "4K 随机读写 (IOPS) 与耐久度",
        paramEn: "4K Random IOPS & Endurance",
        minZh: "≥ 350K IOPS · TLC 颗粒",
        minEn: "≥ 350K IOPS · TLC NAND",
        recZh: "≥ 800K IOPS · 独立 DRAM 缓存 TLC 颗粒",
        recEn: "≥ 800K IOPS · TLC NAND with DRAM cache",
        flagZh: "≥ 1,000K IOPS · 配备独立金属散热马甲",
        flagEn: "≥ 1,000K IOPS · Dedicated heatsink",
        proZh: "≥ 1,400K IOPS · TBW ≥ 1,200 TB",
        proEn: "≥ 1,400K IOPS · TBW ≥ 1,200 TB",
        noteZh: "高随机 IOPS 显著加速细粒度长期记忆写入与跨任务知识索引。",
        noteEn: "High random IOPS keeps persistent memory writes and indexed recall crisp.",
      },
    ],
  },
  {
    id: "power",
    titleZh: "六、供电、功耗与散热规格（Power & Thermal）",
    titleEn: "6. Power Delivery & Thermal Design",
    subZh: "保障长时间连续思考与实时三维渲染下不降频、不重启",
    subEn: "Ensures sustained zero-throttling operation across long-running sessions",
    rows: [
      {
        paramZh: "显卡持续功耗释放 (TGP)",
        paramEn: "Sustained GPU Power (TGP)",
        minZh: "≥ 75 – 115 W",
        minEn: "≥ 75 – 115 W",
        recZh: "≥ 140 – 220 W（笔记本需满血功耗版本）",
        recEn: "≥ 140 – 220 W (full-TGP laptop or desktop)",
        flagZh: "320 – 450 W",
        flagEn: "320 – 450 W",
        proZh: "450 – 600 W+",
        proEn: "450 – 600 W+",
        noteZh: "笔记本用户请务必插电并开启“性能/狂暴散热模式”，纯电池供电会触发严格功耗限制导致推理明显变慢。",
        noteEn: "Laptop users should stay plugged in under Performance mode; battery power throttles GPU clocks heavily.",
      },
      {
        paramZh: "整机电源 (PSU) / 笔记本适配器",
        paramEn: "PSU / Laptop Power Brick",
        minZh: "台式机 ≥ 550 W (80+ 铜牌) / 笔记本 ≥ 180 W",
        minEn: "Desktop ≥ 550 W (80+ Bronze) / Laptop ≥ 180 W",
        recZh: "台式机 ≥ 750 – 850 W (80+ 金牌 ATX 3.0) / 笔记本 ≥ 280 – 330 W",
        recEn: "Desktop ≥ 750–850 W (80+ Gold ATX 3.0) / Laptop ≥ 280–330 W",
        flagZh: "台式机 ≥ 1,000 W (80+ 白金牌 ATX 3.1)",
        flagEn: "Desktop ≥ 1,000 W (80+ Platinum ATX 3.1)",
        proZh: "工作站 ≥ 1,200 – 1,600 W (80+ 钛金牌，支持双卡冗余)",
        proEn: "Workstation ≥ 1,200–1,600 W (80+ Titanium)",
        noteZh: "显卡瞬时峰值功耗往往高于标称均值，预留充足电源余量可确保长期稳定。",
        noteEn: "Headroom absorbs transient GPU power spikes cleanly under continuous load.",
      },
      {
        paramZh: "温控与散热建议",
        paramEn: "Thermal Envelope",
        minZh: "GPU ≤ 85 °C · CPU ≤ 92 °C",
        minEn: "GPU ≤ 85 °C · CPU ≤ 92 °C",
        recZh: "GPU ≤ 80 °C · CPU ≤ 88 °C · 双风扇均热板或 240 水冷",
        recEn: "GPU ≤ 80 °C · CPU ≤ 88 °C · Vapor chamber or 240mm AIO",
        flagZh: "GPU ≤ 75 °C · CPU ≤ 82 °C · 360 一体式水冷与前进后出风道",
        flagEn: "GPU ≤ 75 °C · CPU ≤ 82 °C · 360mm AIO & high-airflow case",
        proZh: "工作站级涡轮/液冷散热，支持 7×24 小时满载运行",
        proEn: "Workstation blower or liquid cooling rated for 24/7 duty",
        noteZh: "良好的散热不仅延长硬件寿命，也避免 NVMe 主控与显存颗粒高温降速。",
        noteEn: "Cool thermals prevent sustained clock throttling on VRAM and NVMe controllers.",
      },
    ],
  },
  {
    id: "os",
    titleZh: "七、操作系统、驱动与图形接口（OS & Software Stack）",
    titleEn: "7. Operating System, Drivers & Graphics APIs",
    subZh: "确保本地安全沙箱、现代硬件光影渲染与张量加速开箱即用",
    subEn: "Clean support for safety sandboxes, modern PBR rendering, and tensor acceleration",
    rows: [
      {
        paramZh: "支持操作系统",
        paramEn: "Supported Operating Systems",
        minZh: "Windows 10 22H2 (64位) / Ubuntu 22.04 LTS / macOS 14.5+",
        minEn: "Windows 10 22H2 (64-bit) / Ubuntu 22.04 LTS / macOS 14.5+",
        recZh: "Windows 11 23H2 / 24H2 (64位) 或 Ubuntu 24.04 LTS (Kernel ≥ 6.8)",
        recEn: "Windows 11 23H2 / 24H2 (64-bit) or Ubuntu 24.04 LTS (Kernel ≥ 6.8)",
        flagZh: "Windows 11 Pro 24H2 / Ubuntu 24.04 LTS / macOS 15+ (Apple Silicon)",
        flagEn: "Windows 11 Pro 24H2 / Ubuntu 24.04 LTS / macOS 15+",
        proZh: "Ubuntu 24.04 LTS Server/Workstation 或 Windows 11 Pro for Workstations",
        proEn: "Ubuntu 24.04 LTS Workstation or Windows 11 Pro for Workstations",
        noteZh: "仅支持 64 位现代操作系统；Linux 平台下内存映射与显存回收开销通常更低。",
        noteEn: "64-bit modern OS required; Linux offers slightly leaner memory overhead under continuous load.",
      },
      {
        paramZh: "显卡驱动与计算环境",
        paramEn: "GPU Drivers & Compute",
        minZh: "NVIDIA 驱动 ≥ 550.xx（支持 CUDA 12.2+）",
        minEn: "NVIDIA Driver ≥ 550.xx (CUDA 12.2+)",
        recZh: "NVIDIA Studio / Game Ready 驱动 ≥ 560.xx（支持 CUDA 12.4+）",
        recEn: "NVIDIA Studio / Game Ready ≥ 560.xx (CUDA 12.4+)",
        flagZh: "NVIDIA 最新 Studio 驱动（CUDA 12.6+ / 硬件加速 GPU 计划开启）",
        flagEn: "Latest NVIDIA Studio Driver (CUDA 12.6+ / HAGS enabled)",
        proZh: "NVIDIA Data Center / Production Branch 长期支持驱动",
        proEn: "NVIDIA Production Branch / Data Center Driver",
        noteZh: "保持显卡驱动为最新稳定版可显著改善显存释放效率并消除三维渲染兼容性问题。",
        noteEn: "Up-to-date Studio drivers improve VRAM reclamation and 3D rendering stability.",
      },
      {
        paramZh: "图形与渲染 API",
        paramEn: "Graphics & Rendering API",
        minZh: "Vulkan 1.2 / DirectX 12 / Metal 3",
        minEn: "Vulkan 1.2 / DirectX 12 / Metal 3",
        recZh: "Vulkan 1.3 完整支持（硬件光影与实时三维交互视口）",
        recEn: "Full Vulkan 1.3 support for real-time 3D viewports",
        flagZh: "Vulkan 1.3 + 硬件光线追踪管线",
        flagEn: "Vulkan 1.3 + Hardware Ray Tracing",
        proZh: "Vulkan 1.3 + 无头离屏多视口并行渲染支持",
        proEn: "Vulkan 1.3 + Headless Multi-Viewport Rendering",
        noteZh: "用于呈现高保真三维开放世界与实时视觉感知画面。",
        noteEn: "Powers photorealistic 3D open-world viewports and live visual perception.",
      },
    ],
  },
  {
    id: "io",
    titleZh: "八、显示输出、外设与网络要求（Display, I/O & Network）",
    titleEn: "8. Display, Physical Peripherals & Network",
    subZh: "支持 100% 本地离线独立运行，并原生兼容消费级普通外设接入",
    subEn: "100% offline-capable local operation with accessible everyday peripherals",
    rows: [
      {
        paramZh: "显示器分辨率与刷新率",
        paramEn: "Display Resolution & Refresh",
        minZh: "1920×1080 @ 60 Hz",
        minEn: "1920×1080 @ 60 Hz",
        recZh: "2560×1440 @ 120 Hz（推荐 100% sRGB）",
        recEn: "2560×1440 @ 120 Hz (100% sRGB recommended)",
        flagZh: "3840×2160 (4K) @ 120 Hz+ HDR",
        flagEn: "3840×2160 (4K) @ 120 Hz+ HDR",
        proZh: "双 4K 专业校色显示器（支持多视口监控）",
        proEn: "Dual 4K Calibrated Displays",
        noteZh: "高分辨率广色域屏幕可清晰呈现多视角实时状态与长文分析界面。",
        noteEn: "Crisp high-DPI screens make multi-view inspection and reading effortless.",
      },
      {
        paramZh: "实体设备视觉与控制接口（选配）",
        paramEn: "Physical Hardware I/O (Optional)",
        minZh: "无强制要求（纯软件运行无需外设）",
        minEn: "None required for software-only operation",
        recZh: "1–2 个普通 1080p USB 3.0 摄像头 + USB 3.2 Gen2 (10 Gbps)",
        recEn: "1–2 standard 1080p USB 3.0 cameras + USB 3.2 Gen2 (10 Gbps)",
        flagZh: "2–4 路独立主控 USB 3.2 接口 + 低延迟千兆以太网口",
        flagEn: "2–4 dedicated USB 3.2 controllers + Gigabit Ethernet",
        proZh: "PCIe 独立多路 USB 扩展卡 + 2.5G/10G 低延迟工业以太网",
        proEn: "Dedicated PCIe USB host cards + 2.5G/10G Ethernet",
        noteZh: "接入真实机械臂等物理设备时，仅需普通消费级 USB 摄像头即可工作，无需昂贵的工业深度相机或外置力矩传感器。",
        noteEn: "Physical embodiment works with ordinary consumer USB webcams—no costly industrial depth or force sensors needed.",
      },
      {
        paramZh: "网络连接要求",
        paramEn: "Network Connectivity",
        minZh: "日常运行 0 流量（100% 支持离线运行）",
        minEn: "Zero bandwidth required day-to-day (100% offline capable)",
        recZh: "日常离线可用；首次下载与更新建议 ≥ 100 Mbps 宽带",
        recEn: "Offline-ready; ≥ 100 Mbps broadband for initial install & updates",
        flagZh: "千兆局域网（适合家庭/工作室多设备协同）",
        flagEn: "Gigabit LAN for multi-device studio workflows",
        proZh: "2.5G / 10G 局域网（支持多机协同与私有知识同步）",
        proEn: "2.5G / 10G LAN for multi-node sync",
        noteZh: "您的核心数据与长期记忆始终保存在本地设备中，无需将敏感信息上传云端。",
        noteEn: "Your work and persistent memory stay private on your own hardware without mandatory cloud upload.",
      },
    ],
  },
];

const REQUIREMENTS_FLOORS = [
  {
    metric: "≥ 12 GB VRAM",
    titleZh: "为什么推荐 12 GB 显存，而不是 8 GB？",
    titleEn: "Why 12 GB VRAM is the recommended sweet spot",
    descZh: "实时运行状态下，显存不仅要装载当前激活的智能核心，还要同时为长程记忆上下文、实时视觉感知与三维渲染视口留出空间。12 GB 显存可将实际峰值稳定控制在 10.8 GB 以内，彻底避免系统桌面抢占显存引发的意外闪退。",
    descEn: "Live execution shares VRAM across active intelligence weights, context memory, visual perception, and 3D viewports. 12 GB keeps live peaks under 10.8 GB with generous OS stability margin.",
  },
  {
    metric: "≥ 24 GB/s PCIe",
    titleZh: "为什么总线与显存带宽同样重要？",
    titleEn: "Why bus & memory bandwidth matter as much as capacity",
    descZh: "当多个专业智能模块在系统内存与显卡之间按需切换时，如果总线带宽不足（如老旧外接坞站或单通道内存），再强的显卡算力也会被迫空转等待数据。PCIe 4.0 x16 与双通道 DDR5 让跨模块切换如丝般顺滑。",
    descEn: "Even the fastest GPU sits idle waiting for weights if host memory or PCIe lanes bottleneck transfers. PCIe 4.0 x16 and dual-channel DDR5 keep dynamic module swaps effortless.",
  },
  {
    metric: "32 GB DDR5",
    titleZh: "为什么内存建议一步到位 32 GB？",
    titleEn: "Why 32 GB system RAM makes a night-and-day difference",
    descZh: "在完整本地模式下，系统内存充当未激活专家模块的高速“停泊港”，同时承载物理引擎与安全沙箱，实际峰值水位在 25–27 GB 左右。32 GB 内存可让系统全程免于频繁读写硬盘，响应安静且干脆。",
    descEn: "Host RAM serves as the warm harbor for standby specialist modules alongside physics and safety sandboxes (peaking around 25–27 GB), keeping everything fast and silent.",
  },
  {
    metric: "Growing NVMe",
    titleZh: "为什么必须配备高速 NVMe 固态硬盘？",
    titleEn: "Why fast NVMe storage is non-negotiable",
    descZh: "任何有限容量的显存都无法单独装下无限增长的真实世界经验。ProjectT 依靠外置可持续增长的本地长期记忆库实现“越用越懂你”，高速 PCIe 4.0 NVMe 固态盘让海量记忆检索与冷启动近乎瞬时完成。",
    descEn: "No finite GPU memory alone can hold a lifetime of open-world experience. High-IOPS PCIe 4.0 NVMe storage powers instant cold starts and continually growing long-term memory.",
  },
];
