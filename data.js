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
  { id: "product",      route: "product/",      zh: "产品",   en: "Product" },
  { id: "capabilities", route: "capabilities/", zh: "能力",   en: "Capabilities" },
  { id: "safety",       route: "safety/",       zh: "安全",   en: "Safety" },
  { id: "roadmap",      route: "roadmap/",      zh: "路线图", en: "Roadmap" },
  { id: "blog",         route: "blog/",         zh: "新闻",   en: "Blog" },
  { id: "about",        route: "about/",        zh: "关于",   en: "About" },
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
    homeAnnouncementBadge: "新品发布",
    homeAnnouncementText: "认识 ProjectT：面向真实世界的下一代通用智能产品",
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

    /* Roadmap */
    rmKicker: "产品路线图",
    rmTitle: "清晰、克制地走向开放世界通用智能。",
    rmLead: "点击下方任意阶段即可展开细项任务。我们坚持一步一个脚印，直至最终愿景的实现。",
    rmExpandAll: "全部展开",
    rmCollapseAll: "全部收起",

    /* Blog (新闻) */
    blogKicker: "新闻",
    blogTitle: "产品发布、公司动态与长期思考。",
    blogLead: "在这里了解 ProjectT 的最新产品进展、设计理念以及我们对通用智能未来的官方观点。",
    blogReadMore: "阅读全文",
    blogAllCat: "全部",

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
    homeAnnouncementBadge: "Introducing",
    homeAnnouncementText: "Meet ProjectT: General intelligence built for the real world",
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

    /* Roadmap */
    rmKicker: "Product Roadmap",
    rmTitle: "A calm, deliberate path to open-world General Intelligence.",
    rmLead: "Select any stage below to explore its milestones. Every phase builds steadily toward our ultimate destination.",
    rmExpandAll: "Expand All",
    rmCollapseAll: "Collapse All",

    /* Blog */
    blogKicker: "Blog",
    blogTitle: "Product announcements, perspectives, and company updates.",
    blogLead: "Stories from the ProjectT team on building calm, capable, and trustworthy general intelligence.",
    blogReadMore: "Read article",
    blogAllCat: "All",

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
    titleZh: "奠定可靠与可信的产品基石",
    titleEn: "Establishing a Trustworthy Foundation",
    summaryZh: "确立会自我校验的思考框架、清晰透明的安全底线，以及轻盈高效的运行基础。",
    summaryEn: "Building self-checking reasoning, clear safety boundaries, and an efficient foundation that runs cleanly without excess.",
    tasks: [
      {
        zhTitle: "自我校验的思考机制",
        enTitle: "Self-Checking Reasoning",
        zhDesc: "让产品在面对复杂任务时能够先审视自身思路，显著减少草率与矛盾。",
        enDesc: "Enables the system to inspect its own logic before delivering conclusions.",
      },
      {
        zhTitle: "内生安全与诚实边界",
        enTitle: "Native Safety & Candor",
        zhDesc: "将边界意识与风险预检融入产品内核，确保不编造、不越界。",
        enDesc: "Embeds honesty and proactive safety checks directly into the core experience.",
      },
      {
        zhTitle: "轻盈高效的运行体验",
        enTitle: "Light, Responsive Operation",
        zhDesc: "摆脱对庞大云端设施的盲目依赖，为广泛普及打下可持续的成本与响应基础。",
        enDesc: "Delivers smooth, sustainable responsiveness without excessive infrastructure bloat.",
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
    titleZh: "走出屏幕，理解现实世界",
    titleEn: "Stepping Off the Screen Into Reality",
    summaryZh: "让智能跨越纯文本局限，建立对三维空间、自然光线、物体形态与真实接触的直观理解。",
    summaryEn: "Moving beyond pure text to grasp three-dimensional space, natural lighting, object geometry, and gentle physical contact.",
    tasks: [
      {
        zhTitle: "自然视觉与空间直觉",
        enTitle: "Natural Visual & Spatial Sense",
        zhDesc: "在明暗变化与杂乱摆放的真实场景中，依然保持稳定、清晰的环境理解。",
        enDesc: "Maintains clear spatial understanding across shifting lighting and cluttered scenes.",
      },
      {
        zhTitle: "细腻平稳的物理交互",
        enTitle: "Gentle Physical Interaction",
        zhDesc: "通过真实触感与反馈判断物体状态，以从容克制的动作完成日常操作。",
        enDesc: "Reads subtle physical feedback to interact with everyday objects safely and smoothly.",
      },
      {
        zhTitle: "多步骤连续协作",
        enTitle: "Multi-Step Continuity",
        zhDesc: "能够有条不紊地衔接一系列动作与目标，而不是孤立地应对单一指令。",
        enDesc: "Connects multi-stage goals coherently instead of reacting one isolated prompt at a time.",
      },
    ],
  },
  {
    id: "stage-3",
    status: "active",
    stageZh: "第三阶段",
    stageEn: "Stage 03",
    badgeZh: "正在推进",
    badgeEn: "In Progress",
    titleZh: "独立自主与陌生场景泛化",
    titleEn: "Autonomous Adaptation in Unfamiliar Settings",
    summaryZh: "逐步卸下所有人工预设辅助，让 ProjectT 在从未见过的环境与任务中依靠自身判断独立完成工作。",
    summaryEn: "Removing pre-scripted scaffolding so ProjectT observes, decides, and succeeds independently in brand-new environments.",
    tasks: [
      {
        zhTitle: "告别固定流程预设",
        enTitle: "Beyond Pre-Scripted Routines",
        zhDesc: "由系统根据现场情况自主制定策略，不再依赖人工写死的固定步骤。",
        enDesc: "Generates its own approach from live understanding rather than fixed templates.",
      },
      {
        zhTitle: "零提示陌生任务通关",
        enTitle: "Zero-Hint Generalization",
        zhDesc: "在没有任何额外提示的情况下，面对全新物品与全新目标依然稳健可靠。",
        enDesc: "Handles brand-new objects and objectives reliably without hand-holding.",
      },
      {
        zhTitle: "长期记忆与自主成长",
        enTitle: "Durable Experience & Growth",
        zhDesc: "将每一次真实互动转化为可持续复用的经验，越用越聪明、越用越稳妥。",
        enDesc: "Turns lived interactions into lasting skill that compounds steadily over time.",
      },
    ],
  },
  {
    id: "stage-4",
    status: "planned",
    stageZh: "第四阶段",
    stageEn: "Stage 04",
    badgeZh: "即将开启",
    badgeEn: "Upcoming",
    titleZh: "高保真开放世界与现实硬件落地",
    titleEn: "Rich Open Worlds & Real-World Deployment",
    summaryZh: "进入高度拟真的复杂开放场景，并与真实实体硬件深度融合，正式服务千行百业与日常家庭。",
    summaryEn: "Expanding into rich, dynamic open-world environments and real physical hardware built for everyday work and life.",
    tasks: [
      {
        zhTitle: "复杂开放环境全面适配",
        enTitle: "Complex Open-World Readiness",
        zhDesc: "从容应对动态变化、多方协作与充满意外的广阔现实空间。",
        enDesc: "Operates gracefully amid dynamic surroundings, collaboration, and unexpected change.",
      },
      {
        zhTitle: "真实硬件无缝协同",
        enTitle: "Seamless Hardware Integration",
        zhDesc: "将统一智能体验落地到真实世界终端设备，实现安全、顺滑的端到端交付。",
        enDesc: "Brings one cohesive intelligence directly to physical devices with end-to-end safety.",
      },
      {
        zhTitle: "向全球用户与伙伴开放",
        enTitle: "Global Product Availability",
        zhDesc: "面向个人创作者、企业团队与合作伙伴正式提供稳定、易用的产品服务。",
        enDesc: "Opens dependable, polished product experiences to creators, teams, and partners worldwide.",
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
    summaryZh: "打造一款真正安全、诚实、能在开放现实世界中与人类并肩创造未来的通用智能产品。",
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
    id: "introducing-projectt",
    featured: true,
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
      "路线图摒弃了晦涩难懂的内部代号，清晰勾勒出四个递进阶段以及我们共同奔赴的终极目标——开放世界通用人工智能（AGI）的诞生。",
      "目前，我们已经扎实完成了前两个阶段的基石建设，正全力推进第三阶段“独立自主与陌生场景泛化”。每一次跨越，我们都会在新闻栏目中与你坦诚分享。",
    ],
    bodyEn: [
      "Building general intelligence for the open world is a patient, multi-year craft. To make our direction clear to everyone—not just insiders—we have published our updated product roadmap.",
      "Free of opaque internal jargon, it traces four clear stages leading toward our ultimate destination: safe, open-world General Intelligence.",
      "With our first two foundational stages complete, our team is now focused squarely on independent adaptation in unfamiliar environments. We will continue sharing every meaningful step right here on the Blog.",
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
