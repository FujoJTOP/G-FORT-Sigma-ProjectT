/* ==========================================================================
   ProjectT / G-FORT-Sigma — Commercial Enterprise Portal Data (EN / 中文)
   All performance figures, hardware telemetry, and theorem counts remain
   100% strictly audited against persisted repository logs & Lean 4 Core.
   ========================================================================== */

const REPO_URL = "https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT";
const REPO_BLOB = `${REPO_URL}/blob/main`;
const ZENODO_DOI = "https://doi.org/10.5281/zenodo.25253463";

const I18N = {
  en: {
    brandTag: "G-FORT-Σ",
    navProduct: "Platform",
    navCompare: "Why Local",
    navCapabilities: "Benchmarks",
    navRobotics: "Embodied 3D",
    navResearch: "Whitepapers",
    navRoadmap: "Roadmap",
    navCta: "Deploy Now",
    menuBtn: "MENU",

    heroEyebrow: "PROJECTT G-FORT-Σ · ENTERPRISE LOCAL-FIRST INTELLIGENCE",
    heroTitle: "Verified Local Intelligence.<br/><span class='accent'>Zero Cloud Dependency.</span>",
    heroSubtitle: "ProjectT G-FORT-Σ runs a dynamically paged 41.47B specialist AI kernel on a single 11 GiB consumer GPU — combining compiler-verified Lean 4 mathematical safety, zero-false-positive autonomous verification, and real-time 3D robotics control.",
    heroCtaPrimary: "Deploy & Quickstart",
    heroCtaSecondary: "Explore Whitepapers",
    heroCtaGithub: "GitHub Repository ↗",
    trust1: "≤ 10.29 GiB Peak VRAM",
    trust2: "0% False-Positive Verification",
    trust3: "95+ Lean 4 Core Proofs (0 sorryAx)",
    trust4: "100% Air-Gapped Local Execution",

    consoleTop: "G-FORT-Σ ATLAS ORCHESTRATOR · LIVE SPEC",
    consoleStatus: "≤ 11.0 GiB ENVELOPE ACTIVE",
    consolePrompt: "SELECT ACTIVE SPECIALIST CHART (6-MODEL ATLAS · 41.474B TOTAL)",
    vramCapLabel: "GPU VRAM ALLOCATION VS 11.0 GiB HARD CAP",
    cm1Lbl: "Deterministic Eviction",
    cm2Lbl: "Cloud API RTT / OpEx",
    cm3Lbl: "Audit Defect Rate",

    m1Val: "7.03×",
    m1Title: "VRAM Compression Ratio",
    m1Sub: "77.31 GiB BF16 multi-model catalog paged smoothly inside 11.0 GiB single GPU.",
    m2Val: "0.00%",
    m2Title: "False-Positive Rate (193/193)",
    m2Sub: "91/91 defective checks autonomously pruned across 5 independent runs including Cold OOD.",
    m3Val: "0%",
    m3Title: "3D Collision Rate Under 6.25× Drift",
    m3Sub: "24/24 MuJoCo 3D rigid-body reach & 12/12 pure-RGB pick-and-place with zero GT coords.",
    m4Val: "95+",
    m4Title: "Compiler-Verified Safety Proofs",
    m4Sub: "Pure zero-import Lean 4.36.0 Core theorems (0 sorryAx) + 11 independent anti-hype audits.",

    secPillarsKicker: "CORE PLATFORM CAPABILITIES",
    secPillarsTitle: "Built for Mission-Critical, Air-Gapped & High-Safety Autonomy",
    secPillarsDesc: "G-FORT-Σ replaces fragile cloud wrappers with a mathematically grounded local execution kernel engineered for deterministic memory, verifiable code, and physical-world safety.",

    secCompareKicker: "ARCHITECTURAL ADVANTAGE",
    secCompareTitle: "Why Cloud Monolith APIs Fail Where ProjectT Excels",
    secCompareDesc: "Backed by formal impossibility proofs (Paper II, Obstructions O1–O6) and live commercial HTTPS gateway benchmarks against OpenAI, Anthropic, and Google endpoints.",
    cmpColDim: "Operational Dimension",
    cmpColCloud: "Stateless Cloud Monolith APIs",
    cmpColProj: "ProjectT G-FORT-Σ Local Kernel",

    secBenchKicker: "VERIFIED PERFORMANCE & ASSURANCE",
    secBenchTitle: "Audited Benchmarks Across Verification, Scaling & Formal Logic",
    secBenchDesc: "Every metric is backed by isolated sandbox execution (python -I), SHA-256 frozen cold out-of-distribution tests, and pure Lean 4.36.0 compiler logs.",
    tabSelfVerif: "Autonomous Verification (F–J)",
    tabScaling: "Local Scaling & Discovery",
    tabFormal: "Lean 4 Proof Suite (9 Modules)",
    tabWalls: "Transparent R&D Boundaries",
    vramTitle: "Hardware-Proven Minimum VRAM Bounds (MIN_VRAM_AGI_THEOREM.lean)",
    vramDesc: "Eight <code>#print axioms</code>-verified theorems define exact GPU memory floors from offline streaming to static monoliths.",
    transTag: "ENGINEERING TRANSPARENCY COVENANT",
    transBody: "<strong>Disciplined Scope Disclosure:</strong> Human-level open-world AGI has not yet emerged on this hardware. ProjectT G-FORT-Σ is an independently audited <strong>Regime II Local Proto-AGI Kernel</strong> (Milestones A–K++, <code>0 P0</code> fabrication/leakage defects). We publish unsolved nonlinear theorem and depth-4 physics boundaries transparently to drive our 2026 Atlas v3 (~108B) engineering release.",

    secRoboKicker: "REAL-TIME EMBODIED AUTONOMY",
    secRoboTitle: "Closed-Loop 3D Robotics Control Without Cloud Latency or GT Coords",
    secRoboDesc: "Validated in real MuJoCo 4.1.0 physics with genuine sensor noise (σ_q = 10⁻³ rad), dynamic intruding obstacles, and 5×–6.25× unknown mass×gravity drift.",
    videoHeader: "MILESTONE K++ · LIVE MUJOCO 4.1.0 PURE-RGB PICK-AND-PLACE (5× DRIFT)",
    videoBadge: "12/12 SUCCESS · ZERO GT COORDS",
    rgbStackHeader: "PURE-RGB PINHOLE LOCALIZATION & POST-RELEASE VERIFICATION",
    preRgbLabel: "Pre-Grasp Top-RGB Input (ep_1006)",
    postRgbLabel: "Post-Release RGB Verification (12/12 Match)",
    rgbMetric1Lbl: "Cube RGB Loc Error",
    rgbMetric2Lbl: "Final Placement Error",
    rgbMetric3Lbl: "RGB-GT Agreement",
    embColTrack: "Deployment Scenario",
    embColBaseline: "Baseline / Ablation",
    embColGfort: "ProjectT G-FORT-Σ",
    embColDetail: "Audited Telemetry",

    secResKicker: "TECHNICAL WHITEPAPERS & EVIDENCE",
    secResTitle: "The Limits of Emergence Monograph & Five-Paper Series",
    secResDesc: "Full mathematical specifications, Nature Machine Intelligence submission archive, programmatic 300-DPI benchmark charts, and permanent Zenodo DOI archival.",
    figHead: "Programmatic Benchmark Telemetry (Click to Expand)",
    figSub: "Generated directly from persisted experiment JSON logs via Python/Matplotlib.",
    bibHeader: "BIBTEX CITATION · PROJECTT / G-FORT-Σ (2026)",

    secRoadKicker: "PRODUCT ROADMAP & DEVELOPER QUICKSTART",
    secRoadTitle: "2026 Atlas v3 (~108B) & One-Command Local Verification",
    secRoadDesc: "Upgrading from our audited 41.47B v2 kernel to a ~108B cross-lineage heterogeneous 6-chart platform (Qwen4 + Gemma-4 + Goedel-Prover + BitNet-1.58) — strictly inside ≤ 11.0 GiB VRAM.",
    reproHeader: "QUICKSTART · VERIFY PROOFS & BENCHMARKS LOCALLY (POWERSHELL)",
    copyBtn: "Copy",
    copiedBtn: "Copied",

    ctaBandTitle: "Deploy Verified Local Intelligence on Your Own Hardware",
    ctaBandDesc: "Full open-source orchestrator, pure Lean 4.36.0 proof modules, MuJoCo 3D controllers, and audited JSON logs available now on GitHub and Zenodo.",
    ctaBandBtn1: "Get Started on GitHub ↗",
    ctaBandBtn2: "Zenodo Archive (DOI) ↗",

    footerDesc: "ProjectT Autonomous Systems Laboratory builds formally verified, hardware-efficient local intelligence kernels bridging formal logic, autonomous self-verification, and safe 3D physical control.",
    footerCol1: "Platform",
    footerCol2: "Documentation",
    footerCol3: "Governance & Archive",
    flGithub: "GitHub Repository ↗",
    flMonograph: "Master Monograph (PDF) ↗",
    flAtlas: "Atlas v3 2026 Plan ↗",
    flEngMono: "Engineering Monograph ↗",
    flZenodo: "Zenodo Archive (DOI) ↗",
    flLean: "Lean 4.36.0 Proofs ↗",
    flLogs: "Audited JSON Logs ↗",
    footerCopy: "© 2026 ProjectT Autonomous Systems Laboratory. All open-source code & formal archives publicly verifiable.",
    footerNote: "Principal Investigator: Yuxuan Jiang · Permanent Archive: doi:10.5281/zenodo.25253463"
  },

  zh: {
    brandTag: "G-FORT-Σ",
    navProduct: "核心产品",
    navCompare: "对比云端",
    navCapabilities: "实测基准",
    navRobotics: "3D 具身控制",
    navResearch: "技术白皮书",
    navRoadmap: "演进路线",
    navCta: "立即部署",
    menuBtn: "菜单",

    heroEyebrow: "PROJECTT G-FORT-Σ · 新一代本地可验证智能内核平台",
    heroTitle: "数学级可验证本地智能。<br/><span class='accent'>彻底告别云端算力枷锁。</span>",
    heroSubtitle: "ProjectT G-FORT-Σ 在单张 11 GiB 消费级 GPU 上动态调度 41.47B 多专家图册内核——将纯 Lean 4 数学级安全证明、零误报自主代码自验证与毫秒级 3D 具身控制融为一体，专为高隐私、低延迟、强安全关键业务场景打造。",
    heroCtaPrimary: "快速部署与复现",
    heroCtaSecondary: "查阅技术白皮书",
    heroCtaGithub: "GitHub 开源仓库 ↗",
    trust1: "峰值显存 ≤ 10.29 GiB",
    trust2: "0% 误报自主验证",
    trust3: "95+ 条 Lean 4 安全定理",
    trust4: "100% 离线私有化运行",

    consoleTop: "G-FORT-Σ 图册调度引擎 · 实时规格遥测",
    consoleStatus: "≤ 11.0 GiB 显存硬红线受控",
    consolePrompt: "点击切换当前驻留专家图册（6 模型动态分页 · 总参 41.474B）",
    vramCapLabel: "单卡显存占用 vs 11.0 GiB 物理上限",
    cm1Lbl: "确定性显存驱逐残余",
    cm2Lbl: "云端往返延迟 / API 成本",
    cm3Lbl: "独立审计造假缺陷",

    m1Val: "7.03×",
    m1Title: "单卡显存等效压缩倍率",
    m1Sub: "77.31 GiB BF16 多专家总图册确定性分页运行于单张 11.0 GiB 消费级显卡。",
    m2Val: "0.00%",
    m2Title: "自主验证误报率（193/193）",
    m2Sub: "跨越 5 轮独立实测（含冷盲 OOD），91/91 幻觉缺陷检查全部自动拦截剪枝。",
    m3Val: "0%",
    m3Title: "6.25× 物理漂移下 3D 碰撞率",
    m3Sub: "真实 MuJoCo 3D 刚体 24/24 安全到达，纯 RGB 闭环抓取 12/12 全胜（零真值坐标）。",
    m4Val: "95+",
    m4Title: "编译器核验数学安全定理",
    m4Sub: "零外部依赖纯 Lean 4.36.0 Core 证明（0 sorryAx），通过 11 轮独立防吹嘘审计。",

    secPillarsKicker: "核心产品能力",
    secPillarsTitle: "面向高安全、零外泄、强实时自主系统的工程基座",
    secPillarsDesc: "G-FORT-Σ 摒弃脆弱的云端黑盒封装，以确定性显存调度、零误报双过滤自验证与机器可检形式化安全证明，重构端侧通用智能基础设施。",

    secCompareKicker: "架构级商业优势",
    secCompareTitle: "云端单体 API vs ProjectT G-FORT-Σ 本地内核",
    secCompareDesc: "依托严格的六重结构性数学障碍证明（白皮书 II）与针对 OpenAI、Anthropic、Google 商业网关的实测 HTTPS 延迟安全压测。",
    cmpColDim: "关键业务维度",
    cmpColCloud: "传统无状态云端大模型 API",
    cmpColProj: "ProjectT G-FORT-Σ 本地分页内核",

    secBenchKicker: "经审计的性能与安全保障",
    secBenchTitle: "覆盖自主自验证、本地缩放与形式化逻辑的全维基准",
    secBenchDesc: "所有数据均源自隔离沙箱实测（python -I）、SHA-256 零字节冻结冷盲 OOD 评估与纯 Lean 4.36.0 编译器审计日志。",
    tabSelfVerif: "零误报自验证 (F–J)",
    tabScaling: "本地缩放与科学发现",
    tabFormal: "Lean 4 证明套件 (9 模块)",
    tabWalls: "透明披露研发边界",
    vramTitle: "机器证明的最小 GPU 显存四层物理下界（MIN_VRAM_AGI_THEOREM.lean）",
    vramDesc: "8 条经 <code>#print axioms</code> 核验的核心定理精确划定了从离线流式分页到静态巨型单体的硬件显存成本边界。",
    transTag: "工程透明度与边界声明",
    transBody: "<strong>审慎边界披露：</strong>人类级开放世界 AGI 尚未在本机硬件上涌现。ProjectT G-FORT-Σ 当前为经 11 轮独立审计验证的 <strong>Regime II 本地原型 AGI 内核</strong>（里程碑 A–K++，<code>0 P0</code> 造假或数据泄漏缺陷）。我们主动公开尚未攻克的非线性定理与深度 4 物理边界，作为 2026 Atlas v3（~108B）商业换代路线的直接牵引。",

    secRoboKicker: "实时 3D 具身自主控制",
    secRoboTitle: "无云端延迟、零真值坐标的闭环 3D 物理机器人控制",
    secRoboDesc: "在真实 MuJoCo 4.1.0 物理引擎下引入真实关节/速度传感器噪声（σ_q = 10⁻³ rad）、动态入侵障碍物与 5×–6.25× 未知质量重力漂移实测验证。",
    videoHeader: "里程碑 K++ · 真实 MUJOCO 4.1.0 纯 RGB 3D 抓取放置实录（5× 漂移）",
    videoBadge: "12/12 全胜 · 零真值坐标",
    rgbStackHeader: "纯 RGB 针孔相机视觉定位与释放后自主验真",
    preRgbLabel: "抓取前顶视 RGB 输入（ep_1006）",
    postRgbLabel: "释放后 RGB 自主验真（12/12 一致）",
    rgbMetric1Lbl: "方块定位均值误差",
    rgbMetric2Lbl: "最终落位均值误差",
    rgbMetric3Lbl: "视觉与真值一致率",
    embColTrack: "工业 / 具身验证场景",
    embColBaseline: "传统基线 / 消融对照",
    embColGfort: "ProjectT G-FORT-Σ 实证结果",
    embColDetail: "审计遥测指标",

    secResKicker: "技术白皮书与实证图谱",
    secResTitle: "《涌现的极限》总专著与五篇独立技术白皮书",
    secResDesc: "完整英文 LaTeX 论文、Nature Machine Intelligence 投稿档案、300-DPI 程序化实验图谱与 Zenodo 永久 DOI 归档。",
    figHead: "核心实证数据图谱（点击查看大图）",
    figSub: "100% 由实验持久化 JSON 日志经 Python/Matplotlib 自动绘制，零 AI 虚构插图。",
    bibHeader: "BIBTEX 引用格式 · PROJECTT / G-FORT-Σ (2026)",

    secRoadKicker: "2026 产品演进路线与快速启动",
    secRoadTitle: "迈向 ~108B Atlas v3 异构平台与一键本地验证",
    secRoadDesc: "从 41.47B v2 内核全面升级至 ~108B 跨血统 6 图册异构架构（Qwen4 + Gemma-4 + Goedel-Prover + BitNet-1.58），仍严格锁死在单卡 ≤ 11.0 GiB 显存内。",
    reproHeader: "QUICKSTART · 一键本地运行形式化证明与基准复现（POWERSHELL）",
    copyBtn: "复制",
    copiedBtn: "已复制",

    ctaBandTitle: "在自有本地硬件上部署经数学验证的智能内核",
    ctaBandDesc: "完整开源调度引擎、纯 Lean 4.36.0 证明模块、MuJoCo 3D 具身控制器与全量审计 JSON 日志现已在 GitHub 与 Zenodo 开放获取。",
    ctaBandBtn1: "前往 GitHub 开始部署 ↗",
    ctaBandBtn2: "查阅 Zenodo 永久档案 ↗",

    footerDesc: "ProjectT 自主系统实验室专注研发数学可验证、低显存高能效的本地通用智能内核，打通形式逻辑证明、零误报自主代码验证与安全 3D 物理具身控制。",
    footerCol1: "产品与平台",
    footerCol2: "技术文档",
    footerCol3: "治理与归档",
    flGithub: "GitHub 开源仓库 ↗",
    flMonograph: "《涌现的极限》总专著 (PDF) ↗",
    flAtlas: "Atlas v3 2026 升级路线 ↗",
    flEngMono: "实验室工程总报告 ↗",
    flZenodo: "Zenodo 永久归档 (DOI) ↗",
    flLean: "Lean 4.36.0 证明源码 ↗",
    flLogs: "全量审计 JSON 日志 ↗",
    footerCopy: "© 2026 ProjectT Autonomous Systems Laboratory · 开源代码与形式化档案全程可公开核验。",
    footerNote: "项目负责人：Yuxuan Jiang · 永久存档号：doi:10.5281/zenodo.25253463"
  }
};

/* Interactive Hero Console — 6 Live Charts */
const CHARTS_DATA = [
  {
    short: "Qwen3-14B",
    name: "Qwen3-14B-bnb-4bit",
    params: "14.77B",
    prec: "NF4 4-bit",
    vramGiB: "9.82 GiB",
    vramPct: 89.3,
    roleEn: "Flagship reasoning, zero-pseudocode synthesis, 16/16 Deep-ToM, and persistent SQLite L3 Lean 4 lemma vault bootstrapping.",
    roleZh: "主力推理、零伪代码算法综合、16/16 深度心智理论，以及持久化 SQLite L3 Lean 4 引理库自举。"
  },
  {
    short: "R1-Qwen3-8B",
    name: "DeepSeek-R1-0528-Qwen3-8B",
    params: "8.19B",
    prec: "NF4 4-bit",
    vramGiB: "6.40 GiB",
    vramPct: 58.2,
    roleEn: "Long-chain analytical reasoning and independent juror in the heterogeneous Condorcet zero-FP self-verification committee.",
    roleZh: "长链深度分析推理，以及异构 Condorcet 零误报自验证陪审团核心独立投票成员。"
  },
  {
    short: "Qwen2.5-7B",
    name: "Qwen2.5-7B-Instruct",
    params: "7.61B",
    prec: "NF4 4-bit",
    vramGiB: "5.95 GiB",
    vramPct: 54.1,
    roleEn: "High-speed structured tool execution, runtime failover synthesis, and cross-chart consensus verification.",
    roleZh: "高速结构化工具调用、运行时故障转移代码综合与跨图册验证共识引擎。"
  },
  {
    short: "Prover-V2-7B",
    name: "DeepSeek-Prover-V2-7B",
    params: "6.91B",
    prec: "NF4 4-bit",
    vramGiB: "5.50 GiB",
    vramPct: 50.0,
    roleEn: "Dedicated formal proof specialist delivering +25 pp zero-curriculum Lean 4.36.0 Core proving lead over 14.77B general models.",
    roleZh: "形式化定理证明专精引擎，零课程 Lean 4.36.0 Core 证明率领先 14.77B 通用模型 +25 个百分点。"
  },
  {
    short: "Qwen2.5-VL-3B",
    name: "Qwen2.5-VL-3B-Instruct",
    params: "3.75B",
    prec: "NF4 4-bit",
    vramGiB: "3.45 GiB",
    vramPct: 31.4,
    roleEn: "Raw-RGB multimodal perception and Channel-2 active visual safety vetoes (8/8 quadrant checks, 5/5 active VLM vetoes).",
    roleZh: "原生 RGB 多模态视觉感知与 Channel-2 主动视觉安全否决（8/8 象限核验，5/5 准确否决）。"
  },
  {
    short: "Whisper-Small",
    name: "openai/whisper-small",
    params: "0.244B",
    prec: "FP16",
    vramGiB: "0.65 GiB",
    vramPct: 6.0,
    roleEn: "Zero-cloud local audio and speech ingestion channel operating deterministically within the single-GPU envelope.",
    roleZh: "零云端依赖的本地端侧语音/音频实时感知通道，与视觉与推理图册无缝协同。"
  }
];

/* 4 Commercial Enterprise Capability Pillars */
const PILLARS_DATA = [
  {
    num: "01",
    statEn: "7.03× VRAM EFFICIENCY",
    statZh: "7.03× 显存等效压缩",
    titleEn: "Dynamic Multi-Specialist Atlas Engine",
    titleZh: "动态多专家图册分页引擎",
    descEn: "Execute 41.474B parameters (77.31 GiB BF16) of specialized reasoning, coding, vision, audio, and formal proving on a single 11 GiB laptop/workstation GPU with deterministic CUDA eviction down to 0.0079 GiB.",
    descZh: "在单张 11 GiB 消费级/工作站 GPU 上确定性调度 41.474B 参数（77.31 GiB BF16）的多专家模型矩阵，跨图册切换显存残余低至 0.0079 GiB，彻底免除集群采购与云端账单。",
    tagsEn: ["Single RTX 4080", "Zero Cross-Chart Conflict", "$0 Cloud API OpEx"],
    tagsZh: ["单张 RTX 4080 直跑", "零跨图册显存冲突", "零云端 API 持续成本"]
  },
  {
    num: "02",
    statEn: "193 / 193 ZERO-FP",
    statZh: "193 / 193 零误报认证",
    titleEn: "Two-Sided Autonomous Self-Verification",
    titleZh: "双侧零误报自主代码自验证",
    descEn: "Combines cross-chart Condorcet consensus with arity-deduplicated stub filtering inside isolated python -I sandboxes. Autonomously pruned 91/91 hallucinated checks and preserved 7/7 live Cold OOD improvements with zero false rollbacks.",
    descZh: "融合跨图册 Condorcet 陪审团共识与隔离沙箱（python -I）双过滤机制，在无人工单题测试前提下自动剪枝 91/91 幻觉检查，并在全新冷盲 OOD 领域保留 7/7 正向跃迁且零误回滚。",
    tagsEn: ["Condorcet Jury K=5", "Cold Blind OOD Proven", "0% False Positives"],
    tagsZh: ["K=5 异构共识陪审团", "冷盲 OOD 冻结实测", "0% 误报安全门控"]
  },
  {
    num: "03",
    statEn: "95+ LEAN 4 PROOFS",
    statZh: "95+ 条机器证明定理",
    titleEn: "Compiler-Verified Mathematical Assurance",
    titleZh: "编译器核验的数学级安全保障",
    descEn: "Replace heuristic AI safety prompts with machine-checked proofs. Nine zero-import pure Lean 4.36.0 Core modules (0 sorryAx) formally verify VRAM bounds, exponential control barrier functions, and structural impossibility walls.",
    descZh: "告别脆弱的概率提示词护栏。9 个零外部依赖纯 Lean 4.36.0 Core 模块（0 sorryAx）经编译器严格核验最小显存界、指数控制障碍安全函数与云端架构物理上限。",
    tagsEn: ["Lean 4.36.0 Core", "0 sorryAx", "Zero Custom Axioms"],
    tagsZh: ["纯 Lean 4.36.0 Core", "0 sorryAx", "零自定义公理"]
  },
  {
    num: "04",
    statEn: "0% COLLISION · 1.56 mm",
    statZh: "0 碰撞 · 1.56 mm 视觉精度",
    titleEn: "Real-Time Embodied 3D Physical Control",
    titleZh: "实时闭环 3D 物理具身控制",
    descEn: "Sub-millisecond local RRT + Active 3D CBF + noisy-sensor RLS adapts online to 5×–6.25× unknown mass×gravity drift. Achieves 24/24 rigid-body safety and 12/12 closed-loop pure-RGB 3D pick-and-place with zero ground-truth coordinates.",
    descZh: "亚毫秒本地 3D RRT + 主动 CBF + 含噪 RLS 在线自适应 5×–6.25× 未知动力学漂移，在真实 MuJoCo 4.1.0 引擎下实现 24/24 刚体零碰撞到达与 12/12 纯 RGB 闭环抓取放置。",
    tagsEn: ["MuJoCo 4.1.0 Verified", "Pure-RGB Stereo Gate", "Zero Cloud RTT Breach"],
    tagsZh: ["MuJoCo 4.1.0 实测", "纯像素双视安全门", "彻底消除云端延迟违约"]
  }
];

/* Commercial Comparison Matrix */
const COMPARE_ROWS = [
  {
    dimEn: "Data Sovereignty & Privacy",
    dimZh: "数据主权与隐私合规",
    cloudBadgeEn: "EXTERNAL EXPOSURE",
    cloudBadgeZh: "云端外传风险",
    cloudEn: "Sensitive code, proprietary physics, and camera telemetry leave your perimeter to third-party cloud APIs.",
    cloudZh: "核心代码、专有物理参数与工业摄像头画面必须上传第三方云端网关，难以满足涉密或离线合规要求。",
    projBadgeEn: "100% AIR-GAPPED LOCAL",
    projBadgeZh: "100% 离线私有化",
    projEn: "All 6 specialist charts, SQLite L3 memory vaults, and isolated verification sandboxes run strictly on local hardware.",
    projZh: "全部 6 张专家图册、SQLite L3 记忆库与代码执行沙箱 100% 本地闭环运行，零外部网络请求。"
  },
  {
    dimEn: "Physical Control Latency & Safety",
    dimZh: "物理实时控制与安全边界",
    cloudBadgeEn: "99.99–100% CBF BREACH",
    cloudBadgeZh: "99.99–100% 延迟违约",
    cloudEn: "Live HTTPS TCP/TLS probes to commercial OpenAI/Anthropic/Google gateways cause catastrophic delayed CBF failure in 10,000-trial MC.",
    cloudZh: "针对商业云端网关的真实 HTTPS 往返时延探测在 10,000 次 CBF 蒙特卡洛仿真中导致 99.99–100% 安全违约。",
    projBadgeEn: "0.00% BREACH · 0 COLLISIONS",
    projBadgeZh: "0.00% 违约 · 零碰撞",
    projEn: "Deterministic local 3D CBF + noisy-sensor RLS delivers 24/24 (100%) safe reach and 5,553 active zero-contact hazard interventions.",
    projZh: "确定性本地 3D CBF 与含噪在线辨识实现 24/24 零碰撞到达，及动态入侵障碍 5,553 次零接触主动防护。"
  },
  {
    dimEn: "Hardware & Inference Economics",
    dimZh: "硬件门槛与推理 TCO 成本",
    cloudBadgeEn: "HIGH OPEX / CLUSTER LOCK-IN",
    cloudBadgeZh: "高昂集群 / 持续按量计费",
    cloudEn: "Static monoliths demand 27–170+ GiB server GPUs or perpetual per-token cloud billing that scales linearly with agent loops.",
    cloudZh: "静态巨型单体需 27–170+ GiB 机房级算力或持续高昂的 Token 账单，长程自主循环成本失控。",
    projBadgeEn: "SINGLE 11 GiB GPU · $0 API",
    projBadgeZh: "单张 11 GiB 显卡 · 零 API 费",
    projEn: "Dynamically pages 41.474B specialist capacity (and ~108B in Atlas v3) inside a single consumer RTX 4080 laptop GPU.",
    projZh: "在单张消费级 RTX 4080 笔记本 GPU 上动态分页运行 41.474B（Atlas v3 升级至 ~108B）专家能力，边际成本趋零。"
  },
  {
    dimEn: "Reliability & Hallucination Control",
    dimZh: "代码可靠性与幻觉防线",
    cloudBadgeEn: "PROBABILISTIC PRM SATURATION",
    cloudBadgeZh: "概率判别器误报饱和",
    cloudEn: "Single-family neural verifiers suffer correlated blind spots and q_FP = Θ(1/H) failure over long horizons.",
    cloudZh: "单一模型族神经验证器存在同源盲区与长视界误报饱和，易放行隐蔽回归缺陷。",
    projBadgeEn: "193/193 CLEAN · 91/91 PRUNED",
    projBadgeZh: "193/193 零误报 · 91/91 拦截",
    projEn: "Dual-filtered Condorcet consensus + isolated execution achieves 0% false positives across 5 audited runs including blind Cold OOD.",
    projZh: "异构 Condorcet 共识与双过滤沙箱在 5 轮独立审计（含冷盲 OOD）中始终保持 0% 误报。"
  },
  {
    dimEn: "Formal Verification & Auditability",
    dimZh: "数学可证明性与审计合规",
    cloudBadgeEn: "UNVERIFIED BLACK BOX",
    cloudBadgeZh: "不可证明黑盒",
    cloudEn: "No formal machine-checked guarantees on memory bounds, stability, or safety margins.",
    cloudZh: "缺乏针对显存上限、系统稳定性与安全裕度的机器可检数学证明。",
    projBadgeEn: "9 LEAN 4 MODULES · 0 sorryAx",
    projBadgeZh: "9 模块 Lean 4 · 0 sorryAx",
    projEn: "95+ #print axioms-audited theorems in pure Lean 4.36.0 Core + persisted JSON telemetry reproducible in one command.",
    projZh: "95+ 条纯 Lean 4.36.0 Core 机器验证定理与全量持久化 JSON 遥测，支持任意第三方一键复核。"
  }
];

/* Exact 4-Floor Minimum VRAM Bounds */
const VRAM_FLOORS = [
  {
    tagEn: "FLOOR 1 · OFFLINE STREAMING",
    tagZh: "下界 1 · 离线流式分页",
    range: "0.58–2.33 GiB",
    descEn: "Theoretical offline streaming bound without real-time latency constraints.",
    descZh: "无实时延迟约束下的理论离线分层流式显存下界。",
    featured: false
  },
  {
    tagEn: "FLOOR 2 · 1.58-BIT PAGED (REAL-TIME)",
    tagZh: "下界 2 · 1.58-bit 实时分页（目标区间）",
    range: "4.79–9.19 GiB",
    descEn: "Real-time ternary LART + chart paging envelope — squarely inside single 11 GiB consumer GPU.",
    descZh: "实时三值 LART + 动态图册分页区间——精准落入单张 11 GiB 消费级显卡物理显存内。",
    featured: true
  },
  {
    tagEn: "FLOOR 3 · 4-BIT NF4 PRACTICAL",
    tagZh: "下界 3 · 4-bit NF4 实用分页",
    range: "12.20–35.69 GiB",
    descEn: "Practical 4-bit NF4 envelope for 150B–500B catalog / 20B–60B active open-world AGI.",
    descZh: "面向 150B–500B 目录 / 20B–60B 激活参数开放世界 AGI 的 4-bit 实用边界。",
    featured: false
  },
  {
    tagEn: "FLOOR 4 · STATIC MONOLITH",
    tagZh: "下界 4 · 静态巨型单体",
    range: "27.24–170.41 GiB",
    descEn: "Unpaged monoliths suffer massive hardware inflation and open-world capacity impossibility.",
    descZh: "静态无分页单体面临极高硬件成本通胀与开放世界容量不可能性壁垒。",
    featured: false
  }
];

/* 9 Pure Lean 4.36.0 Core Modules */
const LEAN_MODULES = [
  { file: "GFORT.lean", path: "ontology/lean_proofs/GFORT.lean", suiteEn: "Vol I · Core", suiteZh: "核心本体", countEn: "41 theorems", countZh: "41 条定理", scopeEn: "Formal ontology quotient algebra, causal DAG invariants, & discrete Lyapunov stability", scopeZh: "形式本体商代数、因果 DAG 不变量与离散李雅普诺夫稳定性" },
  { file: "OW_GFORT.lean", path: "openworld/lean_proofs/OW_GFORT.lean", suiteEn: "Vol II · Open-World", suiteZh: "开放世界", countEn: "20 theorems", countZh: "20 条定理", scopeEn: "Open-world compositional transfer, epistemic state updates, & recursive Theory of Mind", scopeZh: "开放世界组合迁移、认知状态更新与递归心智理论" },
  { file: "OW_CAPACITY_BOUND.lean", path: "openworld/lean_proofs/OW_CAPACITY_BOUND.lean", suiteEn: "Vol II · Capacity", suiteZh: "容量下界", countEn: "5 theorems", countZh: "5 条定理", scopeEn: "Information-theoretic pigeonhole capacity floors & static monolith impossibility", scopeZh: "信息论鸽巢容量下界与静态单体开放世界不可能性" },
  { file: "MIN_VRAM_AGI_THEOREM.lean", path: "openworld/lean_proofs/MIN_VRAM_AGI_THEOREM.lean", suiteEn: "Vol II · Hardware", suiteZh: "显存下界", countEn: "8 theorems", countZh: "8 条定理", scopeEn: "Exact 4-floor minimum GPU VRAM bounds (0.58 GiB streaming to 170.41 GiB static monolith)", scopeZh: "四层精确最小 GPU 显存下界（0.58 GiB 至 170.41 GiB）" },
  { file: "GRAND_AGI_THEOREM.lean", path: "tier3_agi/lean_proofs/GRAND_AGI_THEOREM.lean", suiteEn: "Vol III · Kernel", suiteZh: "系统内核", countEn: "21 theorems", countZh: "21 条定理", scopeEn: "Chart-local PCIe paging, ternary 1.58-bit encodeTrit5, exponential CBF, & epistemic signaling", scopeZh: "图册局部 PCIe 分页、1.58-bit 三值编码、离散指数 CBF 与认知信号" },
  { file: "CLOUD_LLM_OBSTRUCTIONS.lean", path: "emergence_limits_series/lean_proofs/CLOUD_LLM_OBSTRUCTIONS.lean", suiteEn: "Paper II · Cloud", suiteZh: "云端障碍", countEn: "Audited", countZh: "已全量审计", scopeEn: "Six structural obstructions (O1–O6) barring stateless cloud LLMs from open-world AGI", scopeZh: "阻碍无状态云端大模型抵达开放世界 AGI 的六重数学障碍（O1–O6）" },
  { file: "AGI_EXISTENCE_THEOREM.lean", path: "emergence_limits_series/lean_proofs/AGI_EXISTENCE_THEOREM.lean", suiteEn: "Paper III · Existence", suiteZh: "存在定理", countEn: "Audited", countZh: "已全量审计", scopeEn: "Seven AGI axioms, Structural Necessity Dichotomy (AE5), & Classical.choice-free constructive witness", scopeZh: "AGI 七公理、结构必然性二分法与零选择公理构造性存在见证" },
  { file: "ASI_DICHOTOMY_THEOREM.lean", path: "emergence_limits_series/lean_proofs/ASI_DICHOTOMY_THEOREM.lean", suiteEn: "Paper IV · ASI", suiteZh: "ASI 二分", countEn: "8 (16 decls)", countZh: "8 审计 / 16 声明", scopeEn: "Grand ASI Dichotomy: Type-I physical ASI existence vs. seven Type-II impossibility proofs", scopeZh: "宏大 ASI 二分定理：I 型有界物理 ASI 存在 vs 七条 II 型不可能定理" },
  { file: "EMERGENCE_DEEP_THEOREMS.lean", path: "emergence_limits_series/lean_proofs/EMERGENCE_DEEP_THEOREMS.lean", suiteEn: "Series · Deep", suiteZh: "深度定理", countEn: "8 (32 decls)", countZh: "8 审计 / 32 声明", scopeEn: "Arbitrary odd-K Condorcet amplification, Kolmogorov count, exact delayed CBF iff, & horizon gap", scopeZh: "任意奇数 K Condorcet 放大、定量柯氏不可压缩、延迟 CBF 充要边界" }
];

/* Benchmark Tabs */
const BENCHMARK_TABS = {
  selfVerif: {
    headersEn: ["Audit Scope / Milestone", "Hallucinated Checks Pruned", "Surviving Clean Checks", "Subtle-Mutant Recall", "Verified Outcome"],
    headersZh: ["审计范围 / 里程碑", "缺陷检查自动剪枝", "留存检查零误报", "隐蔽变异体召回率", "经审计实证结论"],
    rows: [
      {
        scopeEn: "Aggregated 5-Run Audit (F + G + H + Cold OOD I + J)",
        scopeZh: "五轮独立实验汇总审计（F + G + H + 冷盲 OOD I + J）",
        prunedEn: "91 / 91 (100.0%)", prunedZh: "91 / 91 (100.0% 剪枝)",
        cleanEn: "193 / 193 (0% FP)", cleanZh: "193 / 193 (0% 误报)",
        recallEn: "Zero-FP Gate", recallZh: "零误报安全门控",
        noteEn: "Cross-chart Condorcet consensus + arity-deduplicated stub filter inside isolated python -I sandboxes.",
        noteZh: "跨图册 Condorcet 共识 + 去重非常数桩过滤，全程运行于隔离 python -I 沙箱（零人工测试）。"
      },
      {
        scopeEn: "Milestone H · Iterative Wake-Sleep Self-Hardening",
        scopeZh: "里程碑 H · 迭代唤醒-睡眠自加固",
        prunedEn: "100% pruned", prunedZh: "100% 剪枝",
        cleanEn: "0% FP", cleanZh: "0% 误报",
        recallEn: "8 / 8 (100.0%)", recallZh: "8 / 8 (100.0%)",
        noteEn: "Intercepted 4/4 live regressions autonomously; lifted closed-loop verified pass rate from 1/6 to 5/6.",
        noteZh: "自主拦截 4/4 线上回归缺陷；闭环验证通过率由 1/6 跃升至 5/6。"
      },
      {
        scopeEn: "Milestone I · SHA-256 Frozen Cold Blind OOD (8 Unseen Domains)",
        scopeZh: "里程碑 I · SHA-256 零字节冻结冷盲 OOD（8 新领域）",
        prunedEn: "22 / 22 (100.0%)", prunedZh: "22 / 22 (100.0% 剪枝)",
        cleanEn: "32 / 32 (0% FP)", cleanZh: "32 / 32 (0% 误报)",
        recallEn: "3 / 8 (37.5%)", recallZh: "3 / 8 (37.5%)",
        noteEn: "Zero-byte-drift Milestone H rubric transferred blind to EVOLUTION_OOD_M_I; 4/4 organic gains preserved.",
        noteZh: "冻结准则零漂移迁移至全新冷盲基准；4/4 真实正向增益保留，零误回滚。"
      },
      {
        scopeEn: "Milestone J · K=5 Self-Consistent Condorcet Jury (Cold OOD)",
        scopeZh: "里程碑 J · K=5 自洽 Condorcet 陪审团（冷盲 OOD）",
        prunedEn: "100% pruned", prunedZh: "100% 剪枝",
        cleanEn: "0% FP (8/8 cover)", cleanZh: "0% 误报（8/8 全覆盖）",
        recallEn: "5 / 8 (62.5%, +25 pp)", recallZh: "5 / 8 (62.5%, +25 pp)",
        noteEn: "Lifted clean coverage 7/8 → 8/8, sound retention 45.7% → 73.2%, preserving 7/7 live gains (0 false rollbacks).",
        noteZh: "纯净覆盖率 7/8 → 8/8，有效检查留存率 45.7% → 73.2%，完整保留 7/7 正向跃迁（零误回滚）。"
      }
    ]
  },
  scaling: {
    headersEn: ["Capability Domain", "Progression / Ablation", "Audited Peak Result", "Underlying Mechanism"],
    headersZh: ["核心能力评测维度", "演进 / 对照消融", "审计峰值战绩", "底层工程机制"],
    rows: [
      {
        scopeEn: "16-Story Natural-Language Deep Theory of Mind",
        scopeZh: "16 故事自然语言深度心智理论（Deep-ToM）",
        prog: "12 → 13 → 14 → 16 / 16",
        peakEn: "16 / 16 (100.0%)", peakZh: "16 / 16 (100.0%)",
        mechEn: "4-point local scaling law across paged 41.474B specialist atlas inside ≤ 10.29 GiB peak reserved VRAM.",
        mechZh: "在 ≤ 10.29 GiB 峰值显存内跨 41.474B 分页专家图册实测 4 点本地缩放律。"
      },
      {
        scopeEn: "Hard-8 Zero-Pseudocode Algorithmic Synthesis",
        scopeZh: "Hard-8 零伪代码高难算法代码综合",
        prog: "0 → 4 → 5 → 7 / 8",
        peakEn: "8 / 8 Live Failover Union", peakZh: "8 / 8 实时故障转移并集",
        mechEn: "Milestone E2 single-session runtime cross-chart failover union verified inside isolated python -I sandbox.",
        mechZh: "里程碑 E2 单会话跨图册故障转移并集，经隔离 python -I 沙箱实测执行通过。"
      },
      {
        scopeEn: "Bidirectional Zero-Import Lean 4.36.0 Core Proving",
        scopeZh: "双向互补零导入 Lean 4.36.0 定理证明",
        prog: "Prover-7B 6/8 vs Qwen3-14B 4/8 → 7/8",
        peakEn: "7 / 8 (0 sorryAx)", peakZh: "7 / 8（0 sorryAx）",
        mechEn: "6.91B Prover beats 14.77B by +25 pp zero-curriculum; Qwen3-14B self-bootstraps SQLite L3 vault to prove chart_saves_pcie.",
        mechZh: "6.91B 证明专家零课程领先 14.77B 模型 +25 pp；Qwen3-14B 自举 SQLite L3 引理库攻克 chart_saves_pcie。"
      },
      {
        scopeEn: "Zero-Template Evolutionary Physics + Active Galileo QBC",
        scopeZh: "零模板演化物理发现 + 主动伽利略 QBC 实验设计",
        prog: "1/4 LLM-only → 4/4 Orig-4",
        peakEn: "6 / 7 OOD (R² ≥ 0.985)", peakZh: "6 / 7 OOD（R² ≥ 0.985）",
        mechEn: "Strictly in-box Query-by-Committee breaks structural degeneracy on tanh_saturation vs. sample-matched uniform random control.",
        mechZh: "严格盒内主动查询委员会在 tanh_saturation 上打破结构简并，显著胜出等样本均匀随机对照。"
      }
    ]
  },
  walls: {
    headersEn: ["Transparent R&D Frontier Wall", "Tested Configuration", "Audited Telemetry", "2026 Atlas v3 Engineering Plan"],
    headersZh: ["诚实披露的研发前沿边界", "实测版本与配置", "审计失败遥测", "2026 Atlas v3 破墙工程方案"],
    rows: [
      {
        scopeEn: "Nonlinear Pure Lean 4.36.0 Core Algebra (two_ab_le_sq_sum, nat_sq_ge_self, int_sub_sq_nonneg_expand)",
        scopeZh: "零导入纯 Lean 4.36.0 非线性代数墙（two_ab_le_sq_sum 等三条目标）",
        testedEn: "Milestones K2 & K+ (Qwen3-14B / Prover-7B)",
        testedZh: "里程碑 K2 与 K+（Qwen3-14B / Prover-7B）",
        telEn: "K2: 2/5 proved (0/3 nonlinear) · K+ 14B: 0/5",
        telZh: "K2 通过 2/5（非线性 0/3）· K+ 14B 0/5",
        remEn: "Deploying Qwen4-35B-A3B (Chart 7) + Princeton Goedel-Prover-V2-8B native compiler-feedback RL in Milestones L & M2.",
        remZh: "在里程碑 L 与 M2 接入 Qwen4-35B-A3B（图册 7）与 Princeton Goedel-Prover-V2-8B 原生报错自纠错 RL 专家。"
      },
      {
        scopeEn: "1-Shot LLM Depth-4 Symbolic Physics Composition",
        scopeZh: "单次 LLM 深度 4 复合符号物理公式发现",
        testedEn: "Milestone K3 (Qwen3-14B vs Pure GP)",
        testedZh: "里程碑 K3（Qwen3-14B 对照纯遗传编程）",
        telEn: "0 / 3 LLM wins over Pure GP (1/3)",
        telZh: "LLM 0/3 胜出（纯 GP 1/3）",
        remEn: "Unified MDL residual neuro-symbolic GP pipeline powered by Qwen4-35B-A3B in Milestone L4.",
        remZh: "在里程碑 L4 部署基于 Qwen4-35B-A3B 的统一 MDL 残差神经-符号遗传编程引擎。"
      },
      {
        scopeEn: "3B Single-Family VLM Stereo Collision Collapse",
        scopeZh: "3B 小尺寸视觉模型立体碰撞保守坍缩",
        testedEn: "Milestone K1 (Qwen2.5-VL-3B)",
        testedZh: "里程碑 K1（Qwen2.5-VL-3B）",
        telEn: "4 / 8 accuracy (constant NO_SAFE collapse)",
        telZh: "准确率 4/8（恒定输出 NO_SAFE 坍缩）",
        remEn: "Solved via Pure-Pixel Dual-View (XY+XZ) AND-Gate (10/10) now, and upgraded to Gemma-4-E4B + Qwen3.5-9B in Atlas v3.",
        remZh: "现已由纯像素双视（XY+XZ）与门以 10/10 完美替代，并将在 Atlas v3 升级至 Gemma-4-E4B 与 Qwen3.5-9B。"
      }
    ]
  }
};

/* Embodied 3D MuJoCo Data */
const EMBODIED_DATA = [
  {
    trackEn: "K1 · 3D Rigid-Body Control (24 Unseen Layouts, 6.25× Drift, Noisy Sensors)",
    trackZh: "K1 · 3D 刚体控制（24 未见布局 · 6.25× 漂移 · 含噪传感器）",
    baseEn: "Frozen: 4/24 (8 coll.) · PID+RRT w/o RLS: 13/24 (11 drift coll.)",
    baseZh: "冻结基线 4/24（8 碰撞）· 无 RLS 13/24（11 漂移碰撞）",
    gfortEn: "24 / 24 (100.0%) · 0 Collisions",
    gfortZh: "24 / 24 (100.0%) · 0 碰撞",
    detailEn: "min_h = +0.0573 m; noisy-sensor RLS estimated mg = 6.249 vs. 6.250 physical truth.",
    detailZh: "安全裕度 min_h = +0.0573 m；含噪 RLS 在线辨识 mg = 6.249（物理真值 6.250）。"
  },
  {
    trackEn: "K1 · Dual-View Pure-Pixel Stereo RGB Safety Gate (10 Decoy Scenes)",
    trackZh: "K1 · 双视角纯像素立体 RGB 安全门控（10 视差诱饵场景）",
    baseEn: "Top-XY: 8/10 · Front-XZ: 8/10 · Qwen2.5-VL-3B: 4/8",
    baseZh: "单顶视 XY 8/10 · 单前视 XZ 8/10 · Qwen2.5-VL-3B 4/8",
    gfortEn: "10 / 10 (100.0%) Stereo AND-Gate",
    gfortZh: "10 / 10 (100.0%) 双视与门全准",
    detailEn: "Eliminates symmetric Z-parallax and Y-parallax collision decoys directly from raw rendered PNGs.",
    detailZh: "直接基于原生渲染 RGB 图像消除对称 Z 轴与 Y 轴视差诱饵，零漏报误报。"
  },
  {
    trackEn: "K+ · Dynamic Intruding Obstacle Active 3D CBF (12 Episodes)",
    trackZh: "K+ · 动态入侵障碍物主动 3D CBF 防护（12 幕次）",
    baseEn: "No-CBF Ablation: 0/12 safe reach · 12 collisions (6,117 contact steps)",
    baseZh: "无 CBF 对照：0/12 安全到达 · 12 碰撞（6,117 物理接触步）",
    gfortEn: "11 / 12 Safe Reach · 0 Collisions",
    gfortZh: "11 / 12 安全到达 · 0 碰撞",
    detailEn: "0 physical hazard contact steps across 5,553 active 3D CBF interventions (min_h = +0.00095 m).",
    detailZh: "经 5,553 次主动 3D CBF 实时干预达成 0 危险接触步（min_h = +0.00095 m）。"
  },
  {
    trackEn: "K++ · Closed-Loop Pure-RGB 3D Pick-and-Place (Zero GT Coords)",
    trackZh: "K++ · 闭环纯 RGB 3D 抓取放置（控制器零真值坐标）",
    baseEn: "Zero ground-truth object or target coordinates supplied to controller",
    baseZh: "物体与目标坐标完全由纯 RGB 针孔相机实时估计，零真值泄漏",
    gfortEn: "12 / 12 (100.0%) · 6/6 Nominal + 6/6 5× Drift",
    gfortZh: "12 / 12 (100.0%) · 6/6 标称 + 6/6 5× 漂移",
    detailEn: "1.56 mm mean cube RGB loc error, 0.50 mm target loc error, 2.81 mm placement error, 12/12 RGB verification.",
    detailZh: "方块定位误差 1.56 mm，目标区 0.50 mm，落位误差 2.81 mm，释放后 RGB 验真 12/12 一致。"
  }
];

/* Whitepapers & Monograph */
const PUBLICATIONS_DATA = [
  {
    featured: true,
    badgeEn: "FLAGSHIP MONOGRAPH · 7 CHAPTERS",
    badgeZh: "旗舰总专著 · 七章完整体系",
    title: "The Limits of Emergence: Information-Theoretic, Formal, and Physical Boundaries of Open-World AGI & ASI",
    descEn: "Unified treatise combining capacity percolation laws, six cloud LLM structural obstructions, constructive AGI existence, the Grand ASI Dichotomy, and audited RTX 4080 empirical anchoring.",
    descZh: "系统统一容量渗流定律、云端大模型六大结构性障碍、构造性 AGI 存在定理、宏大 ASI 二分法与单卡 RTX 4080 全量实证锚定的旗舰技术专著。",
    pdf: `${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.pdf`,
    tex: `${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.tex`
  },
  {
    featured: false,
    badgeEn: "SYSTEMS ARCHITECTURE · 12 PP",
    badgeZh: "核心系统白皮书 · 12 页",
    title: "G-FORT-Σ: Dynamically Paged 41.47B Local-PC Proto-AGI Kernel Under 11 GiB VRAM",
    descEn: "Complete architecture specification of the 6-chart orchestrator, deterministic CUDA eviction, scaling laws, Active Galileo QBC, and dual-filtered verification.",
    descZh: "详述 6 图册动态调度器、确定性 CUDA 驱逐机制、本地缩放定律与双过滤自主验证架构。",
    pdf: `${REPO_BLOB}/tier3_live/paper/GFORT_Sigma_Local_PC_AGI_Kernel_Paper.pdf`
  },
  {
    featured: false,
    badgeEn: "PAPER I · SCALING & PERCOLATION",
    badgeZh: "白皮书 I · 涌现相变与窗口",
    title: "Emergence Regimes and the AGI Birth Window (0.5B–671B Fits)",
    descEn: "Compositional Horizon Percolation and empirical Gompertz fits across Qwen2.5, Llama 3.1, and DeepSeek-R1/V3 pinning open-world AGI to 150B–500B catalog / 20B–60B active.",
    descZh: "基于 0.5B–671B 公开权重缩放拟合，将人类级开放世界 AGI 锚定在 150B–500B 目录 / 20B–60B 激活区间。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper1_Emergence_Regimes_and_AGI_Birth_Window.pdf`
  },
  {
    featured: false,
    badgeEn: "PAPER II · CLOUD OBSTRUCTIONS",
    badgeZh: "白皮书 II · 云端结构性障碍",
    title: "Why Cloud LLMs Cannot Reach Open-World AGI (O1–O6)",
    descEn: "Six formal obstructions plus live HTTPS latency probes to commercial gateways and 10,000-trial embodied CBF Monte Carlo (99.99–100% cloud breach vs. 0% local).",
    descZh: "六重数学障碍证明叠加商业网关真实 HTTPS 延迟实测与万次安全控制蒙特卡洛对比。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.pdf`
  },
  {
    featured: false,
    badgeEn: "PAPER III · AGI EXISTENCE",
    badgeZh: "白皮书 III · AGI 存在定理",
    title: "The AGI Existence Theorem: Axioms & Constructive Witness",
    descEn: "Seven AGI axioms, Structural Necessity Dichotomy (AE5), and Classical.choice-free Regime-IV finite-VRAM witness in pure Lean 4 (>30 orders below Bekenstein–Bremermann).",
    descZh: "AGI 七公理体系、结构必然性二分法（AE5）与纯 Lean 4 零选择公理 Regime-IV 有限显存构造性存在见证。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper3_AGI_Existence_Theorem.pdf`
  },
  {
    featured: false,
    badgeEn: "PAPER IV · ASI DICHOTOMY",
    badgeZh: "白皮书 IV · ASI 二分定理",
    title: "ASI Existence and Impossibility Theorems (Type-I vs. Type-II)",
    descEn: "Proves Type-I bounded physical ASI constructively exists while proving Type-II omniscient/singularity ASI impossible across seven mathematical and physical laws (ASI-I1–I7).",
    descZh: "证明 I 型有界物理 ASI 存在性，并依托七条数学与物理定律严格证伪 II 型全知/奇点爆炸式 ASI。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper4_ASI_Existence_and_Impossibility_Theorems.pdf`
  },
  {
    featured: false,
    badgeEn: "PAPER V · EMPIRICAL AUDIT",
    badgeZh: "白皮书 V · 单卡实证锚定",
    title: "G-FORT-Σ Empirical Anchoring: Milestones A–K & Falsification Gates",
    descEn: "Full statistical audit with exact Clopper–Pearson 95% confidence intervals, Fisher tests, and SHA-256 frozen Cold Blind OOD generalization.",
    descZh: "附精确 Clopper–Pearson 95% 置信区间、Fisher 检验与 SHA-256 冻结冷盲 OOD 泛化的端到端审计报告。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper5_GFORT_Sigma_Empirical_Anchoring.pdf`
  }
];

/* Curated Programmatic Figures */
const FIGURES_DATA = [
  {
    src: "assets/fig_p1_emergence_curves.png",
    tagEn: "SCALING PHASE TRANSITION",
    tagZh: "缩放相变曲线",
    titleEn: "Compositional Horizon Percolation & AGI Birth Window",
    titleZh: "组合视界渗流与开放世界 AGI 窗口",
    capEn: "Gompertz percolation across 0.5B–671B open-weight models confirming 47.9×–95.9× verification compression.",
    capZh: "覆盖 0.5B–671B 公开权重模型的 Gompertz 渗流拟合，实证 47.9×–95.9× 验证压缩效应。"
  },
  {
    src: "assets/fig_p2_cloud_llm_obstructions.png",
    tagEn: "CLOUD VS LOCAL SAFETY",
    tagZh: "云端 vs 本地安全压测",
    titleEn: "Live HTTPS Gateway Latency & 10,000-Trial CBF Breach",
    titleZh: "商业网关 HTTPS 时延与万次 CBF 违约对比",
    capEn: "Commercial cloud gateways suffer 99.99–100% embodied CBF safety failure vs. 0.00% local deterministic control.",
    capZh: "商业云端网关在万次具身安全仿真中违约率高达 99.99–100%，本地内核为 0.00%。"
  },
  {
    src: "assets/fig_p5_6chart_scaling.png",
    tagEn: "SINGLE-GPU 41.47B ATLAS",
    tagZh: "单卡 41.47B 动态分页",
    titleEn: "4-Point Local Scaling Laws Inside ≤ 11.0 GiB VRAM",
    titleZh: "≤ 11.0 GiB 显存内的本地缩放律",
    capEn: "16-story Deep-ToM scales 12 → 16/16 (100%) and Hard-8 coding scales 0 → 7/8 (8/8 live failover union).",
    capZh: "16 故事深度心智理论升至 16/16（100%），Hard-8 编程升至 7/8（8/8 实时故障转移并集）。"
  },
  {
    src: "assets/fig_t3_v2_milestone_h_5tier_ladder.png",
    tagEn: "AUTONOMOUS VERIFICATION",
    tagZh: "五阶自验证演化",
    titleEn: "5-Tier Self-Hardening Ladder at 0% False Positives",
    titleZh: "零误报五阶自主自加固阶梯",
    capEn: "Iterative Wake-Sleep verification achieves 8/8 (100%) subtle-mutant recall and 4/4 regression interception.",
    capZh: "迭代唤醒-睡眠自加固实现 8/8（100%）隐蔽变异体召回与 4/4 回归缺陷拦截。"
  },
  {
    src: "assets/fig_u3_milestone_i_cold_ood.png",
    tagEn: "COLD BLIND OOD AUDIT",
    tagZh: "冷盲 OOD 泛化审计",
    titleEn: "SHA-256 Frozen Generalization Across 8 Unseen Domains",
    titleZh: "SHA-256 冻结准则在 8 新领域的冷盲泛化",
    capEn: "0% false positives maintained on brand-new domains; Milestone J lifts mutant recall 37.5% → 62.5% (+25 pp).",
    capZh: "全新未知领域全程维持 0% 误报，Milestone J 将隐蔽变异体召回率提升至 62.5%（+25 pp）。"
  },
  {
    src: "assets/fig_p4_asi_dichotomy_frontiers.png",
    tagEn: "PHYSICAL ASI FRONTIERS",
    tagZh: "物理 ASI 边界定理",
    titleEn: "Grand ASI Dichotomy: Physical Existence vs. Impossibility",
    titleZh: "宏大 ASI 二分边界：物理可行域 vs 不可能墙",
    capEn: "Quantitative Kolmogorov, thermodynamic, causal-probe, and light-cone bounds separating engineering reality from myth.",
    capZh: "定量刻画柯氏复杂度、热力学、因果探针与光锥边界，严格区分工程可行域与奇点神话。"
  }
];

/* 2026 Atlas v3 (~108B) Commercial Roadmap */
const ROADMAP_STAGES = [
  {
    codeEn: "RELEASE 1 · MILESTONE L",
    codeZh: "第一阶段 · 里程碑 L",
    statusEn: "ACTIVE",
    statusZh: "推进中",
    active: true,
    titleEn: "Qwen4-35B-A3B Flagship Chart 7",
    titleZh: "Qwen4-35B-A3B 旗舰图册 7 换代",
    descEn: "Replacing Qwen3-14B with a ~57B total-param MoE+PLE native multimodal engine executing in ~7.0–9.5 GiB VRAM via llama.cpp mmap + partial DDR5 offload.",
    descZh: "以约 57B 总参（35B MoE + 20.5B PLE + 原生视觉）旗舰替代 Qwen3-14B，在 ~7.0–9.5 GiB 单卡显存内高速运行。",
    specs: [
      "chart_qwen4_35b_a3b (32.94 GB, UD-IQ4_XS)",
      "Targets: Cold OOD Jury · Lean 4 Nonlinear · MDL GP"
    ]
  },
  {
    codeEn: "RELEASE 2 · CROSS-LINEAGE",
    codeZh: "第二阶段 · 跨血统融合",
    statusEn: "NEXT",
    statusZh: "下一阶段",
    active: false,
    titleEn: "Alibaba × Google Dual-Flagship & Goedel-Prover",
    titleZh: "跨血统双旗舰陪审团与专精证明器",
    descEn: "Pairing Gemma-4-26B-A4B with Qwen4 to eliminate single-family jury correlation, plus Princeton's Goedel-Prover-V2-8B for compiler-error RL theorem proving.",
    descZh: "引入 Google Gemma-4-26B-A4B 消除同源陪审团盲区，接入 Goedel-Prover-V2-8B 实现 Lean 4 报错自纠错 RL 证明。",
    specs: [
      "chart_gemma4_26b_a4b (14.79 GB, 4B Active MoE)",
      "chart_goedel_prover_v2_8b (5.03 GB, Apache-2.0)"
    ]
  },
  {
    codeEn: "RELEASE 3 · REGIME III",
    codeZh: "第三阶段 · Regime III 平台",
    statusEn: "2026 TARGET",
    statusZh: "2026 目标",
    active: false,
    titleEn: "~108B Heterogeneous Atlas + Native 1.58-Bit",
    titleZh: "~108B 异构总图册 + 原生 1.58-bit 三值闭环",
    descEn: "Completing the 6-chart ~108B heterogeneous local platform inside ≤ 11.0 GiB VRAM with native omni perception and BitNet-b1.58-2B-4T validating Floor 2.",
    descZh: "完成总参数约 108B 的 6 图册异构本地平台（仍严守 ≤ 11.0 GiB 红线），接入原生全模态与 BitNet-b1.58-2B-4T。",
    specs: [
      "chart_gemma4_e4b_omni (5.97 GB) + Qwen3.5-9B (6.60 GB)",
      "chart_bitnet_158_2b (1.19 GB, Native 1.58-bit)"
    ]
  }
];

const BIBTEX_TEXT = `@misc{jiang2026gfortsigma,
  author       = {Jiang, Yuxuan},
  title        = {The Limits of Emergence and G-FORT-Sigma (ProjectT): A Formally Grounded, Dynamically Paged 41.47B Local-PC Proto-AGI Kernel Under an 11 GiB Consumer GPU Envelope},
  year         = {2026},
  month        = {dec},
  publisher    = {Zenodo / ProjectT Autonomous Systems Laboratory},
  doi          = {10.5281/zenodo.25253463},
  url          = {https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT}
}`;

const REPRO_COMMANDS = `# Clone ProjectT G-FORT-Sigma
git clone https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT.git
cd G-FORT-Sigma-ProjectT

# 1. Compiler-verify all pure Lean 4.36.0 Core modules (0 sorryAx)
pwsh -NoProfile -ExecutionPolicy Bypass -File emergence_limits_series\\lean_project\\verify_all_lean.ps1

# 2. Run Cold OOD benchmark oracles & SymPy Emergence Limits theorems (CPU, <5s)
.venv\\Scripts\\python.exe tier3_live\\ood_benchmark_m_i.py
.venv\\Scripts\\python.exe tier3_live\\paper\\verify_emergence_theorems.py

# 3. Execute live Milestone J Cold OOD Condorcet Verifier (Single RTX 4080 <= 11.0 GiB VRAM)
.venv\\Scripts\\python.exe -u tier3_live\\run_milestone_j_condorcet_jury_ood.py`;
