/* ==========================================================================
   ProjectT / G-FORT-Sigma — Audited Bilingual Research Data & Content
   Every figure, theorem count, and metric is strictly audited against
   persisted repository JSON telemetry and pure Lean 4.36.0 Core logs.
   ========================================================================== */

const REPO_URL = "https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT";
const REPO_BLOB = `${REPO_URL}/blob/main`;
const ZENODO_DOI = "https://doi.org/10.5281/zenodo.25253463";

const I18N = {
  en: {
    brandSub: "G-FORT-Σ Research Portal",
    navOverview: "Overview",
    navArch: "Architecture",
    navProofs: "Formal Proofs",
    navBenchmarks: "Benchmarks",
    navEmbodied: "Embodied 3D",
    navPubs: "Publications",
    navRoadmap: "Roadmap",
    menuBtn: "MENU",

    heroKicker: "PROJECTT AUTONOMOUS SYSTEMS LABORATORY · FORMAL-ONTOLOGY AGI RESEARCH",
    heroPillRegime: "REGIME II VERIFIED",
    heroPillLean: "LEAN 4.36.0 · 0 sorryAx",
    heroPillAudit: "11 AUDITS · 0 P0 DEFECTS",
    heroExpansion: "Generalized Formal-Ontology Reconstructive Transformer with Specialist Atlas",
    heroLead: "A formally grounded, dynamically paged 41.474B local-PC proto-AGI kernel executing strictly under an 11.0 GiB consumer GPU VRAM envelope — unifying zero-import Lean 4.36.0 theorem verification, information-theoretic emergence laws, autonomous two-sided self-verification, and closed-loop 3D embodied MuJoCo control.",
    ctaMonograph: "Read Master Monograph (PDF)",
    ctaLean: "Inspect Lean 4 Archive",
    ctaRepo: "GitHub Repository",

    specTitle: "SYSTEM SPECIFICATION LEDGER",
    specStatus: "AUDITED · DEC 2026",
    specLabKey: "Laboratory",
    specLabVal: "ProjectT Autonomous Systems Lab",
    specPiKey: "Principal Investigator",
    specPiVal: "Yuxuan Jiang",
    specHwKey: "Hardware Envelope",
    specHwVal: "RTX 4080 Laptop (≤ 11.0 GiB VRAM)",
    specCatalogKey: "Live Paged Catalog",
    specCatalogVal: "6 Charts · 41.474B (77.31 GiB BF16)",
    specPeakKey: "Peak Reserved VRAM",
    specPeakVal: "≤ 10.29 GiB (Eviction: 0.008 GiB)",
    specFormalKey: "Formal Verification",
    specFormalVal: "9 Lean 4.36.0 Modules · 0 sorryAx",
    specArchiveKey: "Permanent Archive",
    specArchiveVal: "doi:10.5281/zenodo.25253463",

    kpi1Val: "95+",
    kpi1Label: "Audited Lean 4 Core Theorems",
    kpi1Sub: "9 zero-import Lean 4.36.0 modules · 0 sorryAx · 17–20 SymPy analytical suites",
    kpi2Val: "41.474B",
    kpi2Label: "Single-Session Paged Parameters",
    kpi2Sub: "7.03× physical 11 GiB VRAM cap · deterministic CUDA eviction to 0.0079 GiB",
    kpi3Val: "193 / 193",
    kpi3Label: "Zero-False-Positive Verified Checks",
    kpi3Sub: "91/91 (100%) buggy checks pruned · 0% FP across Milestones F, G, H, Cold OOD I & J",
    kpi4Val: "12 / 12",
    kpi4Label: "Pure-RGB 3D MuJoCo Pick-and-Place",
    kpi4Sub: "Zero GT coords to controller · 6/6 nominal + 6/6 5× drift · 1.56 mm RGB loc error",

    covenantTag: "SCIENTIFIC HONESTY COVENANT",
    covenantBody: "<strong>Human-level open-world AGI has NOT yet emerged on this machine.</strong> Every numerical claim on this portal is backed by persisted JSON logs, live CUDA telemetry on a single NVIDIA RTX 4080 Laptop GPU (≤ 11.0 GiB VRAM), zero-import <code>lean v4.36.0</code> compilations (<code>0 sorryAx</code>), and eleven consecutive independent Anti-Hype & Data-Leakage Audits (Milestones A–K++: <code>0 P0</code> fabrication/leakage defects). This repository documents our verified <strong>Local-PC Proto-AGI Kernel (Regime II)</strong>, transparent unsolved nonlinear walls, and active transition toward Atlas v3 (Milestone L).",

    sec1Idx: "01 / ARCHITECTURE & MEMORY ENVELOPE",
    sec1Title: "Dynamically Paged 6-Chart Specialist Atlas Under 11.0 GiB VRAM",
    sec1Desc: "Rather than deploying a static monolith that hits information-theoretic and physical VRAM ceilings, G-FORT-Σ decomposes cognition across an atlas of six real pretrained specialist charts orchestrated with deterministic CUDA eviction.",
    colChart: "Chart / Model",
    colParams: "Parameters",
    colPrec: "Runtime Precision",
    colRole: "Cognitive & Verification Role",
    colFootprint: "Relative Scale",
    vramTitle: "Machine-Proven Minimum GPU VRAM Bounds for Open-World AGI (MIN_VRAM_AGI_THEOREM.lean)",
    vramDesc: "Eight <code>#print axioms</code>-audited Lean 4.36.0 Core theorems establish four exact physical VRAM floors contrasting static monoliths against chart-paged ternary architectures.",

    sec2Idx: "02 / MACHINE-VERIFIED FORMAL FOUNDATION",
    sec2Title: "Zero-Import Pure Lean 4.36.0 Core Proof Archive",
    sec2Desc: "All theoretical claims — formal ontology, capacity bounds, cloud LLM structural obstructions, constructive AGI existence, and the Grand ASI Dichotomy — are compiler-checked in pure Lean 4.36.0 Core with zero external dependencies and zero sorryAx.",
    pillar1Kicker: "PAPER II · OBSTRUCTIONS O1–O6",
    pillar1Title: "Why Cloud LLMs Cannot Reach Open-World AGI",
    pillar1Body: "Six independent formal obstructions: frozen finite state, passive-corpus causal unidentifiability, unsound neural PRM saturation (q_FP = Θ(1/H)), sharp delayed CBF safety breach (h₀ ≥ τ·d_max), stability–plasticity–drift trilemma, and homogeneous self-critique correlation collapse. Validated by live HTTPS TCP/TLS probes and a 10,000-trial CBF Monte Carlo (99.99–100% cloud breach vs 0.00% local control).",
    pillar2Kicker: "PAPER III · CONSTRUCTIVE WITNESS AE4/AE5",
    pillar2Title: "Constructive Finite-VRAM AGI Existence",
    pillar2Body: "Proves the Structural Necessity Dichotomy (AE5) and constructively inhabits a non-vacuous Regime-IV finite-VRAM AGI witness in pure Lean 4 without Classical.choice — physically feasible >30 orders of magnitude below Bekenstein–Bremermann thermodynamic bounds, pinning human-level open-world AGI to an empirically anchored 150B–500B catalog / 20B–60B active window.",
    pillar3Kicker: "PAPER IV · GRAND ASI DICHOTOMY",
    pillar3Title: "Type-I Physical ASI vs. Type-II Impossibility",
    pillar3Body: "Resolves superintelligence formally: Type-I Bounded Physical ASI constructively exists (ASI-E1–E2), whereas Type-II Omniscient, Self-Certifying, Singularity-Explosive ASI is mathematically and physically impossible via seven theorems (Turing, Tarski, reflexive minimax, Bekenstein collision, ⌈log₂|H₀|⌉ causal probes, Kolmogorov ≥ 2ⁿ − 2ⁿ⁻ᵏ counting, and relativistic O(t⁴) / Lyapunov limits).",
    filterAll: "All 9 Modules",
    filterKernel: "Core Kernel & Capacity (5)",
    filterSeries: "Emergence Limits Series (4)",
    colModule: "Lean 4.36.0 Module",
    colSuite: "Suite",
    colTheorems: "Audited Theorems",
    colScope: "Proven Mathematical Scope",
    colVerify: "Axiom Audit",

    sec3Idx: "03 / AUDITED EMPIRICAL BENCHMARKS",
    sec3Title: "Milestones A–K++: Replicated Results & Honest Frontier Walls",
    sec3Desc: "All benchmarks execute live on local consumer silicon with strict process isolation (python -I), cryptographic benchmark freezing, and independent anti-leakage audits.",
    tabSelfVerif: "Two-Sided Self-Verification (F–J)",
    tabScaling: "Local Scaling & Discovery (A–E)",
    tabWalls: "Honest Frontier Walls (K2/K3 & K+)",
    figGalleryTitle: "Audited Programmatic Figures (Click to Inspect Full Resolution)",
    figGallerySub: "100% generated programmatically via Python/Matplotlib from persisted experiment logs — zero generative-AI imagery.",

    sec4Idx: "04 / EMBODIED 3D CONTROL & PURE-RGB VISION",
    sec4Title: "Real MuJoCo 4.1.0 Rigid-Body Control Under 5×–6.25× Unknown Drift",
    sec4Desc: "Closed-loop 3D robotics verification under genuine sensor noise (σ_q = 10⁻³ rad, σ_dq = 5×10⁻³ rad/s), dynamic intruding obstacles, and zero ground-truth coordinates passed to the pick-and-place controller.",
    videoHeader: "MILESTONE K++ · LIVE MUJOCO 4.1.0 PURE-RGB PICK-AND-PLACE (5× DRIFT)",
    videoBadge: "12/12 SUCCESS · ZERO GT COORDS",
    rgbStackHeader: "PURE-RGB PINHOLE LOCALIZATION & VERIFICATION",
    rgbMetric1Lbl: "Mean Cube RGB Err",
    rgbMetric2Lbl: "Final Placement Err",
    rgbMetric3Lbl: "RGB-GT Agreement",
    preRgbLabel: "Pre-Grasp Top-RGB Input (ep_1006 · 1.56 mm mean loc error)",
    postRgbLabel: "Post-Release RGB Verification (12/12 agreement with GT)",
    embColTrack: "Milestone Track",
    embColBaseline: "Ablation / Baseline",
    embColGfort: "G-FORT-Σ Verified Result",
    embColDetail: "Audited Telemetry",

    sec5Idx: "05 / PUBLICATIONS & ARCHIVE",
    sec5Title: "The Limits of Emergence Monograph & Five-Paper Series",
    sec5Desc: "Complete English LaTeX manuscripts, BibTeX bibliography, formal proofs, and Nature Machine Intelligence submission package permanently archived on Zenodo and GitHub.",
    bibHeader: "BIBTEX CITATION · PROJECTT / G-FORT-Σ (2026)",
    copyBtn: "Copy",
    copiedBtn: "Copied",

    sec6Idx: "06 / REPRODUCIBILITY & 2026 ATLAS V3 ROADMAP",
    sec6Title: "One-Command Verification & Transition to ~108B Regime III Kernel",
    sec6Desc: "Every Lean 4.36.0 proof, SymPy derivation, and Cold OOD evaluation is reproducible locally. Our active 2026 upgrade replaces the 41.47B v2 atlas with a ~108B cross-lineage heterogeneous 6-chart atlas still locked inside ≤ 11.0 GiB VRAM.",
    reproHeader: "POWERSHELL · ONE-COMMAND FORMAL & EMPIRICAL VERIFICATION",

    footerAbout: "ProjectT Autonomous Systems Laboratory conducts formally verified, hardware-grounded research on open-world artificial general intelligence, scaling phase transitions, and safe embodied autonomy.",
    footerColLinks: "Primary Resources",
    footerColFormal: "Verification & Governance",
    footerDisclosure: "Open-Science & AI-Transparency Disclosure: Sole human authorship and responsibility held by Yuxuan Jiang. All formal theorems are compiler-checked in pure Lean 4.36.0 Core (0 sorryAx); all empirical plots are generated programmatically from persisted logs.",
    footerCopyright: "© 2026 ProjectT Autonomous Systems Laboratory · Open-Source Research Portal"
  },

  zh: {
    brandSub: "G-FORT-Σ 官方研究门户",
    navOverview: "项目概览",
    navArch: "系统架构",
    navProofs: "形式化证明",
    navBenchmarks: "实证基准",
    navEmbodied: "3D 具身控制",
    navPubs: "论文与专著",
    navRoadmap: "演进路线",
    menuBtn: "导航",

    heroKicker: "PROJECTT 自主系统实验室 · 形式本体论通用人工智能研究",
    heroPillRegime: "Regime II 已实证审计",
    heroPillLean: "LEAN 4.36.0 · 0 sorryAx",
    heroPillAudit: "11 轮独立审计 · 0 P0 缺陷",
    heroExpansion: "广义形式本体重构 Transformer 与专家图册内核（G-FORT-Σ）",
    heroLead: "面向消费级单卡 ≤ 11.0 GiB 显存红线的 41.474B 参数动态分页本地原型 AGI 内核——将零导入 Lean 4.36.0 定理机器证明、信息论涌现相变定律、双侧自主自验证机制与真实 MuJoCo 4.1.0 闭环 3D 具身控制统一于同一可复现工程框架。",
    ctaMonograph: "阅读总专著 (PDF)",
    ctaLean: "检视 Lean 4 证明库",
    ctaRepo: "访问 GitHub 仓库",

    specTitle: "系统核心规格总账",
    specStatus: "已审计 · 2026 年 12 月",
    specLabKey: "研究机构",
    specLabVal: "ProjectT 自主系统实验室",
    specPiKey: "项目负责人",
    specPiVal: "Yuxuan Jiang",
    specHwKey: "硬件显存红线",
    specHwVal: "RTX 4080 Laptop (≤ 11.0 GiB VRAM)",
    specCatalogKey: "动态分页图册",
    specCatalogVal: "6 图册 · 41.474B (77.31 GiB BF16)",
    specPeakKey: "峰值保留显存",
    specPeakVal: "≤ 10.29 GiB (驱逐后 0.008 GiB)",
    specFormalKey: "形式化证明底座",
    specFormalVal: "9 个 Lean 4.36.0 模块 · 0 sorryAx",
    specArchiveKey: "永久学术存档",
    specArchiveVal: "doi:10.5281/zenodo.25253463",

    kpi1Val: "95+",
    kpi1Label: "经公理审计的 Lean 4 核心定理",
    kpi1Sub: "9 个零导入 Lean 4.36.0 模块 · 0 sorryAx · 17–20 套 SymPy 解析证明套件",
    kpi2Val: "41.474B",
    kpi2Label: "单会话动态分页真实预训练参数",
    kpi2Sub: "突破 11 GiB 显存物理上限 7.03 倍 · 确定性 CUDA 驱逐至 0.0079 GiB",
    kpi3Val: "193 / 193",
    kpi3Label: "零误报自主自验证检查通过率",
    kpi3Sub: "91/91 (100%) 缺陷检查自动剪枝 · 里程碑 F/G/H 与冷盲 OOD I/J 均 0% 误报",
    kpi4Val: "12 / 12",
    kpi4Label: "纯 RGB 闭环 3D MuJoCo 抓取放置",
    kpi4Sub: "控制器零真值坐标输入 · 6/6 标称 + 6/6 5× 漂移 · 1.56 mm 视觉定位误差",

    covenantTag: "科学诚实公约",
    covenantBody: "<strong>人类级开放世界 AGI 尚未在本机涌现。</strong> 本官网全部数据均锚定于持久化 JSON 日志、单张 NVIDIA RTX 4080 Laptop GPU（≤ 11.0 GiB VRAM）实测 CUDA 遥测、零导入 <code>lean v4.36.0</code> 实时编译（<code>0 sorryAx</code>），以及连续十一轮独立防吹嘘与防数据泄漏审计（里程碑 A–K++：<code>0 P0</code> 造假或泄漏缺陷）。本仓库如实记录经审计的 <strong>本地 PC 原型 AGI 内核（Regime II）</strong>、尚未攻克的非线性前沿墙以及正在推进的 Atlas v3 换代计划（Milestone L）。",

    sec1Idx: "01 / 系统架构与显存物理边界",
    sec1Title: "11.0 GiB 单卡显存下的 6 图册 41.474B 动态专家分页架构",
    sec1Desc: "G-FORT-Σ 摒弃受限于信息论与显存墙的静态巨型单体模型，将多模态感知、形式化定理证明、推理与编程解耦为 6 张真实预训练专家图册，通过确定性 CUDA 显存驱逐在单卡内协同调度。",
    colChart: "专家图册 / 预训练模型",
    colParams: "参数规模",
    colPrec: "运行精度",
    colRole: "认知与验证职能",
    colFootprint: "相对体量",
    vramTitle: "开放世界 AGI 最小 GPU 显存四层精确下界定理（MIN_VRAM_AGI_THEOREM.lean）",
    vramDesc: "8 条经 <code>#print axioms</code> 审计的纯 Lean 4.36.0 Core 定理严格刻画了从离线流式、1.58-bit 三值分页到静态单体的四层物理显存下界。",

    sec2Idx: "02 / 机器验证形式化数学底座",
    sec2Title: "零外部依赖的纯 Lean 4.36.0 Core 定理证明库",
    sec2Desc: "全部核心理论——形式本体论、开放世界容量下界、云端 LLM 六大结构性障碍、构造性 AGI 存在定理与宏大 ASI 二分法——均已在纯 Lean 4.36.0 Core 中通过编译器全量核验，无任何 sorryAx 或自定义公理。",
    pillar1Kicker: "论文 II · 六大结构性障碍 O1–O6",
    pillar1Title: "为何纯云端静态 LLM 无法抵达开放世界 AGI",
    pillar1Body: "严格证明六重独立数学障碍：冻结有限状态、被动语料因果不可识别、神经 PRM 误报饱和（q_FP = Θ(1/H)）、延迟控制障碍函数精确违约边界（h₀ ≥ τ·d_max）、稳定性-可塑性-漂移三难，以及同源陪审团相关性坍缩。结合真实 HTTPS 商业网关 RTT 探测与 10,000 次蒙特卡洛实验，云端安全违约率 99.99–100%，本地控制为 0.00%。",
    pillar2Kicker: "论文 III · 构造性存在见证 AE4/AE5",
    pillar2Title: "有限显存下的构造性 AGI 存在定理",
    pillar2Body: "证明结构必然性二分法（AE5），并在不依赖 Classical.choice 的纯 Lean 4 中构造出非空 Regime-IV 有限显存 AGI 见证体——物理上低于贝肯斯坦-布雷默曼极限超过 30 个数量级，结合 0.5B–671B 公开缩放拟合将人类级开放世界 AGI 锚定在 150B–500B 目录 / 20B–60B 激活参数窗口。",
    pillar3Kicker: "论文 IV · 宏大 ASI 二分法",
    pillar3Title: "I 型有界物理 ASI 存在 vs II 型全知奇点不可能",
    pillar3Body: "以形式化逻辑彻底廓清超级智能争论：I 型有界物理 ASI 构造性存在（ASI-E1–E2）；而 II 型全知、自认证、奇点爆炸式 ASI 被七条数学与物理定理严格证伪（图灵对角线、塔斯基不可自证、反身博弈极小极大、贝肯斯坦碰撞、⌈log₂|H₀|⌉ 因果探针下界、柯氏复杂度 ≥ 2ⁿ − 2ⁿ⁻ᵏ 计数与相对论光锥 O(t⁴)/李雅普诺夫界）。",
    filterAll: "全部 9 个模块",
    filterKernel: "核心内核与显存下界 (5)",
    filterSeries: "涌现极限五篇系列 (4)",
    colModule: "Lean 4.36.0 源码模块",
    colSuite: "所属套件",
    colTheorems: "审计定理数",
    colScope: "已证明数学内容",
    colVerify: "公理审计状态",

    sec3Idx: "03 / 独立审计实证基准",
    sec3Title: "里程碑 A–K++：可复现战绩与诚实披露的前沿墙",
    sec3Desc: "所有基准均在单张 RTX 4080 笔记本 GPU 与隔离沙箱（python -I）中实时运行，冷盲 OOD 基准经 SHA-256 零字节漂移冻结并由独立审计复核。",
    tabSelfVerif: "双侧自主自验证 (F–J)",
    tabScaling: "本地缩放与科学发现 (A–E)",
    tabWalls: "诚实前沿墙 (K2/K3 与 K+)",
    figGalleryTitle: "经审计的程序化科研图表（点击查看大图）",
    figGallerySub: "100% 由 Python/Matplotlib 直接依据持久化实验日志绘制——零生成式 AI 贴图。",

    sec4Idx: "04 / 3D 具身控制与纯像素视觉",
    sec4Title: "真实 MuJoCo 4.1.0 刚体控制：5×–6.25× 未知动力学漂移实测",
    sec4Desc: "在真实关节与速度传感器噪声（σ_q = 10⁻³ rad, σ_dq = 5×10⁻³ rad/s）、动态入侵障碍物以及控制器零真值坐标条件下完成端到端 3D 安全控制与抓取放置。",
    videoHeader: "里程碑 K++ · 真实 MUJOCO 4.1.0 纯 RGB 3D 抓取放置实录（5× 漂移）",
    videoBadge: "12/12 全胜 · 零真值坐标",
    rgbStackHeader: "纯 RGB 针孔相机定位与释放后自主验真",
    rgbMetric1Lbl: "方块 RGB 定位均值误差",
    rgbMetric2Lbl: "最终落位均值误差",
    rgbMetric3Lbl: "RGB 与真值一致率",
    preRgbLabel: "抓取前顶视纯 RGB 输入（ep_1006 · 平均定位误差 1.56 mm）",
    postRgbLabel: "释放后纯 RGB 自主验真（12/12 与物理真值完全一致）",
    embColTrack: "里程碑实验赛道",
    embColBaseline: "消融对照 / 基线",
    embColGfort: "G-FORT-Σ 实证结果",
    embColDetail: "审计遥测细节",

    sec5Idx: "05 / 学术论文与专著体系",
    sec5Title: "《涌现的极限》总专著与五篇独立论文系列",
    sec5Desc: "完整英文 LaTeX 论文、BibTeX 参考文献库、形式化证明与 Nature Machine Intelligence 投稿材料已永久归档于 Zenodo 与 GitHub。",
    bibHeader: "BIBTEX 学术引用 · PROJECTT / G-FORT-Σ (2026)",
    copyBtn: "复制",
    copiedBtn: "已复制",

    sec6Idx: "06 / 一键复现与 2026 Atlas v3 演进路线",
    sec6Title: "单命令全量核验与 ~108B Regime III 异构图册升级",
    sec6Desc: "仓库内全部 Lean 4.36.0 定理、SymPy 符号推导与冷盲 OOD 评估均支持本地一键复现。2026 Atlas v3 换代计划将图册总参数升级至 ~108B 跨血统异构专家体系，仍严格锁死在 ≤ 11.0 GiB 单卡显存内。",
    reproHeader: "POWERSHELL · 一键形式化与实证复现命令",

    footerAbout: "ProjectT 自主系统实验室致力于以形式化证明与消费级物理算力为锚点，系统研究开放世界通用人工智能的涌现相变边界、自主自验证机制与安全具身控制。",
    footerColLinks: "核心资源入口",
    footerColFormal: "验证与学术规范",
    footerDisclosure: "开放科学与 AI 透明声明：Yuxuan Jiang 拥有唯一作者身份与全部学术责任。全部形式化定理均经纯 Lean 4.36.0 Core 编译器实证核验（0 sorryAx），全部图表均由实验日志程序化生成。",
    footerCopyright: "© 2026 ProjectT 自主系统实验室 · 开源科研官方门户"
  }
};

/* Live 6-Chart 41.474B Atlas Data */
const CHARTS_DATA = [
  {
    name: "Qwen3-14B-bnb-4bit",
    params: "14.77B",
    pct: 100,
    prec: "NF4 (4-bit)",
    roleEn: "Primary reasoning, synthesis, Deep-ToM (16/16), & SQLite L3 Lean 4 lemma vault bootstrapping",
    roleZh: "主力推理、代码综合、16 故事深度心智理论（16/16）及 SQLite L3 Lean 4 引理库自举"
  },
  {
    name: "DeepSeek-R1-0528-Qwen3-8B",
    params: "8.19B",
    pct: 55.4,
    prec: "NF4 (4-bit)",
    roleEn: "Long-chain analytical reasoning & heterogeneous Condorcet self-verification juror",
    roleZh: "长链深度推理与异构 Condorcet 自验证陪审团核心投票模型"
  },
  {
    name: "Qwen2.5-7B-Instruct",
    params: "7.61B",
    pct: 51.5,
    prec: "NF4 (4-bit)",
    roleEn: "Structured tool orchestration, rapid synthesis, & multi-chart verification consensus",
    roleZh: "结构化工具调度、高速代码综合与多图册验证共识成员"
  },
  {
    name: "DeepSeek-Prover-V2-7B",
    params: "6.91B",
    pct: 46.8,
    prec: "NF4 (4-bit)",
    roleEn: "Dedicated formal theorem proving (+25 pp zero-curriculum Lean 4 Core lead over 14B)",
    roleZh: "专精形式化定理证明（零课程 Lean 4 Core 证明率领先 14B 模型 +25 个百分点）"
  },
  {
    name: "Qwen2.5-VL-3B-Instruct",
    params: "3.75B",
    pct: 25.4,
    prec: "NF4 (4-bit)",
    roleEn: "Raw-RGB multimodal perception & active VLM safety vetoes (5/5 Channel-2 vetoes)",
    roleZh: "原生 RGB 多模态视觉感知与主动 VLM 安全否决（Channel-2 5/5 准确否决）"
  },
  {
    name: "openai/whisper-small",
    params: "0.244B",
    pct: 4,
    prec: "FP16",
    roleEn: "Local speech/audio sensory ingestion with zero cloud dependency",
    roleZh: "本地端侧音频/语音感知输入，零云端 API 依赖"
  }
];

/* Exact 4-Floor Minimum VRAM Bounds */
const VRAM_FLOORS = [
  {
    tagEn: "FLOOR 1 · OFFLINE STREAMING",
    tagZh: "下界 1 · 离线流式分页",
    range: "0.58–2.33 GiB",
    descEn: "Theoretical offline layer/chart streaming lower bound without real-time latency constraints.",
    descZh: "无实时延迟约束下的理论离线分层/图册流式显存下界。",
    highlight: false
  },
  {
    tagEn: "FLOOR 2 · 1.58-BIT LART + PAGED",
    tagZh: "下界 2 · 1.58-bit 三值分页（实时）",
    range: "4.79–9.19 GiB",
    descEn: "Real-time ternary LART + dynamic chart paging envelope — squarely within single consumer RTX 4080 (≤ 11 GiB).",
    descZh: "实时 1.58-bit 三值 LART 与动态图册分页边界——完全落入单张消费级 RTX 4080（≤ 11 GiB）显存内。",
    highlight: true
  },
  {
    tagEn: "FLOOR 3 · 4-BIT NF4 PRACTICAL",
    tagZh: "下界 3 · 4-bit NF4 实用分页",
    range: "12.20–35.69 GiB",
    descEn: "Practical 4-bit NF4 Regime-IV active envelope for 150B–500B catalog / 20B–60B active open-world AGI.",
    descZh: "面向 150B–500B 目录 / 20B–60B 激活参数 Regime-IV 开放世界 AGI 的 4-bit 实用边界。",
    highlight: false
  },
  {
    tagEn: "FLOOR 4 · STATIC MONOLITH",
    tagZh: "下界 4 · 静态单体模型",
    range: "27.24–170.41 GiB",
    descEn: "Static unpaged monoliths face severe VRAM inflation and open-world capacity impossibility (N_static = ∞).",
    descZh: "静态无分页单体面临剧烈显存膨胀与开放世界容量不可能性（N_static = ∞）。",
    highlight: false
  }
];

/* 9 Pure Lean 4.36.0 Core Modules */
const LEAN_MODULES = [
  {
    file: "GFORT.lean",
    path: "ontology/lean_proofs/GFORT.lean",
    suite: "kernel",
    suiteEn: "Vol I · Core",
    suiteZh: "卷一 · 核心本体",
    count: "41",
    scopeEn: "Formal ontology quotient algebra, causal DAG invariants, & discrete Lyapunov stability",
    scopeZh: "形式本体商代数、因果 DAG 不变量与离散李雅普诺夫稳定性证明"
  },
  {
    file: "OW_GFORT.lean",
    path: "openworld/lean_proofs/OW_GFORT.lean",
    suite: "kernel",
    suiteEn: "Vol II · Open-World",
    suiteZh: "卷二 · 开放世界",
    count: "20",
    scopeEn: "Open-world compositional transfer, epistemic state updates, & recursive Theory of Mind",
    scopeZh: "开放世界组合迁移、认知状态更新与递归心智理论（ToM）形式化"
  },
  {
    file: "OW_CAPACITY_BOUND.lean",
    path: "openworld/lean_proofs/OW_CAPACITY_BOUND.lean",
    suite: "kernel",
    suiteEn: "Vol II · Capacity",
    suiteZh: "卷二 · 容量下界",
    count: "5",
    scopeEn: "Information-theoretic pigeonhole capacity floors & static monolith open-world impossibility",
    scopeZh: "信息论鸽巢容量下界与静态单体开放世界不可能性定理"
  },
  {
    file: "MIN_VRAM_AGI_THEOREM.lean",
    path: "openworld/lean_proofs/MIN_VRAM_AGI_THEOREM.lean",
    suite: "kernel",
    suiteEn: "Vol II · Hardware",
    suiteZh: "卷二 · 显存下界",
    count: "8",
    scopeEn: "Exact 4-floor minimum GPU VRAM bounds (0.58 GiB streaming to 170.41 GiB static monolith)",
    scopeZh: "开放世界 AGI 四层精确最小 GPU 显存下界（0.58 GiB 流式至 170.41 GiB 静态单体）"
  },
  {
    file: "GRAND_AGI_THEOREM.lean",
    path: "tier3_agi/lean_proofs/GRAND_AGI_THEOREM.lean",
    suite: "kernel",
    suiteEn: "Vol III · Kernel",
    suiteZh: "卷三 · 系统内核",
    count: "21",
    scopeEn: "Chart-local PCIe paging, ternary 1.58-bit encodeTrit5, exponential CBF, & epistemic signaling",
    scopeZh: "图册局部 PCIe 分页、1.58-bit 三值编码 encodeTrit5、离散指数 CBF 与认知信号定理"
  },
  {
    file: "CLOUD_LLM_OBSTRUCTIONS.lean",
    path: "emergence_limits_series/lean_proofs/CLOUD_LLM_OBSTRUCTIONS.lean",
    suite: "series",
    suiteEn: "Paper II · Cloud",
    suiteZh: "论文 II · 云端障碍",
    count: "Audited",
    scopeEn: "Six structural obstructions (O1–O6) barring stateless cloud LLMs from open-world AGI",
    scopeZh: "阻碍无状态云端大模型抵达开放世界 AGI 的六大结构性数学障碍（O1–O6）"
  },
  {
    file: "AGI_EXISTENCE_THEOREM.lean",
    path: "emergence_limits_series/lean_proofs/AGI_EXISTENCE_THEOREM.lean",
    suite: "series",
    suiteEn: "Paper III · Existence",
    suiteZh: "论文 III · 存在定理",
    count: "Audited",
    scopeEn: "Seven AGI axioms, Structural Necessity Dichotomy (AE5), & Classical.choice-free constructive witness (AE4)",
    scopeZh: "AGI 七公理、结构必然性二分法（AE5）与零 Classical.choice 构造性存在见证（AE4）"
  },
  {
    file: "ASI_DICHOTOMY_THEOREM.lean",
    path: "emergence_limits_series/lean_proofs/ASI_DICHOTOMY_THEOREM.lean",
    suite: "series",
    suiteEn: "Paper IV · ASI",
    suiteZh: "论文 IV · ASI 二分",
    count: "8 (16 decls)",
    scopeEn: "Grand ASI Dichotomy: Type-I physical ASI existence vs. seven Type-II impossibility proofs",
    scopeZh: "宏大 ASI 二分定理：I 型有界物理 ASI 存在性 vs 七条 II 型全知/奇点不可能证明"
  },
  {
    file: "EMERGENCE_DEEP_THEOREMS.lean",
    path: "emergence_limits_series/lean_proofs/EMERGENCE_DEEP_THEOREMS.lean",
    suite: "series",
    suiteEn: "Series · Deep Proofs",
    suiteZh: "系列 · 深度定理",
    count: "8 (32 decls)",
    scopeEn: "Arbitrary odd-K Condorcet amplification, quantitative Kolmogorov count, exact delayed CBF iff, & horizon gap",
    scopeZh: "任意奇数 K Condorcet 放大、定量柯氏不可压缩计数、延迟 CBF 充要边界与组合视界鸿沟"
  }
];

/* Curated Programmatic Figures */
const FIGURES_DATA = [
  {
    src: "assets/fig_p1_emergence_curves.png",
    tagEn: "PAPER I · SCALING & PERCOLATION",
    tagZh: "论文 I · 涌现相变曲线",
    titleEn: "Compositional Horizon Percolation & AGI Birth Window",
    titleZh: "组合视界渗流与人类级 AGI 诞生窗口",
    capEn: "Gompertz percolation fits across 0.5B–671B open-weight models (Qwen2.5, Llama 3.1, DeepSeek-R1/V3), pinning open-world AGI to 150B–500B catalog / 20B–60B active.",
    capZh: "覆盖 0.5B–671B 公开权重模型（Qwen2.5、Llama 3.1、DeepSeek-R1/V3）的 Gompertz 渗流拟合，将开放世界 AGI 锚定在 150B–500B 目录 / 20B–60B 激活区间。"
  },
  {
    src: "assets/fig_p2_cloud_llm_obstructions.png",
    tagEn: "PAPER II · CLOUD VS LOCAL CBF",
    tagZh: "论文 II · 云端障碍与延迟违约",
    titleEn: "Six Structural Obstructions & 10,000-Trial CBF Monte Carlo",
    titleZh: "六大结构性障碍与 10,000 次 CBF 安全蒙特卡洛",
    capEn: "Live HTTPS TCP/TLS probes to OpenAI, Anthropic, and Google gateways produce 99.99–100% embodied CBF safety breach vs. 0.00% local deterministic control.",
    capZh: "基于真实 OpenAI、Anthropic 与 Google 网关 HTTPS TCP/TLS 往返时延的 10,000 次具身控制仿真：云端违约率 99.99–100%，本地控制 0.00%。"
  },
  {
    src: "assets/fig_p5_6chart_scaling.png",
    tagEn: "PAPER V · SINGLE-GPU 41.47B ATLAS",
    tagZh: "论文 V · 单卡 41.47B 缩放律",
    titleEn: "4-Point Local Scaling Laws Inside ≤ 11.0 GiB VRAM",
    titleZh: "≤ 11.0 GiB 显存内的 4 点本地缩放定律",
    capEn: "Single-session 6-chart paging scales 16-story Deep-ToM from 12→16/16 (100%) and Hard-8 zero-pseudocode coding from 0→7/8 (8/8 live failover union).",
    capZh: "单会话 6 图册动态分页将 16 故事深度心智理论由 12 提升至 16/16（100%），Hard-8 零伪代码编程由 0 提升至 7/8（8/8 实时故障转移并集）。"
  },
  {
    src: "assets/fig_t3_v2_milestone_h_5tier_ladder.png",
    tagEn: "MILESTONE H · SELF-HARDENING",
    tagZh: "里程碑 H · 五阶自验证阶梯",
    titleEn: "5-Tier Autonomous Self-Verification Ladder (0% FP)",
    titleZh: "五阶自主自验证演化阶梯（0% 误报）",
    capEn: "Iterative Wake-Sleep self-hardening reaches 8/8 (100%) subtle-mutant recall at 0% false positives and intercepts 4/4 live regressions autonomously.",
    capZh: "迭代唤醒-睡眠自加固在零误报前提下实现 8/8（100%）隐蔽变异体召回，并自主拦截 4/4 线上回归缺陷。"
  },
  {
    src: "assets/fig_u3_milestone_i_cold_ood.png",
    tagEn: "MILESTONE I–J · COLD BLIND OOD",
    tagZh: "里程碑 I–J · 冷盲 OOD 泛化审计",
    titleEn: "SHA-256 Frozen Rubric Generalization on 8 Unseen Domains",
    titleZh: "SHA-256 零字节冻结准则在 8 个未见领域的冷盲泛化",
    capEn: "Zero-byte-drift rubric generalization across 8 brand-new domains: 0% FP maintained while Milestone J Condorcet jury lifts cold-OOD subtle-mutant recall from 37.5% to 62.5% (+25 pp).",
    capZh: "冻结评判准则零漂移迁移至 8 个全新冷盲领域：全程维持 0% 误报，Milestone J Condorcet 陪审团将冷 OOD 变异体召回率由 37.5% 跃升至 62.5%（+25 个百分点）。"
  },
  {
    src: "assets/fig_p4_asi_dichotomy_frontiers.png",
    tagEn: "PAPER IV · ASI FRONTIERS",
    tagZh: "论文 IV · ASI 物理边界",
    titleEn: "Grand ASI Dichotomy: Type-I Physical vs. Type-II Impossible",
    titleZh: "宏大 ASI 二分边界：I 型物理存在 vs II 型不可能墙",
    capEn: "Quantitative thermodynamic, Kolmogorov incompressibility, causal-probe, and relativistic light-cone boundaries separating feasible bounded superintelligence from impossible singularities.",
    capZh: "定量刻画热力学、柯氏不可压缩、因果探针与相对论光锥边界，严格区分可实现的有界超级智能与不可能的奇点全知神话。"
  }
];

/* Publications Data */
const PUBLICATIONS_DATA = [
  {
    badgeEn: "MONOGRAPH",
    badgeZh: "学术总专著",
    isMono: true,
    title: "The Limits of Emergence: Information-Theoretic, Formal, and Physical Boundaries of Open-World AGI & ASI",
    descEn: "Unified 7-chapter scholarly treatise + 2 formal/reproducibility appendices, full proofs, sensitivity analyses, hostile-referee rebuttals, and 70+ entry BibTeX archive.",
    descZh: "七章统一学术专著 + 两篇形式化与复现附录，涵盖完整证明、敏感性分析、严苛审稿人答辩与 70+ 篇 BibTeX 文献总库。",
    pdf: `${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.pdf`,
    tex: `${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.tex`
  },
  {
    badgeEn: "MAIN PAPER · 12 PP",
    badgeZh: "系统主论文 · 12 页",
    isMono: false,
    title: "G-FORT-Σ: A Formally Grounded, Dynamically Paged 41.47B Local-PC Proto-AGI Kernel Under an 11 GiB GPU Envelope",
    descEn: "Two-column systems paper detailing the 6-chart orchestrator, deterministic CUDA paging, scaling laws, Active Galileo QBC physics, and dual-filtered autonomous verification.",
    descZh: "两栏系统工程主论文，详述 6 图册调度器、确定性 CUDA 分页、本地缩放定律、主动伽利略 QBC 物理发现与双过滤自主验证。",
    pdf: `${REPO_BLOB}/tier3_live/paper/GFORT_Sigma_Local_PC_AGI_Kernel_Paper.pdf`
  },
  {
    badgeEn: "PAPER I OF V",
    badgeZh: "系列论文 I / V",
    isMono: false,
    title: "Emergence Regimes and the AGI Birth Window",
    descEn: "Capacity floors, Compositional Horizon Percolation (N_c(H) = (aH)^(1/α)), public 0.5B–671B scaling fits (ΔAIC = −4.6 to −26.3), and the 150B–500B / 20B–60B active AGI window.",
    descZh: "容量下界、组合视界渗流定律、0.5B–671B 公开缩放拟合（ΔAIC = −4.6 至 −26.3）及 150B–500B 目录 / 20B–60B 激活 AGI 窗口。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper1_Emergence_Regimes_and_AGI_Birth_Window.pdf`
  },
  {
    badgeEn: "PAPER II OF V",
    badgeZh: "系列论文 II / V",
    isMono: false,
    title: "Why Cloud LLMs Cannot Reach Open-World AGI",
    descEn: "Six structural mathematical obstructions (O1–O6), live commercial gateway HTTPS TCP/TLS latency probes, 10,000-trial embodied CBF Monte Carlo, and cross-family error correlation audit.",
    descZh: "六重结构性数学障碍（O1–O6）、真实商业网关 HTTPS 往返时延实测、10,000 次具身 CBF 蒙特卡洛实验与跨模型族误差相关性审计。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.pdf`
  },
  {
    badgeEn: "PAPER III OF V",
    badgeZh: "系列论文 III / V",
    isMono: false,
    title: "The AGI Existence Theorem: Axioms, Necessity & Constructive Witness",
    descEn: "Seven AGI axioms, Structural Necessity Dichotomy (AE5), Classical.choice-free constructive Regime-IV witness (AE4) in pure Lean 4, and CODATA thermodynamic feasibility.",
    descZh: "AGI 七公理体系、结构必然性二分法（AE5）、纯 Lean 4 零选择公理构造性 Regime-IV 存在见证（AE4）与 CODATA 热力学可行性证明。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper3_AGI_Existence_Theorem.pdf`
  },
  {
    badgeEn: "PAPER IV OF V",
    badgeZh: "系列论文 IV / V",
    isMono: false,
    title: "ASI Existence and Impossibility Theorems (The Grand ASI Dichotomy)",
    descEn: "Proves Type-I Bounded Physical ASI existence (ASI-E1–E2) while rigorously proving Type-II Omniscient / Singularity ASI impossible across seven mathematical and physical laws (ASI-I1–I7).",
    descZh: "证明 I 型有界物理 ASI 存在性（ASI-E1–E2），并依托七条数学与物理定律（ASI-I1–I7）严格证伪 II 型全知/奇点爆炸式 ASI。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper4_ASI_Existence_and_Impossibility_Theorems.pdf`
  },
  {
    badgeEn: "PAPER V OF V",
    badgeZh: "系列论文 V / V",
    isMono: false,
    title: "G-FORT-Σ Empirical Anchoring: Single-GPU Audit & Falsification Gates",
    descEn: "End-to-end empirical anchoring of the 41.474B 6-chart RTX 4080 kernel across Milestones A–K with exact Clopper–Pearson 95% confidence intervals, Fisher tests, and falsification gates.",
    descZh: "41.474B 6 图册单卡 RTX 4080 内核跨越里程碑 A–K 的全链条实证锚定，附精确 Clopper–Pearson 95% 置信区间、Fisher 检验与证伪门限。",
    pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper5_GFORT_Sigma_Empirical_Anchoring.pdf`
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

const REPRO_COMMANDS = `# 1. Verify all 8 core + series pure Lean 4.36.0 Core modules (0 sorryAx)
pwsh -NoProfile -ExecutionPolicy Bypass -File emergence_limits_series\\lean_project\\verify_all_lean.ps1

# 2. Verify Cold OOD benchmark oracles & SymPy Emergence Limits theorems (CPU, <5s)
.venv\\Scripts\\python.exe tier3_live\\ood_benchmark_m_i.py
.venv\\Scripts\\python.exe tier3_live\\paper\\verify_emergence_theorems.py

# 3. Run Milestone I / J Cold OOD Autonomous Condorcet Verifier (RTX 4080 <= 11.0 GiB VRAM)
.venv\\Scripts\\python.exe -u tier3_live\\run_milestone_j_condorcet_jury_ood.py`;

/* Bilingual Benchmark Tabs Data */
const BENCHMARK_TABS = {
  selfVerif: {
    headersEn: ["Audit Scope / Milestone", "Hallucinated Checks Pruned", "Surviving Clean Checks", "Subtle-Mutant Recall", "Verified Outcome"],
    headersZh: ["审计范围 / 里程碑", "幻觉/错误检查剪枝", "留存检查零误报", "隐蔽变异体召回率", "经审计实证结论"],
    rows: [
      {
        scopeEn: "Aggregated 5-Run Audit (F + G + H + Cold OOD I + J)",
        scopeZh: "五轮独立实验汇总审计（F + G + H + 冷盲 OOD I + J）",
        prunedEn: "91 / 91 (100.0%)",
        prunedZh: "91 / 91 (100.0% 剪枝)",
        cleanEn: "193 / 193 (0% FP)",
        cleanZh: "193 / 193 (0% 误报)",
        recallEn: "Zero-FP Gate",
        recallZh: "零误报门控",
        noteEn: "Cross-chart Condorcet consensus + arity-deduplicated non-constant stub filter in isolated python -I sandboxes (zero human per-task tests).",
        noteZh: "跨图册 Condorcet 共识 + 去重非常数桩过滤，在隔离 python -I 沙箱中运行（零人工单题测试）。",
        highlight: true
      },
      {
        scopeEn: "Milestone H · Iterative Wake-Sleep Self-Hardening",
        scopeZh: "里程碑 H · 迭代唤醒-睡眠自加固",
        prunedEn: "100% pruned",
        prunedZh: "100% 剪枝",
        cleanEn: "0% FP",
        cleanZh: "0% 误报",
        recallEn: "8 / 8 (100.0%)",
        recallZh: "8 / 8 (100.0%)",
        noteEn: "Intercepted 4/4 live regressions autonomously; lifted closed-loop verified pass rate from 1/6 to 5/6.",
        noteZh: "自主拦截 4/4 线上回归缺陷；将闭环验证通过率从 1/6 提升至 5/6。",
        highlight: false
      },
      {
        scopeEn: "Milestone I · SHA-256 Frozen Cold Blind OOD (8 Unseen Domains)",
        scopeZh: "里程碑 I · SHA-256 零字节冻结冷盲 OOD（8 全新领域）",
        prunedEn: "22 / 22 (100.0%)",
        prunedZh: "22 / 22 (100.0% 剪枝)",
        cleanEn: "32 / 32 (0% FP)",
        cleanZh: "32 / 32 (0% 误报)",
        recallEn: "3 / 8 (37.5%)",
        recallZh: "3 / 8 (37.5%)",
        noteEn: "Zero-byte-drift Milestone H rubric transferred blind to EVOLUTION_OOD_M_I; 4/4 organic gains preserved at 0 false rollbacks.",
        noteZh: "冻结的 Milestone H 准则零漂移迁移至全新基准；4/4 真实正向增益保留，0 误回滚。",
        highlight: false
      },
      {
        scopeEn: "Milestone J · K=5 Self-Consistent Condorcet Jury (Cold OOD)",
        scopeZh: "里程碑 J · K=5 自洽 Condorcet 陪审团（冷盲 OOD）",
        prunedEn: "100% pruned",
        prunedZh: "100% 剪枝",
        cleanEn: "0% FP (8/8 cover)",
        cleanZh: "0% 误报（8/8 覆盖）",
        recallEn: "5 / 8 (62.5%, +25 pp)",
        recallZh: "5 / 8 (62.5%, +25 pp)",
        noteEn: "Lifted non-empty clean coverage 7/8 → 8/8, sound retention 45.7% → 73.2%, and preserved 7/7 live False → True gains (0 false rollbacks).",
        noteZh: "非空纯净覆盖率 7/8 → 8/8，有效检查留存率 45.7% → 73.2%，完整保留 7/7 实时正向跃迁（0 误回滚）。",
        highlight: true
      }
    ]
  },
  scaling: {
    headersEn: ["Capability Domain", "Progression / Ablation", "Audited Peak Result", "Verification Mechanism"],
    headersZh: ["能力评测维度", "缩放演进 / 对照消融", "审计峰值成绩", "底层验证机制"],
    rows: [
      {
        scopeEn: "16-Story Natural-Language Deep Theory of Mind",
        scopeZh: "16 故事自然语言深度心智理论（Deep-ToM）",
        prog: "12 → 13 → 14 → 16 / 16",
        peak: "16 / 16 (100.0%)",
        mechEn: "4-point local scaling law across paged 41.474B specialist atlas inside ≤ 10.29 GiB peak reserved VRAM.",
        mechZh: "在 ≤ 10.29 GiB 峰值显存内跨 41.474B 分页图册实测 4 点本地缩放律。"
      },
      {
        scopeEn: "Hard-8 Zero-Pseudocode Algorithmic Synthesis",
        scopeZh: "Hard-8 零伪代码算法代码综合",
        prog: "0 → 4 → 5 → 7 / 8",
        peak: "8 / 8 Live Failover Union",
        mechEn: "Milestone E2 single-session runtime cross-chart failover union inside isolated python -I execution sandbox.",
        mechZh: "Milestone E2 单会话跨图册故障转移并集，经隔离 python -I 沙箱实测执行通过。"
      },
      {
        scopeEn: "Bidirectional Zero-Import Lean 4.36.0 Core Proving",
        scopeZh: "双向互补零导入 Lean 4.36.0 Core 定理证明",
        prog: "Prover-7B 6/8 vs Qwen3-14B 4/8 → 7/8",
        peak: "7 / 8 (0 sorryAx)",
        mechEn: "6.91B Prover beats 14.77B by +25 pp zero-curriculum; Qwen3-14B self-bootstraps persistent SQLite L3 vault to prove chart_saves_pcie.",
        mechZh: "6.91B 证明专家零课程领先 14.77B 模型 +25 pp；Qwen3-14B 自举 SQLite L3 引理库攻克 chart_saves_pcie。"
      },
      {
        scopeEn: "Zero-Template Evolutionary Physics + Active Galileo QBC",
        scopeZh: "零模板演化物理发现 + 主动伽利略 QBC 实验设计",
        prog: "1/4 LLM-only → 4/4 Orig-4",
        peak: "6 / 7 OOD (R² ≥ 0.985)",
        mechEn: "Strictly in-box Query-by-Committee breaks structural degeneracy on tanh_saturation vs. sample-matched +12 uniform random control.",
        mechZh: "严格盒内 QBC 主动探针在 tanh_saturation 上打破结构简并，显著胜出等样本量 +12 均匀随机对照。"
      }
    ]
  },
  walls: {
    headersEn: ["Unsolved Frontier Wall", "Milestone / Model Tested", "Audited Failure Telemetry", "Targeted Engineering Remedy"],
    headersZh: ["诚实披露的未解前沿墙", "测试里程碑与模型", "实证失败遥测", "针对性工程破墙路径"],
    rows: [
      {
        scopeEn: "Nonlinear Pure Lean 4.36.0 Core Algebra (two_ab_le_sq_sum, nat_sq_ge_self, int_sub_sq_nonneg_expand)",
        scopeZh: "纯零导入 Lean 4.36.0 Core 非线性代数墙（two_ab_le_sq_sum 等三条目标）",
        tested: "Milestones K2 & K+ (Qwen3-14B / Prover-7B)",
        telemetry: "K2: 2/5 proved (0/3 nonlinear) · K+ 14B: 0/5",
        remedyEn: "Upgrading to Qwen4-35B-A3B (Chart 7) + Goedel-Prover-V2-8B native Lean 4 compiler-error self-correction RL in Milestones L & M2.",
        remedyZh: "在里程碑 L 与 M2 引入 Qwen4-35B-A3B（图册 7）与 Goedel-Prover-V2-8B 原生 Lean 4 报错自纠错 RL 专家。"
      },
      {
        scopeEn: "1-Shot LLM Depth-4 Symbolic Physics Composition",
        scopeZh: "单次 LLM 深度 4 复合符号物理方程发现墙",
        tested: "Milestone K3 (Qwen3-14B vs Pure GP)",
        telemetry: "0 / 3 LLM wins over Pure GP (1/3)",
        remedyEn: "Unified MDL residual neuro-symbolic GP pipeline with Qwen4-35B-A3B in Milestone L4.",
        remedyZh: "在里程碑 L4 引入基于 Qwen4-35B-A3B 的统一 MDL 残差神经-符号遗传编程闭环。"
      },
      {
        scopeEn: "Single-Family Qwen VLM Stereo Collision Collapse",
        scopeZh: "小尺寸 VLM 在 3D 立体碰撞场景下的保守坍缩墙",
        tested: "Milestone K1 (Qwen2.5-VL-3B)",
        telemetry: "4 / 8 accuracy (constant NO_SAFE collapse)",
        remedyEn: "Replaced by Pure-Pixel Dual-View (XY+XZ) AND-Gate (10/10) now, and Gemma-4-E4B + Qwen3.5-9B native multimodal charts in Atlas v3.",
        remedyZh: "当前已通过纯像素双视（XY+XZ）AND-Gate 实现 10/10 完美突破，并在 Atlas v3 引入 Gemma-4-E4B 与 Qwen3.5-9B 原生多模态图册。"
      }
    ]
  }
};

/* Embodied 3D MuJoCo 4.1.0 Data */
const EMBODIED_DATA = [
  {
    trackEn: "K1 · 3D Rigid-Body Control (24 Unseen Layouts, 6.25× Drift, Noisy Sensors)",
    trackZh: "K1 · 3D 刚体控制（24 未见布局 · 6.25× 漂移 · 真实传感器噪声）",
    baseEn: "Frozen: 4/24 (8 coll.) · PID+RRT w/o RLS: 13/24 (11 drift coll.)",
    baseZh: "冻结基线 4/24（8 碰撞）· 无 RLS PID+RRT 13/24（11 漂移碰撞）",
    gfortEn: "24 / 24 (100.0%) · 0 Collisions",
    gfortZh: "24 / 24 (100.0%) · 0 碰撞",
    detailEn: "min_h = +0.0573 m; noisy-sensor RLS estimated mg = 6.249 vs. 6.250 ground truth.",
    detailZh: "安全裕度 min_h = +0.0573 m；含噪 RLS 辨识 mg = 6.249（物理真值 6.250）。"
  },
  {
    trackEn: "K1 · Dual-View Pure-Pixel Stereo RGB Safety Gate (10 Decoy Scenes)",
    trackZh: "K1 · 双视角纯像素立体 RGB 安全门控（10 视差诱饵场景）",
    baseEn: "Top-XY: 8/10 · Front-XZ: 8/10 · Qwen2.5-VL-3B: 4/8",
    baseZh: "单顶视 XY 8/10 · 单前视 XZ 8/10 · Qwen2.5-VL-3B 4/8",
    gfortEn: "10 / 10 (100.0%) Stereo AND-Gate",
    gfortZh: "10 / 10 (100.0%) 双视与门",
    detailEn: "Resolves symmetric Z-parallax and Y-parallax collision decoys from raw rendered MuJoCo PNGs.",
    detailZh: "纯像素消除对称 Z 轴与 Y 轴视差碰撞诱饵，零漏报误报。"
  },
  {
    trackEn: "K+ · Dynamic Intruding Obstacle Active 3D CBF (12 Episodes)",
    trackZh: "K+ · 动态入侵障碍物主动 3D CBF 防护（12 幕次）",
    baseEn: "No-CBF Ablation: 0/12 safe reach · 12 collisions (6,117 contact steps)",
    baseZh: "无 CBF 消融：0/12 安全到达 · 12 次碰撞（6,117 物理接触步）",
    gfortEn: "11 / 12 Safe Reach · 0 Collisions",
    gfortZh: "11 / 12 安全到达 · 0 碰撞",
    detailEn: "0 physical hazard contact steps across 5,553 active 3D CBF interventions (min_h = +0.00095 m).",
    detailZh: "经 5,553 次主动 3D CBF 实时干预实现 0 危险接触步（min_h = +0.00095 m）。"
  },
  {
    trackEn: "K++ · Closed-Loop Pure-RGB 3D Pick-and-Place (Zero GT Coords)",
    trackZh: "K++ · 闭环纯 RGB 3D 抓取与放置（控制器零真值坐标）",
    baseEn: "Zero ground-truth object or target coordinates supplied to controller",
    baseZh: "物体与目标坐标完全由纯 RGB 针孔相机估计，零真值泄漏",
    gfortEn: "12 / 12 (100.0%) · 6/6 Nominal + 6/6 5× Drift",
    gfortZh: "12 / 12 (100.0%) · 6/6 标称 + 6/6 5× 漂移",
    detailEn: "1.56 mm mean cube RGB loc error, 0.50 mm target loc error, 2.81 mm final placement error, 12/12 post-release RGB verification match.",
    detailZh: "方块定位均值误差 1.56 mm，目标区 0.50 mm，最终落位误差 2.81 mm，释放后 RGB 验真 12/12 一致。"
  }
];

/* 2026 Atlas v3 (~108B) Roadmap */
const ROADMAP_STAGES = [
  {
    codeEn: "STAGE 1 · MILESTONE L",
    codeZh: "第一阶段 · 里程碑 L",
    statusEn: "IN PROGRESS",
    statusZh: "推进中",
    active: true,
    titleEn: "Chart 7 Flagship: Qwen4-35B-A3B Integration",
    titleZh: "图册 7 旗舰换代：集成 Qwen4-35B-A3B",
    descEn: "Replacing Qwen3-14B with a ~57B total-param MoE+PLE native multimodal chart running in ~7.0–9.5 GiB VRAM via llama.cpp mmap + partial DDR5 expert offload.",
    descZh: "以约 57B 总参（35B MoE 3.8B 激活 + 20.5B PLE + 原生视觉）旗舰替代 Qwen3-14B，经 llama.cpp mmap 与 DDR5 卸载稳控在 ~7.0–9.5 GiB 显存内。",
    models: [
      "chart_qwen4_35b_a3b (32.94 GB, UD-IQ4_XS + mmproj)",
      "L1–L4: Cold OOD Jury · Lean 4 Nonlinear · 3D Vision · MDL GP"
    ]
  },
  {
    codeEn: "STAGE 2 · CROSS-LINEAGE",
    codeZh: "第二阶段 · 跨血统融合",
    statusEn: "QUEUED",
    statusZh: "待执行",
    active: false,
    titleEn: "Alibaba × Google Dual-Flagship & Goedel-Prover",
    titleZh: "跨血统双旗舰陪审团与 Lean 4 专精证明器",
    descEn: "Eliminating single-family correlation blind spots with Google DeepMind's Gemma-4-26B-A4B and upgrading formal theorem proving with Princeton's Goedel-Prover-V2-8B.",
    descZh: "引入 Google DeepMind Gemma-4-26B-A4B 打破同族陪审团相关性盲区，并以 Princeton Goedel-Prover-V2-8B 升级 Lean 4 报错自纠错 RL 证明。",
    models: [
      "chart_gemma4_26b_a4b (14.79 GB, 4B active MoE)",
      "chart_goedel_prover_v2_8b (5.03 GB, Apache-2.0)"
    ]
  },
  {
    codeEn: "STAGE 3 · MILESTONE M",
    codeZh: "第三阶段 · 里程碑 M",
    statusEn: "REGIME III",
    statusZh: "迈向 Regime III",
    active: false,
    titleEn: "~108B Heterogeneous Atlas & Native 1.58-Bit Ternary",
    titleZh: "~108B 异构专家总图册与原生 1.58-bit 三值闭环",
    descEn: "Completing the 6-chart 2026 atlas (~108B total parameters strictly inside ≤ 11.0 GiB VRAM) with native omni perception and Microsoft BitNet-b1.58-2B-4T empirically validating Floor 2.",
    descZh: "构建总参数约 108B 的 2026 异构图册（仍严守 ≤ 11.0 GiB 单卡红线），补齐原生全模态与 BitNet-b1.58-2B-4T 实证最小显存下界 Floor 2。",
    models: [
      "chart_gemma4_e4b_omni (5.97 GB, Text+Image+Audio)",
      "chart_qwen35_9b (6.60 GB) + chart_bitnet_158_2b (1.19 GB)"
    ]
  }
];
