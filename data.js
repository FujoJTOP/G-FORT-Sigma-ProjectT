/* ==========================================================================
   ProjectT — "Toward the Future: A Small Research Project Dedicated to AGI/ASI"
   Completely rewritten concise editorial content across 10 clean subpages.
   ========================================================================== */

const REPO_URL = "https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT";
const REPO_BLOB = `${REPO_URL}/blob/main`;
const ZENODO_DOI = "https://doi.org/10.5281/zenodo.25253463";

const SITE_NAV = [
  { id: "news", route: "news/", en: "News", zh: "最新消息", live: true },
  { id: "vision", route: "vision/", en: "Vision", zh: "愿景" },
  { id: "architecture", route: "architecture/", en: "Architecture", zh: "架构" },
  { id: "proofs", route: "proofs/", en: "Proofs", zh: "形式证明" },
  { id: "verification", route: "verification/", en: "Verification", zh: "自验证" },
  { id: "embodied", route: "embodied/", en: "Embodied", zh: "具身控制" },
  { id: "research", route: "research/", en: "Research", zh: "研究" },
  { id: "roadmap", route: "roadmap/", en: "Roadmap", zh: "路线图" }
];

const COPY = {
  en: {
    brandSub: "Toward the Future",
    navCta: "GitHub",
    menuBtn: "Menu",
    homeCrumb: "Home",
    prevLabel: "Previous",
    nextLabel: "Next Chapter",
    copy: "Copy",
    copied: "Copied",

    /* Home */
    homeBannerTag: "NEW · DEC 17",
    homeBannerText: "Milestones Z–AF + JMLR Flagship + Four Super-Theories & Ξ_AGI: 32/32 Zero-P0 Audits, 162 Lean 4 Theorems + 89/89 Tree-Sort Vault, 5-DOF Arm & Cut 1 AG →",
    homeKicker: "PROJECTT · SMALL-SCALE FRONTIER AGI & ASI RESEARCH",
    homeHeadline: "<span class='lead-sans'>Toward the Future.</span> <span class='mission-serif'>A small independent research project dedicated to understanding and building verifiable AGI &amp; ASI — grounded in formal mathematics, physical limits, and single-GPU silicon.</span>",
    homeCta1: "Read our vision",
    homeCta2: "Explore research",
    atlasBadge: "G-FORT-Σ · 6-CHART MANIFOLD",
    atlasPlay: "Pause",
    atlasPaused: "Resume",
    atlasVramLbl: "Resident VRAM / 11.00 GiB Cap",
    atlasReady: "DETERMINISTIC EVICTION: 0.0079 GiB · ZERO CLOUD DEPENDENCY",
    atlasEvicting: "EVICTING CHART → 0.0079 GiB → LOADING SPECIALIST...",
    atlasCoreCap: "11 GiB CAP",

    homeHlEyebrow: "SELECTED DIRECTIONS",
    homeHlTitle: "Focused questions, <span class='serif-em'>quietly answered in code and proof.</span>",
    homeHlMore: "All research",
    homeDoorsEyebrow: "EXPLORE PROJECTT",
    homeDoorsTitle: "Each pillar lives in its own room.",
    homeDoorsLead: "Rather than crowding everything onto one page, ProjectT separates philosophy, architecture, formal proofs, robotics, and manuscripts into dedicated chapters.",

    /* Vision */
    visTitle: "Toward the Future: <span class='serif-em'>why a small project tackles AGI &amp; ASI.</span>",
    visLead: "Progress toward general and superhuman intelligence does not belong exclusively to hyperscale data centers. Structure, verification, and physical honesty matter as much as raw parameter count.",
    visQ1Label: "01 · THESIS",
    visQ1Quote: "Scaling static monoliths in the cloud hits hard mathematical walls before true open-world intelligence arrives.",
    visP1: "ProjectT began with a simple conviction: before chasing ever-larger opaque models, we must establish the exact information-theoretic, logical, and physical boundaries of emergence. What is the smallest hardware footprint capable of open-world AGI? Why do stateless cloud LLMs fail under real-time physical constraints? Where does feasible superintelligence end and mathematical impossibility begin?",
    visP2: "Working deliberately as a small, focused research effort on a single consumer laptop GPU (NVIDIA RTX 4080, ≤ 11.0 GiB VRAM), we treat hardware scarcity not as a handicap, but as a forcing function for architectural clarity.",
    visQ2Label: "02 · DISCIPLINE",
    visQ2Quote: "Every claim is either compiler-verified in Lean 4 or backed by persisted local telemetry.",
    visP3: "Rather than publishing manifesto essays detached from reality, every theoretical step in ProjectT is anchored to two unforgiving judges: zero-import pure Lean 4.36.0 Core compilation (162 authored theorems + 89/89 live L3 vault, zero sorryAx) and audited single-GPU live execution across 32 consecutive milestones (A–AF + AF1-Patch).",
    covLabel: "Honesty Covenant",
    covBody: "<strong>Human-level open-world AGI has not yet emerged on this machine.</strong> ProjectT currently documents an independently audited <strong>Regime II → III Local Proto-AGI Kernel</strong> (32/32 zero-P0 audits; 29 consecutive zero-P0-M across D–AF). We publish our unsolved walls and live Cut-1 (AG) zero-FSM iterations openly so every step toward Open-World AGI and Type-I physical ASI remains falsifiable.",

    /* Architecture */
    archTitle: "G-FORT-Σ: <span class='serif-em'>a dynamically paged 41.47B kernel under 11 GiB.</span>",
    archLead: "Instead of forcing one monolithic neural network to hold the entire world in VRAM, ProjectT orchestrates six real pretrained specialists with deterministic CUDA eviction.",
    archVramHead: "Exact Four-Floor Minimum VRAM Bounds",
    archVramLead: "Machine-verified in <code>MIN_VRAM_AGI_THEOREM.lean</code> (8 audited theorems), contrasting static monoliths against chart-paged ternary architectures.",
    archCmpHead: "Cloud Monoliths vs. Local Paged Kernel",
    archCmpLead: "Four structural contrasts proven in Paper II and empirically measured on live silicon.",
    cmpH1: "Dimension", cmpH2: "Stateless Cloud Monoliths", cmpH3: "ProjectT G-FORT-Σ",

    /* Proofs */
    proofTitle: "Pure Lean 4.36.0 Core: <span class='serif-em'>162 authored theorems + 89/89 live vault.</span>",
    proofLead: "A small AGI/ASI project earns trust through rigor. All 15 modules — ontology, VRAM bounds, cloud obstructions, AGI existence, ASI dichotomy, E-GFORT, Ξ_AGI criticality, and Four Super-Theories — compile with zero external imports and zero sorryAx.",
    fAll: "All 15 Modules", fCore: "Kernel & Super-Theories (11)", fSeries: "Emergence Series (4)",

    /* Verification */
    verTitle: "Two-Sided Autonomous Verification: <span class='serif-em'>193/193 clean, 0% FP.</span>",
    verLead: "Self-improving intelligence fails if its internal judge hallucinates. Pairing heterogeneous Condorcet voting with isolated python -I sandboxes keeps false positives at zero — even on blind unseen domains.",
    gate1K: "CANDIDATE CHECKS", gate1V: "284 Evaluated",
    gate2K: "CONDORCET + STUB FILTER", gate2V: "91 / 91 Pruned",
    gate3K: "PRODUCTION GATE", gate3V: "193 / 193 · 0% FP",
    verTab1: "Self-Verification (F–J)", verTab2: "Local Scaling (A–E)", verTab3: "Honest Unsolved Walls",

    /* Embodied */
    embTitle: "Embodied 3D Control: <span class='serif-em'>real physics, noisy sensors, zero collisions.</span>",
    embLead: "True general intelligence must survive continuous physical dynamics without cloud round-trip delay. Validated in MuJoCo 4.1.0 under 5×–6.25× unknown mass×gravity drift.",
    vidTitle: "MILESTONE K++ · PURE-RGB 3D PICK-AND-PLACE (5× DRIFT)",
    vidBadge: "12/12 · ZERO GT COORDS",
    rgbTitle: "PINHOLE RGB LOCALIZATION & VERIFICATION",
    preCap: "Pre-Grasp Top-RGB (ep_1006)",
    postCap: "Post-Release RGB Match (12/12)",
    rk1: "Cube RGB Err", rk2: "Placement Err", rk3: "RGB-GT Match",
    embH1: "Embodied Track", embH2: "Baseline / Ablation", embH3: "ProjectT G-FORT-Σ", embH4: "Audited Telemetry",

    /* Research Index */
    resTitle: "The Limits of Emergence: <span class='serif-em'>Monograph &amp; Five-Paper Series.</span>",
    resLead: "Our theoretical framework mapping the exact phase transitions of AGI and the physical limits of ASI, permanently archived on Zenodo and GitHub.",
    monoBadge: "MASTER MONOGRAPH · 7 CHAPTERS + 2 APPENDICES",
    monoTitle: "The Limits of Emergence: Information-Theoretic, Formal, and Physical Boundaries of Open-World AGI & ASI",
    monoDesc: "Unified treatise combining 0.5B–671B scaling fits, six cloud LLM obstructions, constructive AGI existence, the Grand ASI Dichotomy, and single-GPU empirical anchoring.",
    roomsHead: "Deep-Dive Reading Rooms",
    papersHead: "Complete Manuscript Index",
    bibHead: "BIBTEX CITATION · PROJECTT (2026)",

    /* Research Subpage 1: Emergence */
    emCrumb: "Emergence & Cloud Limits",
    emTitle: "Emergence Regimes &amp; <span class='serif-em'>Why Cloud LLMs Cannot Reach AGI.</span>",
    emLead: "Synthesizing Papers I & II: empirical scaling phase transitions from 0.5B to 671B and six formal mathematical obstructions barring stateless cloud models.",
    emQ1Label: "PAPER I · AGI BIRTH WINDOW",
    emQ1Quote: "150B–500B catalog / 20B–60B active — anchored by Gompertz percolation across 0.5B–671B open models.",
    emP1: "Fitting seven official open-weight scaling curves (Qwen2.5, Llama 3.1, DeepSeek-R1/V3) confirms Gompertz compositional horizon percolation over linear-log scaling (ΔAIC = −4.6 to −26.3), revealing an 81.25× rightward horizon shift and 47.9×–95.9× RL verification compression.",
    emQ2Label: "PAPER II · OBSTRUCTIONS O1–O6",
    emQ2Quote: "Live HTTPS latency to commercial cloud gateways causes 99.99–100% embodied CBF failure vs. 0.00% local control.",
    emP2: "We prove six independent obstructions in pure Lean 4: frozen finite state, passive-corpus causal unidentifiability, unsound neural PRM saturation (q_FP = Θ(1/H)), sharp multi-step delayed CBF safety breach (h₀ ≥ τ·d_max), stability–plasticity–drift trilemma, and homogeneous self-critique correlation collapse.",

    /* Research Subpage 2: Existence & ASI */
    asiCrumb: "AGI Existence & ASI Dichotomy",
    asiTitle: "Constructive AGI Existence &amp; <span class='serif-em'>The Grand ASI Dichotomy.</span>",
    asiLead: "Synthesizing Papers III & IV: proving finite-VRAM AGI constructively exists while cleanly separating feasible physical ASI from mathematically impossible singularity myths.",
    asiQ1Label: "PAPER III · EXISTENCE WITNESS",
    asiQ1Quote: "A non-vacuous Regime-IV finite-VRAM AGI witness inhabited in pure Lean 4 without Classical.choice.",
    asiP1: "From seven formal AGI axioms, we prove the Structural Necessity Dichotomy (AE5) and construct a concrete finite-memory Regime-IV witness (AE4) physically feasible more than 30 orders of magnitude below Bekenstein–Bremermann thermodynamic limits.",
    asiQ2Label: "PAPER IV · GRAND ASI DICHOTOMY",
    asiQ2Quote: "Type-I Bounded Physical ASI exists. Type-II Omniscient, Singularity-Explosive ASI is impossible.",
    asiP2: "Superintelligence need not be a debate of faith. Type-I bounded physical ASI is constructively witnessed (ASI-E1–E2), whereas Type-II omniscient, self-certifying, singularity-explosive ASI is ruled out by seven formal laws: Turing, Tarski, reflexive minimax, Bekenstein collision, ⌈log₂|H₀|⌉ causal probes, Kolmogorov ≥ 2ⁿ − 2ⁿ⁻ᵏ counting, and relativistic light-cone O(t⁴) / Lyapunov limits.",

    /* Roadmap */
    roadTitle: "Macro Roadmap: <span class='serif-em'>the path to Open-World AGI.</span>",
    roadLead: "Synced live with EMBODIED_AGI_GOAL_MASTER_ROADMAP.md: from 32 consecutive zero-P0 audited milestones (A–AF + AF1-Patch, Gate 0 & Gate 1+2 Base cleared) through our Pre-AK Four Crutch-Removal Cuts (AG–AJ + Zero-Hint U1/U2) and Post-AK Dual-Kernel Godot 4 Open World (AK–AZ), converging on the Birth of Open-World AGI.",
    mmExpandAll: "Expand All Branches",
    mmCollapseAll: "Collapse All",
    mmLegDone: "Completed & Audited",
    mmLegActive: "Active Frontier",
    mmLegPlanned: "Future Milestone",
    mmLegGoal: "Ultimate Task",
    mmSubtasks: "sub-tasks",
    reproHead: "ONE-COMMAND LOCAL VERIFICATION (POWERSHELL)",

    /* News Hub */
    newsHeroKicker: "FLAGSHIP DISPATCH · MILESTONE AF (AUDIT #32) + JMLR SUBMISSION + CUT 1 AG LIVE",
    newsHeroTitle: "5-DOF Articulated Arm, Active-Probe Drawer/Puck, <span class='serif-em'>JMLR Flagship &amp; 89/89 Tree-Sort.</span>",
    newsHeroDesc: "Thirty-two consecutive zero-P0 audits (A–AF + AF1-Patch): Gate 0 (5-DOF articulated arm + 12-layer real physics) & Gate 1+2 Base (drawer + wide-puck physical Active Probe + 7-pt Jacobian WB-CBF) cleared; 162 authored Lean 4 theorems (Ξ_AGI + Four Super-Theories) + 89/89 live Tree-Sort vault; 2/2 cold 6/6 exact 3D physics; 31-page JMLR flagship submitted; Cut 1 (AG) zero-FSM Code-as-Policy now running!",
    newsHeroCta1: "Compare Videos",
    newsHeroCta2: "Read Dispatches",
    jumpCarousel: "Latest Stories",
    jumpStudio: "Sync Video Lab",
    jumpLog: "Full Changelog",
    carouselEyebrow: "LATEST UPDATES · LIVE 30FPS PREVIEWS",
    carouselTitle: "Milestones AC through AF &amp; JMLR <span class='serif-em'>in motion.</span>",
    carouselReadBtn: "Read & Watch",
    homeNewsEyebrow: "LATEST NEWS · LIVE 30FPS ROLLOUTS",
    homeNewsTitle: "Milestones Z–AF &amp; JMLR <span class='serif-em'>from the lab.</span>",
    homeNewsAll: "All updates",
    newsCrumb: "Latest News",
    newsTitle: "Latest News: <span class='serif-em'>Milestones Z–AF, JMLR Flagship &amp; Live 3D Rollouts.</span>",
    newsLead: "Real-time research dispatches and 30fps MuJoCo 4.1.0 experiment videos documenting 32 consecutive zero-P0 audits (A–AF), Four Super-Theories, Ξ_AGI Criticality, 31-page JMLR flagship submission, and active Cut 1 (Milestone AG).",
    newsK1V: "32 / 32", newsK1L: "Consecutive audits · 0 P0 (D–AF 29× 0 P0-M)",
    newsK2V: "162 + 89", newsK2L: "Authored Lean 4 theorems (15 modules) + 89/89 live vault",
    newsK3V: "2/2 · 6/6", newsK3L: "Brand-new cold exact canonical 3D laws (+0.99999/+1.00000)",
    newsK4V: "JMLR · 14/14", newsK4L: "31p flagship (429/429 0-FP streak, 14/14 AICc/LOOCV)",
    newsStudioEyebrow: "30FPS MUJOCO 4.1.0 VIDEO ARCHIVE",
    newsStudioTitle: "Watch side-by-side <span class='serif-em'>baseline failures vs. G-FORT-Σ.</span>",
    newsSyncBtn: "Sync Play Both",
    newsLogEyebrow: "CHRONOLOGICAL RESEARCH DISPATCH",
    newsLogTitle: "Milestones L through AF + AG Cut 1 <span class='serif-em'>progress log.</span>",
    newsWatchBtn: "Load Video ↑",
    newsReportBtn: "JSON Audit ↗",

    /* Footer */
    footerMission: "Toward the Future — a small research project dedicated to verifiable, physically grounded AGI & ASI.",
    footerCta1: "GitHub Repository ↗",
    footerCta2: "Zenodo Archive ↗",
    footerCopy: "© 2026 ProjectT · Independent AGI/ASI Research Project",
    footerPi: "Yuxuan Jiang · doi:10.5281/zenodo.25253463"
  },

  zh: {
    brandSub: "走向未来",
    navCta: "GitHub",
    menuBtn: "菜单",
    homeCrumb: "首页",
    prevLabel: "上一章",
    nextLabel: "下一章",
    copy: "复制",
    copied: "已复制",

    /* Home */
    homeBannerTag: "最新 · 12月17日",
    homeBannerText: "里程碑 Z–AF + JMLR 旗舰投稿 + 四大超理论 & Ξ_AGI：32 轮零 P0 审计、162 条核心定理 + 89/89 树排序库、5 自由度关节臂与第一刀 AG 启动 →",
    homeKicker: "PROJECTT · 走向未来 — 致力于 AGI / ASI 的小型科研项目",
    homeHeadline: "<span class='lead-sans'>走向未来。</span> <span class='mission-serif'>一个致力于 AGI 与 ASI 的小型独立科研项目——以形式化数学、物理边界与消费级单卡算力为锚，安静而严谨地探索通用智能的下一站。</span>",
    homeCta1: "阅读项目愿景",
    homeCta2: "浏览研究体系",
    atlasBadge: "G-FORT-Σ · 6 图册动态分页流形",
    atlasPlay: "暂停",
    atlasPaused: "继续",
    atlasVramLbl: "当前驻留显存 / 11.00 GiB 红线",
    atlasReady: "确定性显存驱逐残余：0.0079 GiB · 零云端依赖",
    atlasEvicting: "正在驱逐当前图册 → 0.0079 GiB → 装载专家模型...",
    atlasCoreCap: "11 GiB 红线",

    homeHlEyebrow: "核心研究进展",
    homeHlTitle: "把宏大问题拆解为<span class='serif-em'>可验证的数学证明与代码实验。</span>",
    homeHlMore: "全部研究",
    homeDoorsEyebrow: "分章探索",
    homeDoorsTitle: "每一页只讲清一件事。",
    homeDoorsLead: "我们不把所有图表与公式堆砌在首页，而是将愿景、系统架构、形式化证明、自主自验证、3D 具身控制与理论专著分别沉淀为独立的洁净阅读空间。",

    /* Vision */
    visTitle: "走向未来：<span class='serif-em'>为何一个小型科研项目敢于直面 AGI 与 ASI。</span>",
    visLead: "通往通用智能与超级智能的道路，不只属于万卡集群。清晰的数学结构、严格的自我验证与对物理定律的敬畏，同样决定未来。",
    visQ1Label: "01 · 核心信念",
    visQ1Quote: "在抵达真正的开放世界通用智能之前，纯云端静态巨型单体模型会先撞上硬性的数学与物理高墙。",
    visP1: "ProjectT 始于一个克制却根本的追问：在盲目堆砌更大黑盒模型之前，我们能否用机器可验证的数学，先把涌现的极限算清楚？开放世界 AGI 所需的最小硬件显存究竟是多少？无状态云端大模型为何在真实物理世界屡屡失灵？可实现的物理超级智能（ASI）与不可能的奇点神话之间，究竟隔着哪几条定律？",
    visP2: "我们刻意保持小型独立科研团队的轻盈姿态，将全部实证锚定在单张消费级笔记本显卡（NVIDIA RTX 4080，≤ 11.0 GiB 显存）之上——把算力稀缺转化为倒逼架构优雅的磨刀石。",
    visQ2Label: "02 · 科研准则",
    visQ2Quote: "项目中的每一项结论，要么经 Lean 4 编译器逐行证毕，要么锚定于持久化本地实测日志。",
    visP3: "我们拒绝脱离工程现实的空谈。ProjectT 的每一步推进都同时接受两把严苛尺度的检验：零外部依赖的纯 Lean 4.36.0 Core 形式化编译（162 条核心定理 + 89/89 活体 L3 引理库，0 sorryAx），以及跨越 32 轮独立防吹嘘与防数据泄漏审计（里程碑 A–AF + AF1-Patch）的真实单卡运行记录。",
    covLabel: "科学诚实公约",
    covBody: "<strong>人类级开放世界 AGI 尚未在本机硬件上涌现。</strong> ProjectT 目前如实记录经 32 轮独立审计验证的 <strong>Regime II → III 本地原型 AGI 内核</strong>（连续 32 轮 0 P0，D–AF 连续 29 轮零方法缺陷）。我们主动公开未解前沿墙与第一刀（AG）去状态机实测进展，确保通往开放世界 AGI 与 I 型物理 ASI 的每一步都可证伪。",

    /* Architecture */
    archTitle: "G-FORT-Σ：<span class='serif-em'>11 GiB 单卡内的 41.47B 动态分页内核。</span>",
    archLead: "不再强求单一巨型模型吞下整个世界，而是将推理、编程、定理证明、视觉与音频解耦为 6 张真实预训练专家图册，通过确定性显存驱逐协同工作。",
    archVramHead: "机器证明的四层最小 GPU 显存下界",
    archVramLead: "由 <code>MIN_VRAM_AGI_THEOREM.lean</code>（8 条审计定理）严格证明，定量对比离线流式、三值分页与静态单体模型。",
    archCmpHead: "无状态云端单体 vs 本地分页内核",
    archCmpLead: "白皮书 II 证明并在真实硬件上实测的四重核心差异。",
    cmpH1: "维度", cmpH2: "无状态云端单体", cmpH3: "ProjectT G-FORT-Σ 本地内核",

    /* Proofs */
    proofTitle: "纯 Lean 4.36.0 Core：<span class='serif-em'>162 条核心定理 + 89/89 活体引理库。</span>",
    proofLead: "小型 AGI/ASI 科研项目最硬的底气是数学严谨性。全部 15 个零导入模块——涵盖本体论、显存下界、云端障碍、AGI 存在性、ASI 二分法、E-GFORT、Ξ_AGI 临界数与四大超理论——均由编译器零 sorryAx 核验。",
    fAll: "全部 15 个模块", fCore: "核心内核与超理论 (11)", fSeries: "涌现极限系列 (4)",

    /* Verification */
    verTitle: "双侧自主自验证：<span class='serif-em'>193/193 零误报，冷盲 OOD 泛化。</span>",
    verLead: "如果智能体内部的裁判会频繁产生幻觉，自我演化便会走向崩溃。跨图册 Condorcet 共识结合 python -I 隔离沙箱，在五轮实测中将误报率压至零。",
    gate1K: "待检候选断言", gate1V: "284 项评估",
    gate2K: "Condorcet + 桩双过滤", gate2V: "91 / 91 剪枝",
    gate3K: "最终留存安全门", gate3V: "193 / 193 · 0% 误报",
    verTab1: "自主自验证 (F–J)", verTab2: "本地缩放与发现 (A–E)", verTab3: "诚实披露的未解墙",

    /* Embodied */
    embTitle: "3D 具身物理控制：<span class='serif-em'>真实噪声与漂移下的零碰撞闭环。</span>",
    embLead: "走向真实世界的通用智能，必须摆脱云端往返延迟并驾驭未知物理变化。我们在 MuJoCo 4.1.0 中完成了 5×–6.25× 质量重力漂移实测。",
    vidTitle: "里程碑 K++ · 纯 RGB 3D 抓取放置实录（5× 漂移）",
    vidBadge: "12/12 全胜 · 零真值坐标",
    rgbTitle: "纯像素针孔定位与释放后自主验真",
    preCap: "抓取前顶视 RGB（ep_1006）",
    postCap: "释放后 RGB 一致验真（12/12）",
    rk1: "方块定位误差", rk2: "最终落位误差", rk3: "视觉真值一致",
    embH1: "具身实验赛道", embH2: "基线 / 消融对照", embH3: "ProjectT G-FORT-Σ", embH4: "审计遥测数据",

    /* Research Index */
    resTitle: "《涌现的极限》：<span class='serif-em'>七章总专著与五篇独立论文体系。</span>",
    resLead: "系统描绘开放世界 AGI 的涌现相变窗口与超级智能 ASI 的数学物理边界，全文与代码永久归档于 Zenodo 与 GitHub。",
    monoBadge: "学术总专著 · 七章正文 + 两篇形式化附录",
    monoTitle: "The Limits of Emergence：开放世界 AGI 与 ASI 的信息论、形式化与物理边界",
    monoDesc: "统一整合 0.5B–671B 公开缩放拟合、云端大模型六重结构性障碍、零选择公理 AGI 存在见证、宏大 ASI 二分法与单卡 RTX 4080 实证锚定。",
    roomsHead: "专题深度阅读室",
    papersHead: "完整论文与技术报告索引",
    bibHead: "BIBTEX 学术引用 · PROJECTT (2026)",

    /* Research Subpage 1: Emergence */
    emCrumb: "涌现相变与云端边界",
    emTitle: "涌现相变窗口与<span class='serif-em'>云端大模型的六重结构障碍。</span>",
    emLead: "深度导读论文 I 与论文 II：跨越 0.5B 至 671B 的组合视界渗流拟合，以及阻碍无状态云端大模型抵达 AGI 的六条形式化定理。",
    emQ1Label: "论文 I · AGI 诞生窗口",
    emQ1Quote: "150B–500B 目录 / 20B–60B 激活——经 0.5B–671B 公开权重 Gompertz 渗流拟合锚定。",
    emP1: "对七条官方公开权重缩放曲线（Qwen2.5、Llama 3.1、DeepSeek-R1/V3）的统计拟合表明，Gompertz 组合视界渗流定律显著优于对数线性模型（ΔAIC = −4.6 至 −26.3），揭示了 81.25× 视界右移与 47.9×–95.9× RL 验证压缩效应。",
    emQ2Label: "论文 II · 六重结构障碍 O1–O6",
    emQ2Quote: "商业云端网关真实 HTTPS 延迟导致万次 CBF 仿真违约率达 99.99–100%，而本地控制为 0.00%。",
    emP2: "我们在纯 Lean 4 中严格证明六项独立障碍：冻结有限状态、被动语料因果不可识别、神经 PRM 误报饱和（q_FP = Θ(1/H)）、多步延迟 CBF 精确违约边界（h₀ ≥ τ·d_max）、稳定性-可塑性-漂移三难，以及同源陪审团相关性坍缩。",

    /* Research Subpage 2: Existence & ASI */
    asiCrumb: "AGI 存在性与 ASI 二分",
    asiTitle: "构造性 AGI 存在定理与<span class='serif-em'>宏大 ASI 二分法。</span>",
    asiLead: "深度导读论文 III 与论文 IV：在纯 Lean 4 中构造有限显存 AGI 见证体，并以七条数学物理定理终结关于超级智能奇点的空泛争论。",
    asiQ1Label: "论文 III · 构造性存在见证",
    asiQ1Quote: "不依赖 Classical.choice，在纯 Lean 4 中直接构造非空 Regime-IV 有限显存 AGI 见证体。",
    asiP1: "基于七条 AGI 形式化公理，我们证明了结构必然性二分法（AE5），并在纯 Lean 4 中完成零选择公理的构造性存在证明（AE4），其物理能耗与存储低于贝肯斯坦-布雷默曼极限超过 30 个数量级。",
    asiQ2Label: "论文 IV · 宏大 ASI 二分法",
    asiQ2Quote: "I 型有界物理 ASI 构造性存在；II 型全知、自认证、奇点爆炸式 ASI 数学上不可能。",
    asiP2: "超级智能并非信仰之争。我们证明 I 型有界物理 ASI 构造性存在（ASI-E1–E2），同时依托七条形式化定律严格证伪 II 型全知奇点式 ASI：图灵对角线、塔斯基不可自证、反身博弈极小极大、贝肯斯坦碰撞、⌈log₂|H₀|⌉ 因果探针下界、柯氏复杂度 ≥ 2ⁿ − 2ⁿ⁻ᵏ 计数与相对论光锥 O(t⁴)/李雅普诺夫界。",

    /* Roadmap */
    roadTitle: "宏观演进路线图：<span class='serif-em'>通往开放世界 AGI 诞生。</span>",
    roadLead: "与 EMBODIED_AGI_GOAL_MASTER_ROADMAP.md 实时同步：从已完成 32 轮零 P0 审计的单卡底座、四大超理论、Gate 0 五自由度关节臂与 Gate 1+2 抽屉/宽块主动探测（里程碑 A–AF），穿过 AK 前“去外助力四刀”（AG–AJ + 零提示实测 U1/U2）与 AK 后 Godot 4 双核 90% 真实物理开放世界（AK–AZ），最终汇聚至终极任务：AGI（开放世界）诞生。",
    mmExpandAll: "展开全部节点",
    mmCollapseAll: "收起全部",
    mmLegDone: "已完成并审计",
    mmLegActive: "当前攻关前沿",
    mmLegPlanned: "中远期规划",
    mmLegGoal: "终极汇聚任务",
    mmSubtasks: "项前置任务",
    reproHead: "一键本地验证与基准复现（POWERSHELL）",

    /* News Hub */
    newsHeroKicker: "最新旗舰进展 · 里程碑 AF（第 32 轮审计）+ JMLR 旗舰投稿 + 第一刀 AG 启动",
    newsHeroTitle: "5 自由度关节臂、主动探测抽屉/宽块推运、<span class='serif-em'>JMLR 旗舰与 89/89 树排序库。</span>",
    newsHeroDesc: "连续 32 轮独立审计 0 P0（里程碑 A–AF + AF1-Patch）：通关 Gate 0（5 自由度串联关节臂 + 12 层真实物理）与 Gate 1+2 底座（抽屉与不可直抓宽块真实接触主动探测 + 7 点雅可比全身 CBF）；手写核心定理扩至 162 条（新增 Ξ_AGI 临界数与四大超理论）+ 89/89 活体树排序库；冷盲 3D 物理首次 2/2 精确 6/6 标准型恢复；31 页 JMLR 旗舰论文成稿，第一刀（AG）去状态机代码策略已上线实测。",
    newsHeroCta1: "双屏对比视频",
    newsHeroCta2: "完整进展通报",
    jumpCarousel: "最新快讯",
    jumpStudio: "双屏视频对比",
    jumpLog: "全量战报日志",
    carouselEyebrow: "最新快讯 · 30FPS 实录预览",
    carouselTitle: "里程碑 AC 至 AF 与 JMLR 核心突破<span class='serif-em'>一览。</span>",
    carouselReadBtn: "查看详情",
    homeNewsEyebrow: "最新消息 · 30FPS 实验实录",
    homeNewsTitle: "来自实验室的<span class='serif-em'>里程碑 Z–AF 与 JMLR 快讯。</span>",
    homeNewsAll: "进入消息站",
    newsCrumb: "最新消息",
    newsTitle: "最新消息：<span class='serif-em'>里程碑 Z–AF、JMLR 旗舰与 3D 实录视频。</span>",
    newsLead: "持续更新的实验战报与 30fps MuJoCo 4.1.0 物理实录——记录 ProjectT 连续 32 轮零 P0 审计（A–AF）、四大超理论与 Ξ_AGI 临界数、31 页 JMLR 旗舰投稿，以及正在推进的去外助力第一刀（AG）。",
    newsK1V: "32 / 32", newsK1L: "连续独立审计 · 0 P0（D–AF 连续 29 轮零方法缺陷）",
    newsK2V: "162 + 89", newsK2L: "核心 Lean 4 定理（15 模块）+ 89/89 活体树排序库",
    newsK3V: "2/2 · 6/6", newsK3L: "全新冷盲 3D 物理方程精确 6 参标准型恢复（+0.99999）",
    newsK4V: "JMLR · 14/14", newsK4L: "31 页旗舰投稿（429/429 零误报，14/14 AICc/LOOCV）",
    newsStudioEyebrow: "30FPS MUJOCO 4.1.0 实验结果视频库",
    newsStudioTitle: "同屏对比<span class='serif-em'>基线失效与 G-FORT-Σ 完整闭环。</span>",
    newsSyncBtn: "双屏同步播放",
    newsLogEyebrow: "按时间倒序 · 科研进展通报",
    newsLogTitle: "里程碑 L 至 AF + 第一刀 AG <span class='serif-em'>最新突破记录。</span>",
    newsWatchBtn: "加载对应视频 ↑",
    newsReportBtn: "审计 JSON ↗",

    /* Footer */
    footerMission: "走向未来 — 一个致力于可验证、锚定物理现实的 AGI 与 ASI 小型科研项目。",
    footerCta1: "GitHub 仓库 ↗",
    footerCta2: "Zenodo 永久档案 ↗",
    footerCopy: "© 2026 ProjectT · 独立 AGI/ASI 科研项目",
    footerPi: "Yuxuan Jiang · doi:10.5281/zenodo.25253463"
  }
};

/* 6 Specialist Charts for Kinetic Manifold */
const CHARTS_DATA = [
  { short: "Qwen3-14B", name: "Qwen3-14B-bnb-4bit", params: "14.77B", prec: "NF4", vramNum: 9.82, vramGiB: "9.82 GiB", vramPct: 89.3, x: 240, y: 52, roleEn: "Primary reasoning, 16/16 Deep-ToM, and persistent SQLite L3 Lean 4 lemma vault self-bootstrapping.", roleZh: "主力推理、16/16 深度心智理论，以及持久化 SQLite L3 Lean 4 引理库自举。" },
  { short: "R1-Qwen3-8B", name: "DeepSeek-R1-0528-Qwen3-8B", params: "8.19B", prec: "NF4", vramNum: 6.40, vramGiB: "6.40 GiB", vramPct: 58.2, x: 376, y: 122, roleEn: "Long-chain analytical reasoning and core independent juror in the Condorcet self-verification committee.", roleZh: "长链深度分析推理与 Condorcet 零误报自验证陪审团核心独立成员。" },
  { short: "Qwen2.5-7B", name: "Qwen2.5-7B-Instruct", params: "7.61B", prec: "NF4", vramNum: 5.95, vramGiB: "5.95 GiB", vramPct: 54.1, x: 376, y: 258, roleEn: "Structured tool orchestration, single-session runtime failover synthesis (Hard-8 8/8), and consensus checks.", roleZh: "结构化工具调度、单会话故障转移并集（Hard-8 8/8）与共识核验。" },
  { short: "Prover-V2-7B", name: "DeepSeek-Prover-V2-7B", params: "6.91B", prec: "NF4", vramNum: 5.50, vramGiB: "5.50 GiB", vramPct: 50.0, x: 240, y: 328, roleEn: "Formal theorem proving specialist outperforming 14.77B general models by +25 pp zero-curriculum in Lean 4 Core.", roleZh: "形式化定理证明专精图册，零课程纯 Lean 4 Core 证明率领先 14.77B 模型 +25 pp。" },
  { short: "Qwen2.5-VL-3B", name: "Qwen2.5-VL-3B-Instruct", params: "3.75B", prec: "NF4", vramNum: 3.45, vramGiB: "3.45 GiB", vramPct: 31.4, x: 104, y: 258, roleEn: "Raw-RGB multimodal perception and Channel-2 active visual safety vetoes (8/8 quadrant, 5/5 vetoes).", roleZh: "原生 RGB 多模态感知与 Channel-2 主动视觉安全否决（8/8 象限，5/5 否决）。" },
  { short: "Whisper-Small", name: "openai/whisper-small", params: "0.244B", prec: "FP16", vramNum: 0.65, vramGiB: "0.65 GiB", vramPct: 6.0, x: 104, y: 122, roleEn: "Local speech and audio sensory ingestion coordinated cleanly within the single-GPU envelope.", roleZh: "零云端依赖的本地端侧语音感知通道，与视觉和推理图册统一调度。" }
];

/* Home: 3 Editorial Highlights (Link to Subpages) */
const HOME_HIGHLIGHTS = [
  { catEn: "ARCHITECTURE", catZh: "系统架构", tag: "≤ 9.59 GiB · ZERO-TORCH", metric: "110.4B", titleEn: "Four-lab specialist atlas paged on one laptop GPU", titleZh: "单张消费级显卡零 torch 分页运行 110.4B 四实验室图册", descEn: "Atomic cross-lab paging across Alibaba, Google DeepMind, Princeton & Microsoft strictly inside 11 GiB VRAM.", descZh: "单会话原子分页阿里、Google、普林斯顿与微软 6 款前沿模型，峰值显存稳控 9.59 GiB（0 OOM）。", ctaEn: "Open architecture", ctaZh: "进入架构页", route: "architecture/" },
  { catEn: "FORMAL PROOFS", catZh: "形式化数学", tag: "15 MODULES · 0 SORRYAX", metric: "162 + 89", titleEn: "Machine-verified limits, Ξ_AGI & Four Super-Theories", titleZh: "162 条核心定理 + 89/89 活体树排序库（0 sorryAx）", descEn: "Pure zero-import Lean 4.36.0 Core covering Emergence Limits, E-GFORT, Ξ_AGI Criticality, Four Super-Theories & live Tree-Sort.", descZh: "零导入纯 Lean 4 核验涌现极限、E-GFORT、Ξ_AGI 临界数、四大超理论及 89/89 自主活体证明库。", ctaEn: "Inspect proofs", ctaZh: "进入证明库", route: "proofs/" },
  { catEn: "RESEARCH SERIES", catZh: "理论与投稿", tag: "JMLR 31P + MONOGRAPHS", metric: "150–500B", titleEn: "JMLR Flagship, The Limits of Emergence & Ξ_AGI", titleZh: "31 页 JMLR 旗舰投稿、《涌现的极限》与四大超理论", descEn: "14/14 4-lab AICc/LOOCV fits (p=6.10e-5), 429/429 zero-FP streak, Ξ_AGI ignition manifold & Four Super-Theories.", descZh: "4 实验室 14 组缩放全胜、429/429 零误报连胜、Ξ_AGI 点火测地线与四大同行级超理论专著。", ctaEn: "Read manuscripts", ctaZh: "进入研究页", route: "research/" }
];

/* Home: 4 Minimalist Exploration Doors (Link to Subpages) */
const HOME_DOORS = [
  { route: "vision/", svg: `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 4v4M12 16v4M4 12h4M16 12h4"/></svg>`, titleEn: "Vision & Covenant", titleZh: "愿景与诚实公约", descEn: "Why a small research project investigates AGI/ASI under 32 consecutive zero-P0 audits.", descZh: "为什么一个小型独立项目坚持 32 轮零 P0 独立审计探索 AGI/ASI。", footEn: "vision/", footZh: "阅读愿景 →" },
  { route: "verification/", svg: `<svg viewBox="0 0 24 24"><circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="6.5" r="2.5"/><circle cx="18" cy="17.5" r="2.5"/><path d="M8.3 11L15.6 7.5M8.3 13l7.3 3.5"/></svg>`, titleEn: "Self-Verification", titleZh: "零误报自验证", descEn: "429/429 clean checks across 9 milestones (0.00% FP) & 8/8 blind Cold OOD recall.", descZh: "连续 9 里程碑 429/429 零误报留存与冷盲 OOD 8/8 满杀实测。", footEn: "verification/", footZh: "查看基准 →" },
  { route: "embodied/", svg: `<svg viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>`, titleEn: "Embodied 3D Control", titleZh: "3D 具身物理控制", descEn: "5-DOF articulated arm, drawer & wide-puck active probing, PICAT achromatic stereo & 7-pt Jacobian WB-CBF.", descZh: "5 自由度关节臂、抽屉与宽块主动探测、PICAT 无色立体视觉与 7 点雅可比全身 CBF。", footEn: "embodied/", footZh: "观看实录 →" },
  { route: "roadmap/", svg: `<svg viewBox="0 0 24 24"><path d="M4 18h16M6 14l4-4 4 3 4-7"/></svg>`, titleEn: "Macro AGI Roadmap", titleZh: "宏观 AGI 思维导图", descEn: "Live mind-map: Audits A–AF, Pre-AK Four Crutch-Removal Cuts (AG–AJ + U1/U2), Dual-Kernel Godot 4 (AK–AZ) → Open-World AGI.", descZh: "实时路线图：A–AF 已通关、AK 前去外助力四刀（AG–AJ + 零提示 U1/U2）、Godot 4 90% 真实物理开放世界 → AGI 诞生。", footEn: "roadmap/", footZh: "展开路线图 →" }
];

/* Shared Datasets */
const VRAM_FLOORS = [
  { tagEn: "FLOOR 1 · OFFLINE STREAMING", tagZh: "下界 1 · 离线流式", range: "0.58–2.33 GiB", descEn: "Theoretical offline layer/chart streaming lower bound.", descZh: "无实时延迟约束下的理论离线流式显存下界。", featured: false },
  { tagEn: "FLOOR 2 · 1.58-BIT PAGED", tagZh: "下界 2 · 1.58-bit 实时分页", range: "4.79–9.19 GiB", descEn: "Real-time ternary LART + chart paging inside a single 11 GiB GPU.", descZh: "实时三值与动态分页区间——精准落入单张 11 GiB 消费级显卡。", featured: true },
  { tagEn: "FLOOR 3 · 4-BIT NF4 PRACTICAL", tagZh: "下界 3 · 4-bit NF4 实用界", range: "12.20–35.69 GiB", descEn: "Practical 4-bit active envelope for 150B–500B open-world AGI.", descZh: "面向 150B–500B 目录 / 20B–60B 激活开放世界 AGI 的实用界。", featured: false },
  { tagEn: "FLOOR 4 · STATIC MONOLITH", tagZh: "下界 4 · 静态巨型单体", range: "27.24–170.41 GiB", descEn: "Severe VRAM inflation and open-world capacity impossibility.", descZh: "剧烈显存通胀与开放世界容量不可能性壁垒。", featured: false }
];

const COMPARE_ROWS = [
  { dimEn: "Data Sovereignty", dimZh: "数据主权", cTagEn: "External Cloud", cTagZh: "外传风险", cDescEn: "Code, physics telemetry, and vision frames leave your local machine.", cDescZh: "代码、物理遥测与视觉画面必须上传外部云端接口。", pTagEn: "100% Local", pTagZh: "100% 离线本地", pDescEn: "All 6 charts, SQLite L3 vaults, and python -I sandboxes run air-gapped.", pDescZh: "全部 6 图册、SQLite L3 记忆库与执行沙箱纯本地闭环运行。" },
  { dimEn: "Physical Safety", dimZh: "实时物理安全", cTagEn: "99.99–100% Breach", cTagZh: "99.99–100% 违约", cDescEn: "HTTPS round-trip delay breaks real-time CBF margins in 10,000-trial MC.", cDescZh: "商业网关 HTTPS 往返时延导致万次 CBF 仿真安全违约。", pTagEn: "0.00% Breach", pTagZh: "0.00% 违约", pDescEn: "Deterministic local 3D CBF + noisy RLS achieves 0 collisions.", pDescZh: "确定性本地 3D CBF 与含噪辨识实现零碰撞安全控制。" },
  { dimEn: "Hardware Footprint", dimZh: "算力门槛", cTagEn: "Cluster / API OpEx", cTagZh: "集群 / 持续计费", cDescEn: "Static monoliths require server clusters or unbounded API billing.", cDescZh: "静态单体依赖机房级集群或随循环暴涨的按量账单。", pTagEn: "Single 11 GiB GPU", pTagZh: "单张 11 GiB 显卡", pDescEn: "Pages 41.47B today (~108B in v3) on one consumer RTX 4080 laptop.", pDescZh: "单张笔记本 RTX 4080 即可运行 41.47B（v3 达 ~108B）图册。" },
  { dimEn: "Mathematical Rigor", dimZh: "数学可证明性", cTagEn: "Opaque Heuristic", cTagZh: "不可证明黑盒", cDescEn: "Probabilistic guardrails without machine-checked structural proofs.", cDescZh: "仅依赖概率护栏，缺乏机器核验的结构与安全证明。", pTagEn: "95+ Lean 4 Proofs", pTagZh: "95+ Lean 4 定理", pDescEn: "Pure zero-import Lean 4.36.0 Core proofs (0 sorryAx) + JSON audits.", pDescZh: "零导入纯 Lean 4.36.0 Core 编译器实证核验（0 sorryAx）。" }
];

const LEAN_MODULES = [
  { file: "GFORT.lean", path: "ontology/lean_proofs/GFORT.lean", group: "core", suiteEn: "Vol I · Core", suiteZh: "核心本体", countEn: "41 theorems", countZh: "41 条定理", scopeEn: "Formal ontology quotient algebra, causal DAG invariants, & discrete Lyapunov stability", scopeZh: "形式本体商代数、因果 DAG 不变量与离散李雅普诺夫稳定性" },
  { file: "OW_GFORT.lean", path: "openworld/lean_proofs/OW_GFORT.lean", group: "core", suiteEn: "Vol II · Open-World", suiteZh: "开放世界", countEn: "20 theorems", countZh: "20 条定理", scopeEn: "Open-world compositional transfer, epistemic state updates, & recursive Theory of Mind", scopeZh: "开放世界组合迁移、认知状态更新与递归心智理论" },
  { file: "OW_CAPACITY_BOUND.lean", path: "openworld/lean_proofs/OW_CAPACITY_BOUND.lean", group: "core", suiteEn: "Vol II · Capacity", suiteZh: "容量下界", countEn: "5 theorems", countZh: "5 条定理", scopeEn: "Information-theoretic pigeonhole capacity floors & static monolith impossibility", scopeZh: "信息论鸽巢容量下界与静态单体开放世界不可能性" },
  { file: "MIN_VRAM_AGI_THEOREM.lean", path: "openworld/lean_proofs/MIN_VRAM_AGI_THEOREM.lean", group: "core", suiteEn: "Vol II · Hardware", suiteZh: "显存下界", countEn: "8 theorems", countZh: "8 条定理", scopeEn: "Exact 4-floor minimum GPU VRAM bounds (0.58 GiB streaming to 170.41 GiB monolith)", scopeZh: "四层精确最小 GPU 显存下界（0.58 GiB 至 170.41 GiB）" },
  { file: "GRAND_AGI_THEOREM.lean", path: "tier3_agi/lean_proofs/GRAND_AGI_THEOREM.lean", group: "core", suiteEn: "Vol III · Kernel", suiteZh: "系统内核", countEn: "21 theorems", countZh: "21 条定理", scopeEn: "Chart-local PCIe paging, ternary 1.58-bit encodeTrit5, exponential CBF, & signaling", scopeZh: "图册局部 PCIe 分页、1.58-bit 三值编码、离散指数 CBF 与认知信号" },
  { file: "EMBODIED_AGI_THEOREM.lean", path: "tier3_agi/lean_proofs/EMBODIED_AGI_THEOREM.lean", group: "core", suiteEn: "E-GFORT · Embodied", suiteZh: "E-GFORT 具身统一", countEn: "18 + 1 lemmas", countZh: "18 主 + 1 辅助", scopeEn: "Formalized elementary lemmas unifying E-GFORT's 6 embodied AGI pillars (0 warnings, 0 custom axioms)", scopeZh: "统一 E-GFORT 具身 AGI 六大支柱的 19 条零警告形式化引理（独立于 89/89 自主 L3 引理库）" },
  { file: "AGI_CRITICALITY_THEOREM.lean", path: "tier3_agi/lean_proofs/AGI_CRITICALITY_THEOREM.lean", group: "core", suiteEn: "Ξ_AGI · Criticality", suiteZh: "Ξ_AGI 临界数", countEn: "13 theorems", countZh: "13 条纯构造定理", scopeEn: "Universal AGI Criticality Number (Ξ_AGI) Lawson ignition boundary, zero-weakest-link annihilation, & feasibility manifold", scopeZh: "通用 AGI 临界点火数（Ξ_AGI）劳森判据、零短板归零定理与可行流形测地线（0 Classical.choice）" },
  { file: "BOUNDED_RESOURCE_AGI_COMPLETION.lean", path: "tier3_agi/lean_proofs/BOUNDED_RESOURCE_AGI_COMPLETION.lean", group: "core", suiteEn: "Super-Theory I · MT-BR", suiteZh: "超理论 I · 有界资源", countEn: "12 lemmas", countZh: "12 条纯构造引理", scopeEn: "MT-BR-AGI (Theorem VIII): 3-stratum timescale decoupling (1148.5× η_rt), zero-stall overlap, 1.58-bit 146.79B warm capacity", scopeZh: "有界资源开放世界 AGI 完备定理（Theorem VIII）：三层时间尺度解耦、零停顿重叠与 1.58-bit 146.79B 容载" },
  { file: "AEI_AUTOPOIETIC_IGNITION_THEOREM.lean", path: "tier3_agi/lean_proofs/AEI_AUTOPOIETIC_IGNITION_THEOREM.lean", group: "core", suiteEn: "Super-Theory II · AEI", suiteZh: "超理论 II · 自创生点火", countEn: "9 lemmas", countZh: "9 条纯构造引理", scopeEn: "AEI-G-FORT: Zero-FP catalytic L3 skill compounding (R_auto = 2.016 > 1, extinction cliff 3.51%, finite-time II→III crossing)", scopeZh: "自创生涌现点火理论：零误报催化 L3 技能复利增长（R_auto > 1、灭绝悬崖 3.51% 与有限时间相变）" },
  { file: "EFBL_EQUIVARIANT_DISCOVERY_THEOREM.lean", path: "tier3_agi/lean_proofs/EFBL_EQUIVARIANT_DISCOVERY_THEOREM.lean", group: "core", suiteEn: "Super-Theory III · EFBL-SR", suiteZh: "超理论 III · 等变纤维丛", countEn: "8 lemmas", countZh: "8 条纯构造引理", scopeEn: "EFBL-SR: Lie velocity-gauge × 1D radial envelope × equivariant tensor factorization (851×–22,522× search collapse)", scopeZh: "等变纤维丛物理定律发现理论：李群速度规范 × 径向包络 × 等变张量分解（搜索空间坍缩 851×–22,522×）" },
  { file: "PICAT_VISUAL_INVARIANCE_THEOREM.lean", path: "tier3_agi/lean_proofs/PICAT_VISUAL_INVARIANCE_THEOREM.lean", group: "core", suiteEn: "Super-Theory IV · PICAT", suiteZh: "超理论 IV · 光度不变视觉", countEn: "7 lemmas", countZh: "7 条纯构造引理", scopeEn: "PICAT-Vision: Irradiance-clipping collapse, illumination-ratio invariance, achromatic 3D prominence & CBF margin preservation", scopeZh: "光度不变因果可供性拓扑视觉理论：过曝裁剪坍缩定理、照明比不变性与无色立体 3D 安全裕度" },
  { file: "CLOUD_LLM_OBSTRUCTIONS.lean", path: "emergence_limits_series/lean_proofs/CLOUD_LLM_OBSTRUCTIONS.lean", group: "series", suiteEn: "Paper II · Cloud", suiteZh: "云端障碍", countEn: "Audited", countZh: "已审计", scopeEn: "Six structural obstructions (O1–O6) barring stateless cloud LLMs from open-world AGI", scopeZh: "阻碍无状态云端大模型抵达开放世界 AGI 的六重数学障碍（O1–O6）" },
  { file: "AGI_EXISTENCE_THEOREM.lean", path: "emergence_limits_series/lean_proofs/AGI_EXISTENCE_THEOREM.lean", group: "series", suiteEn: "Paper III · Existence", suiteZh: "存在定理", countEn: "Audited", countZh: "已审计", scopeEn: "Seven AGI axioms, Structural Necessity Dichotomy, & Classical.choice-free witness", scopeZh: "AGI 七公理、结构必然性二分法与零选择公理构造性存在见证" },
  { file: "ASI_DICHOTOMY_THEOREM.lean", path: "emergence_limits_series/lean_proofs/ASI_DICHOTOMY_THEOREM.lean", group: "series", suiteEn: "Paper IV · ASI", suiteZh: "ASI 二分", countEn: "8 (16 decls)", countZh: "8 审计 / 16 声明", scopeEn: "Grand ASI Dichotomy: Type-I physical ASI existence vs. seven Type-II impossibility laws", scopeZh: "宏大 ASI 二分定理：I 型有界物理 ASI 存在 vs 七条 II 型不可能定理" },
  { file: "EMERGENCE_DEEP_THEOREMS.lean", path: "emergence_limits_series/lean_proofs/EMERGENCE_DEEP_THEOREMS.lean", group: "series", suiteEn: "Series · Deep", suiteZh: "深度定理", countEn: "8 (32 decls)", countZh: "8 审计 / 32 声明", scopeEn: "Arbitrary odd-K Condorcet amplification, Kolmogorov count, exact delayed CBF iff", scopeZh: "任意奇数 K Condorcet 放大、定量柯氏不可压缩与延迟 CBF 充要边界" }
];

const BENCHMARK_TABS = {
  selfVerif: {
    headersEn: ["Milestone / Scope", "Buggy Pruned", "Zero-FP Gate", "Mutant Recall", "Audited Outcome"],
    headersZh: ["里程碑 / 范围", "缺陷剪枝", "零误报留存", "变异体召回", "经审计结论"],
    rows: [
      { sEn: "5-Run Aggregate (F + G + H + Cold OOD I + J)", sZh: "五轮独立实测汇总（F + G + H + 冷盲 OOD I + J）", pEn: "91 / 91 (100%)", pZh: "91 / 91 (100%)", cEn: "193 / 193 (0% FP)", cZh: "193 / 193 (0% 误报)", rEn: "0% FP Gate", rZh: "零误报安全门", nEn: "Condorcet consensus + stub filtering in python -I sandboxes.", nZh: "跨图册 Condorcet 共识 + 隔离沙箱双过滤。" },
      { sEn: "Milestone H · Wake-Sleep Self-Hardening", sZh: "里程碑 H · 唤醒-睡眠自加固", pEn: "100% pruned", pZh: "100% 剪枝", cEn: "0% FP", cZh: "0% 误报", rEn: "8 / 8 (100%)", rZh: "8 / 8 (100%)", nEn: "4/4 live regressions intercepted; verified pass 1/6 → 5/6.", nZh: "自主拦截 4/4 回归缺陷；闭环通过率 1/6 → 5/6。" },
      { sEn: "Milestone I · SHA-256 Frozen Cold Blind OOD", sZh: "里程碑 I · SHA-256 冻结冷盲 OOD", pEn: "22 / 22 (100%)", pZh: "22 / 22 (100%)", cEn: "32 / 32 (0% FP)", cZh: "32 / 32 (0% 误报)", rEn: "3 / 8 (37.5%)", rZh: "3 / 8 (37.5%)", nEn: "Zero-byte-drift transfer to 8 unseen domains; 4/4 gains kept.", nZh: "准则零漂移迁移至 8 个全新领域；4/4 增益保留。" },
      { sEn: "Milestone J · K=5 Self-Consistent Jury (OOD)", sZh: "里程碑 J · K=5 自洽陪审团（冷盲 OOD）", pEn: "100% pruned", pZh: "100% 剪枝", cEn: "0% FP (8/8 cover)", cZh: "0% 误报（8/8 覆盖）", rEn: "5 / 8 (62.5%, +25 pp)", rZh: "5 / 8 (62.5%, +25 pp)", nEn: "Sound retention 45.7% → 73.2%; 7/7 live gains preserved.", nZh: "有效留存 45.7% → 73.2%；7/7 正向跃迁保留。" }
    ]
  },
  scaling: {
    headersEn: ["Capability", "Progression", "Audited Peak", "Mechanism"],
    headersZh: ["评测维度", "演进曲线", "审计峰值", "底层机制"],
    rows: [
      { sEn: "16-Story Deep Theory of Mind", sZh: "16 故事深度心智理论", prog: "12 → 13 → 14 → 16/16", pkEn: "16 / 16 (100%)", pkZh: "16 / 16 (100%)", mEn: "4-point local scaling across paged 41.47B atlas.", mZh: "41.47B 分页图册实测 4 点本地缩放律。" },
      { sEn: "Hard-8 Zero-Pseudocode Synthesis", sZh: "Hard-8 零伪代码算法综合", prog: "0 → 4 → 5 → 7/8", pkEn: "8 / 8 Live Failover", pkZh: "8 / 8 故障转移并集", mEn: "Single-session cross-chart failover union (Milestone E2).", mZh: "里程碑 E2 单会话跨图册故障转移并集。" },
      { sEn: "Bidirectional Lean 4 Core Proving", sZh: "双向互补 Lean 4 定理证明", prog: "7B 6/8 vs 14B 4/8 → 7/8", pkEn: "7 / 8 (0 sorryAx)", pkZh: "7 / 8（0 sorryAx）", mEn: "Prover-7B +25 pp zero-curriculum; 14B bootstraps SQLite vault.", mZh: "7B 零课程领先 +25 pp；14B 自举 SQLite 引理库。" },
      { sEn: "Evolutionary Physics + Active QBC", sZh: "零模板演化物理 + 主动 QBC", prog: "1/4 LLM → 4/4 Orig-4", pkEn: "6 / 7 OOD (R² ≥ 0.985)", pkZh: "6 / 7 OOD（R² ≥ 0.985）", mEn: "In-box Query-by-Committee breaks tanh_saturation degeneracy.", mZh: "盒内主动查询打破 tanh_saturation 结构简并。" }
    ]
  },
  walls: {
    headersEn: ["Unsolved Wall", "Tested Setup", "Audited Failure", "Atlas v3 Remedy"],
    headersZh: ["未解前沿墙", "实测配置", "审计失败记录", "Atlas v3 破墙方案"],
    rows: [
      { sEn: "Nonlinear Lean 4 Core Algebra (3 targets)", sZh: "零导入纯 Lean 4 非线性代数墙（3 条）", tEn: "K2 & K+ (14B / 7B)", tZh: "K2 与 K+（14B / 7B）", fEn: "K2: 2/5 (0/3 nonlinear)", fZh: "K2 2/5（非线性 0/3）", rmEn: "Qwen4-35B-A3B + Goedel-Prover-V2-8B compiler-feedback RL.", rmZh: "引入 Qwen4-35B-A3B 与 Goedel-Prover-V2-8B 报错自纠错 RL。" },
      { sEn: "1-Shot LLM Depth-4 Symbolic Physics", sZh: "单次 LLM 深度 4 复合符号物理公式", tEn: "K3 (14B vs Pure GP)", tZh: "K3（14B 对照纯 GP）", fEn: "0/3 wins vs GP (1/3)", fZh: "LLM 0/3（纯 GP 1/3）", rmEn: "Unified MDL residual neuro-symbolic GP in Milestone L4.", rmZh: "里程碑 L4 引入统一 MDL 残差神经-符号 GP。" },
      { sEn: "3B VLM Stereo Collision Collapse", sZh: "3B 视觉模型立体碰撞保守坍缩", tEn: "K1 (Qwen2.5-VL-3B)", tZh: "K1（Qwen2.5-VL-3B）", fEn: "4/8 (constant NO_SAFE)", fZh: "4/8（恒定输出 NO_SAFE）", rmEn: "Solved by Pure-Pixel Stereo Gate (10/10); Gemma-4-E4B in v3.", rmZh: "现由纯像素双视与门 10/10 替代，v3 升级 Gemma-4-E4B。" }
    ]
  }
};

const EMBODIED_DATA = [
  { tEn: "K1 · 3D Rigid-Body Control (24 Layouts, 6.25× Drift)", tZh: "K1 · 3D 刚体控制（24 布局 · 6.25× 漂移）", bEn: "Frozen 4/24 · No-RLS 13/24", bZh: "冻结 4/24 · 无 RLS 13/24", gEn: "24 / 24 (100%) · 0 Collisions", gZh: "24 / 24 (100%) · 0 碰撞", dEn: "min_h = +0.0573 m; noisy RLS est_mg = 6.249 vs 6.250.", dZh: "安全裕度 +0.0573 m；含噪辨识 mg = 6.249（真值 6.250）。" },
  { tEn: "K1 · Dual-View Stereo RGB Safety Gate (10 Decoys)", tZh: "K1 · 双视角纯像素立体安全门（10 诱饵）", bEn: "XY 8/10 · XZ 8/10 · VLM 4/8", bZh: "单 XY 8/10 · 单 XZ 8/10 · VLM 4/8", gEn: "10 / 10 (100%) Stereo Gate", gZh: "10 / 10 (100%) 双视与门", dEn: "Eliminates symmetric Z-parallax and Y-parallax decoys.", dZh: "纯像素消除对称 Z/Y 轴视差碰撞诱饵。" },
  { tEn: "K+ · Dynamic Intruding Obstacle Active 3D CBF", tZh: "K+ · 动态入侵障碍物主动 3D CBF 防护", bEn: "No-CBF: 0/12 (6,117 contacts)", bZh: "无 CBF：0/12（6,117 接触步）", gEn: "11 / 12 Safe · 0 Collisions", gZh: "11 / 12 安全 · 0 碰撞", dEn: "0 hazard contact steps across 5,553 active CBF interventions.", dZh: "5,553 次主动 3D CBF 干预实现 0 危险接触步。" },
  { tEn: "K++ · Closed-Loop Pure-RGB 3D Pick-and-Place", tZh: "K++ · 闭环纯 RGB 3D 抓取放置（零真值）", bEn: "Zero ground-truth coords to controller", bZh: "控制器零真值坐标输入", gEn: "12 / 12 (6 Nominal + 6 5× Drift)", gZh: "12 / 12（6 标称 + 6 5× 漂移）", dEn: "1.56 mm cube error, 2.81 mm placement, 12/12 RGB verify.", dZh: "方块 1.56 mm，落位 2.81 mm，RGB 验真 12/12 一致。" }
];

const RESEARCH_ROOMS = [
  { route: "research/emergence/", tagEn: "PAPERS I & II · DEEP DIVE", tagZh: "论文 I & II · 专题阅读室", titleEn: "Emergence Regimes & Cloud LLM Obstructions", titleZh: "涌现相变窗口与云端六大障碍", descEn: "Explore the 0.5B–671B Gompertz percolation fits pinning open-world AGI to 150B–500B catalog / 20B–60B active, plus live HTTPS gateway CBF failure telemetry.", descZh: "深入阅读 0.5B–671B 组合视界渗流拟合如何锚定 AGI 诞生窗口，以及商业云端网关真实延迟下的万次安全违约实测。", ctaEn: "Enter reading room", ctaZh: "进入阅读室" },
  { route: "research/existence-asi/", tagEn: "PAPERS III & IV · DEEP DIVE", tagZh: "论文 III & IV · 专题阅读室", titleEn: "Constructive AGI Existence & The Grand ASI Dichotomy", titleZh: "构造性 AGI 存在定理与宏大 ASI 二分法", descEn: "Examine our Classical.choice-free Regime-IV witness and the seven formal laws separating feasible Type-I physical ASI from impossible Type-II singularities.", descZh: "检视零选择公理 Regime-IV 构造性见证体，以及严格划分 I 型有界物理 ASI 与 II 型不可能奇点的七条数学物理定律。", ctaEn: "Enter reading room", ctaZh: "进入阅读室" }
];

const PAPERS_DATA = [
  { tagEn: "JMLR FLAGSHIP · 31 PP · NEW", tagZh: "JMLR 旗舰投稿 · 31 页 · 最新", title: "The Limits of Emergence (JMLR Flagship Submission)", descEn: "9-module Lean 4 (113 theorems, D5/D6 + E-GFORT), 4-lab 14-series AICc/LOOCV (14/14, p=6.10e-5), 9-milestone 429/429 zero-FP streak & pooled 3D MuJoCo CBF.", descZh: "31 页旗舰论文：9 模块 Lean 4、4 实验室 14 组 AICc/LOOCV 全胜（p=6.10e-5）、连续 9 里程碑 429/429 零误报与 3D MuJoCo 实证。", pdf: `${REPO_BLOB}/emergence_limits_series/jmlr_submission/JMLR_Main_Manuscript.pdf` },
  { tagEn: "Ξ_AGI MONOGRAPH · 13 LEAN 4", tagZh: "Ξ_AGI 临界数专著 · 13 定理", title: "Universal AGI Criticality Number (Ξ_AGI) & Feasibility Manifold", descEn: "Lawson ignition criterion (Ξ_AGI = 1.00000), 6 coupled feasibility bounds, Log-Ξ geodesic navigator, and 13 pure-constructive Lean 4 theorems.", descZh: "通用 AGI 临界点火劳森判据（Ξ_AGI = 1）、六重耦合可行界、对数势测地线导航器与 13 条纯构造 Lean 4 定理。", pdf: `${REPO_BLOB}/tier3_live/paper/XI_AGI_Universal_Criticality_Number_Paper.pdf` },
  { tagEn: "SUPER-THEORIES I–IV · 36 LEAN 4", tagZh: "四大超理论 · 36 条 Lean 4", title: "MT-BR-AGI (Theorem VIII) · Bounded-Resource AGI Completion", descEn: "3-stratum timescale decoupling (1148.5× η_rt), 1.58-bit 146.79B warm capacity & 3D engine exclusivity under 12 GiB VRAM.", descZh: "三层时间尺度解耦、1.58-bit 146.79B 容载与 12 GiB 单卡 3D 引擎时分复用完备定理（12 条纯构造引理）。", pdf: `${REPO_BLOB}/tier3_live/paper/MT_BR_AGI_Bounded_Resource_Completion_Paper.pdf` },
  { tagEn: "SUPER-THEORY II · AEI-G-FORT", tagZh: "超理论 II · 自创生点火", title: "AEI-G-FORT · Autopoietic Emergence-Ignition Theory", descEn: "Zero-FP catalytic L3 skill compounding (R_auto > 1), 3.51% extinction cliff & finite-time Regime II→III phase crossing.", descZh: "零误报催化 L3 技能复利自创生点火理论、3.51% 灭绝悬崖与有限时间 Regime II→III 跃迁（9 条引理）。", pdf: `${REPO_BLOB}/tier3_live/paper/AEI_GFORT_Autopoietic_Emergence_Ignition_Paper.pdf` },
  { tagEn: "SUPER-THEORY III · EFBL-SR", tagZh: "超理论 III · 等变纤维丛", title: "EFBL-SR · Equivariant Fiber-Bundle Law Discovery", descEn: "Lie velocity-gauge × 1D radial envelope × equivariant factorization (851×–22,522× collapse; cracked 2/2 cold 6/6 3D laws).", descZh: "等变纤维丛物理定律发现理论（851×–22,522× 搜索坍缩，已在 AD/AE/AF 实测连续攻克精确 3D 物理方程）。", pdf: `${REPO_BLOB}/tier3_live/paper/EFBL_SR_Equivariant_Fiber_Bundle_Law_Discovery_Paper.pdf` },
  { tagEn: "SUPER-THEORY IV · PICAT-VISION", tagZh: "超理论 IV · 光度不变视觉", title: "PICAT-Vision · Photometric-Invariant Causal-Affordance Topology", descEn: "Irradiance-clipping collapse theorem & achromatic stereo-3D prominence (0/6 → 6/6 on zero-color scenes in Milestone AD).", descZh: "光度不变因果可供性拓扑视觉理论，在里程碑 AD 零色彩单色场景实现 0/6 → 6/6 立体感知突破（7 条引理）。", pdf: `${REPO_BLOB}/tier3_live/paper/PICAT_Vision_Photometric_Invariant_Causal_Affordance_Paper.pdf` },
  { tagEn: "E-GFORT SPECIAL · 19 LEAN 4", tagZh: "E-GFORT 具身专刊 · 19 引理", title: "E-GFORT: Embodied AGI Unified Theory (18+1 Lean 4 Lemmas)", descEn: "Companion monograph unifying ProjectT's 6 embodied pillars with 19 zero-warning Lean 4.36.0 lemmas and empirical audits.", descZh: "统一具身 AGI 六大支柱的专题论文，附 19 条零警告 Lean 4 引理与跨里程碑实证审计。", pdf: `${REPO_BLOB}/tier3_live/paper/EGFORT_Embodied_AGI_Unified_Theory_Paper.pdf` },
  { tagEn: "SYSTEMS · 12 PP", tagZh: "系统主论文 · 12 页", title: "G-FORT-Σ Local-PC Proto-AGI Kernel (≤ 11 GiB)", descEn: "6-chart dynamic orchestrator, deterministic CUDA eviction, and dual-filtered autonomy.", descZh: "6 图册动态调度、确定性显存驱逐与双过滤自主系统架构。", pdf: `${REPO_BLOB}/tier3_live/paper/GFORT_Sigma_Local_PC_AGI_Kernel_Paper.pdf` },
  { tagEn: "PAPER I OF V", tagZh: "系列论文 I / V", title: "Emergence Regimes & the AGI Birth Window", descEn: "Compositional Horizon Percolation & 0.5B–671B open-weight scaling fits.", descZh: "组合视界渗流定律与 0.5B–671B 公开权重缩放拟合。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper1_Emergence_Regimes_and_AGI_Birth_Window.pdf` },
  { tagEn: "PAPER II OF V", tagZh: "系列论文 II / V", title: "Why Cloud LLMs Cannot Reach Open-World AGI", descEn: "Six structural obstructions (O1–O6) and 10,000-trial live HTTPS CBF Monte Carlo.", descZh: "六重结构性数学障碍（O1–O6）与万次云端延迟 CBF 仿真。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.pdf` },
  { tagEn: "PAPER III OF V", tagZh: "系列论文 III / V", title: "The AGI Existence Theorem", descEn: "Seven AGI axioms, Structural Necessity Dichotomy, and constructive finite-VRAM witness.", descZh: "AGI 七公理、结构必然性二分法与有限显存构造性存在见证。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper3_AGI_Existence_Theorem.pdf` },
  { tagEn: "PAPER IV OF V", tagZh: "系列论文 IV / V", title: "ASI Existence & Impossibility Theorems", descEn: "Type-I bounded physical ASI exists vs. Type-II omniscient/singularity ASI impossible.", descZh: "I 型有界物理 ASI 存在性 vs 七条 II 型全知奇点不可能定理。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper4_ASI_Existence_and_Impossibility_Theorems.pdf` },
  { tagEn: "PAPER V OF V", tagZh: "系列论文 V / V", title: "G-FORT-Σ Empirical Anchoring (Milestones A–K)", descEn: "Single-GPU RTX 4080 statistical audit with exact 95% CIs and Cold Blind OOD gates.", descZh: "单卡 RTX 4080 跨里程碑 A–K 统计审计、置信区间与冷盲 OOD。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper5_GFORT_Sigma_Empirical_Anchoring.pdf` }
];

/* Macro Expandable Mind-Map Roadmap (Synced with EMBODIED_AGI_GOAL_MASTER_ROADMAP.md) -> Final Node: AGI (Open-World) Birth */
const MACRO_ROADMAP = [
  {
    id: "phase-1",
    state: "done",
    codeEn: "MACRO PHASE I · REGIME I → II",
    codeZh: "宏观阶段 I · Regime I → II",
    badgeEn: "COMPLETED · AUDITS A–K",
    badgeZh: "已完成 · 审计 A–K",
    titleEn: "Formal Mathematical Foundation & Single-GPU Paging Kernel",
    titleZh: "形式化数学底座与单卡 11 GiB 分页内核建立",
    descEn: "Proved the theoretical limits of emergence, cloud obstructions, and minimum VRAM bounds in pure Lean 4, while building the first dynamically paged 41.47B kernel and 3D embodied safety stack on one laptop GPU.",
    descZh: "在纯 Lean 4 中完成涌现极限、云端障碍与最小显存下界证明，并在单张笔记本 GPU 上建成首代 41.47B 动态分页内核与 3D 具身安全控制栈。",
    tasks: [
      { state: "done", tagEn: "DONE · 95+ → 162 THEOREMS", tagZh: "已完成 · 162 条核心定理", titleEn: "Zero-Import Pure Lean 4.36.0 Core Axiomatic Base", titleZh: "零导入纯 Lean 4.36.0 Core 公理底座", descEn: "Compiler-verified zero-sorryAx foundation: formal ontology, 4-floor VRAM bounds, 6 cloud obstructions, constructive AGI existence, and Grand ASI Dichotomy.", descZh: "编译器零 sorryAx 核验：覆盖形式本体论、显存四层界、云端六大障碍、构造性 AGI 存在与宏大 ASI 二分法。" },
      { state: "done", tagEn: "DONE · 7.03× COMPRESSION", tagZh: "已完成 · 7.03× 压缩", titleEn: "Deterministic Single-GPU Multi-Chart Paging (41.47B v2)", titleZh: "单卡确定性多图册分页引擎（v2 41.47B）", descEn: "Eviction down to 0.0079 GiB under 11.0 GiB cap; established 4-point local scaling laws (16/16 Deep-ToM, 8/8 Hard-8 failover union).", descZh: "确定性显存驱逐低至 0.0079 GiB，实证 4 点本地缩放律（Deep-ToM 16/16，Hard-8 故障转移并集 8/8）。" },
      { state: "done", tagEn: "DONE · 0 COLLISIONS", tagZh: "已完成 · 零碰撞", titleEn: "Contact-Rich 3D MuJoCo Safety & Pure-RGB Pick-and-Place", titleZh: "接触物理 3D 安全控制与纯 RGB 闭环抓取", descEn: "24/24 rigid-body control under 6.25× drift with noisy sensors, active 3D CBF (5,553 interventions), 12/12 pure-RGB pick-and-place, and color-agnostic geometric invariance.", descZh: "真实噪声与 6.25× 漂移下 24/24 零碰撞、主动 3D CBF 5,553 次干预、12/12 纯 RGB 闭环抓取与颜色无关几何不变性。" }
    ]
  },
  {
    id: "phase-2",
    state: "done",
    codeEn: "MACRO PHASE II · REGIME II SCALE-UP",
    codeZh: "宏观阶段 II · 跨实验室底座扩张",
    badgeEn: "COMPLETED · AUDITS L–Z",
    badgeZh: "已完成 · 审计 L–Z",
    titleEn: "110.4B Four-Lab Atlas v3, 429/429 Zero-FP Streak, Multi-Arm Pure-RGB & Ξ_AGI",
    titleZh: "110.4B 四实验室 Atlas v3、429/429 零误报、多臂纯 RGB 与 Ξ_AGI 临界数",
    descEn: "Scaled to a 110.4B 4-lab atlas (≤ 9.16–10.19 GiB VRAM), hit 8/8 Cold Blind OOD recall (429/429 zero-FP), mastered 3-arm dynamic rescan & specular-glare 5-way pure-RGB CBF, proved 67/67 Lean 4 lemmas, and derived the Universal AGI Criticality Number (Ξ_AGI).",
    descZh: "单会话分页四大实验室 110.4B 模型，创下 9 里程碑 429/429 零误报与冷盲 OOD 8/8 满杀，通关 3 臂动态重扫、强反光 5 路纯 RGB 与 4-DOF 偏航控制，并发表 E-GFORT 与 Ξ_AGI 临界点火数专著。",
    tasks: [
      { state: "done", tagEn: "DONE · 429/429 CLEAN", tagZh: "已完成 · 429/429 零误报", titleEn: "110.4B Atomic 4-Lab Paging & 9-Milestone 0.00% FP Self-Verification", titleZh: "110.4B 四实验室原子分页与连续 9 里程碑零误报自验证", descEn: "Alibaba × Google × Princeton × Microsoft paged cleanly under 11 GiB; pruned 135/135 buggy checks and preserved 429/429 clean checks (8/8 Cold OOD recall).", descZh: "单卡原子调度四大实验室 6 款模型；累计剪枝 135/135 缺陷检查并保持 429/429 零误报与 8/8 冷盲 OOD 满杀。" },
      { state: "done", tagEn: "DONE · Y1/X1/U1/Z1", tagZh: "已完成 · 多臂强反光与偏航", titleEn: "3-Arm Dynamic Rescan, Specular 5-Way Pure-RGB CBF & 4-DOF Yaw Control", titleZh: "3 臂动态重扫、强反光 5 路纯 RGB 隔离与 4-DOF 廉价舵机偏航控制", descEn: "Eliminated mocap/table_z_m/encoder-sharing priors; passed specular-glare 5-way isolation (Y1 2/2) and 4-DOF yaw cheap-servo manipulation (Z1/AA1 12/12 multi-seed).", descZh: "彻底去除真值与跨臂编码器共享，通过强反光 5 路隔离（Y1）、3 臂重扫（U1）及 12/12 重复偏航对准（Z1/AA1）。" },
      { state: "done", tagEn: "DONE · 13 + 19 LEAN 4", tagZh: "已完成 · Ξ_AGI 与 E-GFORT", titleEn: "Universal AGI Criticality Number (Ξ_AGI), E-GFORT & 67/67 Live Vault", titleZh: "通用 AGI 临界数（Ξ_AGI）、E-GFORT 专刊与 67/67 零警告引理库", descEn: "Native --reasoning-budget 2800 eliminated fallbacks (0/31); proved Nicomachus's theorem, myRev_myRev & insSort_mem; mechanized Ξ_AGI = 1 ignition manifold.", descZh: "原生推理预算消除跨实验室回退（0/31）；自主证毕尼科马霍斯定理与反转对合，并形式化 Ξ_AGI = 1 点火测地线。" }
    ]
  },
  {
    id: "phase-3",
    state: "done",
    codeEn: "MACRO PHASE III · GATE 0 & GATE 1+2 BASE",
    codeZh: "宏观阶段 III · 真实机械臂、四大超理论与 JMLR 旗舰",
    badgeEn: "CLEARED · AUDITS AA–AF + JMLR",
    badgeZh: "已通关 · 审计 AA–AF + JMLR",
    titleEn: "Four Super-Theories, 5-DOF Articulated Arm (Gate 0), Drawer/Puck Active Probe (Gate 1+2) & JMLR Flagship",
    titleZh: "四大超理论、5 自由度关节臂（Gate 0）、抽屉/宽块主动探测（Gate 1+2）与 31 页 JMLR 旗舰",
    descEn: "Zero-torch process tree (≤ 9.59 GiB VRAM, 0 OOMs), 36-theorem Four Super-Theories, PICAT achromatic 3D (0/6→6/6), 5-DOF articulated arm + 12-layer real physics (AE), drawer & wide-puck physical Active Probe + 7-pt Jacobian WB-CBF (AF + Patch), 89/89 Tree-Sort Lean 4, 2/2 cold 6/6 exact 3D laws & 31-page JMLR flagship submission.",
    descZh: "实现全进程树零 torch（≤ 9.59 GiB，0 OOM）、四大超理论（36 条 Lean 4）、PICAT 无色立体视觉（0/6→6/6）、5 自由度真实关节臂（AE）、抽屉与不可直抓宽块真实接触主动探测 + 7 点雅可比全身 CBF（AF）、89/89 树排序库、冷盲 3D 物理 2/2 精确 6/6 及 31 页 JMLR 旗舰投稿。",
    tasks: [
      { state: "done", tagEn: "CLEARED · GATE 0 (AE)", tagZh: "已通关 · Gate 0（AE）", titleEn: "5-DOF Articulated Serial-Link Arm + Hard Joint Limits + 12-Layer Real Physics", titleZh: "5 自由度串联关节臂 + 硬限位 + 12 层真实物理（Gate 0）", descEn: "Real serial links (limited='true'), JL-CBF, elliptic friction, 2nd-order inertial dq-coupled backlash, 20+10 ms delay, OU buffeting & 0.000% white-out dark checkerboard (AC/AD/AE).", descZh: "摆脱龙门架，落地真实 5 自由度串联关节臂、二阶惯性齿隙、双向延迟、随机风扰与 0.000% 过曝暗棋盘格及 PICAT 无色立体视觉。" },
      { state: "done", tagEn: "CLEARED · GATE 1+2 BASE (AF)", tagZh: "已通关 · Gate 1+2 底座（AF）", titleEn: "Articulated Drawer & Ungraspable Wide-Puck Push + Physical Active Probe + 7-Pt Jacobian WB-CBF", titleZh: "1-DOF 抽屉与不可直抓宽块推运 + 真实接触主动探测 + 7 点雅可比全身 CBF", descEn: "Zero F/T sensor Active Galileo Micro-Probe infers unknown stiction/friction (2/2 canonical + 3/4 combined CF specificity, 19/19 CBF zero-collision rollouts, 7-pt Jacobian ≤ 3.88e-5).", descZh: "零力矩传感器主动微探测辨识未知静摩擦/阻力（2/2 基准 + 反事实特异，19/19 全程零碰撞，7 点雅可比误差 ≤ 3.88e-5）。" },
      { state: "done", tagEn: "DONE · 89/89 VAULT + 2/2 COLD 6/6", tagZh: "已完成 · 89/89 库与冷盲 3D", titleEn: "Insertion-Sort / BST / Tree-Sort Lean 4 (89/89) & Cold 6/6 Exact 3D Laws (EFBL-SR)", titleZh: "插入排序全规范 / BST / 树排序 Lean 4（89/89）与冷盲 3D 物理 2/2 精确 6/6", descEn: "Cracked insSort_sorted (AB2), insSort_correct (AC2), insertBST_correct (AE2) & bstToList (AF2) with 0 sorryAx; Joint-Jv EFBL-SR cracked 2/2 brand-new cold 6/6 exact 3D laws (+0.99999/+1.00000).", descZh: "连破插入排序有序性、全排列正确性、BST 完整规范与树排序（89/89 零 sorryAx）；联合 EFBL-SR 首次冷盲精确恢复 2/2 六参 3D 方程。" },
      { state: "done", tagEn: "DONE · JMLR 31P + 4 SUPER-THEORIES", tagZh: "已完成 · JMLR 31 页与四大超理论", titleEn: "31-Page JMLR Flagship Submission & Four Peer-Level Super-Theories (36 Lean 4 Lemmas)", titleZh: "31 页 JMLR 旗舰论文成稿 & 四大同行级超理论（36 条纯构造引理）", descEn: "Unified MT-BR-AGI, AEI-G-FORT, EFBL-SR & PICAT-Vision monographs plus 31p JMLR flagship (4-lab 14/14 AICc/LOOCV, p=6.10e-5, 429/429 zero-FP streak, Overleaf jmlr2e bundle).", descZh: "发布四大超理论与 31 页 JMLR 旗舰论文（4 实验室 14/14 缩放全胜、p=6.10e-5、429/429 零误报与 Overleaf 完整包）。" }
    ]
  },
  {
    id: "phase-4",
    state: "active",
    codeEn: "MACRO PHASE IV · PRE-AK FOUR CRUTCH-REMOVAL CUTS",
    codeZh: "宏观阶段 IV · AK 前“去外助力四刀”（AG → AJ）+ 零提示 U1/U2",
    badgeEn: "ACTIVE FRONTIER · CUT 1 (AG) RUNNING",
    badgeZh: "正在攻关 · 第一刀（AG）实测中",
    titleEn: "Four Crutch-Removal Cuts (AG–AJ): Zero-FSM Code-as-Policy, Weight Self-Evolution & Zero-Hint U1/U2",
    titleZh: "AK 前去外助力四刀（AG–AJ）：废除状态机、本地权重自进化与零提示 U1/U2 实测",
    descEn: "Mandatory pre-AK discipline from EMBODIED_AGI_GOAL_MASTER_ROADMAP.md: strip away every human crutch — hardcoded FSMs, frozen weights, handcrafted color rules, and external PI supervision — verified under strict zero-hint prompts (U1 unknown mechanisms & U2 slippery-surface leverage vs. honest infeasibility).",
    descZh: "严格执行 EMBODIED_AGI_GOAL_MASTER_ROADMAP.md：在进入 Godot 4（AK）之前砍掉全部四块外助力——硬编码状态机、冻结权重、手工色度规则与外部监督，并通过严苛零提示实测（U1 未知机构与 U2 光滑桌面借力/诚实不可达）。",
    tasks: [
      { state: "active", tagEn: "IN PROGRESS · CUT 1 (AG)", tagZh: "攻关中 · 第一刀（AG）", titleEn: "Cut 1 (AG): Abolish Hardcoded Task FSMs → Model-Authored Code-as-Policy + Zero-Hint U1 Stage 1", titleZh: "第一刀（AG）：废除硬编码状态机 → 模型自主编写/自修复控制代码 + 零提示 U1 一期", descEn: "Local Qwen4-35B + Gemma-4-26B synthesize and self-repair continuous Python PolicyController.step(obs) inside isolated sandboxes (spinal JL/WB-CBF only) on wide-puck & unseen 1-DOF hinged hatch (U1) + AG2 Tree-Sort complete (90 vault live; initial Cut-1 zero-FSM run 0/2 honestly recorded while iterating!).", descZh: "彻底移除 PULL_DRAWER/PUSH_SERVO 状态机，由本地双模型在隔离沙箱内自主编写并迭代自修复连续控制代码，零提示挑战宽块与未知铰链翻盖（U1）+ AG2 完整树排序（首轮零状态机实测 0/2 诚实公开，90 引理库已增量入库，正在迭代破局）。" },
      { state: "planned", tagEn: "NEXT · CUT 2 (AH)", tagZh: "下一刀 · 第二刀（AH）", titleEn: "Cut 2 (AH): Abolish Frozen Weights → Local Cerebellar LoRA/RL Self-Evolution + Zero-Hint U2 Stage 1", titleZh: "第二刀（AH）：废除冻结权重 → 本地小脑权重真实自进化 + 3 层异步解耦 + 零提示 U2 一期", descEn: "Real gradient/weight updates on local 4B–9B cerebellar adapter (≤ 11 GiB VRAM) outperforming frozen weights + 500 Hz/30 Hz/0.5 Hz MT-BR-AGI async loop + U2 dual-world counterfactuals (U2-A creative edge/wall/tool leverage vs. U2-B strictly infeasible cavity honest refusal).", descZh: "11 GiB 显存内实现本地 4B–9B 小脑权重真实梯度更新，落地 MT-BR-AGI 三层异步解耦，并在同一零提示下双分支实测 U2（U2-A 自主借边缘/墙壁/工具起物 vs U2-B 物理死局诚实拒绝不造假）。" },
      { state: "planned", tagEn: "PLANNED · CUT 3 (AI)", tagZh: "规划 · 第三刀（AI）", titleEn: "Cut 3 (AI): Abolish Handcrafted sat>55 Rules + Host RAM < 26.0 GiB + 0% FP L3 Skill Compounding", titleZh: "第三刀（AI）：废除手工色度规则 + 主机内存稳控 < 26.0 GiB + 零误报 L3 具身技能复利", descEn: "Zero-prior PICAT 3D visual affordance across arbitrary natural textures, permanent closure of host RAM < 26.0 GiB across all pins, and AEI-G-FORT catalytic L3 embodied skill compounding (R_auto > 1).", descZh: "以零先验 PICAT 3D 视觉可供性取代手工 sat>55 规则，永久攻克全针脚内存 < 26.0 GiB 红线，并落地 AEI-G-FORT 零误报 L3 技能复利加速。" },
      { state: "planned", tagEn: "PLANNED · CUT 4 (AJ · PRE-AK GATE)", tagZh: "规划 · 第四刀（AJ · AK 前必过）", titleEn: "Cut 4 (AJ): Abolish External PI Supervision → Autonomous Self-Directed Research & Full U1+U2 Certification", titleZh: "第四刀（AJ）：废除外部 PI 监督 → 本地自主提出/解题/防吹嘘自审闭环 + 全量 U1/U2 认证", descEn: "G-FORT-Σ autonomously proposes novel physical/formal challenges, synthesizes & debugs zero-hint policies, runs the 0% FP anti-hype self-verifier, and commits verified skills & weights before unlocking Godot 4 (AK).", descZh: "内核自主提出物理/数学难题、自主调试零提示策略、运行零误报防吹嘘自审门并提交记忆与权重演化——四刀全斩后方可解锁 AK！" }
    ]
  },
  {
    id: "phase-5",
    state: "planned",
    codeEn: "MACRO PHASE V · DUAL-KERNEL GODOT 4 OPEN WORLD & SIM2REAL",
    codeZh: "宏观阶段 V · AK 后 Godot 4 双核 90% 真实物理开放世界（AK–AZ）与真机 Sim2Real",
    badgeEn: "POST-AK ARCHITECTURE · AK → AZ → BA+",
    badgeZh: "AK 后架构 · AK → AZ → 真机 BA+",
    titleEn: "Godot 4.7.2 + Dedicated Heavy-Contact Hybrid Open World (AK–AZ), 150B–500B Window & Real Hardware Sim2Real",
    titleZh: "Godot 4.7.2 + 专用接触内核双核开放世界（AK–AZ）、AGI 诞生窗口与真机机械臂部署（BA+）",
    descEn: "Local Godot v4.7.2-stable Mono (+ Jolt 3D, < 0.8 GiB VRAM) co-simulates photorealistic multi-room PBR environments alongside MuJoCo 4.1.0/MPM heavy-contact & soft-body kernels, scaling into the 150B–500B Regime IV birth window and real consumer 6-DOF hardware.",
    descZh: "本地已就绪的 Godot 4.7.2 + Jolt 3D（< 0.8 GiB 显存）负责多房间真实 PBR 光影与家具交互，与 MuJoCo 4.1.0 / 软体内核双核协同构建 90% 真实物理开放世界，推进至 150B–500B 涌现窗口与真实消费级 6-DOF 机械臂。",
    tasks: [
      { state: "planned", tagEn: "PLANNED · AK BRIDGE", tagZh: "规划 · AK 桥接", titleEn: "Godot 4.7.2 + Jolt 3D Live Closed-Loop Bridge (≤ 11 GiB VRAM & < 26 GiB RAM)", titleZh: "Godot 4.7.2 + Jolt 3D 实时闭环桥接（≤ 11 GiB 显存 / < 26 GiB 内存）", descEn: "Live headless/GUI IPC bridge co-resident with AtlasV3Orchestrator (zero torch), 30fps PBR capture, and first native articulated-arm control inside Godot 4.", descZh: "与 AtlasV3Orchestrator 同机共存的实时 IPC 桥接、30fps PBR 实录与首个 Godot 4 原生关节臂闭环控制。" },
      { state: "planned", tagEn: "PLANNED · AL–AR (90% REAL)", tagZh: "规划 · AL–AR（90% 真实物理）", titleEn: "90% Real-World Hybrid Physics & Whole-Body Mobile Bimanual Manipulation (Gate 3)", titleZh: "双核 90% 真实物理栈（软体/液粒/玻璃反光）与全身移动双臂协同（Gate 3）", descEn: "MuJoCo/MPM governs elliptic friction, cables/cloth/granular physics while Godot 4 renders multi-room hinged doors, switches, glass/metal reflections, dynamic people & whole-body QP-CBF.", descZh: "专用内核主控重接触、绳索布料与颗粒流体，Godot 4 呈现多房间柜门开关、玻璃反光、动态行人及移动底盘+双臂全身 QP-CBF。" },
      { state: "planned", tagEn: "PLANNED · AS–AZ & WINDOW", tagZh: "规划 · AS–AZ 与涌现窗口", titleEn: "A-Series Finale (AS–AZ) & Crossing the 150B–500B / Ξ_AGI ≥ 1.0 Birth Window", titleZh: "A 系列终局（AS–AZ）：无先验多房间开放世界通关与跨越 150B–500B / Ξ_AGI ≥ 1 窗口", descEn: "Zero-crutch kernel enters unseen unstructured kitchens/labs/workshops with native 1.58-bit ternary paging (20B–60B active), mastering U1/U2 Stage 3 under independent 0 P0 audits.", descZh: "零外助力内核自主进入陌生厨房/实验室/工坊并结合原生 1.58-bit 三值分页，通关 U1/U2 三期验收并跨越 Ξ_AGI ≥ 1 点火线。" },
      { state: "planned", tagEn: "PLANNED · B-SERIES (BA+)", tagZh: "规划 · B 系列真机（BA+）", titleEn: "Real Hardware Sim2Real: Consumer 6-DOF Arm + Ordinary USB Cameras", titleZh: "最终物理锚定（BA+）：真实消费级 6 自由度机械臂 + 普通 USB 摄像头 Sim2Real", descEn: "Deploy PICAT-Vision + Active Probing + Self-Learning Cerebellum + JL/WB-CBF onto real physical hardware (zero industrial F/T sensors, zero mocap) on real unstructured tabletops.", descZh: "将全部软件栈部署至真实消费级 6-DOF 机械臂与普通 USB 摄像头（零工业力矩传感器、零动捕），直面真实物理世界。" }
    ]
  },
  {
    id: "phase-final",
    state: "ultimate",
    codeEn: "FINAL ULTIMATE TASK · CONVERGENCE",
    codeZh: "最终终极任务 · 宏大汇聚",
    badgeEn: "ULTIMATE GOAL · REGIME IV (Ξ_AGI ≥ 1.0)",
    badgeZh: "最终目标 · Regime IV 达成（Ξ_AGI ≥ 1.0）",
    titleEn: "Birth of Open-World AGI (AGI 开放世界诞生)",
    titleZh: "最终任务：AGI（开放世界）诞生",
    descEn: "The falsifiable culmination of all five macro phases: an open-world, self-verifying, self-evolving, physically grounded general intelligence crossing Ξ_AGI ≥ 1.00000 — auditable by mathematics, reproducible on finite local hardware, and laying the safe foundation for Type-I Bounded Physical ASI.",
    descZh: "全部宏观阶段的最终汇聚：在有限本地物理算力上跨越 Ξ_AGI ≥ 1.00000 点火边界，诞生真正面向开放世界、具备零误报自验证、本地自进化与真实物理具身能力的通用人工智能——一切以严格可证伪门限为准，并为 I 型有界物理 ASI 奠定安全基石。",
    tasks: [
      { state: "gate", tagEn: "GATE 1 · OPEN WORLD", tagZh: "验收门 1 · 开放泛化", titleEn: "Zero-Prior Generalization Across Unseen Mechanisms & Domains (U1/U2 Certified)", titleZh: "跨任意未知机构与领域的零先验泛化（通过零提示 U1/U2 认证）", descEn: "Independently masters brand-new mathematical, software, scientific, and physical mechanisms without human per-task rubrics, hints, or hardcoded FSMs.", descZh: "无需人工单题脚本、提示或硬编码状态机，在全新数学、代码、科学与陌生实体机构中自主探测建模并闭环求解。" },
      { state: "gate", tagEn: "GATE 2 · SELF-EVOLUTION", tagZh: "验收门 2 · 安全自演化", titleEn: "Closed-Loop Autonomous Weight & L3 Self-Evolution Under 0% FP Guardrails", titleZh: "零误报安全防线下的权重与 L3 记忆闭环自主演化", descEn: "Proposes new abstractions, expands formal proof & embodied skill vaults (R_auto > 1), updates local weights, and blocks regressions automatically at 0.00% FP.", descZh: "自主提出新概念、扩展形式证明与具身技能库、更新本地权重并在经验证的零误报安全门下自动拦截一切退化与幻觉。" },
      { state: "gate", tagEn: "GATE 3 · EMBODIED", tagZh: "验收门 3 · 物理具身", titleEn: "Safe Real-Time Physical Agency in 90%-Real Godot 4 & Real Hardware (Sim2Real)", titleZh: "90% 真实物理开放世界与真机硬件上的安全实时具身行动", descEn: "Operates continuously in noisy, drifting, deformable multi-room 3D environments and real physical arms with provable whole-body CBF safety and honest infeasibility reporting.", descZh: "在含噪、漂移、多房间非结构化仿真与真实实体机械臂上以可证明全身 CBF 安全边界持续交互，并在物理死局时诚实报告。" },
      { state: "gate", tagEn: "GATE 4 · FALSIFIABILITY", tagZh: "验收门 4 · 公开可证伪", titleEn: "Independent Blind Audit & Pathway to Type-I Bounded Physical ASI", titleZh: "独立盲测审计与通往 I 型有界物理 ASI 之路", descEn: "Every claim compiler-verified in Lean 4 and blindly audited under our Scientific Honesty Covenant — establishing the disciplined bridge toward feasible Type-I Physical ASI.", descZh: "全部能力均经独立盲测、Lean 4 编译器核验与公开复现审计，恪守科学诚实公约，稳健迈向可实现的 I 型有界物理 ASI。" }
    ]
  }
];

const FOOTER_ACCORDION = [
  { titleEn: "Explore Chapters", titleZh: "全站导览", links: [
    { en: "Latest News & Videos", zh: "最新消息与实验视频", route: "news/" },
    { en: "Vision & Covenant", zh: "愿景与诚实公约", route: "vision/" },
    { en: "G-FORT-Σ Architecture", zh: "G-FORT-Σ 系统架构", route: "architecture/" },
    { en: "Pure Lean 4 Proofs", zh: "Lean 4 形式化证明", route: "proofs/" },
    { en: "Autonomous Verification", zh: "零误报自主自验证", route: "verification/" },
    { en: "Embodied 3D Control", zh: "3D 具身物理控制", route: "embodied/" }
  ]},
  { titleEn: "Research Reading Rooms", titleZh: "专题研究与论文", links: [
    { en: "Research Index & Monograph", zh: "《涌现的极限》总览", route: "research/" },
    { en: "Emergence & Cloud Obstructions", zh: "涌现相变与云端障碍", route: "research/emergence/" },
    { en: "AGI Existence & ASI Dichotomy", zh: "AGI 存在性与 ASI 二分", route: "research/existence-asi/" },
    { en: "Macro AGI Mind-Map Roadmap", zh: "宏观 AGI 演进思维导图", route: "roadmap/" }
  ]},
  { titleEn: "Open-Source & Permanent Archive", titleZh: "开源仓库与永久存档", links: [
    { en: "GitHub Repository ↗", zh: "GitHub 开源主仓库 ↗", href: REPO_URL, ext: true },
    { en: "Zenodo Archive (DOI) ↗", zh: "Zenodo 永久存档 (DOI) ↗", href: ZENODO_DOI, ext: true },
    { en: "Master Monograph (PDF) ↗", zh: "总专著 PDF ↗", href: `${REPO_BLOB}/emergence_limits_series/monograph/The_Limits_of_Emergence_Monograph.pdf`, ext: true },
    { en: "Audited JSON Telemetry ↗", zh: "审计 JSON 遥测日志 ↗", href: `${REPO_URL}/tree/main/tier3_live/results`, ext: true }
  ]}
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

const REPRO_COMMANDS = `# Clone ProjectT
git clone https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT.git
cd G-FORT-Sigma-ProjectT

# 1. Verify all pure Lean 4.36.0 Core modules (0 sorryAx)
pwsh -NoProfile -ExecutionPolicy Bypass -File emergence_limits_series\\lean_project\\verify_all_lean.ps1

# 2. Verify Cold OOD oracles & SymPy Emergence Limits theorems (CPU, <5s)
.venv\\Scripts\\python.exe tier3_live\\ood_benchmark_m_i.py
.venv\\Scripts\\python.exe tier3_live\\paper\\verify_emergence_theorems.py

# 3. Run Milestone J Cold OOD Condorcet Verifier (RTX 4080 <= 11.0 GiB VRAM)
.venv\\Scripts\\python.exe -u tier3_live\\run_milestone_j_condorcet_jury_ood.py`;

/* ==========================================================================
   Latest News Video Tracks (Real 30fps H.264 MuJoCo 4.1.0 MP4s · Milestones P–AF)
   ========================================================================== */
const NEWS_VIDEO_TRACKS = [
  {
    id: "af1_drawer",
    pillEn: "AF1 · Drawer Active Probe",
    pillZh: "AF1 · 抽屉主动探测",
    titleEn: "Milestone AF + AF1-Patch (Audit #32): 1-DOF Articulated Sliding Drawer + Physical-Contact Active Micro-Probe & 7-Pt Jacobian WB-CBF",
    titleZh: "里程碑 AF + 补丁（第 32 轮审计）：1-DOF 滑动抽屉 + 真实物理接触主动微探测 & 7 点雅可比全身 CBF",
    descEn: "Zero industrial F/T sensors: the 5-DOF articulated arm performs a genuine physical-contact Galileo micro-probe (280 contact steps) to infer unknown stiction (12.5 N) from pure-RGB displacement before boosting pull force, clearing the drawer to 139.53 mm (+12.09 mm clearance, 0 collisions) while the no-probe baseline stalls at 108.69 mm.",
    descZh: "零工业力矩传感器：5 自由度关节臂先发起真实物理接触主动微探测（280 接触步），仅凭纯 RGB 位移辨识 12.5 N 未知静摩擦阻力后自适应增力拉出抽屉至 139.53 mm（零碰撞，净空 +12.09 mm），而无探测基线仅拉至 108.69 mm 失手。",
    metrics: [
      "Canonical Drawer Pull: 139.53 mm PASS (No-Probe 108.69 mm FAIL)",
      "Active Probe Contact: 280 steps (HIGH_STICTION 2.05 vs CF 1.10)",
      "7-Pt Per-Link Jacobian WB-CBF: ≤ 3.88e-5 vs mj_jac (19/19 0-collision)",
      "AF2 Lean 4 Tree-Sort: 89/89 Vault · AF3 Cold 3D: 2/2 Exact 6/6"
    ],
    videos: [
      {
        src: "assets/news/af1_01_drawer_noprobe.mp4",
        badgeEn: "ABLATION · NO ACTIVE PROBE (108.69 mm FAIL)",
        badgeZh: "消融对照 · 无主动探测（仅 108.69 mm 失败）",
        badgeClass: "rust",
        capEn: "Without Active Galileo Micro-Probing to detect high drawer stiction, the nominal pull stalls short of the opening threshold.",
        capZh: "关闭主动微探测后，无法感知 12.5 N 未知高静摩擦阻力，名义拉力在半程卡滞未能完全拉开抽屉。"
      },
      {
        src: "assets/news/af1_01_drawer_full.mp4",
        badgeEn: "AF1-PATCH FULL · ACTIVE PROBE + 7-PT WB-CBF (PASS)",
        badgeZh: "AF1-Patch 完整闭环 · 主动探测 + 7 点全身 CBF（通过）",
        badgeClass: "sage",
        capEn: "Physical-contact micro-probe identifies HIGH_STICTION (2.05×) and opens the drawer cleanly (139.53 mm, +12.09 mm hazard clearance).",
        capZh: "真实接触微探测辨识高静摩擦（2.05×）并平滑避障，成功拉开抽屉至 139.53 mm（全程零碰撞）。"
      }
    ]
  },
  {
    id: "af1_puck",
    pillEn: "AF1 · Wide-Puck Push",
    pillZh: "AF1 · 不可直抓宽块推运",
    titleEn: "Milestone AF1 (Audit #32): Ungraspable 118 mm Wide-Puck Non-Prehensile Push vs. Top-Grasp-Only Failure",
    titleZh: "里程碑 AF1（第 32 轮审计）：超出夹爪开度的 118 mm 宽方块非抓持推运 vs 顶抓失败对照",
    descEn: "Under prompt \"把宽方块推进目标区\", the 118 mm puck exceeds the gripper's physical opening span (top_grasp_only fails at 301.8 mm). Cross-lab VLM dispatches non-prehensile pushing with physical-contact Active Probe (242 steps, 4/4 multi-seed PASS, 7.47 mm final error, +66.03 mm clearance).",
    descZh: "面对超出两指夹爪物理张开宽度的 118 mm 宽方块，传统顶抓基线彻底失败（误差 301.8 mm）；跨实验室 VLM 自主切换非抓持推运并完成 4/4 多种子全通（落位误差仅 7.47 mm，最小净空 +66.03 mm）。",
    metrics: [
      "Wide-Puck Push Error: 7.47 mm PASS (4/4 multi-seed)",
      "Top-Grasp-Only Ablation: 301.8 mm FAIL",
      "7-Pt Jacobian WB-CBF: +66.03 mm clearance (0 contacts)",
      "Low-Friction CF Specificity: 7.35 mm SMOOTH_SLIDING (1.05×)"
    ],
    videos: [
      {
        src: "assets/news/af1_02_puck_topgrasp.mp4",
        badgeEn: "ABLATION · TOP-GRASP ONLY (301.8 mm FAIL)",
        badgeZh: "消融对照 · 传统顶抓（301.8 mm 失败）",
        badgeClass: "rust",
        capEn: "Standard top-down grasping cannot physically enclose the 118 mm wide puck, failing to move it into the target zone.",
        capZh: "传统自顶向下抓取无法物理包络 118 mm 宽方块，目标区落位彻底失败。"
      },
      {
        src: "assets/news/af1_02_puck_full.mp4",
        badgeEn: "NON-PREHENSILE PUSH + ACTIVE PROBE (7.47 mm PASS)",
        badgeZh: "非抓持推运 + 主动探测（7.47 mm 全通）",
        badgeClass: "sage",
        capEn: "Physical-contact probe estimates sliding friction (2.20×) and pushes the ungraspable wide puck cleanly to 7.47 mm error with 0 collisions.",
        capZh: "主动接触探测辨识摩擦后精准侧推不可直抓宽块入区，误差仅 7.47 mm 且零碰撞。"
      }
    ]
  },
  {
    id: "ae1_5dof",
    pillEn: "AE1 · 5-DOF Articulated Arm",
    pillZh: "AE1 · 5 自由度真实关节臂",
    titleEn: "Milestone AE1 (Audit #31 · Gate 0): Real 5-DOF Articulated Serial-Link Arm + Hard Joint Limits + 12-Layer Real Physics",
    titleZh: "里程碑 AE1（第 31 轮审计 · Gate 0）：真实 5 自由度串联关节臂 + 硬限位 + 12 层真实世界物理",
    descEn: "Replaced Cartesian gantries with a real 5-DOF serial-link arm featuring hard mechanical stops (limited='true'), elliptic friction, 2nd-order dq-coupled backlash, 20+10 ms bidirectional delay, heterogeneous unknown masses (0.18–0.42 kg × 1.8× gravity), cable bias, OU buffeting & CMOS flicker.",
    descZh: "彻底告别笛卡尔龙门架，落地真实 5 自由度串联关节臂并叠加 12 层严苛物理（硬限位、椭圆摩擦、二阶惯性齿隙、双向延迟、随机风扰、未知异质质量与 CMOS 噪声），全身 CBF 将 1,897 步碰撞清零。",
    metrics: [
      "Canonical 5-DOF 12-Layer Physics: 2/2 PASS (6/8 multi-seed)",
      "No-CBF Ablation: 1,897 / 393 hazard contacts (−8.43 mm)",
      "Full Articulated CBF: 0 contacts (+62.17 / +48.46 mm)",
      "AE2 Lean 4: 83/83 Complete BST · AE3: First 3/3 3D Physics"
    ],
    videos: [
      {
        src: "assets/news/ae1_01_5dof_nocbf.mp4",
        badgeEn: "ABLATION · ARTICULATED NO-CBF (1,897 CONTACTS)",
        badgeZh: "消融对照 · 关节臂无 CBF（1,897 碰撞步）",
        badgeClass: "rust",
        capEn: "Without whole-body articulated CBF, the moving steel hazard slams directly into the 5-DOF serial links (1,897 contacts, −8.43 mm).",
        capZh: "关闭全身 CBF 后，高速运动钢球与 5 自由度串联连杆发生 1,897 步真实物理碰撞。"
      },
      {
        src: "assets/news/ae1_01_5dof_full.mp4",
        badgeEn: "GATE 0 · 5-DOF ARTICULATED JL+WB CBF (PASS)",
        badgeZh: "Gate 0 · 5 自由度关节臂 JL+WB CBF（零碰撞）",
        badgeClass: "sage",
        capEn: "Zero hazard, table, clutter, or joint-limit hits across 12 layers of real-world disturbances (+62.17 mm clearance, 0.41°–0.89° final yaw).",
        capZh: "在 12 层真实物理扰动下实现零障碍碰撞、零桌面碰撞、零硬限位撞击（净空 +62.17 mm，偏航误差 < 0.9°）。"
      }
    ]
  },
  {
    id: "ad1_picat",
    pillEn: "AD1 · PICAT Achromatic 3D",
    pillZh: "AD1 · PICAT 无色立体视觉",
    titleEn: "Milestone AD1 (Audit #30): First Live PICAT-Vision Achromatic Stereo-3D Manipulation (Zero Color Cues · \"整理积木\")",
    titleZh: "里程碑 AD1（第 30 轮审计）：首个实机 PICAT-Vision 纯黑白灰无色立体 3D 操作（极简指令“整理积木”）",
    descEn: "Removed all object hue saturation (max_sat ≤ 16.0, 0 sat>55 pixels): legacy chromatic detectors collapse to 0/6 while PICAT symmetric stereo-3D prominence recovers 6/6 neutral silver/pewter/espresso bars & trays cleanly (7/7 multi-seed live PASS, +56.09 mm clearance).",
    descZh: "彻底剥离物体色彩饱和度（max_sat ≤ 16.0）：传统色度检测跌至 0/6，而 PICAT 对称立体 3D 显著度在零色彩提示下精准检出 6/6 银/灰/咖色积木与托盘，多种子 7/7 全胜。",
    metrics: [
      "Achromatic Detection: legacy sat>55 0/6 → PICAT 6/6",
      "Executed ad1_01 Multi-Seed Full: 7/7 PASS (0 contacts)",
      "Zero White-Out Clipping: 0.000% across all 5 cameras",
      "AD3 Live EFBL-SR: First 5/5 Exact Canonical Law 1 (+1.00000)"
    ],
    videos: [
      {
        src: "assets/news/ad1_01_picat_noyaw.mp4",
        badgeEn: "ABLATION · NO WRIST YAW (0/3 BARS FAIL)",
        badgeZh: "消融对照 · 无腕部偏航对准（0/3 失败）",
        badgeClass: "rust",
        capEn: "Without 4-DOF wrist-yaw alignment on rotated neutral-tone bars, the gripper physically jams on bar corners (0/3 placed).",
        capZh: "关闭腕部偏航对准后，夹爪在旋转无色长条积木边角物理卡死（0/3 成功）。"
      },
      {
        src: "assets/news/ad1_01_picat_full.mp4",
        badgeEn: "PICAT ACHROMATIC STEREO-3D + YAW CBF (7/7 PASS)",
        badgeZh: "PICAT 无色立体 3D + 偏航 CBF（7/7 全胜）",
        badgeClass: "sage",
        capEn: "Pure monochrome stereo-3D localization + ghost-free TD hazard CBF aligns all 3 neutral bars cleanly (+56.09 mm clearance, 0 contacts).",
        capZh: "纯无色立体 3D 定位与无鬼影运动避障精准归位全部 3 根中性色积木（+56.09 mm 净空，0 碰撞）。"
      }
    ]
  },
  {
    id: "ac1_dark",
    pillEn: "AC1 · Dark Checker & Backlash",
    pillZh: "AC1 · 暗棋盘与二阶惯性齿隙",
    titleEn: "Milestone AC1 (Audit #29): 0.000% White-Out Dark Checkerboard + 2nd-Order Inertial dq-Coupled Backlash (8/8 Live)",
    titleZh: "里程碑 AC1（第 29 轮审计）：0.000% 过曝暗棋盘格 + 二阶惯性速度耦合齿隙（8/8 实测全通）",
    descEn: "Permanently eliminated overhead camera white-out clipping (0.000% across all 3 cameras, 23.9%–49.3% dark tiles) with strict zero-static-fallback temporal differencing and 8-substep symplectic inertial backlash (8/8 live full PASS, 0.04°–0.49° final yaw).",
    descZh: "三相机全部达成 0.000% 过曝白化（暗格占比 23.9%–49.3%），叠加零静态回退帧差追踪与 8 子步辛积分二阶惯性齿隙，实测 8/8 全胜且最终偏航误差仅 0.04°–0.49°。",
    metrics: [
      "Zero-Torch Process Tree: 9.663 GiB Peak VRAM · 0 OOMs",
      "White-Out Clipping: 99.98% (AB) → 0.000% (AC All 3 Cams)",
      "Multi-Seed Full: 8/8 PASS (+57.04/+53.89 mm, 0.04°–0.49°)",
      "AC2 Lean 4: 75/75 Full-Perm insSort_correct + 4 Super-Theories"
    ],
    videos: [
      {
        src: "assets/news/ac1_01_dark_nocbf.mp4",
        badgeEn: "ABLATION · YAW NO-CBF (HAZARD CONTACT)",
        badgeZh: "消融对照 · 无 CBF（障碍碰撞）",
        badgeClass: "rust",
        capEn: "Under dark unclipped checkerboard and inertial backlash, disabling CBF results in moving steel hazard collisions.",
        capZh: "在暗棋盘格与二阶惯性齿隙工况下关闭 CBF 会导致机械臂与运动钢球发生物理碰撞。"
      },
      {
        src: "assets/news/ac1_01_dark_full.mp4",
        badgeEn: "ZERO-TORCH DARK CHECKER + INERTIAL CBF (8/8 PASS)",
        badgeZh: "零 torch 暗棋盘 + 惯性齿隙 CBF（8/8 全通）",
        badgeClass: "sage",
        capEn: "Strict zero-static-fallback TD + inertial backlash CBF clears all 3 rotated bars onto oriented pads (+57.04 mm clearance, 0 contacts).",
        capZh: "零静态回退帧差追踪与惯性齿隙 CBF 精准归位全部 3 根旋转长条（+57.04 mm 净空，0 碰撞）。"
      }
    ]
  },
  {
    id: "y1_specular",
    pillEn: "Y1 · Specular 5-Way CBF",
    pillZh: "Y1 · 强反光 5 路正交隔离",
    titleEn: "Milestone Y1 (Audit #25): Specular-Glare-ON 5-Way Decentralized Pure-RGB Inter-Arm + Moving-Hazard CBF",
    titleZh: "里程碑 Y1（第 25 轮审计）：强高光反光 5 路 3 因子正交去中心化纯 RGB 双臂 + 动态障碍避障",
    descEn: "Re-enabled harsh specular lighting (headlight specular=0.65, glossy housings=0.55) with zero cross-arm encoder sharing and zero simulator hazard reads. Strictly isolated Moving-Hazard CBF via interarm_cbf_only (0 arm conflicts, 811/264 hazard collisions) vs. full_pure_rgb_cbf (4/4 cubes, 0 contacts).",
    descZh: "重新开启强高光反射灯光（specular=0.65，外壳 0.55），零跨臂编码器共享且零障碍真值读取。5 路正交消融严格隔离动态障碍 CBF：仅开双臂互避发生 811 步障碍碰撞，完整纯 RGB 闭环达成 4/4 方块零碰撞全胜。",
    metrics: [
      "5-Way Separation: 0/2, 0/2, 0/2, 0/2 → 2/2",
      "InterArm-Only Ablation: 0 arm, 811 haz collisions",
      "Full Clearance: +104.70/+12.78 mm (0 contacts)",
      "True-Frustum Tracking: 99.0%–100.0% · 0/31 Fallbacks"
    ],
    videos: [
      {
        src: "assets/news/y1_01_interarm_only.mp4",
        badgeEn: "ABLATION · INTER-ARM ONLY (811 HAZ COLL)",
        badgeZh: "消融对照 · 仅双臂互避（811 步障碍碰撞）",
        badgeClass: "rust",
        capEn: "Isolating Moving-Hazard CBF: arms avoid each other (0 arm conflicts) but suffer 811 hazard collisions (−51.96 mm).",
        capZh: "严格隔离动态障碍防护：双臂彼此零冲突，但与横穿黑球发生 811 步严重物理碰撞（−51.96 mm）。"
      },
      {
        src: "assets/news/y1_01_full.mp4",
        badgeEn: "FULL PURE-RGB CBF · 2/2 PASS (0 CONTACTS)",
        badgeZh: "完整纯 RGB 闭环 · 零碰撞 4/4 全胜",
        badgeClass: "sage",
        capEn: "Specular-robust relative-chroma tracking (99–100% valid) clears both arms and hazard cleanly under glare.",
        capZh: "抗高光相对色度追踪（真视锥有效率 99%–100%）在强反光下零碰撞完成跨区整理与中途重扫。"
      }
    ]
  },
  {
    id: "x1_ghostfree",
    pillEn: "X1 · Ghost-Free 4-Way",
    pillZh: "X1 · 无鬼影 2×2 正交",
    titleEn: "Milestone X1 (Audit #24): Ghost-Free True-Frustum 2/2 4-Way Pure-RGB Inter-Arm + Hazard CBF",
    titleZh: "里程碑 X1（第 24 轮审计）：无鬼影真视锥 2/2 4 路正交去中心化纯 RGB 双臂 + 动态障碍",
    descEn: "Eliminated all 505 mm single-frame ghost detections (in_fov_full_traj RMSE 5.07–6.82 mm) and live-verified 6/6 across all 3 possible 2+2 arm partitions × 2 scenes under minimal prompt \"整理方块\" with physically flown mid-execution rescan.",
    descZh: "彻底消除 505 mm 鬼影误检（真视锥全程 RMSE 5.07–6.82 mm），最小提示词“整理方块”跨实验室 2/2 一致，并在全 3 种可能双臂划分 × 2 场景中实证 6/6 零碰撞全胜。",
    metrics: [
      "4-Way Isolation: 0/2, 0/2, 0/2 → 2/2 (6/6 Partitions)",
      "No-CBF Conflicts: 15,823/15,764 arm → 0",
      "True-Frustum RMSE: 5.07–6.82 mm (0 ghosts)",
      "Live Flown Rescan Err: 1.71–3.89 mm"
    ],
    videos: [
      {
        src: "assets/news/x1_02_nocbf.mp4",
        badgeEn: "ABLATION · OPEN-LOOP NO-CBF (15,764 CONFLICTS)",
        badgeZh: "消融对照 · 开环无 CBF（15,764 冲突步）",
        badgeClass: "rust",
        capEn: "Bowtie-cross scene without CBF crashes immediately (0/4 cubes, 15,764 arm conflicts, 125 hazard contacts).",
        capZh: "蝴蝶结交叉场景关闭 CBF 后双臂剧烈互撞（0/4 方块，15,764 冲突步，125 障碍碰撞）。"
      },
      {
        src: "assets/news/x1_02_full.mp4",
        badgeEn: "FULL GHOST-FREE CBF · 4/4 CUBES (0 CONTACTS)",
        badgeZh: "完整无鬼影纯 RGB CBF · 零碰撞全胜",
        badgeClass: "sage",
        capEn: "Ghost-free decentralized pure-RGB tracking + physically flown rescan clears arms (+72.90 mm) and hazard (+38.11 mm).",
        capZh: "无鬼影去中心化纯 RGB 追踪叠加实体飞离重扫，双臂净空 +72.90 mm、障碍净空 +38.11 mm。"
      }
    ]
  },
  {
    id: "u1_3arm_rescan",
    pillEn: "U1 · 3-Arm 15-DOF Dynamic",
    pillZh: "U1 · 3 臂 15 执行器重扫",
    titleEn: "Milestone U1 (Audit #21): 3-Gripper (15-Actuator) Pure-RGB Moving-Hazard CBF + 3-Cube Mid-Rescan",
    titleZh: "里程碑 U1（第 21 轮审计）：3 机械臂（15 执行器）纯 RGB 动态障碍避障 + 3 方块中途重扫",
    descEn: "Three crossing 5-DOF grippers (15 force actuators, 6 free-body cubes, 5.0× drift) execute \"整理方块\" under unannounced 12.5–17.4 cm Wave-2 cube shifts AND a moving steel hazard tracked 100% by 50 Hz pure-RGB triangulation.",
    descZh: "三台交叉协作 5-DOF 机械臂（15 个力执行器、6 个 5.0× 漂移自由体方块）仅凭“整理方块”指令，同步应对第二波 3 方块 12.5–17.4 cm 突发位移与纯视觉 50 Hz 动态钢球避障。",
    metrics: [
      "3 Grippers / 15 Actuators / 6 Free-Body Cubes",
      "OpenLoop 0/2 → RescanNoCBF 0/2 → Full 2/2",
      "Mid-Rescan Err: 2.53–4.89 mm (17.4 cm shift)",
      "Exact Clearance: +45.36/+63.77 mm (0 contacts)"
    ],
    videos: [
      {
        src: "assets/news/u1_01_3arm_openloop.mp4",
        badgeEn: "ABLATION · OPEN-LOOP NO-CBF (FAIL)",
        badgeZh: "消融对照 · 开环无 CBF（失败）",
        badgeClass: "rust",
        capEn: "Open-loop 3-arm execution misses shifted Wave-2 cubes (3/6 placed) and suffers 56 hazard contacts.",
        capZh: "开环无避障模式下三臂抓空移位方块（仅放 3/6），并与动态障碍发生 56 步碰撞。"
      },
      {
        src: "assets/news/u1_01_3arm_full.mp4",
        badgeEn: "FULL 3-ARM RESCAN + PURE-RGB CBF · 6/6",
        badgeZh: "完整 3 臂重扫 + 纯 RGB 避障 · 6/6 全胜",
        badgeClass: "sage",
        capEn: "All 6 cubes tidied cleanly across 3 arms with 0 arm conflicts, 0 hazard contacts, and 0 unassigned cube contacts.",
        capZh: "三臂协同零冲突、零障碍接触、零未分配方块碰触，精准完成全部 6 方块跨区整理。"
      }
    ]
  },
  {
    id: "t1_3arm_tidy",
    pillEn: "T1 · 3-Arm Deadlock-Free",
    pillZh: "T1 · 无死锁 3 臂“整理方块”",
    titleEn: "Milestone T1 (Audit #20): Deadlock-Free 3-Gripper (15-Actuator) Minimal-Prompt \"整理方块\"",
    titleZh: "里程碑 T1（第 20 轮审计）：无死锁 3 臂 15 执行器极简指令“整理方块”跨实验室共识",
    descEn: "Google Gemma-4-26B jumped from 0/12 (Milestone S) to 12/12 exact color matching, achieving 2/2 strict cross-lab consensus with Qwen4-35B. Table-arbitration + All-Pairs 3D CBF eliminated 7,318 head-on conflict steps on Scene 1.",
    descZh: "Google Gemma-4-26B 从里程碑 S 的 0/12 跃升至 12/12 精准配色，与 Qwen4-35B 达成 2/2 严格共识；桌面仲裁叠加全对 3D CBF 将场景 1 的 7,318 步迎面互撞清零。",
    metrics: [
      "Cross-Lab VLM Consensus: 2/2 (12/12 matches)",
      "Scene 1 Conflicts: 7,318 (−2.51 mm) → 0 (+43.10 mm)",
      "CBF + Arbitration Yields: 1,215 + 1,083 steps",
      "Standalone Multi-Partition Stress: 0/4 → 4/4"
    ],
    videos: [
      {
        src: "assets/news/t1_01_3arm_nocbf.mp4",
        badgeEn: "ABLATION · NO MUTUAL CBF (7,318 CONFLICTS)",
        badgeZh: "消融对照 · 无互避 CBF（7,318 冲突步）",
        badgeClass: "rust",
        capEn: "Without deadlock-free mutual CBF, the 3 crossing arms crash head-on (3/6 cubes, 7,318 conflict steps).",
        capZh: "无死锁互避 CBF 关闭时，三台交叉机械臂迎面锁死相撞（仅放 3/6，7,318 冲突步）。"
      },
      {
        src: "assets/news/t1_01_3arm_full.mp4",
        badgeEn: "DEADLOCK-FREE ALL-PAIRS CBF · 6/6 PASS",
        badgeZh: "无死锁全对 CBF · 6/6 零冲突",
        badgeClass: "sage",
        capEn: "All 3 grippers smoothly yield and place 6/6 cubes with 0 conflicts and +43.10 mm exact geometric clearance.",
        capZh: "三臂平滑避让协同，0 冲突完成全部 6 方块归位，精确几何最小净空 +43.10 mm。"
      }
    ]
  },
  {
    id: "r2_r4_noncubic_dual",
    pillEn: "R2 / R4 · Non-Cubic & Dual-Arm",
    pillZh: "R2 / R4 · 非立方体与双臂互避",
    titleEn: "Milestone R (Audit #18): Asymmetric 108mm Pillar↔28mm Slab Stacking & First Dual-Gripper \"整理方块\"",
    titleZh: "里程碑 R（第 18 轮审计）：108mm 高柱↔28mm 薄片非立方体堆叠 & 首代双臂极简指令“整理方块”",
    descEn: "R2 eliminated cubic-size priors across 108 mm pillars and 28 mm slabs (0 collisions, +94.66 mm clearance); R4 launched minimal-prompt 4-character \"整理方块\" dual-gripper cooperative tidying (6,732 arm conflicts → 0).",
    descZh: "R2 打破正方体尺寸先验，完成 108 mm 高柱与 28 mm 薄片纯视觉 3D 堆叠（+94.66 mm 净空）；R4 首次仅凭 4 字指令“整理方块”驱动双臂互避整理（6,732 冲突步清零）。",
    metrics: [
      "R2 Non-Cubic: 108 mm Pillar ↔ 28 mm Slab (2/2)",
      "R2 Clearance: +94.66 / +82.60 mm (0 contacts)",
      "R4 Dual-Arm Conflicts: 6,732 → 0 (+76.45 mm)",
      "R1 Lean 4 Vault: 36/36 (BinTree mirror_mirror)"
    ],
    videos: [
      {
        src: "assets/news/r2_01_noncubic_full.mp4",
        badgeEn: "R2 · 108mm PILLAR ON 28mm SLAB (2/2)",
        badgeZh: "R2 · 108mm 高柱叠 28mm 薄片（0 碰撞）",
        badgeClass: "sage",
        capEn: "Zero cubic-size or table_z_m prior: overhead + chromaticity side-camera measures asymmetric 3D geometry cleanly.",
        capZh: "零立方体尺寸与桌面高度先验：顶视+侧视归一化色度直接测得异形尺寸并零碰撞堆叠。"
      },
      {
        src: "assets/news/r4_01_dual_tidy_full.mp4",
        badgeEn: "R4 · DUAL-GRIPPER \"整理方块\" (2/2)",
        badgeZh: "R4 · 双臂互避“整理方块”（0 冲突）",
        badgeClass: "prussian",
        capEn: "Reciprocal 3D Mutual-CBF (2,260 interventions) eliminates 6,732 arm-arm conflicts (+76.45 mm clearance).",
        capZh: "双向 3D 互避 CBF（2,260 次干预）将 6,732 步双臂冲突归零，实现 4/4 方块跨区归位。"
      }
    ]
  },
  {
    id: "q2_raised",
    pillEn: "Q2 · Zero-Height 80mm",
    pillZh: "Q2 · 零高度先验 80mm",
    titleEn: "Milestone Q2 (Audit #17): Zero-Height-Prior Pure-RGB + Textured Checkerboard 50 Hz CBF",
    titleZh: "里程碑 Q2（第 17 轮审计）：零高度先验纯 RGB + 棋盘格纹理 50 Hz 运动 CBF 3D 堆叠",
    descEn: "Zero table_z_m reads anywhere in the controller. Dual-view RGB estimates grasp/stack heights directly across a 110 mm tabletop elevation swing while temporal frame differencing tracks the moving 3D steel hazard over checkerboard texture.",
    descZh: "控制器全程零 table_z_m 读取，跨越 110 mm 桌面落差由双视角纯 RGB 估计抓放高度，在棋盘格背景下 50 Hz 帧差避障零碰撞。",
    metrics: [
      "Visual Height Error: 3.70 mm (110 mm swing)",
      "Textured Hazard RMSE: 0.72–2.20 mm",
      "Exact Min Clearance: +75.81/+78.38 mm",
      "No-CBF Ablation: Collision (−0.09 mm)"
    ],
    videos: [
      {
        src: "assets/news/q2_01_nocbf.mp4",
        badgeEn: "ABLATION · NO CBF (FAIL)",
        badgeZh: "消融对照 · 无 CBF（碰撞）",
        badgeClass: "rust",
        capEn: "VisHeight without CBF collides with the moving steel hazard sphere (exact mj_geomDistance = −0.09 mm).",
        capZh: "关闭主动 CBF 后机械臂与动态钢球发生真实物理碰撞（mj_geomDistance = −0.09 mm）。"
      },
      {
        src: "assets/news/q2_01_full_gfort.mp4",
        badgeEn: "FULL G-FORT-Σ · 2/2 PASS",
        badgeZh: "完整 G-FORT-Σ · 零碰撞成功",
        badgeClass: "sage",
        capEn: "Zero-height-prior dual-view RGB + textured 50 Hz motion CBF clears the hazard by +75.81 mm and stacks cleanly.",
        capZh: "零高度先验纯视觉高度估计 + 纹理运动 CBF 以 +75.81 mm 裕度避障并精准堆叠。"
      }
    ]
  },
  {
    id: "p1_tower",
    pillEn: "P1 · 3-Cube Free Tower",
    pillZh: "P1 · 纯 RGB 三层叠塔",
    titleEn: "Milestone P1 (Audit #16): 100% Pure-RGB 50 Hz State-CBF 3-Cube Vertical Tower",
    titleZh: "里程碑 P1（第 16 轮审计）：100% 纯 RGB 50 Hz 状态反馈 CBF 三层自由体叠塔",
    descEn: "Eliminates ALL simulator mocap hazard reads (1.42–2.61 mm stereo pixel RMSE) while building an upright 3-cube free-body vertical tower (RED on GREEN on BLUE) under 5.0× weight drift.",
    descZh: "彻底移除仿真器障碍物真值读取（像素三角测距 1.42–2.61 mm），在 5.0× 质量漂移与零焊接下搭起红-绿-蓝三层自由体高塔。",
    metrics: [
      "Tower Height z_top: 0.3599 m",
      "Pure-RGB 50 Hz Triangulation: 1.42–2.61 mm",
      "Active CBF Interventions: 925 steps",
      "Contacts: 19 (No-CBF) → 0 (G-FORT)"
    ],
    videos: [
      {
        src: "assets/news/p1_01_tower_nocbf.mp4",
        badgeEn: "ABLATION · NO CBF (19 CONTACTS)",
        badgeZh: "消融对照 · 无 CBF（19 次碰撞）",
        badgeClass: "rust",
        capEn: "Without pure-RGB state-feedback CBF, the arm collides 19 steps with the moving hazard sphere.",
        capZh: "无状态反馈 CBF 保护时，机械臂在叠塔运输途中与动态障碍发生 19 步碰撞。"
      },
      {
        src: "assets/news/p1_01_tower_full.mp4",
        badgeEn: "PURE-RGB STATE CBF · 0 CONTACTS",
        badgeZh: "纯 RGB 状态 CBF · 0 碰撞成塔",
        badgeClass: "sage",
        capEn: "925 online CBF interventions keep contacts at 0 while stacking RED on GREEN on BLUE (z_top = 0.3599 m).",
        capZh: "925 次纯像素实时 CBF 干预实现零碰撞，成功搭起三层无焊接自由体高塔。"
      }
    ]
  }
];

/* Top 6 Flagship News Cards (Horizontal Peek Carousel on /news/ and /) */
const NEWS_CARDS = [
  {
    id: "af1_drawer",
    dispatchIdx: 1,
    dateEn: "DEC 17, 2026 · AUDIT #32",
    dateZh: "2026年12月17日 · 第 32 轮审计",
    chip: "MILESTONE AF · GATE 1+2",
    video: "assets/news/af1_01_drawer_full.mp4",
    titleEn: "Drawer & Wide-Puck Active Probe, 89/89 Tree-Sort & Cold 6/6 3D",
    titleZh: "抽屉/宽块主动微探测、89/89 树排序库与冷盲 3D 双 6/6",
    summaryEn: "Physical-contact Active Galileo Micro-Probe infers unknown stiction/friction (19/19 0-collision CBF, 7-pt Jacobian), 89/89 Tree-Sort Lean 4, and 2/2 brand-new cold 6/6 exact 3D laws.",
    summaryZh: "零力矩传感器真实接触主动微探测通关抽屉与 118mm 宽块推运（19/19 零碰撞），Lean 4 树排序扩至 89/89，冷盲 3D 物理首次 2/2 精确 6 参恢复。"
  },
  {
    id: "af1_puck",
    dispatchIdx: 0,
    dateEn: "DEC 17, 2026 · JMLR + AG",
    dateZh: "2026年12月17日 · JMLR + 第一刀 AG",
    chip: "JMLR 31P + CUT 1 AG",
    video: "assets/news/af1_02_puck_full.mp4",
    titleEn: "31p JMLR Flagship Submission & Cut 1 (AG) Zero-FSM Launched",
    titleZh: "31 页 JMLR 旗舰投稿成稿 & 去外助力第一刀（AG）上线",
    summaryEn: "JMLR flagship consolidates 4-lab 14/14 AICc/LOOCV (p=6.10e-5) & 429/429 zero-FP streak; Cut 1 (AG) launches zero-FSM Code-as-Policy & U1 unknown hinged hatch real tests.",
    summaryZh: "31 页 JMLR 旗舰论文汇总 14/14 缩放全胜与 429/429 零误报；第一刀（AG）废除硬编码状态机并启动零提示 U1 未知铰链装置与 90 引理树排序实测。"
  },
  {
    id: "ae1_5dof",
    dispatchIdx: 2,
    dateEn: "DEC 17, 2026 · AUDIT #31",
    dateZh: "2026年12月17日 · 第 31 轮审计",
    chip: "MILESTONE AE · GATE 0",
    video: "assets/news/ae1_01_5dof_full.mp4",
    titleEn: "5-DOF Articulated Arm, 12-Layer Real Physics & 83/83 BST Spec",
    titleZh: "5 自由度真实串联关节臂、12 层物理与 83/83 完整 BST",
    summaryEn: "Gate 0 cleared: real 5-DOF serial links + hard limits + 12-layer disturbances (0 contacts vs 1,897), complete BST Lean 4 spec (83/83), and first 3/3 Joint-EFBL 3D physics.",
    summaryZh: "Gate 0 通关：5 自由度关节臂叠硬限位与 12 层真实物理（1,897 碰撞清零），证毕 83/83 完整 BST 规范，联合 EFBL-SR 首次 3/3 全通 3D 物理。"
  },
  {
    id: "ad1_picat",
    dispatchIdx: 3,
    dateEn: "DEC 17, 2026 · AUDIT #30",
    dateZh: "2026年12月17日 · 第 30 轮审计",
    chip: "MILESTONE AD · PICAT",
    video: "assets/news/ad1_01_picat_full.mp4",
    titleEn: "PICAT-Vision Achromatic Stereo-3D (0/6→6/6) & EFBL-SR 5/5 Law",
    titleZh: "PICAT 纯无色立体 3D（0/6→6/6）与 EFBL-SR 首个 5/5 精确方程",
    summaryEn: "Zero color cues (max_sat ≤ 16): PICAT stereo-3D lifts detection 0/6→6/6 (7/7 live full), BST order-invariant hits 79/79, and live EFBL-SR cracks the 7-milestone 3D wall (+1.00000).",
    summaryZh: "纯黑白灰无色场景下 PICAT 立体视觉实现 0/6→6/6 检出并 7/7 零碰撞归位；Lean 4 BST 扩至 79/79；实机 EFBL-SR 精确攻克 7 里程碑 3D 难题（+1.00000）。"
  },
  {
    id: "ac1_dark",
    dispatchIdx: 4,
    dateEn: "DEC 16, 2026 · AUDIT #29",
    dateZh: "2026年12月16日 · 第 29 轮审计",
    chip: "MILESTONE AC · 4 SUPER-THEORIES",
    video: "assets/news/ac1_01_dark_full.mp4",
    titleEn: "Zero-Torch Tree, Four Super-Theories (36 Lean 4) & 75/75 Sort",
    titleZh: "全栈零 torch、四大超理论（36 定理）与 75/75 插入排序全正确性",
    summaryEn: "100% zero-torch process tree (9.663 GiB, 0 OOM), 0.000% white-out dark checkerboard + inertial backlash (8/8 live), insSort_correct (75/75), and 4 peer-level Super-Theory monographs.",
    summaryZh: "全进程树零 torch 稳控 9.663 GiB（0 OOM），0.000% 过曝暗棋盘格 8/8 全通，证毕完整排列插入排序（75/75），同步发布 36 引理四大超理论专著。"
  },
  {
    id: "y1_specular",
    dispatchIdx: 7,
    dateEn: "DEC 16, 2026 · AUDIT #25",
    dateZh: "2026年12月16日 · 第 25 轮审计",
    chip: "MILESTONE Y · E-GFORT",
    video: "assets/news/y1_01_full.mp4",
    titleEn: "Zero-Fallback 0/31, Specular 5-Way CBF & E-GFORT Monograph",
    titleZh: "0/31 零回退架构、强反光 5 路隔离与 E-GFORT 专刊",
    summaryEn: "Native --reasoning-budget 2800 cuts runtime 1.83×, specular-glare pure-RGB passes 5-way isolation (2/2), and insSort_mem expands the vault to 67/67 + E-GFORT Special Paper.",
    summaryZh: "原生推理预算实现跨实验室 0/31 零回退并提速 1.83×；强高光反光下纯 RGB 5 路正交全通；证毕插入排序元素守恒与 19 引理 E-GFORT 专刊。"
  }
];

/* Chronological Editorial Dispatches (Latest First: JMLR + AG Cut 1 -> AF -> AE -> AD -> AC -> AB -> Z-AA -> Y -> X -> W -> V -> U -> T -> S -> R -> Q -> L-P) */
const NEWS_DISPATCHES = [
  {
    date: "2026-12-17 · LIVE",
    tagEn: "JMLR FLAGSHIP + CUT 1 (AG) LIVE",
    tagZh: "JMLR 31 页旗舰投稿 + 第一刀（AG）实测上线",
    videoId: "af1_puck",
    titleEn: "31-Page JMLR Flagship Submission (14/14 AICc/LOOCV, 429/429 Zero-FP) & Pre-AK Cut 1 (Milestone AG) Launched",
    titleZh: "31 页 JMLR 旗舰论文成稿（14/14 缩放全胜、429/429 零误报）& AK 前去外助力第一刀（里程碑 AG）首轮实测",
    leadEn: "Packaged our complete 31-page JMLR flagship submission (Overleaf jmlr2e bundle + Zenodo v1.1 archive) while formally launching the living Embodied AGI Master Goal Roadmap (Four Crutch-Removal Cuts AG–AJ + Zero-Hint U1/U2 + Dual-Kernel Godot 4 AK–AZ).",
    leadZh: "完成 31 页 JMLR 旗舰投稿（附 Overleaf 官方包与完整可复现档案），并正式启动活体路线图第一刀（里程碑 AG）：彻底废除人工编写的任务状态机，在零提示未知铰链机构（U1）与宽块推运上实测模型自主编写/自修复连续控制代码。",
    bulletsEn: [
      "<strong>JMLR Flagship (31 pp, <code>a7169d2</code>):</strong> Consolidates 9-module Lean 4 (113 theorems, D5/D6 + E-GFORT), 4-lab 14-series Gompertz percolation AICc/LOOCV wins (<strong>14/14, p = 6.10×10⁻⁵</strong>), exact 9-milestone <strong>429/429 zero-FP</strong> streak, and pooled 3D MuJoCo CBF evidence.",
      "<strong>Living Roadmap Upgraded (<code>EMBODIED_AGI_GOAL_MASTER_ROADMAP.md</code>):</strong> Embedded the <strong>Four Crutch-Removal Cuts (AG–AJ)</strong>, mandatory <strong>Zero-Hint U1 (unknown mechanisms) & U2 (slippery leverage vs. honest infeasibility)</strong> real-test benchmarks, and the <strong>Post-AK Dual-Kernel Godot 4.7.2 + MuJoCo 4.1.0</strong> 90%-real-physics open world.",
      "<strong>Honest Cut-1 (AG) Live Telemetry (Pending Audit #33):</strong> Zero-<code>torch</code> run (<code>9.796 GiB</code> VRAM, <code>0</code> OOMs, <code>0/39</code> fallbacks) expanded the live Lean 4 vault to <strong><code>90</code> zero-warning lemmas</strong> (<code>isSorted_cons_of_forall_le</code>), while the first zero-FSM Code-as-Policy synthesis scored an honest <strong><code>0/2</code></strong> on wide-puck & unseen hinged hatch — giving concrete physical telemetry for our next zero-crutch iteration."
    ],
    bulletsZh: [
      "<strong>31 页 JMLR 旗舰投稿（<code>a7169d2</code>）：</strong> 汇集 9 模块 Lean 4（113 定理）、4 实验室 14 组公开缩放曲线 AICc/LOOCV <strong>14/14 全胜（p = 6.10×10⁻⁵）</strong>、连续 9 里程碑 <strong>429/429 零误报</strong>与汇总 3D MuJoCo CBF 实证。",
      "<strong>活体路线图全面升级：</strong> 正式确立 AK 前<strong>去外助力四刀（AG–AJ）</strong>、强制<strong>零提示实测基准 U1（未知陌生机构）/ U2（光滑表面借力 vs 物理死局诚实拒绝）</strong>，以及 AK 后 <strong>Godot 4.7.2 + MuJoCo 4.1.0 双核 90% 真实物理开放世界（AK–AZ）</strong>。",
      "<strong>第一刀（AG）首轮实测诚实播报（待第 33 轮独立审计）：</strong> 全程零 <code>torch</code>（峰值显存 <code>9.796 GiB</code>、<code>0</code> OOM、<code>0/39</code> 回退），Lean 4 树排序库增量扩至 <strong><code>90</code> 条零警告引理</strong>（<code>isSorted_cons_of_forall_le</code>）；首轮完全去状态机代码策略在宽块与未知铰链翻盖上诚实录得 <strong><code>0/2</code></strong>，已捕获真实物理轨迹用于下一轮自修复突破。"
    ],
    reportPath: "tier3_live/EMBODIED_AGI_GOAL_MASTER_ROADMAP.md"
  },
  {
    date: "2026-12-17 · AUDIT #32",
    tagEn: "MILESTONE AF + PATCH · GATE 1+2 BASE",
    tagZh: "里程碑 AF + 补丁 · 第 32 轮审计 · Gate 1+2 底座",
    videoId: "af1_drawer",
    titleEn: "Articulated Drawer & Ungraspable Wide-Puck Active Probe (19/19 0-Collision), 89/89 Tree-Sort Lean 4 & 2/2 Cold 6/6 3D Laws",
    titleZh: "1-DOF 抽屉与不可直抓宽块真实接触主动探测（19/19 零碰撞）、89/89 树排序 Lean 4 与冷盲 3D 物理双 6/6 精确恢复",
    leadEn: "Cleared Gate 1+2 Base across 32 consecutive zero-P0 audits: zero-F/T-sensor physical-contact Active Micro-Probing, true 7-pt per-link Jacobian WB-CBF (≤ 3.88e-5), 89/89 zero-sorryAx Tree-Sort Lean 4, and the first 2/2 brand-new cold 6/6 exact canonical 3D vector physics recoveries.",
    leadZh: "达成连续 32 轮零 P0 审计并通关 Gate 1+2 底座：零力矩传感器真实物理接触主动微探测辨识未知阻力/摩擦、真 7 点逐连杆雅可比全身 CBF、89/89 零 sorryAx 树排序引理库，以及首次在两道全新冷盲 3D 方程上双双实现 6/6 精确标准型恢复。",
    bulletsEn: [
      "<strong>AF1 + AF1-Patch (<code>P0-M1 CLOSED</code>, 19/19 CBF 0-Collision):</strong> 4-way canonical ablation separated <code>top_grasp_only 0/2</code> & <code>no_cbf 0/2</code> → <strong><code>full 2/2</code></strong> (drawer <strong>139.53 mm</strong>, wide-puck <strong>7.47 mm</strong> [4/4 multi-seed]), plus <strong>2/2 canonical (3/4 combined)</strong> low-friction Active-Probe counterfactual specificity; 7-pt Jacobian verified <code>≤ 3.88e-5</code> across 50 random configs.",
      "<strong>AF2 Tree-Sort Lean 4 (89/89 Vault, 0 sorryAx):</strong> <code>Qwen4-35B</code> (0/29 fallbacks) proved <code>myLen_bstToList</code>, <code>myMem_bstToList</code>, and pure zero-axiom <code>myMem_of_bstAll []</code>.",
      "<strong>AF3 First 2/2 Cold 6/6 Exact Canonical 3D Laws:</strong> Joint-<code>Jv</code> EFBL-SR cracked brand-new cold cubic-screened swirl (<strong>+0.99999/+1.00000</strong>, 6/6) and Gaussian quadrupole gyro (<strong>+0.99999/+0.99998</strong>, 6/6). <em>Honest P1s:</em> fair <code>full_no_probe [g=1.0]=1/2</code> (drawer fails 108.69 mm, puck passes 10.19 mm), multi-seed <code>5/8</code>, RAM <code>27.65 GiB</code>."
    ],
    bulletsZh: [
      "<strong>AF1 + AF1-Patch（19/19 全程零碰撞，<code>P0-M1</code> 闭环）：</strong> 4 路消融严格分离顶抓失败（0/2）与无 CBF 碰撞（0/2）→ <strong>完整闭环 2/2</strong>（抽屉 <strong>139.53 mm</strong>、宽块 <strong>7.47 mm</strong> [多种子 4/4]），完成 2/2 基准（综合 3/4）低摩擦反事实特异探测；7 点雅可比 50 组随机位形误差 <code>≤ 3.88e-5</code>。",
      "<strong>AF2 树排序 Lean 4（89/89 库，0 sorryAx）：</strong> <code>Qwen4-35B</code>（0/29 回退）证毕 <code>myLen_bstToList</code>、<code>myMem_bstToList</code> 与零公理 <code>myMem_of_bstAll []</code>。",
      "<strong>AF3 首次 2/2 全新冷盲 6/6 精确 3D 方程：</strong> 联合 EFBL-SR 双双精确还原冷盲立方屏蔽旋涡（<strong>+0.99999</strong>）与高斯四极陀螺（<strong>+0.99999</strong>）。<em>诚实披露：</em> 名义无探测 <code>g=1.0</code> 为 1/2（抽屉仍失败，宽块可通过）、多种子 5/8、内存 27.65 GiB。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_af_patch_af1_report.json"
  },
  {
    date: "2026-12-17 · AUDIT #31",
    tagEn: "MILESTONE AE · GATE 0 CLEARED",
    tagZh: "里程碑 AE · 第 31 轮审计 · Gate 0 通关",
    videoId: "ae1_5dof",
    titleEn: "5-DOF Articulated Serial-Link Arm + Hard Joint Limits + 12-Layer Real Physics, Complete BST Lean 4 (83/83) & First 3/3 3D Physics",
    titleZh: "5 自由度真实串联关节臂 + 硬限位 + 12 层真实物理（Gate 0）、83/83 完整 BST 规范与首个 3/3 耦合 3D 物理全通",
    leadEn: "Cleared Gate 0 by moving off Cartesian gantries onto a 5-DOF articulated serial-link arm under 12 stacked real-world disturbances, completed full BST order+membership verification in Lean 4 (83/83), and achieved our first 3/3 sweep on coupled 3D vector physics.",
    leadZh: "正式跨越 Gate 0：落地真实 5 自由度串联关节臂并叠加 12 层物理扰动；纯 Lean 4 证毕二叉搜索树完整有序+成员规范（83/83）；联合 EFBL-SR 首次实现耦合 3D 矢量物理 3/3 全通。",
    bulletsEn: [
      "<strong>AE1 5-DOF Articulated Arm + 12-Layer Real Physics (Gate 0):</strong> <code>no_yaw 0/2</code> | <code>artic_no_cbf 0/2</code> (1,897/393 contacts) → <strong><code>full 2/2</code></strong> (0 hazard/table/clutter/joint-limit hits, +62.17/+48.46 mm; 6/8 multi-seed with 1 real collision on seed 19904 honestly disclosed).",
      "<strong>AE2 & AE3:</strong> Proved <code>bstMem_insert</code>, <code>bstSize_insert_le</code> & <strong><code>insertBST_correct</code></strong> (83/83 vault, 0 sorryAx); Joint-<code>Jv</code> EFBL-SR swept <strong>3/3</strong> coupled 3D laws (+1.00000 canonical 5/5, +0.99073, cold +0.99697) inside <code>9.663 GiB</code> VRAM."
    ],
    bulletsZh: [
      "<strong>AE1 5 自由度关节臂 + 12 层真实物理（Gate 0）：</strong> 无 CBF 撞击 1,897/393 步 → <strong>完整闭环 2/2</strong>（零障碍/桌面/杂物/硬限位撞击，+62.17/+48.46 mm；诚实披露 6/8 多种子噪声压测及 1 例碰撞）。",
      "<strong>AE2 与 AE3：</strong> 证毕 <code>bstMem_insert</code> 与完整 <strong><code>insertBST_correct</code></strong>（83/83 零 sorryAx）；联合 EFBL-SR 在 <code>9.663 GiB</code> 显存内首次实现 3D 矢量物理 <strong>3/3 全通</strong>（+1.00000 / +0.99073 / 冷盲 +0.99697）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_ae_articulated_jlim_bstfull_jointefbl3d_report.json"
  },
  {
    date: "2026-12-17 · AUDIT #30",
    tagEn: "MILESTONE AD · PICAT + EFBL-SR",
    tagZh: "里程碑 AD · 第 30 轮审计 · PICAT 与 EFBL-SR",
    videoId: "ad1_picat",
    titleEn: "First Live PICAT-Vision Achromatic Stereo-3D (0/6 → 6/6), Lean 4 BST Order-Invariant (79/79) & First 5/5 Exact EFBL-SR Law",
    titleZh: "首个实机 PICAT 无色立体 3D 操作（0/6→6/6）、79/79 BST 有序不变量与实机 EFBL-SR 首个 5/5 精确 3D 方程",
    leadEn: "Eliminated all chromatic color cues (max_sat ≤ 16.0) under true minimal prompt \"整理积木\" where legacy detectors fail 0/6 and PICAT stereo-3D hits 6/6 (7/7 multi-seed), proved BST order preservation, and cracked the 7-milestone 3D physics wall to +1.00000 exact 5/5.",
    leadZh: "在纯无色中性灰场景与极简指令“整理积木”下以 PICAT 立体视觉实现 0/6 → 6/6 感知飞跃（7/7 多种子全胜），Lean 4 首次证毕 BST 有序不变量（79/79），实机 EFBL-SR 精确攻克困扰 7 个里程碑的 3D 物理墙（5/5 标准型，+1.00000）。",
    bulletsEn: [
      "<strong>AD1 PICAT Achromatic Stereo-3D (7/7 Live Full):</strong> <code>legacy_sat55 = 0/6 → PICAT = 6/6</code> with 0.000% white-out across 5 cameras, ghost-free TD, and strict VLM gate blocking <code>ad1_02</code> disagreement (0 silent fallback).",
      "<strong>AD2 & AD3:</strong> Proved <code>bstAll_insert []</code> & <code>insertBST_isBST</code> (79/79 vault); live EFBL-SR cracked carry-over Law 1 (V–AC wall) to <strong>+1.00000 exact 5/5 canonical</strong>."
    ],
    bulletsZh: [
      "<strong>AD1 PICAT 无色立体视觉（7/7 全胜）：</strong> 传统色度法 0/6 → PICAT 立体显著度 6/6，5 相机 0.000% 过曝，严格共识门如实拦截 <code>ad1_02</code> 分歧（零静默回退）。",
      "<strong>AD2 与 AD3：</strong> 证毕 <code>bstAll_insert []</code> 与 <code>insertBST_isBST</code>（79/79 库）；实机 EFBL-SR 将 V–AC 七里程碑物理难题精确还原至 <strong>+1.00000（5/5 标准型）</strong>。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_ad_picat_bst_efbl3d_report.json"
  },
  {
    date: "2026-12-16 · AUDIT #29",
    tagEn: "MILESTONE AC + 4 SUPER-THEORIES",
    tagZh: "里程碑 AC + 四大超理论 · 第 29 轮审计",
    videoId: "ac1_dark",
    titleEn: "100% Zero-Torch Tree (9.663 GiB), 0.000% White-Out Dark Checkerboard (8/8), insSort_correct (75/75) & 36-Theorem Four Super-Theories",
    titleZh: "100% 零 torch 进程树（9.663 GiB）、0.000% 过曝暗棋盘 8/8 全胜、75/75 插入排序全正确性与 36 定理四大超理论",
    leadEn: "Purged PyTorch from the entire inference/simulation tree (0 OOMs, 0/30 fallbacks), eliminated camera white-out clipping (0.000%) under 2nd-order inertial backlash, proved complete multiset-permutation insSort_correct (75/75), and published our 36-lemma Four Super-Theories.",
    leadZh: "全推理与仿真进程树 100% 清除 PyTorch（峰值显存 9.663 GiB，0 OOM），三相机 0.000% 过曝暗棋盘格与二阶惯性齿隙实测 8/8 全胜，Lean 4 证毕插入排序完整多重集排列规范（75/75），同步发布 36 引理四大超理论专著。",
    bulletsEn: [
      "<strong>Four Peer-Level Super-Theories (36 Pure-Constructive Lean 4 Lemmas, 0 sorryAx):</strong> Released <code>MT-BR-AGI</code> (12), <code>AEI-G-FORT</code> (9), <code>EFBL-SR</code> (8) & <code>PICAT-Vision</code> (7) plus our Open-World 3D Engine Plan.",
      "<strong>AC1 & AC2:</strong> 0.000% white-out dark checkerboard + 8-substep symplectic inertial backlash passed <strong>8/8 live full</strong> (+57.04/+53.89 mm, 0.04°–0.49°); proved <code>insSort_count</code> & <strong><code>insSort_correct</code></strong> (75/75 vault, 0 Classical.choice)."
    ],
    bulletsZh: [
      "<strong>四大同行级超理论（36 条纯构造 Lean 4 引理，0 sorryAx）：</strong> 同步发表 <code>MT-BR-AGI</code>（12）、<code>AEI-G-FORT</code>（9）、<code>EFBL-SR</code>（8）与 <code>PICAT-Vision</code>（7）专著及 3D 引擎路线规划。",
      "<strong>AC1 与 AC2：</strong> 0.000% 过曝暗棋盘与二阶惯性齿隙实测 <strong>8/8 全胜</strong>（+57.04/+53.89 mm）；自主证毕 <code>insSort_count</code> 与完整 <strong><code>insSort_correct</code></strong>（75/75 库，零选择公理）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_ac_zerotorch_darkchecker_fullperm_paramtie3d_report.json"
  },
  {
    date: "2026-12-16 · AUDIT #28",
    tagEn: "MILESTONE AB · SORTEDNESS CRACKED",
    tagZh: "里程碑 AB · 第 28 轮审计 · 破 6 里程碑排序墙",
    videoId: "ac1_dark",
    titleEn: "Zero-OOM Low-RAM 4-Pin Orchestrator (9.667 GiB, 25m39s), insSort_sorted Proved (71/71) & Monomial-Free Gemma-4 3D (+0.99997)",
    titleZh: "零 OOM 低内存 4 针脚调度（9.667 GiB / 25m39s）、终结 6 里程碑排序有序性墙（71/71）与无单项式提示 3D 物理（+0.99997）",
    leadEn: "Eliminated CUDA OOMs completely (9.667 GiB peak, Qwen4 +25.8% to 45.48 tok/s), shattered the 6-milestone V2–AA2 insSort_sorted wall in zero-import Lean 4 (71/71 vault), and recovered +0.99997 3D rational physics via monomial-free Gemma-4.",
    leadZh: "彻底消除 CUDA OOM（峰值 9.667 GiB，Qwen4 提速 25.8% 至 45.48 tok/s），一举攻克横跨 V2–AA2 六个里程碑的插入排序有序性墙（71/71 库），Google Gemma-4 无单项式提示拿下 3D 有理物理 +0.99997。",
    bulletsEn: [
      "<strong>AB2 End-to-End Insertion Sort Sortedness (71/71 Vault):</strong> Proved autonomous sub-lemma <code>isSorted_cons_of_head_le []</code>, <code>insertNat_sorted</code> & <strong><code>insSort_sorted</code></strong> (Attempt 1, zero grind/Classical.choice).",
      "<strong>AB1 & AB3:</strong> Load-coupled two-body backlash passed 8/8 live full (0.00–1.17 mm XY, 11 live <code>ABORT_UP</code> saves); <code>Gemma-4-26B</code> R2 recovered Law 1 at <strong>+0.99997</strong> with zero monomial hints."
    ],
    bulletsZh: [
      "<strong>AB2 插入排序端到端有序性证毕（71/71 库）：</strong> 自主猜想证毕 <code>isSorted_cons_of_head_le []</code>、<code>insertNat_sorted</code> 与 <strong><code>insSort_sorted</code></strong>（一次通过，零选择公理）。",
      "<strong>AB1 与 AB3：</strong> 负载耦合双体齿隙 8/8 实测全通（XY 误差 0.00–1.17 mm，11 次主动避险）；<code>Gemma-4-26B</code> 无单项式提示恢复 3D 方程达 <strong>+0.99997</strong>。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_ab_lowram_twobody_inssort_neutral3d_report.json"
  },
  {
    date: "2026-12-16 · AUDITS #26–27",
    tagEn: "MILESTONES Z–AA + Ξ_AGI MONOGRAPH",
    tagZh: "里程碑 Z–AA + Ξ_AGI 临界数专著 · 第 26–27 轮审计",
    videoId: "y1_specular",
    titleEn: "Universal AGI Criticality Number (Ξ_AGI, 13 Lean 4 Theorems), Feasibility Manifold & 12/12 Repeatable 4-DOF Oriented-Pad Yaw",
    titleZh: "通用 AGI 临界点火数（Ξ_AGI · 13 条 Lean 4 定理）、可行流形导航器与 12/12 可复现 4-DOF 偏航对准操作",
    leadEn: "Published the Ξ_AGI Lawson ignition criterion monograph + Log-Ξ geodesic navigator, upgraded manipulation to 4-DOF wrist-yaw under cheap-servo backlash & 20 ms FIFO delay (12/12 repeatable oriented pads, 0.00°–0.41° final yaw), and eliminated all KV-cache truncations (0/22).",
    leadZh: "发布通用 AGI 临界数 Ξ_AGI 劳森判据专著与对数势测地线导航器；落地廉价舵机 20 ms 延迟+执行器齿隙下的 4-DOF 腕部偏航控制（12/12 旋转矩形垫精确对准，偏航误差 0.00°–0.41°），并清零 KV 截断（0/22）。",
    bulletsEn: [
      "<strong>Universal AGI Criticality Number (<code>AGI_CRITICALITY_THEOREM.lean</code>, 13 Theorems):</strong> Mechanized exact ignition boundary <code>Ξ_AGI = 1.00000</code>, zero-weakest-link annihilation, 6 feasibility bounds, and steepest-ascent ignition navigator.",
      "<strong>Z1 → AA1 Oriented-Pad Yaw (12/12 Multi-Seed Live):</strong> Pure-RGB 2D PCA aligns rotated bars onto rotated rectangular pads with 0 hazard contacts (+54.47..+65.22 mm clearance, 0.00°–0.41° yaw)."
    ],
    bulletsZh: [
      "<strong>通用 AGI 临界点火数（13 条纯构造定理）：</strong> 形式化证明 <code>Ξ_AGI = 1.00000</code> 点火相变边界、零短板归零定理、6 重耦合可行界与对数势最速上升导航器。",
      "<strong>Z1 → AA1 偏航对准（12/12 多种子复现）：</strong> 纯 RGB 2D PCA 同时对准旋转长条与旋转矩形目标垫，零碰撞（净空 +54.47..+65.22 mm，偏航误差 0.00°–0.41°）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_aa_backlash_inssort_26ray3d_report.json"
  },
  {
    date: "2026-12-16 16:50",
    tagEn: "MILESTONE Y + E-GFORT · AUDIT #25",
    tagZh: "里程碑 Y + E-GFORT 专刊 · 第 25 轮审计",
    videoId: "y1_specular",
    titleEn: "Zero-Fallback Reasoning (0/31, 1.83× Faster), Specular 5-Way Pure-RGB CBF & 67/67 Lean 4 Vault",
    titleZh: "0/31 零回退推理提速 1.83×、强反光 5 路纯 RGB 全隔离、67/67 插入排序守恒证明与 E-GFORT 专刊",
    leadEn: "Wired native --reasoning-budget 2800 into Atlas v3 (cutting fallbacks to 0/31 and runtime 45.3% to 44m41s), passed 5-way orthogonal isolation under harsh specular glare, proved Insertion Sort element preservation, and released the 19-lemma E-GFORT Unified Theory Special Paper.",
    leadZh: "接入 llama-server 原生 --reasoning-budget 2800 将跨实验室回退压至 0/31（整场耗时缩短 45.3% 至 44 分 41 秒）；强反光下完成 5 路正交纯 RGB 隔离；证毕插入排序元素守恒扩库至 67/67，并发布 E-GFORT 具身统一理论专刊。",
    bulletsEn: [
      "<strong>Zero-Fallback Architecture:</strong> <code>Gemma-4: 0/6</code>, <code>Qwen4: 0/25</code> fallbacks (<strong>0/31 = 0.00%</strong>) inside <code>10.1914 GiB < 11.0 GiB</code> physical VRAM (27 fallback retries eliminated).",
      "<strong>Y1 Specular-Glare 5-Way Pure-RGB (0/2 × 4 → 2/2):</strong> Strictly isolated Moving-Hazard CBF (<code>interarm_cbf_only</code>: 0 arm, 811/264 hazard collisions vs. <strong><code>full_pure_rgb_cbf</code> 2/2</strong>: 4/4 cubes, 0 contacts, +104.70/+12.78 mm & +84.49/+43.52 mm, 99–100% true-frustum tracking).",
      "<strong>Y2 Insertion Sort Element Preservation (67/67 Vault) + E-GFORT Paper:</strong> Autonomously proved <code>insertNat_mem</code> & <code>insSort_mem</code> (Attempt 1, zero grind/Classical.choice) + published <code>EMBODIED_AGI_THEOREM.lean</code> (18+1 lemmas, <strong>113</strong> authored theorems total). <em>Honest walls:</em> <code>insSort_sorted</code> (0/2) and cold unseen 3D helical-shear law Y3 (0/2)."
    ],
    bulletsZh: [
      "<strong>0/31 零回退提速 1.83×：</strong> <code>Gemma-4 0/6</code>、<code>Qwen4 0/25</code> 零回退，峰值物理显存 <code>10.1914 GiB < 11.0 GiB</code>，消除 27 次冗余重试将总时长压至 44m41s。",
      "<strong>Y1 强反光 5 路正交隔离（0/2 × 4 → 2/2）：</strong> 首次以 <code>interarm_cbf_only</code>（0 臂冲突、811/264 步障碍碰撞）严格隔离动态障碍防护；<strong>完整闭环 2/2 全胜</strong>（0 接触，净空 +104.70/+12.78 mm，真视锥跟踪率 99%–100%）。",
      "<strong>Y2 插入排序元素守恒（67/67 库）+ E-GFORT 专刊：</strong> 一次证毕 <code>insertNat_mem</code> 与 <code>insSort_mem</code>（零 grind/选择公理），同步发布 19 引理 E-GFORT 统一理论专刊（核心定理达 <strong>113 条</strong>）。<em>诚实前沿墙：</em> <code>insSort_sorted</code>（0/2）与冷盲 3D 螺旋剪切方程 Y3（0/2）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_y_reasoning_budget_5way_inssort_cold3d_report.json"
  },
  {
    date: "2026-12-16 15:24",
    tagEn: "MILESTONE X · AUDIT #24",
    tagZh: "里程碑 X · 第 24 轮审计",
    videoId: "x1_ghostfree",
    titleEn: "Ghost-Free 2/2 4-Way Pure-RGB Inter-Arm + Hazard CBF & Exact 4-Param 3D Octupole Recovery",
    titleZh: "无鬼影 2/2 4 路纯 RGB 双臂+障碍避障、62/62 全定义引理库与精确 4 参 3D 八极物理方程恢复",
    leadEn: "Eliminated all 505 mm ghost detections (6/6 across all possible arm partitions) and achieved the first exact symbol-for-symbol 4-parameter canonical recovery of non-separable 3D octupole physics via strictly in-box SymPy sparse MDL pruning.",
    leadZh: "彻底根除 505 mm 视觉鬼影误检并在全 6 组双臂划分下零碰撞全胜；首次仅凭盒内 SymPy 稀疏 MDL 剪枝精确还原 4 参不可分 3D 八极物理方程。",
    bulletsEn: [
      "<strong>X1 Ghost-Free 2×2 Orthogonal (2/2 + 6/6 Partitions):</strong> <code>open_loop_no_cbf</code> & <code>rescan_no_cbf</code> (15,823/15,764 arm conflicts) & <code>open_loop_with_cbf</code> (2/4) → <strong><code>full_pure_rgb_cbf</code> 2/2</strong> (0 contacts, +107.00/+26.69 mm, in-FOV RMSE 5.07–6.82 mm, 0 ghosts).",
      "<strong>X3 Exact 4-Param 3D Octupole (+1.00000 OOD R²):</strong> Strictly in-box SymPy backward MDL pruning collapsed Qwen4 R2's 7-param superset into exact 4-param <code>ax = c5*vx + (c1*x + c2*y*z)/(c0*r**2 + 1)</code> (all 4 constants within 0.17–0.55%).",
      "<strong>X2 Full-Def Context (62/62 Vault):</strong> Fixed multi-line <code>def</code> truncation, unlocking cross-milestone reuse of Milestone W's <code>insertNat_cons</code>."
    ],
    bulletsZh: [
      "<strong>X1 无鬼影 4 路正交（2/2 + 6/6 全划分）：</strong> 无 CBF 发生 15,823/15,764 步互撞 → <strong>完整闭环 2/2 零碰撞</strong>（真视锥 RMSE 5.07–6.82 mm，0 鬼影，全 3 种双臂划分 6/6 复现）。",
      "<strong>X3 精确 4 参 3D 八极物理（+1.00000 OOD R²）：</strong> 严格盒内 SymPy 稀疏 MDL 剪枝自动将 7 参超集收敛为逐符号精确的 4 参方程，4 个物理常数误差仅 0.17–0.55%。",
      "<strong>X2 全定义上下文修复（62/62 库）：</strong> 修复多行 <code>def</code> 截断并实现跨里程碑复用 <code>insertNat_cons</code>。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_x_ghostfree4way_inssort_parsim3d_report.json"
  },
  {
    date: "2026-12-16 13:11",
    tagEn: "MILESTONE W · AUDIT #23",
    tagZh: "里程碑 W · 第 23 轮审计",
    videoId: "x1_ghostfree",
    titleEn: "Specular-Robust 2×2 Orthogonal Pure-RGB Inter-Arm CBF & Task-Agnostic 3D Octupole Discovery",
    titleZh: "抗高光 2×2 4 路正交纯 RGB 互避、61/61 零警告库与通用特征 3D 八极物理突破",
    leadEn: "Replaced absolute RGB thresholds with relative-chroma masks lifting true-frustum tracking to 99.9%–100.0%, and achieved dual-lab +0.99997 / +0.99999 OOD R² on non-separable 3D octupole physics using strictly generic degree-2 OLS diagnostics.",
    leadZh: "以相对色度掩码将真视锥跟踪率拉升至 99.9%–100.0%，并仅凭通用二次特征筛查双双在不可分 3D 八极方程上取得 +0.99997 / +0.99999 OOD R²。",
    bulletsEn: [
      "<strong>W1 Full 2×2 Orthogonal Isolation:</strong> Strictly separated rescan & CBF on <code>w1_01</code> (10,839 conflicts → 0, +115.28 mm, 4/4 cubes); honestly reported <code>w1_02</code> Wave-2 20 mm blob merge (fixed cleanly in Milestone X).",
      "<strong>W3 Generic-Diagnostic 3D Octupole:</strong> Both <code>Qwen4-35B</code> (+0.99997) and <code>Gemma-4-26B</code> (+0.99999) independently solved 3D octupole OOD extrapolation with zero custom probes (6-param superset)."
    ],
    bulletsZh: [
      "<strong>W1 完整 2×2 正交消融：</strong> 在 <code>w1_01</code> 上严格分离重扫与避障贡献（10,839 冲突步 → 0，+115.28 mm）；诚实披露 <code>w1_02</code> 移位合并缺陷（已在 X1 彻底修复）。",
      "<strong>W3 通用诊断 3D 八极发现：</strong> 阿里与 Google 双实验室在零任务定制探针下分别取得 +0.99997 与 +0.99999 泛化精度。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_w_complete_inssort_4way_3dgeneric_report.json"
  },
  {
    date: "2026-12-16 11:30",
    tagEn: "MILESTONE V + PATCH · AUDIT #22",
    tagZh: "里程碑 V + 补丁 · 第 22 轮审计",
    videoId: "x1_ghostfree",
    titleEn: "100% Decentralized Pure-RGB Inter-Arm CBF, Physically Flown Rescan, insSort_len (59/59) & 3D Yukawa",
    titleZh: "100% 去中心化纯 RGB 臂间互避、实体飞离重扫、首个排序性质证明（59/59）与各向异性 3D 物理",
    leadEn: "Eliminated continuous cross-arm encoder sharing and snapshot teleportation (arms physically fly off-camera under MuJoCo forces), proved Insertion Sort length preservation, and cracked anisotropic 3D Yukawa drag (+1.00000).",
    leadZh: "彻底移除跨臂连续编码器共享与瞬移快照（双臂真实受驱飞离相机视野完成重扫），自主证毕插入排序长度守恒（59/59 库）与各向异性 3D 汤川力（+1.00000）。",
    bulletsEn: [
      "<strong>V1 Decentralized Pure-RGB Inter-Arm:</strong> Arm 1 sees Arm 2 strictly via 50 Hz dual-view RGB; patched park-CBF achieved 4/4 cubes, 0 conflicts (+38.89 mm) vs. 10,838 conflicts without CBF.",
      "<strong>V2 & V3:</strong> Proved 4/5 on Attempt 1 (<code>myMap_myApp</code>, <code>myLen_myMap</code>, <code>myMap_myRev</code>, <strong><code>insSort_len</code></strong>; 59/59 0-warning vault) + Google <code>Gemma-4</code> cracked 3D anisotropic Yukawa (+1.00000)."
    ],
    bulletsZh: [
      "<strong>V1 去中心化纯 RGB 互避：</strong> 双臂仅经 50 Hz 纯 RGB 相互定位并实体飞离重扫，将 10,838 冲突步归零（+38.89 mm 净空）。",
      "<strong>V2 与 V3：</strong> 一次证毕 4/5（含高阶 <code>myMap</code> 与插入排序 <strong><code>insSort_len</code></strong>，59/59 零警告）；Google <code>Gemma-4</code> 零模板恢复 3D 各向异性汤川力（+1.00000）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_v_pure_rgb_interarm_inssort_3dnonsep_report.json"
  },
  {
    date: "2026-12-16 08:23",
    tagEn: "MILESTONE U + PATCH · AUDIT #21",
    tagZh: "里程碑 U + 补丁 · 第 21 轮审计",
    videoId: "u1_3arm_rescan",
    titleEn: "3-Arm 15-Actuator Pure-RGB Hazard + Rescan (2/2), 5/5 Lean 4 (myRev_myRev, 51/51) & 3D Vector Physics (+1.00000)",
    titleZh: "3 臂 15 执行器纯 RGB 动态避障重扫（2/2）、5/5 攻克反转对合 5 里程碑墙（51/51）与 3D 矢量物理双满贯",
    leadEn: "Unified 3-gripper dynamic rescan with 50 Hz pure-RGB moving-hazard CBF (0 contacts), shattered the 5-milestone myRev_myRev & four_mul_sumCube walls (5/5 main theorems), and achieved 2/2 zero-template coupled 3D vector physics at +1.00000 / +1.00000.",
    leadZh: "三臂协同零碰撞应对 3 方块突发位移与纯视觉动态钢球；纯 Lean 4 5/5 全通攻克困扰 5 个里程碑的反转对合与立方和墙；首次零模板耦合 3D 矢量物理双双达到 +1.00000。",
    bulletsEn: [
      "<strong>U1 3-Arm Dynamic Rescan + Pure-RGB Hazard (2/2):</strong> <code>OpenLoop 0/2 → RescanNoCBF 0/2 → Full 2/2</code> (6/6 cubes, 0 arm/hazard/unassigned contacts, 2.53–4.89 mm mid-rescan across 17.4 cm shifts).",
      "<strong>U2 Lean 4 5/5 (51/51 0-Warning Vault):</strong> Proved <code>four_mul_sumCube</code> (4-milestone O→R→T→U chain), <code>myApp_nil_right</code>, <code>myRev_myApp</code>, <strong><code>myRev_myRev</code></strong>, and <code>treeSize_eq_leaves_plus_internal</code>.",
      "<strong>U3 Coupled 3D Vector Physics (2/2 at +1.00000):</strong> <code>Qwen4-35B</code> zero-template recovered 3D Plummer gravity (+1.00000) and exact canonical 3D Lorentz magnetic trap (+1.00000, −624.25-nat R2 jump)."
    ],
    bulletsZh: [
      "<strong>U1 3 臂动态重扫+纯 RGB 避障（2/2）：</strong> 零臂间冲突、零障碍碰撞、零误碰未分配方块，精准重扫 17.4 cm 突发位移（误差 2.53–4.89 mm）。",
      "<strong>U2 Lean 4 5/5 全通（51/51 零警告）：</strong> 证毕 <code>four_mul_sumCube</code>（跨 4 里程碑复利链）、<code>myRev_myApp</code>、<strong><code>myRev_myRev</code></strong> 与二叉树定理。",
      "<strong>U3 耦合 3D 矢量物理（2/2 +1.00000）：</strong> <code>Qwen4-35B</code> 零模板恢复 3D 普朗默引力与精确标准型 3D 洛伦兹磁阱（R2 跃升 −624.25 nat）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_u_3arm_dyn_rescan_list_3dphys_report.json"
  },
  {
    date: "2026-12-16 07:33",
    tagEn: "MILESTONE T · AUDIT #20",
    tagZh: "里程碑 T · 第 20 轮审计",
    videoId: "t1_3arm_tidy",
    titleEn: "Deadlock-Free 3-Gripper \"整理方块\" (2/2), Nicomachus's Theorem (42/42 0-Warning) & 2/2 2D Vector Physics",
    titleZh: "无死锁 3 臂“整理方块”全胜（2/2）、一次证毕尼科马霍斯定理（42/42 零警告）与 2D 矢量物理全通",
    leadEn: "Lifted Gemma-4 from 0/12 to 12/12 exact color-matching for 2/2 3-arm consensus, proved Nicomachus's Theorem on Attempt 1, and solved 2/2 coupled 2D vector physics laws.",
    leadZh: "Gemma-4 配色由 0/12 跃升至 12/12 达成 3 臂跨实验室共识，自主证毕尼科马霍斯立方和定理并将引理库清零全部警告（42/42），同时攻克 2/2 耦合 2D 矢量物理方程。",
    bulletsEn: [
      "<strong>T1 Deadlock-Free 3-Arm (2/2 + 4/4 Stress):</strong> Eliminated 7,318 head-on conflicts on Scene 1 (+43.10 mm clearance) and widened Scene 2 clearance 2.86× to +26.45 mm.",
      "<strong>T2 Nicomachus's Theorem (42/42 0-Warning):</strong> Autonomously conjectured/proved <code>sumTo_sq_succ</code> (reusing Milestone O's <code>two_mul_sumTo</code>) then proved <strong><code>sumCube_eq_sumTo_sq</code></strong> on Attempt 1.",
      "<strong>T3 Coupled 2D Vector Physics (2/2):</strong> <code>Gemma-4-26B</code> solved both central Lorentz (+0.99989) and magnetic Coriolis (+0.99690 via R2 drag-sign fix)."
    ],
    bulletsZh: [
      "<strong>T1 无死锁 3 臂（2/2 + 4/4 压测）：</strong> 场景 1 清零 7,318 冲突步（+43.10 mm），场景 2 净空扩大 2.86× 至 +26.45 mm。",
      "<strong>T2 尼科马霍斯定理（42/42 零警告）：</strong> 自主猜想证毕 <code>sumTo_sq_succ</code> 并一次证毕 <strong><code>sumCube_eq_sumTo_sq</code></strong>。",
      "<strong>T3 耦合 2D 矢量物理（2/2）：</strong> <code>Gemma-4-26B</code> 全通中心洛伦兹势阱（+0.99989）与磁科里奥利势阱（+0.99690）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_t_thinking_budget_triple_nicomachus_2d_report.json"
  },
  {
    date: "2026-12-16 05:59",
    tagEn: "MILESTONE S · AUDIT #19",
    tagZh: "里程碑 S · 第 19 轮审计",
    videoId: "t1_3arm_tidy",
    titleEn: "3-Gripper Strict Consensus Gate Verified, 37/37 BinTree Lean 4 & First Coupled 2D Vector Physics (+1.00000)",
    titleZh: "3 臂严格共识安全门实证拦截、37/37 二叉树定理与首个耦合 2D 矢量物理方程（+1.00000）",
    leadEn: "Proved our strict cross-lab consensus gate genuinely blocks execution on disagreement (0/2 executed with zero silent fallback), proved treeLeaves_eq_internal_plus_one, and achieved +1.00000 on 2D central Lorentz well.",
    leadZh: "实证跨实验室严格共识门在分歧时坚决阻断执行（绝不静默回退）；证毕二叉树叶节点不变量（37/37 库）并首次在耦合 2D 矢量物理中实现 +1.00000 泛化。",
    bulletsEn: [
      "<strong>S1 Strict Consensus Gate:</strong> <code>Qwen4</code> scored 12/12 while <code>Gemma-4</code> failed 0/12; strict <code>if sem_agree:</code> honestly halted execution — leading directly to Milestone T's recovery.",
      "<strong>S2 & S3:</strong> Proved <code>treeLeaves_eq_internal_plus_one</code> on Attempt 1 (37/37 vault) and cracked <code>open_phys_2d_central_lorentz_well</code> (−166.70 → <strong>+1.00000</strong> by <code>Gemma-4</code>)."
    ],
    bulletsZh: [
      "<strong>S1 严格共识安全门：</strong> <code>Qwen4</code> 12/12 而 <code>Gemma-4</code> 0/12 时门控坚决阻断执行，精准暴露并促成里程碑 T 修复。",
      "<strong>S2 与 S3：</strong> 一次证毕 <code>treeLeaves_eq_internal_plus_one</code>（37/37 库）；<code>Gemma-4</code> 首次攻克 2D 中心洛伦兹矢量势阱（+1.00000）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_s_triple_arm_nicomachus_2d_physics_report.json"
  },
  {
    date: "2026-12-16 04:38",
    tagEn: "MILESTONE R · AUDIT #18",
    tagZh: "里程碑 R · 第 18 轮审计",
    videoId: "r2_r4_noncubic_dual",
    titleEn: "Non-Cubic Pure-RGB Stacking, Minimal-Prompt \"整理方块\" Dual-Arm Mutual-CBF & 36/36 BinTree Vault",
    titleZh: "异形非立方体纯 RGB 堆叠、4 字极简指令“整理方块”双臂互避与 36/36 二叉树引理库",
    leadEn: "Launched minimal-prompt cooperative multi-arm tidying (6,732 arm conflicts → 0), eliminated cubic-size priors (108 mm pillar ↔ 28 mm slab), cracked 2/2 hard physics via Round-2 residual refinement, and expanded Lean 4 to algebraic BinTree proofs.",
    leadZh: "开启仅凭 4 字指令“整理方块”的双臂互避协同（6,732 冲突清零），打破立方体尺寸先验（108mm 高柱↔28mm 薄片），二轮残差精炼攻克 2/2 难题物理，引理库扩至 36/36。",
    bulletsEn: [
      "<strong>R4 Dual-Arm \"整理方块\" (2/2):</strong> Both labs independently matched all 4 cubes/pads with zero color rules; Reciprocal 3D Mutual-CBF eliminated 6,732/6,747 conflicts (+76.45/+75.99 mm).",
      "<strong>R1, R2 & R3:</strong> 5 self-conjectured sub-lemmas + <code>mirror_mirror</code> & <code>treeSize_mirror</code> (36/36 vault); non-cubic stacking 2/2 (+94.66 mm); Round-2 physics 2/2 (+0.99968 / +0.99700)."
    ],
    bulletsZh: [
      "<strong>R4 双臂“整理方块”（2/2）：</strong> 零配色规则提示下双实验室 100% 独立一致，双向 3D 互避 CBF 清零 6,732/6,747 冲突步。",
      "<strong>R1 / R2 / R3：</strong> 5 条自猜想子引理 + 二叉树对称定理（36/36 库）；非立方体堆叠 2/2（+94.66 mm）；二轮残差物理 2/2（+0.99968 / +0.99700）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_r_sublemma_noncubic_physics_report.json"
  },
  {
    date: "2026-12-16 03:10",
    tagEn: "MILESTONE Q + PATCH · AUDIT #17",
    tagZh: "里程碑 Q + 补丁 · 第 17 轮审计",
    videoId: "q2_raised",
    titleEn: "Zero-Height-Prior Pure-RGB Textured-CBF 3D Stacking, Quartic-Rational Physics & 29/29 Lean 4 Vault",
    titleZh: "零高度先验纯 RGB 棋盘格 3D 堆叠、四次有理物理方程破解与 29/29 Lean 4 活体引理库",
    leadEn: "Removed every table_z_m read from the 3D controller while crossing a 110 mm elevation swing, and verified active asymptotic blow-up pruning in symbolic physics.",
    leadZh: "彻底清除控制器内一切桌面高度先验读取，跨越 110 mm 桌面落差实现纯视觉 3D 堆叠与纹理运动避障，并在物理发现中实证主动渐近发散剪枝。",
    bulletsEn: [
      "<strong>Q2 Embodied 3D:</strong> HardcodedZ 1/2 → VisHeightNoCBF 0/2 → <strong>Full VisH+TexturedCBF 2/2</strong> (0 contacts, +75.81/+78.38 mm clearance, 1.49 mm lowered stack XY).",
      "<strong>Q1 & Q3:</strong> <code>Gemma-4-26B</code> cracked <code>open_phys_rational_quartic</code> (OOD R² = +0.99988); <code>Qwen4-35B</code> proved <code>myApp_assoc</code> & <code>myLen_myRev</code> (29/29 vault)."
    ],
    bulletsZh: [
      "<strong>Q2 零高度先验 3D 堆叠：</strong> 硬编码高度 1/2 → 无 CBF 0/2 → <strong>完整纯视觉高度 + 棋盘格运动 CBF 2/2</strong>（0 碰撞，+75.81/+78.38 mm 净空，1.49 mm 精度）。",
      "<strong>Q1 与 Q3：</strong> Google <code>Gemma-4</code> 攻克四次有理方程（+0.99988）；<code>Qwen4</code> 证毕 <code>myApp_assoc</code> 与 <code>myLen_myRev</code>（29/29 库）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_q2_patched_ablation.json"
  },
  {
    date: "2026-12-16 01:54",
    tagEn: "MILESTONES L–P · AUDITS #12–16",
    tagZh: "里程碑 L–P · 第 12–16 轮审计",
    videoId: "p1_tower",
    titleEn: "110.4B Four-Lab Atlas v3 Live (≤ 9.16 GiB), 8/8 (100%) Cold Blind OOD Recall & Pure-RGB 3-Cube Tower",
    titleZh: "110.4B 四实验室 Atlas v3 落地（≤ 9.16 GiB）、冷盲 OOD 8/8 满杀零误报与纯 RGB 三层自由体叠塔",
    leadEn: "Unified 4 labs (Alibaba, Google, Princeton, Microsoft) inside one laptop GPU session, extended the zero-FP self-verification streak to 9 milestones (429/429 clean, 8/8 Cold OOD recall), and built a 3-cube free-body tower strictly from 50 Hz stereo RGB pixels.",
    leadZh: "单张 RTX 4080 一次连续会话原子分页四大实验室 6 款模型，创下连续 9 里程碑 429/429 零误报与 8/8 冷盲 OOD 满杀纪录，并仅凭纯像素 50 Hz 追踪搭起三层自由体高塔。",
    bulletsEn: [
      "<strong>L–M Atlas v3:</strong> 110.4B nominal catalog paged in <code><= 9.16 GiB</code> VRAM; Lean 4 nonlinear phase transition <code>0/5 → 10/10</code>; 5-object cluttered tabletop 4/4.",
      "<strong>N–P Foundations:</strong> Depth-4 physics 3/3 + rational physics (+1.00000 by both labs), closed-loop 17 cm mid-rescan (O1), <strong>8/8 (100%) Cold OOD</strong> (135/135 pruned, 429/429 clean), and pure-RGB 3-cube tower (P1, 0 contacts)."
    ],
    bulletsZh: [
      "<strong>L–M Atlas v3：</strong> 110.4B 跨实验室总图册稳控 <code>≤ 9.16 GiB</code>；Lean 4 非线性证明跃升 <code>0/5 → 10/10</code>；5 物体杂乱桌面 4/4。",
      "<strong>N–P 关键跨越：</strong> 深度 4 与有理物理双获 +1.00000、中途 17 cm 重扫（O1）、<strong>冷盲 OOD 8/8（100%）</strong>（429/429 零误报）与纯 RGB 三层高塔（P1，0 碰撞）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_p_pure_rgb_cbf_3tower_ood8_rational_report.json"
  }
];
