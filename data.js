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
    homeBannerTag: "NEW · DEC 16",
    homeBannerText: "Milestones R–Y + E-GFORT Monograph: 25/25 Zero-P0 Audits, 0/31 Fallbacks, 67/67 Lean 4 Vault & 3-Arm/Specular Pure-RGB Videos →",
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
    visP3: "Rather than publishing manifesto essays detached from reality, every theoretical step in ProjectT is anchored to two unforgiving judges: zero-import pure Lean 4.36.0 Core compilation (zero sorryAx) and audited single-GPU live execution across eleven consecutive milestones (A–K++).",
    covLabel: "Honesty Covenant",
    covBody: "<strong>Human-level open-world AGI has not yet emerged on this machine.</strong> ProjectT currently documents an independently audited <strong>Regime II Local Proto-AGI Kernel</strong> (0 P0 fabrication or data-leakage defects across 11 audits). We publish our unsolved walls openly so every future step toward AGI and bounded physical ASI remains falsifiable.",

    /* Architecture */
    archTitle: "G-FORT-Σ: <span class='serif-em'>a dynamically paged 41.47B kernel under 11 GiB.</span>",
    archLead: "Instead of forcing one monolithic neural network to hold the entire world in VRAM, ProjectT orchestrates six real pretrained specialists with deterministic CUDA eviction.",
    archVramHead: "Exact Four-Floor Minimum VRAM Bounds",
    archVramLead: "Machine-verified in <code>MIN_VRAM_AGI_THEOREM.lean</code> (8 audited theorems), contrasting static monoliths against chart-paged ternary architectures.",
    archCmpHead: "Cloud Monoliths vs. Local Paged Kernel",
    archCmpLead: "Four structural contrasts proven in Paper II and empirically measured on live silicon.",
    cmpH1: "Dimension", cmpH2: "Stateless Cloud Monoliths", cmpH3: "ProjectT G-FORT-Σ",

    /* Proofs */
    proofTitle: "Pure Lean 4.36.0 Core: <span class='serif-em'>95+ theorems, zero sorryAx.</span>",
    proofLead: "A small AGI/ASI project earns trust through rigor. All core ontological, capacity, cloud-obstruction, AGI-existence, and ASI-dichotomy theorems compile with zero external imports.",
    fAll: "All 10 Modules", fCore: "Kernel & Embodied (6)", fSeries: "Emergence Series (4)",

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
    roadLead: "An expandable mind-map from formally verified single-GPU foundations and multi-arm pure-RGB breakthroughs (Milestones A–Y, 25/25 audits) through Regime III autonomous generalization and Regime IV emergence, converging on our ultimate mission: the Birth of Open-World AGI.",
    mmExpandAll: "Expand All Branches",
    mmCollapseAll: "Collapse All",
    mmLegDone: "Completed & Audited",
    mmLegActive: "Active Frontier",
    mmLegPlanned: "Future Milestone",
    mmLegGoal: "Ultimate Task",
    mmSubtasks: "sub-tasks",
    reproHead: "ONE-COMMAND LOCAL VERIFICATION (POWERSHELL)",

    /* News Hub */
    newsHeroKicker: "FLAGSHIP DISPATCH · MILESTONE Y (AUDIT #25) + E-GFORT MONOGRAPH",
    newsHeroTitle: "Zero-Fallback Reasoning, Specular 5-Way Pure-RGB CBF <span class='serif-em'>&amp; 67/67 Lean 4 Vault.</span>",
    newsHeroDesc: "Twenty-five consecutive zero-P0 audits (Milestones A–Y): native --reasoning-budget 2800 achieves 0/31 cross-lab fallbacks (1.83× faster), decentralized pure-RGB multi-arm + moving-hazard CBF succeeds under harsh specular glare, Insertion Sort element preservation expands the live vault to 67/67, and the new 19-lemma E-GFORT Unified Theory Special Paper is live.",
    newsHeroCta1: "Compare Videos",
    newsHeroCta2: "Read Dispatches",
    jumpCarousel: "Latest Stories",
    jumpStudio: "Sync Video Lab",
    jumpLog: "Full Changelog",
    carouselEyebrow: "LATEST UPDATES · LIVE 30FPS PREVIEWS",
    carouselTitle: "Milestones R through Y <span class='serif-em'>in motion.</span>",
    carouselReadBtn: "Read & Watch",
    homeNewsEyebrow: "LATEST NEWS · LIVE 30FPS ROLLOUTS",
    homeNewsTitle: "Milestones R–Y <span class='serif-em'>from the lab.</span>",
    homeNewsAll: "All updates",
    newsCrumb: "Latest News",
    newsTitle: "Latest News: <span class='serif-em'>Milestones R through Y &amp; Live 3D Rollouts.</span>",
    newsLead: "Real-time research dispatches and 30fps MuJoCo 4.1.0 experiment videos documenting Milestones R–Y, 25 consecutive zero-P0 audits, 0/31 zero-fallback reasoning, 67/67 live Lean 4 vault, and the E-GFORT Unified Theory Special Paper.",
    newsK1V: "25 / 25", newsK1L: "Consecutive audits · 0 P0 (D–Y 22× 0 P0-M)",
    newsK2V: "0 / 31", newsK2L: "Cross-lab fallbacks (--reasoning-budget 2800, 1.83× faster)",
    newsK3V: "67 / 67", newsK3L: "Live Lean 4 vault + 113 authored theorems (0 sorryAx)",
    newsK4V: "2/2 · 5-Way", newsK4L: "Specular-glare decentralized pure-RGB inter-arm + hazard CBF",
    newsStudioEyebrow: "30FPS MUJOCO 4.1.0 VIDEO ARCHIVE",
    newsStudioTitle: "Watch side-by-side <span class='serif-em'>baseline failures vs. G-FORT-Σ.</span>",
    newsSyncBtn: "Sync Play Both",
    newsLogEyebrow: "CHRONOLOGICAL RESEARCH DISPATCH",
    newsLogTitle: "Milestones L through Y <span class='serif-em'>progress log.</span>",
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
    homeBannerTag: "最新 · 12月16日",
    homeBannerText: "里程碑 R–Y & E-GFORT 专刊：25 轮零 P0 审计、0/31 零回退、67/67 Lean 4 引理库与 3 臂/强反光纯 RGB 实录 →",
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
    visP3: "我们拒绝脱离工程现实的空谈。ProjectT 的每一步推进都同时接受两把严苛尺度的检验：零外部依赖的纯 Lean 4.36.0 Core 形式化编译（0 sorryAx），以及跨越十一轮独立防吹嘘与防数据泄漏审计（里程碑 A–K++）的真实单卡运行记录。",
    covLabel: "科学诚实公约",
    covBody: "<strong>人类级开放世界 AGI 尚未在本机硬件上涌现。</strong> ProjectT 目前如实记录经 11 轮独立审计验证的 <strong>Regime II 本地原型 AGI 内核</strong>（0 P0 造假或数据泄漏缺陷）。我们主动公开尚未攻克的前沿墙，确保通往 AGI 与有界物理 ASI 的每一步都可被公开证伪。",

    /* Architecture */
    archTitle: "G-FORT-Σ：<span class='serif-em'>11 GiB 单卡内的 41.47B 动态分页内核。</span>",
    archLead: "不再强求单一巨型模型吞下整个世界，而是将推理、编程、定理证明、视觉与音频解耦为 6 张真实预训练专家图册，通过确定性显存驱逐协同工作。",
    archVramHead: "机器证明的四层最小 GPU 显存下界",
    archVramLead: "由 <code>MIN_VRAM_AGI_THEOREM.lean</code>（8 条审计定理）严格证明，定量对比离线流式、三值分页与静态单体模型。",
    archCmpHead: "无状态云端单体 vs 本地分页内核",
    archCmpLead: "白皮书 II 证明并在真实硬件上实测的四重核心差异。",
    cmpH1: "维度", cmpH2: "无状态云端单体", cmpH3: "ProjectT G-FORT-Σ 本地内核",

    /* Proofs */
    proofTitle: "纯 Lean 4.36.0 Core：<span class='serif-em'>95+ 条机器证明定理，零 sorryAx。</span>",
    proofLead: "小型 AGI/ASI 科研项目最硬的底气是数学严谨性。从本体论、显存下界、云端障碍到 AGI 存在性与 ASI 二分法，全部零导入编译器实证核验。",
    fAll: "全部 10 个模块", fCore: "核心内核与具身 (6)", fSeries: "涌现极限系列 (4)",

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
    roadLead: "以可展开思维导图清晰呈现 ProjectT 从已完成 25 轮审计的单卡形式化、110.4B 跨实验室底座与多臂纯 RGB 突破（里程碑 A–Y），跨越 Regime III 开放场景攻关与 Regime IV 涌现窗口，最终汇聚至终极任务：AGI（开放世界）诞生。",
    mmExpandAll: "展开全部节点",
    mmCollapseAll: "收起全部",
    mmLegDone: "已完成并审计",
    mmLegActive: "当前攻关前沿",
    mmLegPlanned: "中远期规划",
    mmLegGoal: "终极汇聚任务",
    mmSubtasks: "项前置任务",
    reproHead: "一键本地验证与基准复现（POWERSHELL）",

    /* News Hub */
    newsHeroKicker: "最新旗舰进展 · 里程碑 Y（第 25 轮审计）+ E-GFORT 专题论文",
    newsHeroTitle: "零回退推理架构、强反光 5 路纯 RGB 避障与 <span class='serif-em'>67/67 Lean 4 证明库。</span>",
    newsHeroDesc: "连续 25 轮独立审计 0 P0（里程碑 A–Y）：原生 --reasoning-budget 2800 实现跨实验室 0/31 零回退并提速 1.83×；强高光反光下完成去中心化纯 RGB 双臂+动态障碍 5 路正交全隔离；自主证毕插入排序元素守恒将活体引理库扩至 67/67；同步发布 19 引理 E-GFORT 具身 AGI 统一理论专刊。",
    newsHeroCta1: "双屏对比视频",
    newsHeroCta2: "完整进展通报",
    jumpCarousel: "最新快讯",
    jumpStudio: "双屏视频对比",
    jumpLog: "全量战报日志",
    carouselEyebrow: "最新快讯 · 30FPS 实录预览",
    carouselTitle: "里程碑 R 至 Y 核心突破<span class='serif-em'>一览。</span>",
    carouselReadBtn: "查看详情",
    homeNewsEyebrow: "最新消息 · 30FPS 实验实录",
    homeNewsTitle: "来自实验室的<span class='serif-em'>里程碑 R–Y 快讯。</span>",
    homeNewsAll: "进入消息站",
    newsCrumb: "最新消息",
    newsTitle: "最新消息：<span class='serif-em'>里程碑 R 至 Y 进展与 3D 实录视频。</span>",
    newsLead: "持续更新的实验战报与 30fps MuJoCo 4.1.0 物理实录——记录 ProjectT 连续 25 轮零 P0 审计、0/31 零回退推理架构、去中心化纯 RGB 多臂与强反光避障、67/67 Lean 4 活体引理库与 E-GFORT 专刊发布。",
    newsK1V: "25 / 25", newsK1L: "连续独立审计 · 0 P0（D–Y 连续 22 轮零方法缺陷）",
    newsK2V: "0 / 31", newsK2L: "跨实验室零回退（--reasoning-budget 2800，提速 1.83×）",
    newsK3V: "67 / 67", newsK3L: "活体 Lean 4 引理库 + 113 条核心定理（0 sorryAx）",
    newsK4V: "2/2 · 5路正交", newsK4L: "强反光去中心化纯 RGB 双臂 + 动态障碍全隔离通过",
    newsStudioEyebrow: "30FPS MUJOCO 4.1.0 实验结果视频库",
    newsStudioTitle: "同屏对比<span class='serif-em'>基线失效与 G-FORT-Σ 完整闭环。</span>",
    newsSyncBtn: "双屏同步播放",
    newsLogEyebrow: "按时间倒序 · 科研进展通报",
    newsLogTitle: "里程碑 L 至 Y <span class='serif-em'>最新突破记录。</span>",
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
  { catEn: "ARCHITECTURE", catZh: "系统架构", tag: "≤ 10.29 GiB", metric: "41.47B", titleEn: "Six specialists paged on one laptop GPU", titleZh: "单张消费级显卡分页运行 41.47B 图册", descEn: "7.03× VRAM compression via deterministic CUDA eviction down to 0.0079 GiB.", descZh: "通过确定性显存驱逐实现 7.03× 等效显存压缩，跨图册切换残余仅 0.0079 GiB。", ctaEn: "Open architecture", ctaZh: "进入架构页", route: "architecture/" },
  { catEn: "FORMAL PROOFS", catZh: "形式化数学", tag: "LEAN 4.36.0", metric: "95+", titleEn: "Machine-verified limits of AGI & ASI", titleZh: "95+ 条零导入 Lean 4 定理，0 sorryAx", descEn: "From minimum VRAM bounds and cloud obstructions to constructive AGI existence and ASI impossibility.", descZh: "涵盖最小显存界、云端六大障碍、构造性 AGI 存在定理与宏大 ASI 二分法。", ctaEn: "Inspect proofs", ctaZh: "进入证明库", route: "proofs/" },
  { catEn: "RESEARCH SERIES", catZh: "理论体系", tag: "MONOGRAPH + 5 PAPERS", metric: "150–500B", titleEn: "The Limits of Emergence & AGI window", titleZh: "《涌现的极限》总专著与五篇论文", descEn: "Pinning open-world AGI via 0.5B–671B scaling fits and separating physical ASI from singularity myths.", descZh: "以 0.5B–671B 渗流拟合锚定 AGI 诞生窗口，清晰界定物理 ASI 与奇点不可能墙。", ctaEn: "Read manuscripts", ctaZh: "进入研究页", route: "research/" }
];

/* Home: 4 Minimalist Exploration Doors (Link to Subpages) */
const HOME_DOORS = [
  { route: "vision/", svg: `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 4v4M12 16v4M4 12h4M16 12h4"/></svg>`, titleEn: "Vision & Covenant", titleZh: "愿景与诚实公约", descEn: "Why a small research project investigates AGI/ASI under strict scientific honesty.", descZh: "为什么一个小型独立项目选择以严谨与诚实探索 AGI/ASI。", footEn: "vision/", footZh: "阅读愿景 →" },
  { route: "verification/", svg: `<svg viewBox="0 0 24 24"><circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="6.5" r="2.5"/><circle cx="18" cy="17.5" r="2.5"/><path d="M8.3 11L15.6 7.5M8.3 13l7.3 3.5"/></svg>`, titleEn: "Self-Verification", titleZh: "零误报自验证", descEn: "193/193 clean checks, 91/91 buggy checks pruned, and blind Cold OOD generalization.", descZh: "193/193 零误报留存、91/91 缺陷自动剪枝与冷盲 OOD 泛化实测。", footEn: "verification/", footZh: "查看基准 →" },
  { route: "embodied/", svg: `<svg viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>`, titleEn: "Embodied 3D Control", titleZh: "3D 具身物理控制", descEn: "Real MuJoCo 4.1.0 pure-RGB pick-and-place under 5×–6.25× drift with zero collisions.", descZh: "MuJoCo 4.1.0 真实物理引擎下 5×–6.25× 漂移零碰撞闭环实录。", footEn: "embodied/", footZh: "观看实录 →" },
  { route: "roadmap/", svg: `<svg viewBox="0 0 24 24"><path d="M4 18h16M6 14l4-4 4 3 4-7"/></svg>`, titleEn: "Macro AGI Roadmap", titleZh: "宏观 AGI 思维导图", descEn: "Expandable macro mind-map from Milestones A–Q to our ultimate goal: Birth of Open-World AGI.", descZh: "可展开的宏观思维导图，从里程碑 A–Q 逐级汇聚至最终任务：AGI（开放世界）诞生。", footEn: "roadmap/", footZh: "展开路线图 →" }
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
  { file: "EMBODIED_AGI_THEOREM.lean", path: "tier3_agi/lean_proofs/EMBODIED_AGI_THEOREM.lean", group: "core", suiteEn: "E-GFORT · Embodied", suiteZh: "E-GFORT 具身统一", countEn: "18 + 1 lemmas", countZh: "18 主 + 1 辅助", scopeEn: "Formalized elementary lemmas unifying E-GFORT's 6 embodied AGI pillars (0 warnings, 0 custom axioms)", scopeZh: "统一 E-GFORT 具身 AGI 六大支柱的 19 条零警告形式化引理（独立于 67/67 自主 L3 引理库）" },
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
  { tagEn: "E-GFORT SPECIAL · NEW", tagZh: "E-GFORT 专刊 · 最新", title: "E-GFORT: Embodied AGI Unified Theory (18 Lean 4 Theorems)", descEn: "Companion monograph unifying ProjectT's 6 embodied pillars with 19 zero-warning Lean 4.36.0 lemmas and A–Y empirical audits.", descZh: "统一具身 AGI 六大支柱的专题论文，附 19 条零警告 Lean 4 引理与 A–Y 全量审计证据。", pdf: `${REPO_BLOB}/tier3_live/paper/EGFORT_Embodied_AGI_Unified_Theory_Paper.pdf` },
  { tagEn: "SYSTEMS · 12 PP", tagZh: "系统主论文 · 12 页", title: "G-FORT-Σ Local-PC Proto-AGI Kernel (≤ 11 GiB)", descEn: "6-chart dynamic orchestrator, deterministic CUDA eviction, and dual-filtered autonomy.", descZh: "6 图册动态调度、确定性显存驱逐与双过滤自主系统架构。", pdf: `${REPO_BLOB}/tier3_live/paper/GFORT_Sigma_Local_PC_AGI_Kernel_Paper.pdf` },
  { tagEn: "PAPER I OF V", tagZh: "系列论文 I / V", title: "Emergence Regimes & the AGI Birth Window", descEn: "Compositional Horizon Percolation & 0.5B–671B open-weight scaling fits.", descZh: "组合视界渗流定律与 0.5B–671B 公开权重缩放拟合。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper1_Emergence_Regimes_and_AGI_Birth_Window.pdf` },
  { tagEn: "PAPER II OF V", tagZh: "系列论文 II / V", title: "Why Cloud LLMs Cannot Reach Open-World AGI", descEn: "Six structural obstructions (O1–O6) and 10,000-trial live HTTPS CBF Monte Carlo.", descZh: "六重结构性数学障碍（O1–O6）与万次云端延迟 CBF 仿真。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.pdf` },
  { tagEn: "PAPER III OF V", tagZh: "系列论文 III / V", title: "The AGI Existence Theorem", descEn: "Seven AGI axioms, Structural Necessity Dichotomy, and constructive finite-VRAM witness.", descZh: "AGI 七公理、结构必然性二分法与有限显存构造性存在见证。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper3_AGI_Existence_Theorem.pdf` },
  { tagEn: "PAPER IV OF V", tagZh: "系列论文 IV / V", title: "ASI Existence & Impossibility Theorems", descEn: "Type-I bounded physical ASI exists vs. Type-II omniscient/singularity ASI impossible.", descZh: "I 型有界物理 ASI 存在性 vs 七条 II 型全知奇点不可能定理。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper4_ASI_Existence_and_Impossibility_Theorems.pdf` },
  { tagEn: "PAPER V OF V", tagZh: "系列论文 V / V", title: "G-FORT-Σ Empirical Anchoring (Milestones A–K)", descEn: "Single-GPU RTX 4080 statistical audit with exact 95% CIs and Cold Blind OOD gates.", descZh: "单卡 RTX 4080 跨里程碑 A–K 统计审计、置信区间与冷盲 OOD。", pdf: `${REPO_BLOB}/emergence_limits_series/papers/Paper5_GFORT_Sigma_Empirical_Anchoring.pdf` }
];

/* Macro Expandable Mind-Map Roadmap -> Final Node: AGI (Open-World) Birth */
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
      { state: "done", tagEn: "DONE · 95+ THEOREMS", tagZh: "已完成 · 95+ 定理", titleEn: "Zero-Import Pure Lean 4.36.0 Core Axiomatic Base", titleZh: "零导入纯 Lean 4.36.0 Core 公理底座", descEn: "9 compiler-verified modules (0 sorryAx): formal ontology, capacity bounds, 4-floor VRAM bounds, 6 cloud obstructions, constructive AGI existence, and Grand ASI Dichotomy.", descZh: "9 个编译器核验模块（0 sorryAx）：覆盖形式本体论、显存四层界、云端六大障碍、构造性 AGI 存在与宏大 ASI 二分法。" },
      { state: "done", tagEn: "DONE · 7.03× COMPRESSION", tagZh: "已完成 · 7.03× 压缩", titleEn: "Deterministic Single-GPU Multi-Chart Paging (41.47B v2)", titleZh: "单卡确定性多图册分页引擎（v2 41.47B）", descEn: "Eviction down to 0.0079 GiB under 11.0 GiB cap; established 4-point local scaling laws (16/16 Deep-ToM, 8/8 Hard-8 failover union).", descZh: "确定性显存驱逐低至 0.0079 GiB，实证 4 点本地缩放律（Deep-ToM 16/16，Hard-8 故障转移并集 8/8）。" },
      { state: "done", tagEn: "DONE · 0 COLLISIONS", tagZh: "已完成 · 零碰撞", titleEn: "Contact-Rich 3D MuJoCo Safety & Pure-RGB Pick-and-Place", titleZh: "接触物理 3D 安全控制与纯 RGB 闭环抓取", descEn: "24/24 rigid-body control under 6.25× drift with noisy sensors, active 3D CBF (5,553 interventions), 12/12 pure-RGB pick-and-place, and color-agnostic geometric invariance.", descZh: "真实噪声与 6.25× 漂移下 24/24 零碰撞、主动 3D CBF 5,553 次干预、12/12 纯 RGB 闭环抓取与颜色无关几何不变性。" }
    ]
  },
  {
    id: "phase-2",
    state: "done",
    codeEn: "MACRO PHASE II · REGIME II → III",
    codeZh: "宏观阶段 II · Regime II → III",
    badgeEn: "COMPLETED · AUDITS L–Q",
    badgeZh: "已完成 · 审计 L–Q",
    titleEn: "110.4B Four-Lab Atlas v3, Zero-FP Autonomy & Zero-Height-Prior 3D Control",
    titleZh: "110.4B 四实验室 Atlas v3 落地、零误报自验证与零高度先验 3D 具身突破",
    descEn: "Scaled to a 110.4B cross-lab 6-chart atlas (Alibaba, Google DeepMind, Princeton, Microsoft) strictly under 9.16 GiB physical VRAM, achieving 8/8 Cold Blind OOD recall, 29/29 Lean 4 vault, and pure-RGB textured 3D stacking.",
    descZh: "单会话原子分页阿里、Google、普林斯顿与微软四大实验室 110.4B 模型（峰值 ≤ 9.16 GiB），实现冷盲 OOD 8/8 满杀零误报、29/29 活体引理库与零高度先验棋盘格 3D 堆叠。",
    tasks: [
      { state: "done", tagEn: "DONE · ≤ 9.16 GiB VRAM", tagZh: "已完成 · ≤ 9.16 GiB", titleEn: "Atomic 4-Lab 110.4B Paging Orchestrator", titleZh: "四大实验室 110.4B 单会话原子分页引擎", descEn: "Live single-session swaps across Qwen4-35B-A3B, Gemma-4-26B-A4B, Qwen3.5-9B, Goedel-Prover-V2-8B, Gemma-4-E4B, and BitNet-b1.58-2B-4T.", descZh: "在单张 RTX 4080 一次连续会话内无冲突调度 6 款跨血统前沿专家模型（含原生 1.58-bit 三值实模）。" },
      { state: "done", tagEn: "DONE · 429/429 CLEAN", tagZh: "已完成 · 429/429 零误报", titleEn: "8/8 (100%) Cold Blind OOD Mutant Recall & 9-Milestone Zero-FP Streak", titleZh: "冷盲 OOD 8/8（100%）满杀与连续 9 里程碑 0% 误报", descEn: "Alibaba × Google cross-lab orthogonality pruned 135/135 buggy checks and preserved 429/429 clean checks at 0.00% FP under SHA-256 frozen rubrics.", descZh: "跨实验室异构共识累计剪枝 135/135 缺陷检查，429/429 留存检查保持 0.00% 误报并全杀 8 个未知领域变异体。" },
      { state: "done", tagEn: "DONE · 110 mm SWING", tagZh: "已完成 · 110 mm 落差", titleEn: "Zero-Height-Prior Pure-RGB Textured-CBF 3D Stacking & 3-Cube Tower", titleZh: "零高度先验纯 RGB 棋盘格 3D 堆叠与三层自由体叠塔", descEn: "Removed all simulator mocap and table_z_m reads; dual-view RGB height estimation + 50 Hz textured motion CBF achieved 0 collisions (+75.8/+78.4 mm clearance, 1.49 mm stack precision).", descZh: "彻底清除仿真器障碍真值与桌面高度先验读取，实现零碰撞三层自由体叠塔、17 cm 突发位移重扫与 1.49 mm 级低桌堆叠。" },
      { state: "done", tagEn: "DONE · 29/29 VAULT", tagZh: "已完成 · 29/29 引理库", titleEn: "Cross-Lab Depth-4 Symbolic Physics & 29/29 Self-Bootstrapped Lean 4 Vault", titleZh: "跨实验室深度 4 符号物理发现与 29/29 活体 Lean 4 引理库", descEn: "Recovered gaussian_well, damped_exp_osc, lorentz_well (+1.00000), michaelis_hill (+1.00000), and quartic-rational (+0.99988); proved 29/29 zero-import Lean 4 lemmas including recursive induction and List proofs.", descZh: "双实验室协同破解 5 类深度 4 非线性/有理物理方程，零导入纯 Lean 4 引理库扩充至 29/29 单文件编译通过。" }
    ]
  },
  {
    id: "phase-3",
    state: "active",
    codeEn: "MACRO PHASE III · REGIME III CORE",
    codeZh: "宏观阶段 III · Regime III 核心攻关",
    badgeEn: "ACTIVE FRONTIER · R–Y DONE → Z+",
    badgeZh: "持续突破 · R–Y 完成 → 攻关 Z+",
    titleEn: "Multi-Arm Decentralized Pure-RGB Control, 67/67 Lean 4 Vault & 3D Vector Physics",
    titleZh: "多臂去中心化纯 RGB 控制、67/67 Lean 4 证明库与 3D 矢量物理发现",
    descEn: "Milestones R–Y shattered prior walls: 0/31 zero-fallback reasoning, 3-gripper 15-actuator tidying, specular-glare decentralized pure-RGB CBF, Nicomachus/myRev_myRev/insSort_mem (67/67 vault), and exact 3D octupole physics — now pushing into full sorting correctness (insSort_sorted), cold unseen 3D laws, and unstructured open-world skills.",
    descZh: "里程碑 R–Y 已连续攻克零回退推理（0/31）、3 臂 15 执行器协作、强反光去中心化纯 RGB 避障、尼科马霍斯定理/插入排序元素守恒（67/67 引理库）与精确 3D 八极物理方程；当前正面向完整排序有序性、冷盲 3D 物理与无预设开放技能持续推进。",
    tasks: [
      { state: "done", tagEn: "DONE · 67/67 VAULT", tagZh: "已完成 · 67/67 引理库", titleEn: "Zero-Fallback Lean 4 Compounding (Nicomachus, myRev_myRev, insSort_len/mem)", titleZh: "零回退 Lean 4 复利证明（尼科马霍斯定理、反转对合、插入排序守恒）", descEn: "Native --reasoning-budget 2800 (0/31 fallbacks, 1.83× speedup) & full-def context unlocked 67/67 live single-file lemmas + 19-lemma E-GFORT Unified Theory paper (113 authored theorems, 0 sorryAx).", descZh: "原生 --reasoning-budget 2800 彻底消除回退（0/31，提速 1.83×），自主证毕 67/67 单文件活体引理并发布 19 引理 E-GFORT 专题论文（核心定理 113 条，0 sorryAx）。" },
      { state: "done", tagEn: "DONE · Y1/X1/U1 2/2", tagZh: "已完成 · 多臂强反光全胜", titleEn: "Decentralized Pure-RGB Inter-Arm + Moving-Hazard CBF & 3-Arm Tidying", titleZh: "去中心化纯 RGB 多臂互避、强反光 5 路正交隔离与 3 臂“整理方块”", descEn: "Verified 3-gripper 15-actuator dynamic rescan (U1 2/2), ghost-free 4-way (X1 2/2), and specular-glare-ON 5-way orthogonal isolation (Y1 2/2, 99.0%–100.0% true-frustum valid tracking, 0 contacts).", descZh: "相继通过 3 臂 15 执行器动态重扫（U1）、无鬼影 4 路正交（X1）及强高光反光 5 路 3 因子全隔离（Y1 2/2，真视锥跟踪率 99%–100%，零碰撞）。" },
      { state: "done", tagEn: "DONE · +1.00000 3D", tagZh: "已完成 · 精确 3D 物理", titleEn: "Zero-Template Coupled 3D Vector & Exact 4-Param Octupole Symbolic Physics", titleZh: "零模板耦合 3D 矢量与精确 4 参八极物理方程恢复", descEn: "Recovered 3D Plummer gravity (+1.00000), 3D Lorentz magnetic trap (+1.00000), anisotropic Yukawa (+1.00000), and exact 4-param 3D octupole via strictly in-box SymPy sparse MDL pruning (X3).", descZh: "零模板恢复 3D 普朗默引力、3D 洛伦兹磁阱、各向异性汤川力及精确 4 参不可分 3D 八极势方程（+1.00000 OOD R²）。" },
      { state: "active", tagEn: "ACTIVE · NEXT WALL (Z+)", tagZh: "攻关中 · 下一前沿（Z+）", titleEn: "Complete Algorithm Correctness (insSort_sorted), Cold 3D Laws & Unstructured Open 3D", titleZh: "完整排序有序性证明（insSort_sorted）、冷盲 3D 物理与无脚本开放场景", descEn: "Closing Y2/Y3 honest boundaries: nested case-split sorting proofs, off-axis 3D helical-shear screening, arbitrary natural-texture 3D skills, and cross-session continual L2–L3 memory.", descZh: "直面 Y2/Y3 诚实前沿墙：突破嵌套分类排序有序性证明、非轴向 3D 螺旋剪切筛查、任意自然材质开放 3D 技能与跨日持久记忆。" }
    ]
  },
  {
    id: "phase-4",
    state: "planned",
    codeEn: "MACRO PHASE IV · REGIME IV WINDOW",
    codeZh: "宏观阶段 IV · Regime IV 涌现窗口",
    badgeEn: "THEORETICALLY ANCHORED · 150B–500B",
    badgeZh: "理论锚定 · 150B–500B 窗口",
    titleEn: "Entering the Empirically Anchored AGI Birth Window (150B–500B Catalog / 20B–60B Active)",
    titleZh: "迈入理论锚定的 AGI 诞生窗口（150B–500B 目录 / 20B–60B 激活）",
    descEn: "Scaling the paged specialist architecture into Paper I's percolation window with native 1.58-bit ternary efficiency, long-horizon compositional coherence, and a non-bypassable formal safety kernel.",
    descZh: "结合原生 1.58-bit 三值压缩与稀疏专家分页，将本地异构内核推入论文 I 测定的组合视界渗流窗口，并耦合不可绕过的形式化安全内核。",
    tasks: [
      { state: "planned", tagEn: "PLANNED · FLOOR 2/3", tagZh: "规划 · 显存下界实证", titleEn: "Native 1.58-Bit Ternary + Sparse MoE Paging at 150B–500B Scale", titleZh: "150B–500B 规模原生 1.58-bit 三值与稀疏分页", descEn: "Operationalize MIN_VRAM_AGI_THEOREM Floor 2/3 so 20B–60B active specialist capacity runs locally on accessible workstation silicon.", descZh: "将 MIN_VRAM_AGI_THEOREM 显存下界定理工程落地，使 20B–60B 激活参数级异构智能在本地工作站级算力流畅运行。" },
      { state: "planned", tagEn: "PLANNED · PERCOLATION", tagZh: "规划 · 长视界渗流", titleEn: "Crossing the Compositional Horizon Percolation Threshold", titleZh: "跨越长视界组合渗流相变阈值 N_c(H)", descEn: "Sustain coherent multi-day reasoning, tool creation, and hypothesis testing without exponential error accumulation.", descZh: "在跨天级长程推理、自主造工具与假设检验中保持稳定收敛，彻底打破误差指数发散魔咒。" },
      { state: "planned", tagEn: "PLANNED · SAFETY KERNEL", tagZh: "规划 · 安全宪法", titleEn: "Non-Bypassable Formal Safety & Verification Runtime", titleZh: "不可绕过的底层形式化安全与验证运行时", descEn: "Couple Lean 4 proof checking, zero-FP Condorcet voting, and continuous physical CBF barriers as mandatory execution invariants.", descZh: "将 Lean 4 定理核验、零误报异构共识门与实时物理 CBF 安全屏障固化为不可绕过的内核级不变量。" }
    ]
  },
  {
    id: "phase-final",
    state: "ultimate",
    codeEn: "FINAL ULTIMATE TASK · CONVERGENCE",
    codeZh: "最终终极任务 · 宏大汇聚",
    badgeEn: "ULTIMATE GOAL · REGIME IV",
    badgeZh: "最终目标 · Regime IV 达成",
    titleEn: "Birth of Open-World AGI (AGI 开放世界诞生)",
    titleZh: "最终任务：AGI（开放世界）诞生",
    descEn: "The falsifiable culmination of all four macro phases: an open-world, self-verifying, physically grounded general intelligence — auditable by mathematics, reproducible on finite local hardware, and laying the safe foundation for Type-I Bounded Physical ASI.",
    descZh: "全部宏观阶段的最终汇聚：在有限本地物理算力上诞生真正面向开放世界、具备自主自验证与物理具身能力的通用人工智能——一切以严格可证伪门限为准，并为 I 型有界物理 ASI 奠定安全基石。",
    tasks: [
      { state: "gate", tagEn: "GATE 1 · OPEN WORLD", tagZh: "验收门 1 · 开放泛化", titleEn: "Zero-Prior Generalization Across Unseen Domains", titleZh: "跨任意未知领域的零先验开放世界泛化", descEn: "Independently masters brand-new mathematical, software, scientific, and physical tasks without human per-task rubrics or hardcoded scripts.", descZh: "无需人工单题测试或硬编码状态机，在全新数学、代码、科学与物理任务中自主建模并闭环求解。" },
      { state: "gate", tagEn: "GATE 2 · SELF-EVOLUTION", tagZh: "验收门 2 · 安全自演化", titleEn: "Closed-Loop Autonomous Self-Improvement with Zero-FP Guardrails", titleZh: "零误报安全防线下的闭环自主自我改进", descEn: "Proposes new abstractions, expands its own formal proof & code vaults, and intercepts regressions autonomously under verified zero-FP gates.", descZh: "自主提出新概念、扩展形式证明与代码能力库，并在经验证的零误报安全门下自动拦截一切退化与幻觉。" },
      { state: "gate", tagEn: "GATE 3 · EMBODIED", tagZh: "验收门 3 · 物理具身", titleEn: "Safe Real-Time Physical Agency & Active Causal Discovery", titleZh: "真实物理世界安全实时行动与主动因果探索", descEn: "Operates continuously in noisy, drifting 3D physical environments with provable collision avoidance and active scientific experimentation.", descZh: "在含噪、漂移、非结构化的真实 3D 物理环境中以可证明安全边界持续交互并开展主动实验。" },
      { state: "gate", tagEn: "GATE 4 · FALSIFIABILITY", tagZh: "验收门 4 · 公开可证伪", titleEn: "Independent Blind Audit & Pathway to Type-I Bounded Physical ASI", titleZh: "独立盲测审计与通往 I 型有界物理 ASI 之路", descEn: "Every claim compiler-verified and blindly audited under our Scientific Honesty Covenant — establishing the disciplined bridge toward feasible Type-I Physical ASI.", descZh: "全部能力均经独立盲测、编译器核验与公开复现审计，恪守科学诚实公约，稳健迈向可实现的 I 型有界物理 ASI。" }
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
   Latest News Video Tracks (Real 30fps H.264 MuJoCo 4.1.0 MP4s · Milestones P–Y)
   ========================================================================== */
const NEWS_VIDEO_TRACKS = [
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
    id: "y1_specular",
    dispatchIdx: 0,
    dateEn: "DEC 16, 2026 · 16:50",
    dateZh: "2026年12月16日 · 16:50",
    chip: "MILESTONE Y · AUDIT #25",
    video: "assets/news/y1_01_full.mp4",
    titleEn: "Zero-Fallback 0/31, Specular 5-Way CBF & 67/67 Vault",
    titleZh: "0/31 零回退架构、强反光 5 路隔离与 67/67 引理库",
    summaryEn: "Native --reasoning-budget 2800 cuts runtime 1.83×, specular-glare pure-RGB passes 5-way isolation (2/2), and insSort_mem expands the vault to 67/67 + E-GFORT Special Paper.",
    summaryZh: "原生推理预算实现跨实验室 0/31 零回退并提速 1.83×；强高光反光下纯 RGB 5 路正交全通；证毕插入排序元素守恒与 19 引理 E-GFORT 专刊。"
  },
  {
    id: "x1_ghostfree",
    dispatchIdx: 1,
    dateEn: "DEC 16, 2026 · 15:24",
    dateZh: "2026年12月16日 · 15:24",
    chip: "MILESTONE X · EXACT 3D",
    video: "assets/news/x1_02_full.mp4",
    titleEn: "Ghost-Free 2×2 Pure-RGB & Exact 4-Param 3D Octupole",
    titleZh: "无鬼影 4 路纯 RGB 与精确 4 参 3D 八极物理恢复",
    summaryEn: "Eliminates all 505 mm ghosts (5.07–6.82 mm RMSE, 6/6 partitions) and recovers exact 4-param 3D octupole physics (+1.00000 OOD R²) via in-box SymPy MDL pruning.",
    summaryZh: "消除全部鬼影误检并在 6/6 双臂划分中全胜；仅凭盒内 SymPy 稀疏 MDL 剪枝精确恢复 4 参不可分 3D 八极势方程（+1.00000）。"
  },
  {
    id: "u1_3arm_rescan",
    dispatchIdx: 4,
    dateEn: "DEC 16, 2026 · 08:23",
    dateZh: "2026年12月16日 · 08:23",
    chip: "MILESTONE U · 3-ARM + 3D",
    video: "assets/news/u1_01_3arm_full.mp4",
    titleEn: "3-Arm 15-DOF Dynamic Rescan, myRev_myRev & 3D Physics",
    titleZh: "3 臂 15 执行器动态重扫、破 5 里程碑证明墙与 3D 物理",
    summaryEn: "3 grippers tidy 6 shifted cubes under moving hazard (0 contacts), Lean 4 proves 5/5 (myRev_myRev + four_mul_sumCube), and 3D vector physics hits +1.00000 / +1.00000.",
    summaryZh: "三臂协同零碰撞应对 3 方块突发位移与动态障碍；Lean 4 5/5 攻克反转对合 5 里程碑墙；首次零模板耦合 3D 矢量物理双获 +1.00000。"
  },
  {
    id: "t1_3arm_tidy",
    dispatchIdx: 5,
    dateEn: "DEC 16, 2026 · 07:33",
    dateZh: "2026年12月16日 · 07:33",
    chip: "MILESTONE T · NICOMACHUS",
    video: "assets/news/t1_01_3arm_full.mp4",
    titleEn: "Deadlock-Free 3-Arm Tidying & Nicomachus's Theorem",
    titleZh: "无死锁 3 臂“整理方块”全胜 & 自主证毕尼科马霍斯定理",
    summaryEn: "Gemma-4 leaps 0/12 → 12/12 for 2/2 cross-lab 3-arm consensus (7,318 → 0 conflicts), while Qwen4 proves sumCube_eq_sumTo_sq on Attempt 1 (42/42 0-warning vault).",
    summaryZh: "Gemma-4 配色由 0/12 跃升至 12/12 达成 3 臂跨实验室共识（7,318 冲突清零）；Qwen4 一次证毕尼科马霍斯立方和定理（42/42 零警告）。"
  },
  {
    id: "r2_r4_noncubic_dual",
    dispatchIdx: 7,
    dateEn: "DEC 16, 2026 · 04:38",
    dateZh: "2026年12月16日 · 04:38",
    chip: "MILESTONE R · DUAL-ARM",
    video: "assets/news/r4_01_dual_tidy_full.mp4",
    titleEn: "Minimal-Prompt \"整理方块\" Dual-Arm & Non-Cubic 3D",
    titleZh: "极简 4 字指令“整理方块”双臂互避 & 异形非立方体堆叠",
    summaryEn: "Zero color rules — just \"整理方块\": reciprocal 3D Mutual-CBF cuts 6,732 arm conflicts to 0, while R2 stacks 108 mm pillars on 28 mm slabs cleanly.",
    summaryZh: "零配色规则提示、仅凭 4 字指令“整理方块”实现双臂零冲突整理（6,732 冲突清零），并完成 108mm 高柱↔28mm 薄片异形堆叠。"
  },
  {
    id: "q2_raised",
    dispatchIdx: 8,
    dateEn: "DEC 16, 2026 · 03:10",
    dateZh: "2026年12月16日 · 03:10",
    chip: "MILESTONE Q · ZERO-Z",
    video: "assets/news/q2_01_full_gfort.mp4",
    titleEn: "Zero-Height-Prior Checkerboard 3D Stacking (110 mm Swing)",
    titleZh: "零高度先验棋盘格 3D 堆叠（110 mm 落差自适应）",
    summaryEn: "Zero table_z_m reads across a 110 mm table elevation drop (+75.8/+78.4 mm clearance, 1.49 mm stack precision) and +0.99988 quartic-rational physics.",
    summaryZh: "彻底去除桌面高度先验，跨越 110 mm 落差以 +75.8/+78.4 mm 净空与 1.49 mm 精度堆叠，破解四次有理物理方程。"
  }
];

/* Chronological Editorial Dispatches (Latest First: Y -> X -> W -> V -> U -> T -> S -> R -> Q -> P -> L/M) */
const NEWS_DISPATCHES = [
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
