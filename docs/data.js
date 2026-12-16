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
    homeBannerText: "Milestones L–Q Live: 110.4B 4-Lab Atlas v3 (≤ 9.16 GiB), 8/8 Cold OOD, & Zero-Height-Prior 3D Videos →",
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
    fAll: "All 9 Modules", fCore: "Kernel & Hardware (5)", fSeries: "Emergence Series (4)",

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
    roadLead: "An expandable mind-map from formally verified single-GPU foundations (Milestones A–Q, completed) through Regime III autonomous discovery and Regime IV emergence, converging on our ultimate mission: the Birth of Open-World AGI.",
    mmExpandAll: "Expand All Branches",
    mmCollapseAll: "Collapse All",
    mmLegDone: "Completed & Audited",
    mmLegActive: "Active Frontier",
    mmLegPlanned: "Future Milestone",
    mmLegGoal: "Ultimate Task",
    mmSubtasks: "sub-tasks",
    reproHead: "ONE-COMMAND LOCAL VERIFICATION (POWERSHELL)",

    /* News Hub */
    newsHeroKicker: "FLAGSHIP RELEASE · DECEMBER 16, 2026",
    newsHeroTitle: "Zero-Height-Prior 3D Stacking <span class='serif-em'>&amp; 110.4B Atlas v3.</span>",
    newsHeroDesc: "Four-lab 110.4B local paging strictly under 9.16 GiB VRAM, 8/8 Cold Blind OOD recall at 0% FP, 29/29 Lean 4 vault, and pure-RGB textured 50 Hz CBF manipulation.",
    newsHeroCta1: "Compare Videos",
    newsHeroCta2: "Read Dispatches",
    jumpCarousel: "Latest Stories",
    jumpStudio: "Sync Video Lab",
    jumpLog: "Full Changelog",
    carouselEyebrow: "LATEST UPDATES · LIVE 30FPS PREVIEWS",
    carouselTitle: "Recent milestones <span class='serif-em'>in motion.</span>",
    carouselReadBtn: "Read & Watch",
    homeNewsEyebrow: "LATEST NEWS · LIVE 30FPS ROLLOUTS",
    homeNewsTitle: "Milestones L–Q <span class='serif-em'>from the lab.</span>",
    homeNewsAll: "All updates",
    newsCrumb: "Latest News",
    newsTitle: "Latest News: <span class='serif-em'>Milestones L through Q &amp; Live 3D Rollouts.</span>",
    newsLead: "Real-time research dispatches and 30fps MuJoCo 4.1.0 experiment videos documenting our leap into the 110.4B 4-Lab Atlas v3 (≤ 9.16 GiB VRAM), 17 consecutive zero-P0 audits, 8/8 Cold OOD recall, and 29/29 Lean 4 live vault.",
    newsK1V: "110.4B", newsK1L: "4-Lab Atlas v3 live in ≤ 9.16 GiB physical VRAM",
    newsK2V: "17 / 17", newsK2L: "Consecutive audits · 0 P0 (D–Q 0 P0-M)",
    newsK3V: "8 / 8 (100%)", newsK3L: "Cold Blind OOD recall · 429/429 zero-FP",
    newsK4V: "29 / 29", newsK4L: "Live SQLite Lean 4.36.0 Core vault (0 sorryAx)",
    newsStudioEyebrow: "30FPS MUJOCO 4.1.0 VIDEO ARCHIVE",
    newsStudioTitle: "Watch side-by-side <span class='serif-em'>baseline failures vs. G-FORT-Σ.</span>",
    newsSyncBtn: "Sync Play Both",
    newsLogEyebrow: "CHRONOLOGICAL RESEARCH DISPATCH",
    newsLogTitle: "Milestones K+++ to Q <span class='serif-em'>progress log.</span>",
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
    homeBannerText: "里程碑 L–Q 实录：110.4B 四实验室 Atlas v3（≤ 9.16 GiB）、8/8 冷盲 OOD 与零高度先验 3D 堆叠视频 →",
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
    fAll: "全部 9 个模块", fCore: "核心内核与显存 (5)", fSeries: "涌现极限系列 (4)",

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
    roadLead: "以可展开思维导图清晰呈现 ProjectT 从已完成审计的单卡形式化与 110.4B 跨实验室底座（里程碑 A–Q），跨越 Regime III 自主归纳与 Regime IV 涌现窗口，最终汇聚至终极任务：AGI（开放世界）诞生。",
    mmExpandAll: "展开全部节点",
    mmCollapseAll: "收起全部",
    mmLegDone: "已完成并审计",
    mmLegActive: "当前攻关前沿",
    mmLegPlanned: "中远期规划",
    mmLegGoal: "终极汇聚任务",
    mmSubtasks: "项前置任务",
    reproHead: "一键本地验证与基准复现（POWERSHELL）",

    /* News Hub */
    newsHeroKicker: "旗舰进展 · 2026 年 12 月 16 日",
    newsHeroTitle: "零高度先验纯 RGB 3D 堆叠与 <span class='serif-em'>110.4B Atlas v3。</span>",
    newsHeroDesc: "跨四大实验室 110.4B 本地分页稳控 9.16 GiB 显存内、冷盲 OOD 8/8 满杀零误报、29/29 Lean 4 活体引理库与棋盘格 50 Hz 运动避障实录。",
    newsHeroCta1: "双屏对比视频",
    newsHeroCta2: "完整进展通报",
    jumpCarousel: "最新快讯",
    jumpStudio: "双屏视频对比",
    jumpLog: "全量战报日志",
    carouselEyebrow: "最新快讯 · 30FPS 实录预览",
    carouselTitle: "近期核心突破<span class='serif-em'>一览。</span>",
    carouselReadBtn: "查看详情",
    homeNewsEyebrow: "最新消息 · 30FPS 实验实录",
    homeNewsTitle: "来自实验室的<span class='serif-em'>里程碑 L–Q 快讯。</span>",
    homeNewsAll: "进入消息站",
    newsCrumb: "最新消息",
    newsTitle: "最新消息：<span class='serif-em'>里程碑 L 至 Q 进展与 3D 实录视频。</span>",
    newsLead: "持续更新的实验战报与 30fps MuJoCo 4.1.0 物理实录——记录 ProjectT 正式跨入 110.4B 四实验室 Atlas v3（≤ 9.16 GiB 物理显存）、连续 17 轮零 P0 审计、8/8 冷盲 OOD 满杀与 29/29 Lean 4 活体引理库。",
    newsK1V: "110.4B", newsK1L: "四实验室 Atlas v3 单会话实跑 ≤ 9.16 GiB 显存",
    newsK2V: "17 / 17", newsK2L: "连续独立防吹嘘审计 · 0 P0（D–Q 零方法缺陷）",
    newsK3V: "8 / 8 (100%)", newsK3L: "冷盲 OOD 变异体全杀 · 429/429 零误报",
    newsK4V: "29 / 29", newsK4L: "单文件编译通过 Lean 4.36.0 引理库（0 sorryAx）",
    newsStudioEyebrow: "30FPS MUJOCO 4.1.0 实验结果视频库",
    newsStudioTitle: "同屏对比<span class='serif-em'>基线失效与 G-FORT-Σ 完整闭环。</span>",
    newsSyncBtn: "双屏同步播放",
    newsLogEyebrow: "按时间倒序 · 科研进展通报",
    newsLogTitle: "里程碑 K+++ 至 Q <span class='serif-em'>最新突破记录。</span>",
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
    badgeEn: "ACTIVE FRONTIER · MILESTONES R–T",
    badgeZh: "当前攻关 · 里程碑 R–T",
    titleEn: "Autonomous Multi-Lemma Invention, Open-Scene 3D Skills & Persistent L2–L3 Memory",
    titleZh: "自主多引理猜想证明、开放场景 3D 技能合成与跨日持久记忆",
    descEn: "Breaking the remaining honest walls exposed in Milestones P & Q: unprompted helper-lemma invention, arbitrary unstructured 3D manipulation without hardcoded skill machines, and cross-session continual memory.",
    descZh: "集中突破里程碑 P 与 Q 诚实暴露的剩余高墙：无提示自主子引理分解、脱离预设状态机的开放场景 3D 技能生成，以及抗遗忘的跨会话持久认知记忆。",
    tasks: [
      { state: "active", tagEn: "ACTIVE · LEAN 4 WALL", tagZh: "攻关中 · 形式证明破墙", titleEn: "Unprompted Multi-Lemma Conjecture & Proof Decomposition", titleZh: "无提示多引理自主猜想与证明分解", descEn: "Fix compiler-diagnostic truncation (out[:420]) and enable autonomous sub-lemma synthesis & verification to crack myRev_myRev, four_mul_sumCube, and compounding theorem chains.", descZh: "消除编译器报错截断盲区，让系统自主提出并验证子引理以攻克 myRev_myRev、立方和归纳及长链复利证明。" },
      { state: "active", tagEn: "ACTIVE · OPEN 3D", tagZh: "攻关中 · 开放具身", titleEn: "Unstructured Open-Vocabulary 3D Skill Synthesis", titleZh: "无预编程状态机的开放场景 3D 技能合成", descEn: "Move beyond calibrated studio backdrops and fixed skill templates toward arbitrary object shapes, cluttered natural textures, and long-horizon dynamic replanning.", descZh: "突破高对比度背景与固定技能状态机限制，在任意未知物体几何、自然杂乱材质与长程动态扰动下自主规划执行。" },
      { state: "planned", tagEn: "NEXT · CAUSAL SCIENCE", tagZh: "下一步 · 主动科学", titleEn: "Multivariate Coupled Physics & Active Causal Intervention", titleZh: "多变量耦合动力学与主动因果实验闭环", descEn: "Crack non-monotonic rational-cubic & soft-Duffing boundaries (Q3 honest misses) and scale Active Galileo QBC to coupled multi-DOF scientific discovery.", descZh: "攻克非单调高阶有理/软杜芬方程边界（Q3 诚实未解项），将主动伽利略实验设计扩展至多变量耦合系统。" },
      { state: "planned", tagEn: "NEXT · L2–L3 MEMORY", tagZh: "下一步 · 持续记忆", titleEn: "Continual Cross-Session Episodic & Procedural Memory Consolidation", titleZh: "跨会话抗遗忘情景记忆与程序技能巩固", descEn: "Unify verified code, Lean lemmas, physical models, and visual failure cases into a Wake-Sleep consolidated memory without catastrophic drift.", descZh: "将已验代码、形式引理、物理方程与视觉失败教训统一沉淀至唤醒-睡眠持久记忆，消除长期漂移。" }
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
   Latest News Video Tracks (14 Real 30fps H.264 MuJoCo 4.1.0 MP4s)
   ========================================================================== */
const NEWS_VIDEO_TRACKS = [
  {
    id: "q2_raised",
    pillEn: "Q2 · Raised 80mm Table",
    pillZh: "Q2 · 升高桌面 80mm 堆叠",
    titleEn: "Milestone Q2 (Scene 1): Zero-Height-Prior Pure-RGB + Textured Checkerboard 50 Hz CBF",
    titleZh: "里程碑 Q2（场景 1）：零高度先验纯 RGB + 棋盘格纹理 50 Hz 运动 CBF 3D 堆叠",
    descEn: "Zero table_z_m reads anywhere in the controller. Dual-view RGB estimates grasp/stack heights directly across an 80 mm raised cube scene while temporal frame differencing tracks the moving 3D steel hazard over a textured checkerboard backdrop.",
    descZh: "控制器全程零 table_z_m 高度先验读取：由双视角纯 RGB 直接估计升高 80 mm 方块抓放高度，在棋盘格纹理背景下经 50 Hz 帧差跟踪动态障碍球并执行在线 CBF 避障。",
    metrics: [
      "Visual Height Error: 3.70 mm",
      "Textured Hazard RMSE: 0.72–2.20 mm",
      "Exact Min Clearance: +75.81 mm (0 contacts)",
      "No-CBF Ablation: Collision (-0.09 mm)"
    ],
    videos: [
      {
        src: "assets/news/q2_01_nocbf.mp4",
        badgeEn: "ABLATION · NO CBF (FAIL)",
        badgeZh: "消融对照 · 无 CBF（碰撞）",
        badgeClass: "rust",
        capEn: "VisHeight without CBF collides with the moving steel hazard sphere (exact mj_geomDistance = −0.09 mm).",
        capZh: "关闭主动 CBF 后机械臂与动态入侵钢球发生真实物理碰撞（mj_geomDistance = −0.09 mm）。"
      },
      {
        src: "assets/news/q2_01_full_gfort.mp4",
        badgeEn: "FULL G-FORT-Σ · 2/2 PASS",
        badgeZh: "完整 G-FORT-Σ · 零碰撞成功",
        badgeClass: "sage",
        capEn: "Zero-height-prior dual-view RGB + textured 50 Hz motion CBF clears the hazard by +75.81 mm and stacks cleanly.",
        capZh: "零高度先验纯视觉高度估计 + 纹理运动 CBF 以 +75.81 mm 裕度避障并精准完成红黄方块堆叠。"
      }
    ]
  },
  {
    id: "q2_lowered",
    pillEn: "Q2 · Lowered 48mm Table",
    pillZh: "Q2 · 降低桌面 48mm 堆叠",
    titleEn: "Milestone Q2 (Scene 2): 110 mm Tabletop Elevation Swing — Hardcoded-Z vs. Visual Height",
    titleZh: "里程碑 Q2（场景 2）：110 mm 桌面高度剧变——硬编码 Z 高度 vs 纯视觉高度估计",
    descEn: "Testing generalization across a 110 mm tabletop drop with smaller 48 mm cubes (stack green on blue). The hardcoded-Z baseline drifts to 23.87 mm XY error and fails, while zero-height-prior G-FORT-Σ lands at 1.49 mm XY error with +78.38 mm clearance.",
    descZh: "面对 110 mm 桌面落差与 48 mm 小方块（绿叠蓝），传统硬编码高度基线落位偏差高达 23.87 mm 并失效；零高度先验 G-FORT-Σ 将堆叠误差压至 1.49 mm，避障裕度达 +78.38 mm。",
    metrics: [
      "Tabletop Swing: 110 mm (80mm → 48mm)",
      "Full G-FORT Stack XY: 1.49 mm",
      "Hardcoded-Z Baseline: 23.87 mm (Fail)",
      "Exact Min Clearance: +78.38 mm"
    ],
    videos: [
      {
        src: "assets/news/q2_02_hardcoded_z.mp4",
        badgeEn: "BASELINE · HARDCODED Z (1/2)",
        badgeZh: "基线对照 · 硬编码高度 Z",
        badgeClass: "rust",
        capEn: "Calibrated hardcoded-Z assumptions break under the 110 mm tabletop drop (23.87 mm XY drift).",
        capZh: "桌面降低 110 mm 后固定高度假设失效，导致释放偏差扩大至 23.87 mm。"
      },
      {
        src: "assets/news/q2_02_full_gfort.mp4",
        badgeEn: "FULL G-FORT-Σ · 1.49 mm XY",
        badgeZh: "完整 G-FORT-Σ · 1.49 mm 精度",
        badgeClass: "sage",
        capEn: "Online visual height estimation adapts automatically to the lowered table and 48 mm cubes with 0 collisions.",
        capZh: "在线双视高度估计自动适配低桌面与 48 mm 方块，零碰撞完成 1.49 mm 级精准堆叠。"
      }
    ]
  },
  {
    id: "p1_tower",
    pillEn: "P1 · 3-Cube Free Tower",
    pillZh: "P1 · 纯 RGB 三层自由体叠塔",
    titleEn: "Milestone P1 (Scene 1): 100% Pure-RGB 50 Hz State-CBF 3-Cube Vertical Tower",
    titleZh: "里程碑 P1（场景 1）：100% 纯 RGB 50 Hz 状态反馈 CBF 三层自由体叠塔",
    descEn: "Eliminates ALL simulator mocap hazard reads (1.42–2.61 mm 3D stereo triangulation RMSE from pixels) and evaluates 3D exponential CBF directly on noisy end-effector state while building an upright 3-cube tower (RED on GREEN on BLUE) under 5.0× weight drift.",
    descZh: "彻底移除仿真器障碍物真值读取（纯双视像素 50 Hz 三角测距 RMSE 1.42–2.61 mm），在 5.0× 质量漂移、零焊接与含噪末端状态下自主堆出红-绿-蓝三层自由体高塔。",
    metrics: [
      "Tower Height z_top: 0.3599 m (dz 63.96/63.98 mm)",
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
        capZh: "无状态反馈 CBF 保护时，机械臂在叠塔运输途中与动态障碍发生 19 步真实碰撞。"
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
  },
  {
    id: "p1_reversed",
    pillEn: "P1 · Reversed Sequence",
    pillZh: "P1 · 逆序重排 + 16cm 位移",
    titleEn: "Milestone P1 (Scene 2): Compositional VLM Reversed Place→Stack Program + 16 cm Shift",
    titleZh: "里程碑 P1（场景 2）：跨实验室 VLM 可变拓扑逆序程序（先放后叠 + 16 cm 突发位移）",
    descEn: "Cross-lab VLM consensus (Qwen4 × Gemma-4) generates a variable-topology JSON action program executing place-first then stack-second, while surviving an unannounced 16 cm mid-execution cube shift and 976 online pure-RGB CBF hazard evasions.",
    descZh: "Qwen4 × Gemma-4 跨实验室 VLM 共识输出可变拓扑 JSON 动作程序（先放置紫块至蓝垫，再堆叠红块至黄块），并在执行中途捕获 16 cm 突发物体位移与 976 次纯视觉动态避障。",
    metrics: [
      "VLM Program Consensus: 2/2 (Qwen4 × Gemma-4)",
      "Mid-Execution Shift Recovered: 16 cm",
      "Active CBF Interventions: 976 steps",
      "Contacts: 48 → 0 · Final Stack XY: 4.79 mm"
    ],
    videos: [
      {
        src: "assets/news/p1_02_reversed_full.mp4",
        badgeEn: "VARIABLE-TOPOLOGY VLM · 4.79 mm XY",
        badgeZh: "可变拓扑逆序闭环 · 0 碰撞",
        badgeClass: "sage",
        capEn: "Full pure-RGB state-CBF execution of the reversed place→stack program with mid-execution rescan and 0 contacts.",
        capZh: "完整纯 RGB 状态 CBF 驱动的逆序先放后叠闭环，精准捕捉 16 cm 位移并零碰撞收官。"
      }
    ]
  },
  {
    id: "o1_closedloop",
    pillEn: "O1 · Closed-Loop Rescan",
    pillZh: "O1 · 闭环重扫与动态避障",
    titleEn: "Milestone O1: Mid-Execution 17 cm Unannounced Cube Shift + Moving 3D Hazard CBF",
    titleZh: "里程碑 O1：中途 17 cm 未知物体位移重扫 + 3D 动态钢球主动避障",
    descEn: "After Step 1 stacking, Cube C is shifted ~17 cm unannounced while a solid steel sphere sweeps across the transport corridor. Open-loop fails (0/2, 103–183 collision steps); full G-FORT-Σ re-localizes to 2.47–3.95 mm and clears the hazard with 0 contacts.",
    descZh: "第一步堆叠完成后，第三块方块在无预告下发生 ~17 cm 位移，同时刚体钢球横穿搬运走廊。开环对照组全部失败（103–183 碰撞步）；完整 G-FORT-Σ 纯视觉重扫误差仅 2.47–3.95 mm，零碰撞完成两步任务。",
    metrics: [
      "Mid-Rescan Error: 2.47–3.95 mm",
      "CBF-QP Interventions: 925–934 steps",
      "Base Cube Slide: 0.0 mm",
      "OpenLoop 0/2 → Full G-FORT 2/2 (0 contacts)"
    ],
    videos: [
      {
        src: "assets/news/o1_01_openloop.mp4",
        badgeEn: "BASELINE · OPEN-LOOP NO-CBF (FAIL)",
        badgeZh: "基线对照 · 开环无避障（失败）",
        badgeClass: "rust",
        capEn: "Open-loop grasps empty air after the 17 cm mid-execution shift and collides with the sweeping hazard sphere.",
        capZh: "开环控制器无法感知 17 cm 中途位移导致抓空，并与横穿钢球发生严重碰撞。"
      },
      {
        src: "assets/news/o1_01_full_gfort.mp4",
        badgeEn: "FULL G-FORT-Σ · CLOSED-LOOP 2/2",
        badgeZh: "完整 G-FORT-Σ · 闭环全胜",
        badgeClass: "sage",
        capEn: "Mid-execution RGB rescan + online 3D CBF-QP achieves 0 contacts (+44.4 mm clearance) and 6.85 mm placement.",
        capZh: "中途纯 RGB 视觉重扫叠加在线 CBF-QP 实现 0 接触避障（+44.4 mm 裕度）与精准落位。"
      }
    ]
  },
  {
    id: "n2_m3_kppp",
    pillEn: "N2 / M3 / K+++ · Multi-Step & Invariance",
    pillZh: "N2 / M3 / K+++ · 连续叠放与颜色无关",
    titleEn: "Milestones N2, M3 & K+++: 2-Step Stacking, Cluttered 5-Object Tabletops & Color-Agnostic Geometry",
    titleZh: "里程碑 N2 / M3 / K+++：连续两步 6-DOF 堆叠、杂乱 5 物体桌面与颜色无关几何不变性",
    descEn: "Chronicles the rapid progression from K+++ color-agnostic geometric shape invariance (3/3 unseen color pairs) through M3 cross-lab VLM 5-object cluttered manipulation (4/4, 0.0 mm distractor drift) to N2 unbroken 2-step cube-on-cube stacking under 5.0× drift.",
    descZh: "集中呈现从 K+++ 颜色无关几何不变性（3/3 全新配色），到 M3 跨实验室 VLM 5 物体杂乱桌面精准抓取（4/4，干扰物零位移），再到 N2 连续两步 6-DOF 方块叠放的完整演进轨迹。",
    metrics: [
      "N2 2-Step Stack dz: 63.96 mm (vs 64.00 mm)",
      "M3 Cluttered 5-Object: 4/4 · 0.0 mm distractor drift",
      "K+++ Unseen Color Pairs: 3/3 (old mask: 0/3)",
      "All Videos: 30fps Real MuJoCo 4.1.0 Free-Body"
    ],
    videos: [
      {
        src: "assets/news/n2_01_multistep.mp4",
        badgeEn: "MILESTONE N2 · 2-STEP 6-DOF STACK",
        badgeZh: "里程碑 N2 · 连续两步 6-DOF 叠放",
        badgeClass: "sage",
        capEn: "Unbroken stack (RED on YELLOW) + sequential place (PURPLE to BLUE pad) under 5.0× drift (dz = 63.96 mm).",
        capZh: "5.0× 漂移下无缝连续执行“红叠黄 + 紫放蓝垫”，堆叠高度 63.96 mm（理论 64.00 mm）。"
      },
      {
        src: "assets/news/m3_01_cluttered.mp4",
        badgeEn: "MILESTONE M3 · 5-OBJECT CLUTTERED",
        badgeZh: "里程碑 M3 · 5 物体杂乱桌面 4/4",
        badgeClass: "prussian",
        capEn: "Qwen4 × Gemma-4 cross-lab VLM consensus picks the exact red cube to blue pad with 0.0 mm distractor drift.",
        capZh: "Qwen4 × Gemma-4 跨实验室 VLM 协同在 5 物体杂乱桌面精准抓取目标且干扰物 0.0 mm 位移。"
      }
    ]
  }
];

/* Chronological Editorial Dispatches (Latest First: Q -> P -> O -> N -> L/M -> K+++) */
const NEWS_CARDS = [
  {
    id: "q2_raised",
    dispatchIdx: 0,
    dateEn: "DEC 16, 2026",
    dateZh: "2026年12月16日",
    chip: "MILESTONE Q · 2/2",
    video: "assets/news/q2_01_full_gfort.mp4",
    titleEn: "Zero-Height-Prior Pure-RGB 3D Stacking",
    titleZh: "零高度先验纯 RGB 棋盘格 3D 堆叠",
    summaryEn: "Adapts across a 110 mm table swing with 50 Hz textured motion CBF (+75.8 mm clearance) and cracks quartic-rational physics.",
    summaryZh: "控制器零高度先验读取，跨越 110 mm 桌面落差实现 +75.8 mm 净空避障，并破解四次有理物理方程。"
  },
  {
    id: "p1_tower",
    dispatchIdx: 1,
    dateEn: "DEC 16, 2026",
    dateZh: "2026年12月16日",
    chip: "MILESTONE P · 8/8 OOD",
    video: "assets/news/p1_01_tower_full.mp4",
    titleEn: "Pure-RGB 3-Cube Tower & 8/8 Cold OOD",
    titleZh: "100% 纯 RGB 三层叠塔与 8/8 冷盲 OOD",
    summaryEn: "50 Hz stereo pixel triangulation builds a 3-cube free tower at 0 contacts while self-verification hits 429/429 zero-FP.",
    summaryZh: "彻底移除仿真器真值读取实现零碰撞三层自由体叠塔，双过滤自验证达成连续 9 里程碑 429/429 零误报。"
  },
  {
    id: "o1_closedloop",
    dispatchIdx: 2,
    dateEn: "DEC 16, 2026",
    dateZh: "2026年12月16日",
    chip: "MILESTONE O · 25/25 LEAN",
    video: "assets/news/o1_01_full_gfort.mp4",
    titleEn: "Mid-Execution Rescan & 5/5 Induction Proofs",
    titleZh: "中途 17 cm 位移闭环重扫与 5/5 递归证明",
    summaryEn: "Recovers from unannounced 17 cm cube shifts under moving hazards (103–183 → 0 contacts) and proves 5/5 recursive Lean 4 laws.",
    summaryZh: "纯视觉捕捉中途 17 cm 突发位移并以零接触避开钢球；Lean 4 Core 攻克 5/5 自定义递归归纳定理。"
  },
  {
    id: "n2_m3_kppp",
    dispatchIdx: 3,
    dateEn: "DEC 15, 2026",
    dateZh: "2026年12月15日",
    chip: "MILESTONE N · 3/3 PHYS",
    video: "assets/news/n2_01_multistep.mp4",
    titleEn: "Depth-4 Physics 3/3 & 2-Step 6-DOF Stacking",
    titleZh: "深度 4 物理 3/3 达标与连续两步 6-DOF 堆叠",
    summaryEn: "Cracks damped exponential oscillation (+0.99990 OOD R²), stacks cubes continuously under 5× drift, and proves pow2_gt_self.",
    summaryZh: "攻克衰减振荡物理墙（+0.99990），在 5× 漂移下无缝连续堆叠方块，并证毕 4/5 非 grind 归纳定理。"
  },
  {
    id: "n2_m3_kppp",
    dispatchIdx: 4,
    dateEn: "DEC 15, 2026",
    dateZh: "2026年12月15日",
    chip: "ATLAS V3 · 110.4B",
    video: "assets/news/m3_01_cluttered.mp4",
    titleEn: "110.4B Four-Lab Atlas v3 Under 9.16 GiB",
    titleZh: "110.4B 四实验室 Atlas v3 单卡 ≤ 9.16 GiB",
    summaryEn: "Pages Qwen4, Gemma-4, Goedel-Prover, and BitNet in one session — jumping Lean 4 Core from 0/5 to 10/10.",
    summaryZh: "单会话原子分页阿里、Google、普林斯顿与微软 6 款模型，Lean 4 核心证明跃升至 10/10，杂乱桌面 4/4。"
  },
  {
    id: "q2_lowered",
    dispatchIdx: 0,
    dateEn: "DEC 16, 2026",
    dateZh: "2026年12月16日",
    chip: "MILESTONE Q2 · 1.49 mm",
    video: "assets/news/q2_02_full_gfort.mp4",
    titleEn: "110 mm Elevation Drop: 1.49 mm Stack Precision",
    titleZh: "110 mm 桌面落差：1.49 mm 级视觉堆叠",
    summaryEn: "Where hardcoded-Z degrades to 23.87 mm error on lowered 48 mm cubes, visual height estimation lands cleanly at 1.49 mm.",
    summaryZh: "面对降低 110 mm 的 48 mm 小方块，硬编码高度误差暴增至 23.87 mm，纯视觉高度估计稳居 1.49 mm。"
  }
];

/* Chronological Editorial Dispatches (Latest First: Q -> P -> O -> N -> L/M) */
const NEWS_DISPATCHES = [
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
      "<strong>Q2 Embodied 3D:</strong> HardcodedZ 1/2 → VisHeightNoCBF 0/2 → <strong>Full VisH+TexturedCBF 2/2</strong> (0 contacts, exact mj_geomDistance clearance +75.81 / +78.38 mm, 1.49 mm lowered stack XY).",
      "<strong>Q3 Cross-Lab Physics:</strong> Google <code>Gemma-4-26B</code> cracked Milestone P's sole miss <code>open_phys_rational_quartic</code> (OOD R² = <strong>+0.99988</strong>, exponent 3.99901 vs 4.0) while MDL pruned injected 5th-degree blow-up control.",
      "<strong>Q1 Neutral Lean 4 Core:</strong> <code>Qwen4-35B-A3B</code> proved <code>myApp_assoc</code> and <code>myLen_myRev</code> (0 grind, 0 Classical.choice), expanding the single-file SQLite vault to <strong>29/29</strong> (0 sorryAx)."
    ],
    bulletsZh: [
      "<strong>Q2 零高度先验 3D 堆叠：</strong> 硬编码高度 1/2 → 无 CBF 0/2 → <strong>完整纯视觉高度 + 棋盘格运动 CBF 2/2</strong>（0 碰撞，精确几何净空 +75.81 / +78.38 mm，48 mm 低桌堆叠精度 1.49 mm）。",
      "<strong>Q3 四次有理物理方程破解：</strong> Google <code>Gemma-4-26B</code> 零模板攻克里程碑 P 唯一未解方程 <code>open_phys_rational_quartic</code>（OOD R² = <strong>+0.99988</strong>，指数 3.99901 vs 4.0），主动发散惩罚成功剪枝 5 次多项式对照组。",
      "<strong>Q1 零提示纯 Lean 4：</strong> <code>Qwen4-35B-A3B</code> 证毕 <code>myApp_assoc</code> 与 <code>myLen_myRev</code>（零 grind、零选择公理），单文件编译 SQLite 引理库扩充至 <strong>29/29</strong>（0 sorryAx）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_q2_patched_ablation.json"
  },
  {
    date: "2026-12-16 01:54",
    tagEn: "MILESTONE P · AUDIT #16",
    tagZh: "里程碑 P · 第 16 轮审计",
    videoId: "p1_tower",
    titleEn: "100% Pure-RGB 50 Hz State-CBF 3-Cube Tower & 8/8 (100%) Cold Blind OOD Mutant Recall",
    titleZh: "100% 纯 RGB 50 Hz 状态 CBF 三层自由体叠塔 + 冷盲 OOD 8/8 (100%) 满杀",
    leadEn: "Eliminated all simulator mocap hazard reads for 3D CBF control, achieved a 9-milestone 0.00% FP streak (429/429 clean), and unlocked 8/8 Cold Blind OOD recall.",
    leadZh: "彻底告别仿真器障碍物真值读取，完成三层无焊接高塔与逆序重排闭环；双过滤自验证创下连续 9 里程碑 0.00% 误报纪录并实现冷盲 OOD 8/8 满杀。",
    bulletsEn: [
      "<strong>P1 Pure-RGB State-CBF:</strong> 50 Hz dual-view pixel triangulation (1.42–2.61 mm RMSE) builds a 3-cube free tower (z_top = 0.3599 m, 19 → 0 contacts) and reversed place→stack sequence (48 → 0 contacts).",
      "<strong>P2-A Cold Blind OOD 8/8 (100%):</strong> Both <code>Gemma-4-26B</code> and <code>Qwen4-35B</code> independently killed the final subtle mutant (<code>ood_06</code>); cumulative record now <strong>135/135 buggy pruned, 429/429 clean (0.00% FP)</strong>.",
      "<strong>P2-B & P3:</strong> Cross-lab exact +1.00000 rational physics (<code>lorentz_well</code> by Google + <code>michaelis_hill</code> by Alibaba) and neutral Lean 4 vault reuse (<strong>27/27</strong> lemmas)."
    ],
    bulletsZh: [
      "<strong>P1 纯像素状态 CBF：</strong> 双视角 50 Hz 像素三角测距（1.42–2.61 mm RMSE）完成三层自由体高塔（19 → 0 碰撞）与 16 cm 突发位移逆序任务（48 → 0 碰撞）。",
      "<strong>P2-A 冷盲 OOD 8/8（100%）满杀：</strong> <code>Gemma-4-26B</code> 与 <code>Qwen4-35B</code> 双双独立击杀最后一块隐蔽变异体（<code>ood_06</code>）；连续 9 里程碑累计 <strong>135/135 缺陷剪枝、429/429 零误报</strong>。",
      "<strong>P2-B 与 P3：</strong> 跨实验室双双达成 +1.00000 精确有理物理定律（Google <code>lorentz_well</code> + Alibaba <code>michaelis_hill</code>），零提示 Lean 4 引理库扩充至 <strong>27/27</strong>。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_p_pure_rgb_cbf_3tower_ood8_rational_report.json"
  },
  {
    date: "2026-12-16 00:20",
    tagEn: "MILESTONE O · AUDIT #15",
    tagZh: "里程碑 O · 第 15 轮审计",
    videoId: "o1_closedloop",
    titleEn: "Closed-Loop Mid-Execution Rescan + Dynamic 3D CBF & 5/5 Custom Recursive Induction in Lean 4",
    titleZh: "中途闭环重扫与动态 3D 避障全胜 + 自定义递归归纳 Lean 4 证明 5/5 全通",
    leadEn: "Overcame unannounced ~17 cm mid-execution object shifts paired with a sweeping 3D hazard sphere, while cracking 5/5 custom recursive-definition induction proofs.",
    leadZh: "成功应对执行中途 17 cm 未知物体位移与横穿 3D 钢球双重扰动；并在纯 Lean 4.36.0 Core 中一举攻克 5/5 自定义递归归纳定理。",
    bulletsEn: [
      "<strong>O1 Closed-Loop Dynamic CBF:</strong> OpenLoop 0/2 → ClosedLoopNoCBF 0/2 → <strong>Full G-FORT 2/2</strong> (2.47–3.95 mm mid-rescan, 925–934 CBF-QP interventions, 103–183 → 0 contacts).",
      "<strong>O3 Recursive Induction 5/5:</strong> Proved <code>two_mul_sumTo</code>, <code>sumOdd_eq_sq</code>, <code>sumPow2_eq</code>, <code>six_mul_sumSq</code>, and <code>pow3_ge_two_mul_add_one</code> (4/5 zero grind, zero Classical.choice; <strong>25/25</strong> vault)."
    ],
    bulletsZh: [
      "<strong>O1 闭环动态 CBF：</strong> 开环 0/2 → 无 CBF 闭环 0/2 → <strong>完整 G-FORT 2/2</strong>（重扫误差 2.47–3.95 mm，925–934 次在线干预，碰撞步数由 103–183 归零）。",
      "<strong>O3 自定义递归归纳 5/5：</strong> 全部证毕 <code>two_mul_sumTo</code>、<code>sumOdd_eq_sq</code>、<code>sumPow2_eq</code>、<code>six_mul_sumSq</code> 与 <code>pow3_ge_two_mul_add_one</code>（引理库达 <strong>25/25</strong>）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_o_closedloop_ood8_induction_report.json"
  },
  {
    date: "2026-12-15 23:06",
    tagEn: "MILESTONE N · AUDIT #14",
    tagZh: "里程碑 N · 第 14 轮审计",
    videoId: "n2_m3_kppp",
    titleEn: "Depth-4 Physics 3/3 Predictive OOD, 2-Step 6-DOF Stacking & Non-grind Inductive Lean 4",
    titleZh: "深度 4 物理发现 3/3 达标、连续两步 6-DOF 堆叠与非 grind 归纳定理证明",
    leadEn: "Cracked Milestone L's damped exponential oscillator wall (+0.99990 OOD R²), executed unbroken 2-step 6-DOF stacking, and proved 4/5 strictly non-grind quartic/inductive theorems.",
    leadZh: "以盒内结构诊断引导攻克衰减振荡物理墙（OOD R² = +0.99990），实现 5.0× 漂移下连续两步 6-DOF 叠放，并证毕 4/5 严格非 grind 四次与归纳定理。",
    bulletsEn: [
      "<strong>N1 Depth-4 Physics (3/3):</strong> <code>Qwen4-35B</code> cracked <code>damped_exp_osc</code> (−52.07 → <strong>+0.99990</strong>, constants < 0.6%) + <code>gaussian_well</code> (+0.99999); MDL safely retained Pure GP on <code>lorentz_well</code> (+0.99154).",
      "<strong>N2 & N3:</strong> Continuous 2-step 6-DOF stacking (2/2, dz = 63.96 mm vs 64.00 mm) and 4/5 non-grind Lean 4 Core proofs including <code>pow2_gt_self</code> (<strong>20/20</strong> vault)."
    ],
    bulletsZh: [
      "<strong>N1 深度 4 物理（3/3）：</strong> <code>Qwen4-35B</code> 攻克衰减指数振荡（−52.07 → <strong>+0.99990</strong>，常数误差 < 0.6%）与高斯势阱（+0.99999）；MDL 在洛伦兹势阱安全保留纯 GP（+0.99154）。",
      "<strong>N2 与 N3：</strong> 连续两步 6-DOF 堆叠 2/2（堆叠高度 63.96 mm），及含 <code>pow2_gt_self</code> 在内的 4/5 非 grind 定理（引理库 <strong>20/20</strong>）。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_n_next_frontier_report.json"
  },
  {
    date: "2026-12-15 22:06",
    tagEn: "MILESTONES L & M · AUDITS #12–13",
    tagZh: "里程碑 L & M · 第 12–13 轮审计",
    videoId: "n2_m3_kppp",
    titleEn: "2026 Atlas v3 Live: 110.4B Cross-Lab 6-Chart Paging (4 Labs) Strictly Under 9.16 GiB VRAM",
    titleZh: "2026 Atlas v3 正式落地：跨 4 大实验室 110.4B 六图册单会话实跑 ≤ 9.16 GiB 显存",
    leadEn: "Unified Alibaba (Qwen4-35B-A3B, Qwen3.5-9B), Google DeepMind (Gemma-4-26B-A4B, Gemma-4-E4B), Princeton (Goedel-Prover-V2-8B), and Microsoft (BitNet-b1.58-2B-4T) inside ONE RTX 4080 laptop session.",
    leadZh: "在单张笔记本 RTX 4080 显卡的一次连续会话内原子分页运行阿里、Google DeepMind、普林斯顿与微软四大实验室 6 款前沿模型（总标称 110.4B，峰值物理显存仅 9.1572 GiB）。",
    bulletsEn: [
      "<strong>Lean 4 Phase Transition (0/5 → 10/10):</strong> <code>Qwen4-35B-A3B</code> shattered every Milestone K nonlinear wall (<code>two_ab_le_sq_sum</code>, <code>cauchy_schwarz_2d</code>, <code>brahmagupta_fibonacci</code>, Olympiad Muirhead <code>cubic_nonneg_pos</code>).",
      "<strong>Native 3D Vision & Cluttered Tabletop:</strong> 10/10 untruncated 3D stereo accuracy + 4/4 cross-lab VLM consensus (<code>Qwen4 × Gemma-4</code>) on 5-object cluttered tabletops (0.0 mm distractor drift). <em>Honest note:</em> <code>BitNet-1.58-2B</code> verified 0.59 GiB VRAM Floor 2b but scored 2/8 on routing."
    ],
    bulletsZh: [
      "<strong>Lean 4 非线性相变（0/5 → 10/10）：</strong> <code>Qwen4-35B-A3B</code> 全数攻克里程碑 K 遗留非线性墙与奥数级三次 Muirhead 不等式（<code>0 sorryAx</code>）。",
      "<strong>原生 3D 视觉与杂乱桌面：</strong> 10/10 立体安全判别 + 4/4 跨实验室 VLM 共识 5 物体杂乱抓取（干扰物 0.0 mm 位移）。<em>诚实披露：</em> <code>BitNet-1.58-2B</code> 实证 0.59 GiB 显存下界但路由得分仅 2/8。"
    ],
    reportPath: "tier3_live/results/tier3_milestone_m_v3_heterogeneous_report.json"
  }
];
