/* ==========================================================================
   ProjectT — "Toward the Future: A Small Research Project Dedicated to AGI/ASI"
   Completely rewritten concise editorial content across 10 clean subpages.
   ========================================================================== */

const REPO_URL = "https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT";
const REPO_BLOB = `${REPO_URL}/blob/main`;
const ZENODO_DOI = "https://doi.org/10.5281/zenodo.25253463";

const SITE_NAV = [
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
    roadTitle: "2026 Atlas v3: <span class='serif-em'>~108B heterogeneous intelligence inside 11 GiB.</span>",
    roadLead: "Upgrading our audited 41.47B v2 kernel into a cross-lineage Regime III platform — and reproducing every proof and benchmark locally in one command.",
    reproHead: "ONE-COMMAND LOCAL VERIFICATION (POWERSHELL)",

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
    roadTitle: "2026 Atlas v3：<span class='serif-em'>同等 11 GiB 显存内的 ~108B 跨血统演进。</span>",
    roadLead: "从经审计的 41.47B v2 内核升级至 ~108B 异构 6 图册平台，并支持任意研究者在本地单命令复核全部证明与实验。",
    reproHead: "一键本地验证与基准复现（POWERSHELL）",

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
  { route: "roadmap/", svg: `<svg viewBox="0 0 24 24"><path d="M4 18h16M6 14l4-4 4 3 4-7"/></svg>`, titleEn: "2026 Atlas v3", titleZh: "2026 演进与复现", descEn: "Scaling to ~108B cross-lineage intelligence inside 11 GiB + one-command verification.", descZh: "在 11 GiB 红线内演进至 ~108B 异构图册，以及一键本地复现脚本。", footEn: "roadmap/", footZh: "查看路线 →" }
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

const ROADMAP_STAGES = [
  { codeEn: "STAGE 1 · MILESTONE L", codeZh: "第一阶段 · 里程碑 L", statusEn: "Active", statusZh: "推进中", active: true, titleEn: "Qwen4-35B-A3B Flagship Chart 7", titleZh: "Qwen4-35B-A3B 旗舰图册 7", descEn: "~57B total-param MoE+PLE native multimodal engine running in ~7.0–9.5 GiB VRAM via llama.cpp mmap.", descZh: "约 57B 总参原生多模态旗舰在 ~7.0–9.5 GiB 单卡显存内高速运行，替代 Qwen3-14B。", specs: ["chart_qwen4_35b_a3b (32.94 GB)", "Cold OOD · Lean 4 Nonlinear · MDL GP"] },
  { codeEn: "STAGE 2 · CROSS-LINEAGE", codeZh: "第二阶段 · 跨血统融合", statusEn: "Next", statusZh: "下一阶段", active: false, titleEn: "Gemma-4-26B-A4B & Goedel-Prover-V2", titleZh: "跨血统陪审团与 Lean 4 专精证明器", descEn: "Eliminating single-family jury blind spots and adding native Lean 4 compiler-feedback RL proving.", descZh: "引入 Google Gemma-4-26B-A4B 消除同源盲区，接入 Goedel-Prover-V2-8B 升级证明能力。", specs: ["chart_gemma4_26b_a4b (14.79 GB)", "chart_goedel_prover_v2_8b (5.03 GB)"] },
  { codeEn: "STAGE 3 · REGIME III", codeZh: "第三阶段 · Regime III", statusEn: "2026", statusZh: "2026 目标", active: false, titleEn: "~108B Atlas + Native 1.58-Bit Ternary", titleZh: "~108B 异构总图册与 1.58-bit 闭环", descEn: "Six-chart ~108B heterogeneous local platform inside ≤ 11.0 GiB VRAM with BitNet-b1.58-2B-4T.", descZh: "在 ≤ 11.0 GiB 红线内完成 ~108B 六图册异构体系，实证最小显存下界 Floor 2。", specs: ["chart_gemma4_e4b_omni + Qwen3.5-9B", "chart_bitnet_158_2b (1.19 GB)"] }
];

const FOOTER_ACCORDION = [
  { titleEn: "Explore Chapters", titleZh: "全站导览", links: [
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
    { en: "2026 Atlas v3 Roadmap", zh: "2026 Atlas v3 路线图", route: "roadmap/" }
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
