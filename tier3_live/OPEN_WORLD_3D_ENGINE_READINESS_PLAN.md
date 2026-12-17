# G-FORT-$\Sigma$ (`ProjectT`) 开放世界 3D 仿真引擎演进准备文档
## 从 MuJoCo 4.1.0 精密动力学基准到 Godot 4 / UE5 照片级现实世界仿真（双引擎分层架构）

- **文档版本**：v1.0（Milestone AC 运行期规划，对应 $\Xi_{\text{AGI}}$ 对数导航仪 Phase II 跃迁）
- **目标硬件平台**：单机消费级笔记本 — NVIDIA GeForce RTX 4080 Laptop GPU（**`12 GiB` 物理显存，硬红线严格 `< 11.0 GiB` 且 `0` 次 CUDA OOM**）、`31.19 GiB` DDR5 系统内存、AMD Ryzen 9 7945HX（16C/32T）
- **核心原则**：**零工业级昂贵传感器假设**（纯 RGB 相机 + 消费级 20 ms 通信延迟 + 2 阶惯性齿隙 + 偏心负载）、**零 `torch` 主进程树低内存模式**、**全链路 30fps 视频目视审查 + 独立反吹牛防泄露审计**。

---

## 1. 战略动机：为什么必须从纯 MuJoCo 升级为「双引擎分层架构」？

按照统一 AGI 临界数公式（见 [`XI_AGI_Universal_Criticality_Number_Paper.pdf`](paper/XI_AGI_Universal_Criticality_Number_Paper.pdf)）：

$$\Xi_{\text{AGI}}(\mathcal{A}) = \bigl(\mu_{\text{OOD}} \cdot \mu_{\text{FORM}} \cdot \mu_{\text{EMB}} \cdot \mu_{\text{TOM}}\bigr)^{1/4} \cdot \exp(-L_{\text{dag}}\epsilon_{\text{FP}}) \cdot \frac{S_{\text{ver}}}{H_{\text{env}}} \cdot \min\!\left(1, \frac{\tau_{\text{phys}}}{\tau_{\text{loop}}}\right)$$

1. **专门物理内核（MuJoCo 4.1.0 + 柔体/MPM 求解器）的不可替代优势**：亚毫米级椭圆摩擦锥（`condim="4" cone="elliptic"`）、扭转/滚动接触、精确 `mj_geomDistance` 碰撞间隙审计、隐式快速接触求解（`implicitfast`）、可变形柔体（布料/线缆/颗粒/液体代理）与极低显存开销（`~0.1–0.3 GiB`）。它绝不仅是“回归测试工具”，而是**持续接管重接触与柔体物理的专门物理内核**。
2. **纯 MuJoCo 渲染与大场景交互的天花板**：即使引入无过曝暗格棋盘格与阴影（Milestone AC1），MuJoCo 的 OpenGL 管线在**复杂 PBR 材质（拉丝金属、玻璃、木纹、布料）、真实全局光照/焦散、多房间大场景空间交互与动态遮挡**上仍明显弱于现代 3D 引擎，导致开放世界 $\mu_{\text{EMB}}$ 存在视觉与空间域差距。
3. **结论**：**升级为「混合协同物理内核架构」**：
   - **重接触与柔体专门物理内核**：MuJoCo 4.1.0（及后续专用柔体/MPM 求解器）持续接管精密重接触、椭圆扭转摩擦、齿隙、线缆/柔体形变与 CBF 安全间隙严格验证；
   - **大场景空间交互与光学渲染引擎**：严格在 **Milestone AK（完成 AG–AJ 去外助力四刀之后）** 接入本机已安装的 **Godot 4.7.2 + Jolt Physics 3D**（专攻多房间大场景空间交互、建筑级铰接家具与 PBR 照片级光学渲染），成熟后再按 **G-FORT 时分换页协议**评估接入 **UE5**。

---

## 2. 本机硬件硬账对比（RTX 4080 `12 GiB` VRAM / `31.19 GiB` RAM）

> **显存铁律**：`AtlasV3Orchestrator` 单次加载 `Qwen4-35B-A3B`（16L 文本 `9.34 GiB` / 视觉 `~9.67 GiB`）或 `Gemma-4-26B-A4B`（`~9.16 GiB`）已占用约 `9.2–9.7 GiB` VRAM，剩余同驻裕量仅 **`~1.3–1.8 GiB`**；若加载轻量 `Gemma-4-E4B`（`~4.5–5.5 GiB`），剩余裕量约 **`~5.5 GiB`**。

| 引擎 | 视觉逼真度 | 物理接触严谨度 | 离屏渲染显存开销 | 系统内存 & 磁盘开销 | 与 Atlas v3 协同模式 | 角色定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **专门物理内核（MuJoCo 4.1.0 / 柔体 MPM）**（现役） | 低（基础光栅） | **极高**（重接触/椭圆摩擦锥/柔体/精确几何距离） | `0.1–0.3 GiB` | `< 0.6 GiB` RAM / `< 50 MB` | **全程零冲突同驻** | **持续接管重接触与柔体物理** |
| **Godot 4.7.2 (Jolt 3D)**（**AK 接入主力**） | **高**（完整 PBR、实时动态阴影、玻璃金属反射、多房间场景） | 中高（Jolt 3D 擅长大场景刚体与建筑级关节交互） | **`0.3–0.8 GiB`** | `~0.5–1.5 GiB` RAM / 本机已装 `v4.7.2 Mono` | **可与 26B/35B 轻量同驻或毫秒级换页；与 `Gemma-4-E4B` 完美实时闭环** | **专攻大场景空间交互与光学渲染** |
| **Unity (URP / Robotics)**（备选生态） | 高（URP/HDRP、AI2-THOR / ProcTHOR 资产） | 中高（`ArticulationBody` 机械臂） | `0.8–2.0 GiB` | `~2–4 GiB` RAM / `~8–15 GB` 磁盘 | 极简 URP 勉强同驻；标准场景需时分换页 | 家居多房间交互备选（抽屉/开关/海量资产） |
| **Unreal Engine 5 (UE5)**（**终极考场**） | **顶级照片级**（Lumen 全局光 + Nanite + 真实材质/镜头） | 中（Chaos 偏视觉，精细接触弱于 MuJoCo） | **`3.5–6.5 GiB`** | **`8–14 GiB` RAM** / **`60–120 GB` 磁盘** | **严禁与 26B/35B 同驻！必须执行 Chart-Paged 时分换页** | **Phase III 照片级开放世界 OOD 终极考场** |

---

## 3. 分阶段切入路线图与进入门槛（Gate Criteria）

切入时机**不设在“所有基线彻底结束之后”**，也不在当前中断正在推进的底层攻坚，而是按三个清晰阶段递进：

### Stage 1：MuJoCo 4.1.0 消费级底层铁三角收官（Milestone AC → AD / AE）
- **Milestone AC（运行中）**：全进程树零 `torch` + 主动内存/OOM 守卫 + `0.0%` 过曝暗格棋盘格严格帧差追踪 + 2 阶惯性 `dq` 耦合齿隙 + 插入排序完整规范正确性（有序性 ∧ 多重集重数守恒）+ 盒内参数绑定 MDL 3D 物理发现。
- **Milestone AD / AE（底层收官目标）**：
  1. **去高饱和色块依赖（无色/自然纹理物体）**：目标物与桌面均含低饱和度/杂乱自然纹理，禁止依赖 `sat > 55` 简易色度分割，改用纯 RGB 几何/深度/多视角轮廓或 VLM 开放词汇指代 + 跟踪；
  2. **未知物体几何 & 未知重心抓取**：非长方体（圆柱、不规则复合体）与未知重量自适应抓取；
  3. **形式化与科学发现双翼推进**：在零导入 Lean 4.36.0 Core 扩展至归并排序 / 二叉搜索树（BST）等更深算法，并在 3D 物理继续攻克全新冷定律的精确简约恢复。
- **进入 Stage 2（Godot 4）的 4 条硬门槛**：
  - [ ] 连续保持 `0` 次 CUDA OOM、`nvidia-smi < 11.0 GiB`、峰值系统 RAM `< 26.5 GiB`；
  - [ ] MuJoCo 下消费级 2 阶惯性齿隙 + `20 ms` 延迟 + 无高饱和颜色捷径控制器稳定达标；
  - [ ] 独立反吹牛审计持续保持 `0 P0 / 0 P0-Methodology`；
  - [ ] `tools/godot4/` 便携无头二进制及 Python 零 `torch` 桥接脚本通过 CPU 烟雾测试。

### Stage 2：Godot 4 + Jolt 3D 开放世界沙盒接入（Milestone AF → AG）
- **工程形态**：
  - 安装路径：`e:\ProjectT\tools\godot4\`（已由 `.gitignore` 隔离，**永不提交二进制至 GitHub**）；
  - 通信协议：轻量级本地 `127.0.0.1` TCP / JSON-RPC（`tier3_live/godot4_bridge.py`，**100% 零 `torch`**），支持 `reset(seed, layout)`、`step(ctrl, n_substeps)`、`render_rgb(cam_id, w, h)`、`get_proprioception()`、`audit_contacts()`；
  - 物理引擎：启用 **Godot Jolt Physics**（稳定刚体堆叠与 6-DOF 关节约束）。
- **核心科学考核任务（彻底超越 MuJoCo 合成桌面）**：
  1. **真实 PBR 杂乱桌面整理**：木纹/石纹/金属反光桌面、多方向动态光源与真实软阴影、日常杂物（杯子、罐头、纸盒、工具）与随机遮挡；
  2. **多视角纯 RGB 开放词汇操作**：VLM（`Gemma-4-26B` × `Qwen4-35B` 跨实验室共识）直接根据自然语言指令（如 `"把金属杯放到木质托盘上，避开滚动的小球"`）输出空间指代与动作序列；
  3. **多房间/可动家具初探（AG）**：推开挡路障碍物、打开抽屉/盒盖取物、动态光照突变下的鲁棒视觉重扫。

### Stage 3：Unreal Engine 5 照片级现实世界考场（Milestone AH+）
- **核心架构 — G-FORT Chart-Paged 时分换页协议（解决 `12 GiB` 显存互斥）**：
  ```text
  [Step 1] AtlasV3.pin(Qwen4 / Gemma-4)     -> VRAM ~9.3-9.7 GiB (UE5 未运行)
           读取当前多视角照片级 RGB 帧，产出高层开放世界任务计划 / 控制策略 / 安全约束
  [Step 2] AtlasV3.evict()                  -> VRAM 回收至 ~0.08 GiB，RAM 回收至 ~14 GiB
  [Step 3] 启动 UE5 离屏/无头仿真进程       -> VRAM ~4.0-6.5 GiB（严格 < 11.0 GiB！）
           执行 50 Hz 闭环控制 + 30fps 照片级 MP4 录制 + 采集接触/失败反例帧
  [Step 4] 关闭 UE5 进程并确认显存清零      -> VRAM 回收至 ~0.10 GiB
  [Step 5] AtlasV3.pin(...) 反思与进化      -> 对失败轨迹做因果诊断、修订策略或形式化约束
  ```
- **低延迟实时视觉闭环备选**：若需在 UE5 运行期间实时调用 VLM，仅启用小图谱 `Gemma-4-E4B`（或 `Qwen3.5-9B` 低层量化，需实测总显存严格 `< 10.5 GiB` 并写入 `nvidia-smi` 硬断言）。
- **接口路径**：支持通过 Python Remote Execution / Socket 桥接或已配置的 `unreal-mcp` 服务驱动 UE5 场景加载、光照随机化、相机抓帧与状态回传；**不以 Chaos 替代 MuJoCo 的微米级力学回归测试**。

---

## 4. 反吹牛、防数据泄露与审计红线（全引擎统一标准）

无论切换到 Godot 4 还是 UE5，以下 **5 条审计铁律** 一律沿用，不得妥协：
1. **零地面真值泄露**：控制器与 VLM 只能读取渲染 RGB 像素与带噪关节本体感觉，禁止读取引擎内部物体精确世界坐标（仅限审计模块用于事后计算误差）；
2. **相机像素质量强制自检**：每次预扫与运行自动计算并落盘 `clipped_255_pct`、`luma_mean/std/min/max` 与暗区占比，杜绝过曝纯白假纹理（永久封堵 Audit #28 `P1-1 [HIGH]` 类问题）；
3. **30fps 双视角 H.264 视频必检**：每次消融与完整运行均输出 30fps 双视角 `.mp4`（第三人称透视 + 机载/俯视相机），汇报与审计前必须逐段目视核验；
4. **严格多基线消融**：每个新场景必须保留无视觉重扫 / 无安全护栏（No-CBF）/ 完整闭环对照，禁止只报成功样例；
5. **硬件硬帽不可突破**：全程实时监控 `nvidia-smi` 物理显存（`< 11.0 GiB`）、`cuda_oom_recoveries == 0`、系统峰值内存与 `torch not in sys.modules`（非推理进程）。

---

## 5. 前置准备清单（进入 Stage 2 / Stage 3 前核对）

- **目录与仓库卫生**：
  - [ ] 引擎二进制与 3D 资产统一放入 `e:\ProjectT\tools\godot4\`、`e:\ProjectT\tools\ue5_projects\`，确认 `.gitignore` 覆盖，**绝不提交大体积二进制/纹理包到 GitHub**；
  - [ ] 仅将轻量级控制脚本、场景配置文件（`.tscn` / `.gd` / `.json`）、审计报告与精选 30fps 压缩 `.mp4` 纳入版本控制。
- **磁盘空间预估**：
  - Godot 4 便携版 + 开源 PBR 材质/日用模型（Poly Haven / Kenney / Google Scanned Objects 精选子集）：约 **`0.5–2.0 GB`**（极轻量，随时可落地）；
  - UE5 引擎 + 照片级场景包：约 **`60–120 GB`**（进入 Stage 3 前单独检查 `E:` 盘剩余空间并由用户确认安装位置）。
- **通信与复现性**：
  - [ ] 所有仿真脚本强制固定随机种子、固定物理步长（Fixed Physics Tick `500 Hz` 或 `240 Hz`），保证独立审计子代理可冷启动复现全部轨迹与接触指标。
