# G-FORT-$\Sigma$ v3 (2026) 图册换代下载与研究总计划表

**硬件红线：** 单张 NVIDIA RTX 4080 Laptop GPU（硬性 `<= 11.0 GiB` 物理 VRAM，`nvidia-smi` 实时核验）+ 32 GiB DDR5 RAM + Ryzen 9 7945HX（16C/32T AVX-512）+ `E:` 盘 NVMe（当前剩余 `137.83 GiB`）。  
**统一推理引擎：** `e:\ProjectT\tools\llama_cpp\llama-server.exe`（`ggml-org/llama.cpp b13346`, Windows CUDA 12.4 x64），单图册驻留与确定性退出驱逐（`0.00 GiB` 跨图册显存冲突）。  
**下载加速通道：** 24 路双源并行 HTTP Range 分片引擎（`huggingface.co` + `hf-mirror.com` 交替拉取 + `.chunks.json` 断点续传 + 全文件 SHA-256 ETag 逐位校验）。

---

## 一、分阶段下载计划表（全部文件均经 Hugging Face API 实时验真）

| 阶段 | 状态 | 图册代号 | HF 仓库与精确文件名 | 体积 | 参数规模 & 定位 | 替代旧图册 | RTX 4080 运行显存落位 |
| :---: | :---: | :--- | :--- | ---: | :--- | :--- | :--- |
| **Stage 1** | **进行中** *(24路下载)* | `chart_qwen4_35b_a3b` | `unsloth/Qwen4-35B-A3B-GGUF`<br>• `mmproj-F16.gguf` *(已完成)*<br>• `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`<br>• `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `0.90 GB`<br>`11.52 GB`<br>`20.52 GB`<br>**合计 `32.94 GB`** | **~57B 总参**（35B MoE [`3.8B` 激活] + 20.5B PLE/Engram + 原生视觉）<br>主力推理 / 编程 / 物理 / 3D 视觉旗舰 | 替代 `Qwen3-14B` 主力位 | `~7.0–9.5 GiB` VRAM（20.5B PLE `mmap` + 路由专家部分卸载至 DDR5） |
| **Stage 2A** | 待执行 *(Milestone L 后)* | `chart_gemma4_26b_a4b` | `unsloth/gemma-4-26B-A4B-it-GGUF`<br>• `gemma-4-26B-A4B-it-UD-IQ4_XS.gguf`<br>• `mmproj-F16.gguf` | `13.60 GB`<br>`1.19 GB`<br>**合计 `14.79 GB`** | **26B MoE（`4B` 激活）+ 原生多模态**（Google DeepMind）<br>**异构双旗舰 Condorcet 陪审团核心**（打破纯 Qwen 同源盲区） | 消除同族盲区 | `~7.5–9.5 GiB` VRAM（MoE 专家部分卸载 DDR5） |
| **Stage 2B** | 待执行 *(Milestone L 后)* | `chart_goedel_prover_v2_8b` | `mradermacher/Goedel-Prover-V2-8B-GGUF`<br>• `Goedel-Prover-V2-8B.Q4_K_M.gguf` | **`5.03 GB`** | **8B 形式化定理证明专家**（Princeton，Apache-2.0）<br>原生 Lean 4 编译器报错自纠错 RL | 替代 `DeepSeek-Prover-V2-7B` | `~5.8 GiB` VRAM（全卡直跑） |
| **Stage 3A** | 待执行 *(Milestone M 前)* | `chart_gemma4_e4b_omni` | `unsloth/gemma-4-E4B-it-GGUF`<br>• `gemma-4-E4B-it-Q4_K_M.gguf`<br>• `mmproj-F16.gguf` | `4.98 GB`<br>`0.99 GB`<br>**合计 `5.97 GB`** | **原生全模态 Edge（文+图+音）**（Google DeepMind）<br>统一 3D 视觉/音频感知与端侧快速推理 | 同时替代 `Qwen2.5-VL-3B` + `Whisper-small` | `~6.2 GiB` VRAM（全卡直跑） |
| **Stage 3B** | 待执行 *(Milestone M 前)* | `chart_qwen35_9b` | `unsloth/Qwen3.5-9B-GGUF`<br>• `Qwen3.5-9B-Q4_K_M.gguf`<br>• `mmproj-F16.gguf` | `5.68 GB`<br>`0.92 GB`<br>**合计 `6.60 GB`** | **9B 2026 稠密主力 + 原生视觉**（Apache-2.0）<br>高速工具调用 / 3D 空间视觉 / Condorcet 第 3 投票器 | 同时替代 `Qwen2.5-7B` + `R1-Qwen3-8B` | `~6.9 GiB` VRAM（全卡直跑） |
| **Stage 3C** | 待执行 *(Milestone M 前)* | `chart_bitnet_158_2b` | `microsoft/bitnet-b1.58-2B-4T-gguf`<br>• `ggml-model-i2_s.gguf` | **`1.19 GB`** | **2B 原生 1.58-bit 三值实模**（4T token 原生训练）<br>毫秒级安全路由 / 实证 Floor 2b 最小显存定理 | 补齐原生 1.58-bit 实模闭环 | `< 1.5 GiB` VRAM / 纯 CPU 极速跑 |

---

## 二、存储与容量总账

- **Stage 1 新增下载：** `32.94 GB`（进行中，`task-2308`）
- **Stage 2 + Stage 3 合计新增下载：** `14.79 + 5.03 + 5.97 + 6.60 + 1.19 =` **`33.58 GB`**
- **总新增磁盘占用：** `66.52 GB`（`E:` 盘当前已有 `137.83 GiB` 可用，全部下完后仍剩余 `~71+ GiB` 富余；旧 6 张老图册验证淘汰后还可再释放 `~26 GB`！）
- **换代后 2026 新图册总参数量：** **`~108B`**（`57B + 26B + 8B + 8B[E4B总参] + 9B + 2B`），全部锁死在单卡 **`<= 11.0 GiB` VRAM** 分页运行（跨入 Regime III 异构多专家本地内核）。

---

## 三、里程碑推进顺序（全自动闭环）

1. **Step 1（进行中）**：完成 Stage 1 `Qwen4-35B-A3B`（`UD-IQ4_XS` + `mmproj-F16`）SHA-256 校验落盘。
2. **Step 2（Milestone L）**：立即在 RTX 4080 上运行 [run_milestone_l_qwen4_chart7.py](file:///e:/ProjectT/tier3_live/run_milestone_l_qwen4_chart7.py)（L1 冷 OOD 4-家族验证器 + L2 零导入 Lean 4.36.0 Core 5 条非线性墙 + L3 原生多模态 10 场景 3D 立体视觉 + L4 统一 MDL 残差神经-符号 GP），完成后送交独立防吹嘘/防泄漏审计子代理复核。
3. **Step 3（下载 Stage 2 + Stage 3）**：运行 [download_atlas_v3_stage23.py](file:///e:/ProjectT/tier3_live/download_atlas_v3_stage23.py) 拉取 `Gemma-4-26B-A4B`、`Goedel-Prover-V2-8B`、`Gemma-4-E4B`、`Qwen3.5-9B` 与 `BitNet-b1.58-2B-4T`。
4. **Step 4（Milestone M — 2026 真异构双旗舰图册大会战）**：
   - **M1**：`Qwen4-35B-A3B` × `Gemma-4-26B-A4B` × `Qwen3.5-9B` 真跨血统（Alibaba × Google）Condorcet 自验证器冷 OOD 破墙（向 `8/8` 零 FP 变异体全杀冲刺）；
   - **M2**：`Goedel-Prover-V2-8B` × `Qwen4-35B-A3B` 协同攻克零导入 Lean 4.36.0 Core 非线性定理与自演化 SQLite 证明复利库；
   - **M3**：`Qwen4-35B-A3B` × `Gemma-4-E4B` × `Qwen3.5-9B` 联合闭环真实 MuJoCo 4.1.0 3D 视觉引导抓取（从纯 RGB 图像直接估计物体坐标与碰撞安全，打破“已知坐标”边界！）。
5. **Step 5（同步 GitHub）**：将审计通过的 Milestone K+、L、M 全部代码、Lean 4 证明与 JSON 报告同步推送至 `https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT`。
