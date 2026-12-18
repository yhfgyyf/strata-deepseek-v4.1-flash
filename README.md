<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strata-lockup-dark.svg">
    <img src="docs/assets/readme/strata-lockup-light.svg" alt="Strata" width="220" align="middle">
  </picture>
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/readme/whale-girl.png" alt="DeepSeek Whale-chan" width="156" align="middle">
</p>

[English](README.en.md)

## 更新日志

- **2026-12-19**：新增 **Ubuntu 一键安装包**（`.deb` 与便携 `.tar.gz`）和 **Windows x64 一键安装包**（`setup.exe` 与便携 `.zip`），预置 SM89/SM120 原生 CUDA 引擎及 CUDA 13.2 运行时库（Windows 版额外内嵌 Python 环境），通过 Strata 图形界面（`http://127.0.0.1:30010`）一键启动服务并在缺少本地权重时自动断点下载＋校验 SHA-256（新增 `GSQ-RCO-IQ2_XS-1214-Uncensored` 清单与完整性验证）；完成第 3 轮推理与采样优化（非贪心 Draft/Target Top-64 与 Markov 采样链迁移回 GPU、为 `temperature > 0` 重新启用 DSpark 自适应验证裁剪、推理循环检测与恢复；默认采样温度 `1.0`）。同机单卡 RTX PRO 6000 实测 1214 Uncensored（LongSWE 16,180 输入／512 输出，chunk 8192，100% 2 MiB 大页）：**冷启 prefill `3,740 → 2,557 ms`（1.46×），热态 prefill `1,983 → 1,893 ms`（8,547 tokens/s），热态 decode `164.12 → 183.74 tokens/s`（随机采样）/ `169.11 tokens/s`（贪心）**。
- **2026-12-16**：新增 **DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF**（7 分片 GSQ-PLE 布局与 BF16 DSpark）支持，并进一步加速单卡 RTX PRO 6000 prefill／decode。路由 MoE 新增 `Q3_K` 融合 BF16 张量核 prefill kernel（4-stage 宽加载、零 bank-conflict 写回，融合阈值降至 128）及 decode `Q3_K` warp-specialized TMA＋BF16 HMMA 分组核（含 128-token `tail_replay` 分组路径）；prefill 启用零额外显存分配的双 chunk 层优先编码（encoder 层跨 chunk 共享冷专家上传，prefill H2D 降低约 45%）、双路 BF16 残差、3-stage `cp.async` SMEM 协作 `hc_project`、逆向 RoPE 直出 BF16 对接 `attn_output_a`、F32 GEMM 启用 TF32 张量核并消除 indexer SMEM bank conflict；decode 启用文本模式视觉延迟加载、1214 BF16 草稿稠密投影启动转 Q8_0＋INT8 DP4A 路径（消除 ≤8 行 64 行补零反量化）、2-hit 原始专家缓存准入（常驻专家增至 6,571–6,581）、代数 `PRMT` BF16 `Q5_K` LM/Draft Head 张量核、`hc_pre+rms_q8` 融合、精简前缀事务快照与 CUDA Graph 分段扩展（`mask=3`，含 `attn_kv`），并新增 1214 校准成本表 `data/dspark-costs-rtxpro6000-1214.txt`。同机单卡 RTX PRO 6000 实测 DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF（LongSWE 16,180 输入／512 输出，chunk 8192，100% 2 MiB 大页，无 profiler）：**prefill 从 4,763 提升至 8,198–8,234 tokens/s（1,965–1,974 ms，1.72×）**，**decode 稳态从 96.4 提升至 156.7–165.0 tokens/s（首轮冷启动 59.4 → 129.5–131.3 tokens/s，草稿每步 2.36 → 1.86 ms）**。双 L20 配置不变。
- **2026-11-26**：单卡 RTX PRO 6000 草稿模型提速，输出逐位不变。草稿 q_b／output A／output B 投影保持 Q8_0 存储，在寄存器内舍入为 BF16（与原 BF16 展开取值相同，草稿显存减少约 330 MB），每个 warp 计算两行、共享激活读取；草稿 MoE gate/up 按两半列暂存，共享内存减半；草稿 chain 步改为每行一个线程，规约顺序不变。草稿每步 2.34 → 2.00 ms；LongSWE 同进程对比，生成 token 与接受率完全一致。双 L20 配置不变。
- **2026-11-25**：单卡 RTX PRO 6000 prefill／decode 提速。prefill routed MoE 改为 BF16 张量核融合 kernel：权重在共享内存中按 BF16 cuBLAS 路径完全相同的方式反量化，与该路径只差累加顺序（LongSWE prefill logits 与 cuBLAS 路径的 KL 从 int8 融合 kernel 的 5.6e-2 降到 2.6e-3）；Q5_K 共享专家 down 投影与 q_b 默认使用张量核；RMSNorm＋Q8_1 量化、RoPE＋BF16 舍入融合；route id 回传改到旁路 stream；Engram 支持多盘镜像并行读取，cuBLAS 在启动时预热。LongSWE 16,180 输入：prefill 7,430–7,999 tokens/s，decode 后续请求均值约 197 tokens/s（峰值 244）。双 L20 配置不变。
- **2026-11-19**：单卡 RTX PRO 6000 decode 提速。routed MoE 与注意力 q_b 投影默认使用张量核（MATH500 准确率与逐位一致路径相同，均为 91.2%）；新增分组 routed MoE、草稿 MoE 去重与融合、RoPE／超连接边界融合；专家迁移改为零拷贝轮换并优先从显存缓存复制，decode 期间利用空闲 prefill 工作区扩大专家缓存，后台拷贝线程不再与请求线程共用 CPU。decode 峰值约 207 tokens/s。双 L20 配置不变。

本项目面向 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) 等 harness 环境的实际使用，目标是在保证模型一定推理质量的前提下，尽可能提高推理速度。

在家用电脑运行 DeepSeek-V4.1-Flash：**Intel Core i7-14700KF、单张 RTX PRO 6000 Blackwell 96GB、192GB DDR5-4800**。

基于 [Strata](https://github.com/Niko1221/Strata) 与 [strata-nvfp4](https://github.com/yhfgyyf/strata-nvfp4)，提供原生 DeepSeek 推理、SSD Engram、GPU/内存专家缓存及 **DSpark 推测解码**。适配模型直接读取下载的原始 GGUF，**无需离线转换权重、合并分片或额外量化**。

支持 **1M 上下文容量（1,048,576 tokens）**、**文本＋图片多模态输入**、工具调用，以及 OpenAI Chat Completions / Responses 和 Anthropic Messages。启动配置为单请求槽位、chunk 8192、默认最大输出 32768 tokens。长上下文场景可调整为 **chunk 32K（32768 tokens）**、**最大输出 128K（131072 tokens）**。

**推荐显卡：单张 RTX PRO 6000 Blackwell 96GB，或双张 RTX 5090。**

同一代码树保留两条累计基线：

| 显卡 | 基线 | 启动入口 |
|---|---|---|
| 单张 RTX PRO 6000 Blackwell 96GB | **C37＋GSQ 适配**，支持文本与图片 | [`start.sh`](start.sh) |
| 双张 L20，每卡 48GB | **CED/PP mask479＋DSpark5**，文本模式 | [`start-l20-mask479.sh`](start-l20-mask479.sh) |

双 L20 使用 SM89、P2P 及每卡 40 段普通页锁页内存，配套六分片 GSQ PLE 配置；详见[双 L20 启动说明](docs/INSTALL.md#dual-l20-mask479)。下方 PRO 6000 吞吐表仍对应原测试条件。

## 适配模型

**GSQ-RCO-IQ2_XS** 来自 **ISTA-DASLab / DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF**，搭配独立的 IQ4_NL Engram 文件。UD 两种版本来自 **Unsloth / DeepSeek-V4.1-Flash-1017-GGUF**。

| 主模型 | Hugging Face | ModelScope（魔搭） | 启动配置 |
|---|---|---|---|
| **GSQ-RCO-IQ2_XS-1214-Uncensored** | [AtomicChat 1214 IQ2_XS (7 分片 PLE)](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3) | — | [rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json](examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json) |
| **GSQ-RCO-IQ2_XS** | [GSQ-RCO-IQ2_XS＋IQ4_NL Engram](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/cb02422c900df489cea5833e8a92171224059b3c) | [GSQ-RCO-IQ2_XS＋IQ4_NL Engram](https://www.modelscope.cn/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | [rtxpro6000.gsq-rco-iq2-xs.json](examples/rtxpro6000.gsq-rco-iq2-xs.json) |
| **GSQ-RCO-IQ2_XS-Uncensored** | [AtomicChat IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF/tree/b8bca19979431f96126ceac8cbe0ee7160a28f8a) | — | [rtxpro6000.gsq-rco-iq2-xs-uncensored.json](examples/rtxpro6000.gsq-rco-iq2-xs-uncensored.json) |
| **UD-IQ3_XXS** | [UD-IQ3_XXS 目录](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ3_XXS) | [文件列表，选择 UD-IQ3_XXS](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files) | [rtxpro6000.ud-iq3-xxs.json](examples/rtxpro6000.ud-iq3-xxs.json) |
| **UD-Q2_K_XL** | [UD-Q2_K_XL 目录](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-Q2_K_XL) | [文件列表，选择 UD-Q2_K_XL](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files) | [rtxpro6000.ud-q2-k-xl.json](examples/rtxpro6000.ud-q2-k-xl.json) |

| 模型 | 总权重（GB） | 主模型，不含 Engram（GB） | Engram（GB） |
|---|---:|---:|---:|
| **GSQ-RCO-IQ2_XS** | **265.821** | 155.226 | 110.595 |
| **GSQ-RCO-IQ2_XS-Uncensored (1017)** | **265.821** | 155.226 | 110.595 |
| **GSQ-RCO-IQ2_XS-Uncensored (1214, 7 分片 PLE)** | **292.170** | 181.575 | 110.595 |
| **UD-IQ3_XXS** | **394.737** | 233.452 | 161.285 |
| **UD-Q2_K_XL** | **334.794** | 199.622 | 135.172 |

容量按主模型 GGUF 和 Engram 文件的十进制 GB 统计，不含 DSpark 与 mmproj。上表单卡 1017 GSQ-RCO 配置使用四个主分片和一个外置 Engram 文件，五个文件需放在同一目录；1214 GSQ-RCO-Uncensored 使用七分片 PLE 布局（内含 `per_layer_token_embd`）并兼容其原版 BF16 DSpark（启动自动转为 Q8_0）与 BF16 mmproj。

- **DSpark（1214）**：[Hugging Face](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/blob/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3/DeepSeek-V4.1-Flash-1214-DSpark.gguf)
- **mmproj（1214）**：[Hugging Face](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/blob/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf)
- **DSpark（1017）**：[Hugging Face](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf) · [ModelScope](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files)
- **mmproj（1017）**：[Hugging Face](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/mmproj-BF16.gguf) · [ModelScope](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files)

## 测试机器

| 项目 | 配置 |
|---|---|
| GPU | 单张 NVIDIA RTX PRO 6000 Blackwell Workstation Edition，96GB，SM120 |
| CPU | Intel Core i7-14700KF，20 核 / 28 线程 |
| 内存 | 192GB DDR5，配置为 4800 MT/s |
| 存储 | 本地 NVMe SSD，承载 GGUF 和 Engram 读取 |
| 软件 | Ubuntu Linux、CUDA Toolkit 13.2、NVIDIA 驱动 595.104.02 |
| 显卡链路 | 吞吐测试期间采样为 PCIe 5.0 ×16 |

## 吞吐

**已测最大 prefill：8,234 tokens/s**，使用 DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF（7 分片 PLE，Q3_K down 路由专家）、1214 DSpark、LongSWE 16,180 输入、默认 chunk 8192（2026-12-16 代码，100% 2 MiB 大页，无 profiler，稳态 `8,198–8,234 tokens/s`，较该模型同条件基线 `4,763 tokens/s` 提升 `1.72×`；同测 decode 稳态 `156.7–165.0 tokens/s`，首轮冷启动 `59.4 → 129.5–131.3 tokens/s`）。此前 2026-11-25 代码在 1017 GSQ-RCO-IQ2_XS 上测得 prefill 峰值 **7,999 tokens/s**；更早版本在 32,768 输入、chunk 32768 下为 6,261.998 tokens/s（三次均值 6,245.142）。

**已测最大 decode：244 tokens/s**，GSQ-RCO-IQ2_XS、原格式 DSpark、默认启动配置（chunk 8192）。LongSWE 16,180 输入、固定 512 输出，同一进程内从 token 流的 4 个起始位置（0／3000／6000／9000）各取一段输入：prefill 7,430–7,999 tokens/s（进程首个请求 6,420 tokens/s，该次测量通过 `STRATA_DS41_ENGRAM_MIRRORS` 在第二块 NVMe 上放置了 Engram 文件镜像）；同一 prompt 的后续请求 decode 160–244 tokens/s（均值 196.8），新 prompt 首次 decode 119–165 tokens/s（均值 136.5）。decode 速度随生成内容变化：内容决定需要从内存上传的冷专家数量，同一配置在不同进程中某一窗口的后续请求测得过 114–160 tokens/s。

下表为上一版本代码的测量。GSQ-RCO-IQ2_XS 测量保持同一机器、原始 DSpark、1M 上下文容量和累计运行时。每档输入独立启动进程，1 次预热＋3 次正式测量；每次新建 session，不复用前缀，贪心解码忽略 EOS 以固定完整 512 输出。Maya 专家热度在同进程的四次请求间延续。

| 输入 tokens | 输出 tokens | Chunk | 启动常驻专家数 | Prefill tokens/s | Decode tokens/s |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 512 | 32,768 | 5704 | 6,245.142 ± 23.250 | 104.548 ± 2.675 |
| 131,072 | 512 | 32,768 | 5704 | 6,186.661 ± 48.766 | 107.008 ± 2.448 |
| 524,288 | 512 | 32,768 | 5704 | 4,541.946 ± 7.958 | 112.323 ± 2.758 |

速度为平均值 ± 样本标准差。Prefill 使用原生 prompt 时间；decode 包含生成和最终自适应排空／同步。chunk32768 工作区预留 22.1875 GiB，专家预算自动计算，保持 40 段注册和 100% 大页覆盖。历史测试数据保存在[性能记录](docs/PERFORMANCE_HISTORY.zh-CN.md)中。

## 初始专家 profile 与内存搬运

已使用更广泛的代码、agent 和通用推理 prompt 采集专家路由统计，来源包括 DeepSWE、SWE-bench Pro 与 Verified、R2E-Gym、LongSWE、LiveCodeBench、BigCodeBench、ProgramBench、Terminal-Bench、BFCL 和 HLE，据此调整初始 profile 的专家排序与热度，并保留运行期间的在线自适应。

上述 PRO 6000 配置的专家内存使用 **block-pinned memory（分块锁页内存）＋大页存储**：40 段 CUDA 注册、100% 的 2 MiB 大页覆盖。在 PCIe 5.0 ×16 上，独立 CPU→GPU（H2D）传输对照从单次注册／4 KiB 页的 **23.952 GB/s 提升到 45.104 GB/s（+88.31%）**，详见[性能记录](docs/PERFORMANCE_HISTORY.zh-CN.md)。

**要达到上述传输速度，必须使用 PCIe 5.0 显卡，且 CPU／主板链路实际运行在 PCIe 5.0 ×16。** 如果 PCIe 4.0 或更低版本的链路已经饱和，分块锁页与大页带来的额外传输提升几乎为零。

得益于 PCIe 带宽的大幅提升，项目默认采用 **纯 GPU prefill 和纯 GPU decode**，CPU 不参与模型权重计算。在上述 RTX PRO 6000 测试机上，推理运行时的 **GPU 功耗约为 500 W**。

如果使用支持 **AVX-512、配备大容量内存和高内存带宽的服务器 CPU**，也可以尝试在 **decode 阶段由 CPU 执行 MoE 专家**，GPU 继续处理注意力等适合的工作。

## 构建与启动

### 一键安装包（Ubuntu / Windows）

可直接在 [GitHub Releases](https://github.com/yhfgyyf/strata-deepseek-v4.1-flash/releases) 下载预编译安装包（内置 SM89/SM120 原生 CUDA 引擎与 CUDA 13.2 运行时库，无需自行编译或安装 CUDA Toolkit，仅需 NVIDIA 显卡驱动）：

- **Ubuntu / Debian (x86-64)**：下载 `.deb` 执行 `sudo apt install ./strata-deepseek-v4.1-flash_*_amd64.deb`（或解压便携 `.tar.gz` 运行 `./install-ubuntu.sh`），从应用菜单打开 **Strata DeepSeek V4.1 Flash** 或终端运行 `strata-deepseek41`。
- **Windows (x64)**：下载 `Strata-DeepSeek-V4.1-Flash-*-win64-setup.exe` 双击安装（已内嵌 Python 运行环境，或解压便携 `.zip` 双击 `Strata-GUI.bat`），安装完成自动打开 Strata 图形界面。

浏览器打开 **http://127.0.0.1:30010** 后，选择模型（默认 `GSQ-RCO-IQ2_XS-1214-Uncensored`）与存储目录，点击 **Save configuration** → **Set up and start**，缺少模型文件时会自动断点续传并校验 SHA-256，完成后即可启动服务并点击 **Open chat ↗**。

### 从源码构建

以下单卡源码入口的测试目标为 Linux x86-64、Python 3.10+、C++20、CMake 3.24+、CUDA 13.2 / SM120；indexer 与 CAKE 对象使用 SM120a。需事先准备 CUDA 和大页运行环境，脚本不会修改系统设置。

```bash
git clone https://github.com/yhfgyyf/strata-deepseek-v4.1-flash.git
cd strata-deepseek-v4.1-flash
./start.sh
```

浏览器会打开 **http://127.0.0.1:30010** 管理页。选择模型和存放目录，点**Use model paths**保存，再查看准备计划并点**Set up and start**。工具会创建独立 Python 环境、编译引擎、续传缺少的文件并校验 SHA256；也可以直接填写已有文件路径。页面提供启停、进度、日志和聊天入口。

终端或 AI 可使用非交互命令（支持 1214 与 1017 全部变体）：

```bash
# 1214 七分片 PLE（默认推荐，托管在 Hugging Face / HF Mirror）
./start.sh configure --model GSQ-RCO-IQ2_XS-1214-Uncensored --data-dir /path/to/models --source huggingface
./start.sh plan --json
./start.sh launch --yes --json
# 后续：./start.sh start | status | stop | logs

# 1017 原版 GSQ-RCO（支持 ModelScope / Hugging Face / HF Mirror）
./start.sh configure --config config.1017.json --model GSQ-RCO-IQ2_XS --data-dir /path/to/models
```

若手动编辑示例配置使用 1214 模型，请基于 [examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json](examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json)（`variant` 设为 `GSQ-RCO-IQ2_XS-1214-Uncensored`，配套 1214 的 DSpark/mmproj 与 `data/dspark-costs-rtxpro6000-1214.txt`）；1017 Uncensored 可用 `--config config.uncensored.json --model GSQ-RCO-IQ2_XS-Uncensored --source huggingface`。

默认从 ModelScope 下载；可明确指定 `--source huggingface` 或 `--source hf-mirror`，都必须通过同一组摘要校验。管理页仅监听本机，下载中断保留断点，启停仅针对本工具创建的服务。API 与原有 Web 聊天默认使用 **30011** 端口。原 `serve_experimental.py --config FILE` 入口继续可用。

**双 L20 启动：**先按[安装说明](docs/INSTALL.md#dual-l20-mask479)编译专用 SM89 引擎，将[示例配置](examples/l20-dual.gsq-rco-iq2-xs.json)复制为 `examples/local-l20.json` 并填写模型路径，然后运行：

```bash
STRATA_PYTHON=.venv/bin/python ./start-l20-mask479.sh --config examples/local-l20.json
```

双 L20 API 默认监听 `127.0.0.1:10002`，前台运行，按 `Ctrl+C` 停止。

支持 **OpenAI Chat Completions / Responses** 和 **Anthropic Messages** 兼容接口。

[启动与图形管理](docs/LAUNCHER.md) · [AI 自主部署](docs/AI_SETUP.md) · [手动安装](docs/INSTALL.md) · [配置说明](docs/CONFIGURATION.md) · [API 示例](docs/API.md)。

## 相对上游 Strata 的 DeepSeek 专项适配

| 适配 | 实现内容 |
|---|---|
| 原生 DeepSeek runtime | 压缩/索引注意力、KV 所有权、超连接、路由专家及 CED prompt/tail replay。 |
| 原始 GSQ-RCO GGUF | 四个主分片、外置 IQ4_NL Engram、IQ2/IQ3 混合专家、Q5_K 投影及自动 GPU 专家预算。 |
| 原始 Unsloth GGUF | 七分片读取、IQ3/Q2_K/Q6_K 混合专家格式、主模型与草稿共享词表张量、原 BF16 视觉文件。 |
| DSpark | 最多 5-token 草稿、置信度自适应贪心验证、增量 KV、接受前缀提交、词表行选择。 |
| SM120 算子 | 张量核 routed MoE（含 `Q3_K` 融合 BF16 prefill 与 TMA＋BF16 HMMA decode）、代数 `PRMT` BF16 `Q5_K` LM/Draft Head、3-stage SMEM `hc_project`、双路 BF16 残差与 `q_b` 投影、TF32 F32 GEMM、混合格式解量化、有界 grouped GEMM、IQ/MMVQ 短窗口验证、分组投影、边界融合、indexer 和 CAKE 注意力。 |
| CUDA Graph | 已采用的 decode 输出/router/KV 分段（`mask=3`）、共享专家提前提交、融合 `hc_pre+rms_q8` 与精简路由交接，保留动态路由与迁移边界。 |
| 专家与 Engram | 格式分组内的 Maya 在线自适应、零拷贝迁移轮换、decode 期专家缓存扩展、专家预取、SSD 行缓存、异步 I/O，以及 40 段 block-pinned / 100% 大页准入。 |
| API 与图片 | DeepSeek 消息/tokenizer、thinking/工具编码、文本前缀自动检查点、取消后恢复、图片预处理及原生视觉编码器。 |
| 安装与管理 | CLI 与浏览器共用配置、断点下载与摘要校验、本机构建、服务进程身份记录、健康检查、启停和日志。 |

专家缓存、异构卸载、推测解码、图片输入和兼容 API 已存在于上游 Strata；此处说明的是 DeepSeek 专项实现与接入。[第三方声明](docs/THIRD_PARTY.md) · [MIT 许可证](LICENSE)。

## 微信用户交流群

<details>
<summary>点击展开微信群二维码</summary>

<p align="center">
  <img src="docs/assets/readme/wechat-user-group.png" alt="Strata、vLLM、SGLang AI 推理讨论群二维码" width="420">
</p>

</details>
