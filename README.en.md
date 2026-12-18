<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strata-lockup-dark.svg">
    <img src="docs/assets/readme/strata-lockup-light.svg" alt="Strata" width="220" align="middle">
  </picture>
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/readme/whale-girl.png" alt="DeepSeek Whale-chan" width="156" align="middle">
</p>

[简体中文](README.md)

## Changelog

- **2026-12-19**: Added one-click **Ubuntu** (`.deb` and portable `.tar.gz`) and **Windows x64** (`setup.exe` and portable `.zip`) installers bundling the prebuilt SM89/SM120 CUDA engine and CUDA 13.2 runtime libraries (plus embedded Python on Windows). Launch via the Strata GUI (`http://127.0.0.1:30010`) with automatic resumable SHA-256 verified model downloads (including `GSQ-RCO-IQ2_XS-1214-Uncensored`). Includes Round-3 runtime and sampling optimizations (GPU Top-64 / Markov sampling chain, stochastic DSpark adaptive verification pruning for `temperature > 0`, reasoning loop recovery, and default temperature `1.0`). Measured on the same single RTX PRO 6000 Linux workstation with 1214 Uncensored (LongSWE 16,180 input / 512 output, chunk 8192, 100% 2 MiB huge pages): **cold prefill `3,740 → 2,557 ms` (1.46×), warm prefill `1,983 → 1,893 ms` (8,547 tokens/s), warm decode `164.12 → 183.74 tokens/s` (stochastic) / `169.11 tokens/s` (greedy)**.
- **2026-12-16**: Added **DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF** (7-shard GSQ-PLE layout + BF16 DSpark) support and faster single RTX PRO 6000 prefill and decode. Added fused BF16 tensor-core prefill MoE (`bf16_kernel<11>`, 4-stage wide loads, bank-conflict-free writes, min-token threshold lowered to 128) and warp-specialized TMA + BF16 HMMA decode MoE (`ws_kernel<11>`, also used for 128-token `tail_replay`) for `Q3_K` routed experts; zero-extra-allocation dual-chunk layer-major encoder prefill (sharing cold-expert PCIe uploads across chunks, cutting prefill H2D by ~45%), dual BF16 residuals, a 3-stage `cp.async` SMEM-tiled `hc_project`, inverse RoPE writing BF16 directly into `attn_output_a`, TF32 tensor cores for prefill F32 GEMMs, and padded indexer SMEM; text-mode lazy vision allocation, load-time BF16→Q8_0 conversion + INT8 DP4A projections for 1214 DSpark (eliminating 64-row zero-padding for ≤8 rows), 2-hit raw-cache admission (raising GPU-resident experts from 6,297 to 6,571–6,581), an algebraic `PRMT` BF16 `Q5_K` tensor-core kernel for LM/draft heads (`q5k_bf16_mma_kernel<20>`), fused `hc_pre+rms_q8`, compact prefix transaction snapshots, expanded decode CUDA Graph segments (`mask=3`, including `attn_kv`), and calibrated `data/dspark-costs-rtxpro6000-1214.txt`. Measured on the same single RTX PRO 6000 machine with DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF (LongSWE 16,180 input / 512 output, chunk 8192, 100% 2 MiB huge pages, no profiler): **prefill 4,763 → 8,198–8,234 tokens/s (1,965–1,974 ms, 1.72×)**, **steady-state decode 96.4 → 156.7–165.0 tokens/s (cold warmup 59.4 → 129.5–131.3 tokens/s; draft step 2.36 → 1.86 ms)**. The dual L20 profile is unchanged.
- **2026-11-26**: Faster single RTX PRO 6000 draft model with byte-identical output. The draft q_b, output A and output B projections stay in Q8_0 and are rounded to BF16 in registers (the same values as the earlier BF16 expansion, about 330 MB less draft VRAM), two rows per warp sharing the activation loads; the draft MoE gate/up stages half of the columns at a time, halving its shared memory; the draft chain step runs one vocabulary row per thread with the same reduction order. Draft step 2.34 → 2.00 ms; in an in-process LongSWE comparison the generated tokens and acceptance are identical. The dual L20 profile is unchanged.
- **2026-11-25**: Faster single RTX PRO 6000 prefill and decode. The prefill routed MoE uses a fused BF16 tensor-core kernel that dequantizes weights in shared memory exactly as the BF16 cuBLAS path does and differs from it only in accumulation order (LongSWE prefill-logit KL against the cuBLAS path drops from 5.6e-2 with the int8 fused kernel to 2.6e-3); Q5_K tensor cores are on by default for the shared-expert down projection and q_b; RMSNorm + Q8_1 quantization and RoPE + BF16 rounding are fused; route ids return on a side stream; Engram reads can spread over mirror copies on several drives, and cuBLAS is warmed up at startup. LongSWE, 16,180 input tokens: prefill 7,430–7,999 tokens/s, later-request decode about 197 tokens/s on average (peak 244). The dual L20 profile is unchanged.
- **2026-11-19**: Faster single RTX PRO 6000 decode. Routed MoE and the attention q_b projection use tensor cores by default (MATH500 accuracy matches the bit-exact path at 91.2%); grouped routed MoE, de-duplicated and fused draft MoE, and fused RoPE / hyper-connection boundaries; expert migrations rotate without host copies and copy from GPU-resident blobs when available, decode uses the idle prefill workspace as extra expert cache, and background copy threads no longer share the request CPU. Decode peak about 207 tokens/s. The dual L20 profile is unchanged.

The goal is practical use in agent harnesses such as [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness): make inference as fast as possible while maintaining a useful level of model reasoning quality.

DeepSeek-V4.1-Flash on a home PC: **Intel Core i7-14700KF, one RTX PRO 6000 Blackwell 96GB, and 192GB DDR5-4800**.

Built on [Strata](https://github.com/Niko1221/Strata) and [strata-nvfp4](https://github.com/yhfgyyf/strata-nvfp4), with a native DeepSeek runtime, SSD-backed Engram, GPU/RAM expert residency, and **DSpark speculative decoding**. The supported models use their original GGUF files: **no offline weight conversion, shard merging, or extra quantization is required**.

The service supports **1M context capacity (1,048,576 tokens)**, **multimodal text + image input**, tool calls, OpenAI Chat Completions / Responses, and Anthropic Messages. The starter uses one request slot, chunk 8192, and a default maximum output of 32768 tokens. For long contexts, the setup can be adjusted to **chunk 32K (32768 tokens)** and **a maximum output of 128K (131072 tokens)**.

**Recommended GPUs: one RTX PRO 6000 Blackwell 96GB, or two RTX 5090 cards.**

The same source tree retains two cumulative baselines:

| GPUs | Baseline | Launcher |
|---|---|---|
| One RTX PRO 6000 Blackwell 96GB | **C37 plus GSQ support**, text and images | [`start.sh`](start.sh) |
| Two L20 cards, 48GB each | **CED/PP mask479 plus DSpark5**, text only | [`start-l20-mask479.sh`](start-l20-mask479.sh) |

The L20 profile uses SM89, P2P, 40 ordinary-page pinned blocks per GPU and the six-shard GSQ PLE configuration. See the [dual L20 setup](docs/INSTALL.md#dual-l20-mask479). The PRO 6000 throughput tables below keep their original test conditions.

## Supported models

**GSQ-RCO-IQ2_XS** is from **ISTA-DASLab / DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF**, with a separate IQ4_NL Engram file. The UD variants are from **Unsloth / DeepSeek-V4.1-Flash-1017-GGUF**.

| Main model | Hugging Face | ModelScope | Launch configuration |
|---|---|---|---|
| **GSQ-RCO-IQ2_XS-1214-Uncensored** | [AtomicChat 1214 IQ2_XS (7-shard PLE)](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3) | — | [rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json](examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json) |
| **GSQ-RCO-IQ2_XS** | [GSQ-RCO-IQ2_XS + IQ4_NL Engram](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/cb02422c900df489cea5833e8a92171224059b3c) | [GSQ-RCO-IQ2_XS + IQ4_NL Engram](https://www.modelscope.cn/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | [rtxpro6000.gsq-rco-iq2-xs.json](examples/rtxpro6000.gsq-rco-iq2-xs.json) |
| **GSQ-RCO-IQ2_XS-Uncensored** | [AtomicChat IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF/tree/b8bca19979431f96126ceac8cbe0ee7160a28f8a) | — | [rtxpro6000.gsq-rco-iq2-xs-uncensored.json](examples/rtxpro6000.gsq-rco-iq2-xs-uncensored.json) |
| **UD-IQ3_XXS** | [UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ3_XXS) | [Model files — select UD-IQ3_XXS](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files) | [rtxpro6000.ud-iq3-xxs.json](examples/rtxpro6000.ud-iq3-xxs.json) |
| **UD-Q2_K_XL** | [UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-Q2_K_XL) | [Model files — select UD-Q2_K_XL](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files) | [rtxpro6000.ud-q2-k-xl.json](examples/rtxpro6000.ud-q2-k-xl.json) |

| Model | Total weights (GB) | Main model excluding Engram (GB) | Engram (GB) |
|---|---:|---:|---:|
| **GSQ-RCO-IQ2_XS** | **265.821** | 155.226 | 110.595 |
| **GSQ-RCO-IQ2_XS-Uncensored (1017)** | **265.821** | 155.226 | 110.595 |
| **GSQ-RCO-IQ2_XS-Uncensored (1214, 7-shard PLE)** | **292.170** | 181.575 | 110.595 |
| **UD-IQ3_XXS** | **394.737** | 233.452 | 161.285 |
| **UD-Q2_K_XL** | **334.794** | 199.622 | 135.172 |

Sizes are decimal GB of the main GGUF files and Engram file, excluding DSpark and mmproj. The single-card 1017 GSQ-RCO configurations above use four main shards plus the external Engram file (keep all five together); 1214 GSQ-RCO-Uncensored uses a seven-shard PLE layout (with `per_layer_token_embd` inside the shards) and accepts its original BF16 DSpark (converted to Q8_0 at load time) and BF16 mmproj.

- **DSpark (1214)**: [Hugging Face](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/blob/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3/DeepSeek-V4.1-Flash-1214-DSpark.gguf)
- **mmproj (1214)**: [Hugging Face](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/blob/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf)
- **DSpark (1017)**: [Hugging Face](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf) · [ModelScope](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files)
- **mmproj (1017)**: [Hugging Face](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/mmproj-BF16.gguf) · [ModelScope](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files)

## Machine

| Component | Tested configuration |
|---|---|
| GPU | One NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96GB, SM120 |
| CPU | Intel Core i7-14700KF, 20 cores / 28 threads |
| RAM | 192GB DDR5, configured at 4800 MT/s |
| Storage | Local NVMe SSD for GGUF and Engram reads |
| Software | Ubuntu Linux, CUDA Toolkit 13.2, NVIDIA driver 595.104.02 |
| GPU link | PCIe 5.0 ×16 observed during throughput measurements |

## Throughput

**Maximum measured prefill: 8,234 tokens/s**, with DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF (7-shard PLE, Q3_K down routed experts), 1214 DSpark, LongSWE 16,180 input tokens and the default chunk 8192 (2026-12-16 code, 100% 2 MiB huge pages, no profiler; steady-state `8,198–8,234 tokens/s`, `1.72×` over the same model's `4,763 tokens/s` baseline; steady-state decode `156.7–165.0 tokens/s`, cold warmup `59.4 → 129.5–131.3 tokens/s`). The 2026-11-25 code measured **7,999 tokens/s** prefill on 1017 GSQ-RCO-IQ2_XS; the previous version reached 6,261.998 tokens/s at 32,768 input tokens and chunk 32768 (three-run mean 6,245.142).

**Maximum measured decode: 244 tokens/s**, with GSQ-RCO-IQ2_XS, original DSpark and the default starter configuration (chunk 8192). LongSWE, 16,180 input and exactly 512 output tokens, with inputs taken from four start offsets of the token stream (0/3000/6000/9000) in one process: prefill 7,430–7,999 tokens/s (6,420 tokens/s for the first request of the process, measured with an Engram file mirror on a second NVMe drive via `STRATA_DS41_ENGRAM_MIRRORS`); later requests of the same prompt decode at 160–244 tokens/s (mean 196.8), the first decode of a new prompt at 119–165 tokens/s (mean 136.5). Decode speed depends on the generated text, which determines how many cold experts are uploaded from host memory; later requests of one window measured 114–160 tokens/s with the same configuration in different processes.

The table below was measured with the previous code version. The GSQ-RCO-IQ2_XS measurements keep the same machine, original DSpark, 1M context capacity and cumulative runtime. Each input length uses a fresh process, one warmup and three formal runs, a new session per request and no prefix reuse. Greedy decoding ignores EOS to produce exactly 512 output tokens. Maya expert heat carries across the four requests within each process.

| Input tokens | Output tokens | Chunk | Startup resident experts | Prefill tokens/s | Decode tokens/s |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 512 | 32,768 | 5704 | 6,245.142 ± 23.250 | 104.548 ± 2.675 |
| 131,072 | 512 | 32,768 | 5704 | 6,186.661 ± 48.766 | 107.008 ± 2.448 |
| 524,288 | 512 | 32,768 | 5704 | 4,541.946 ± 7.958 | 112.323 ± 2.758 |

Rates are means ± sample standard deviations. Prefill uses native prompt time; decode includes generation and final adaptive drain/synchronization. The chunk-32768 workspace reserves 22.1875 GiB, with automatic expert budgeting, 40 block registrations and 100% huge-page coverage. Earlier results are preserved in the [performance history](docs/PERFORMANCE_HISTORY.md).

## Expert profile and memory transfers

The calibrated startup profile was refined using expert-routing statistics from a broader mix of coding, agent and general-reasoning prompts: DeepSWE, SWE-bench Pro and Verified, R2E-Gym, LongSWE, LiveCodeBench, BigCodeBench, ProgramBench, Terminal-Bench, BFCL and HLE. These observations inform the initial expert ranking and heat, followed by online adaptive residency.

The PRO 6000 configuration above uses **block-pinned memory with huge pages** for expert RAM: 40 CUDA-registered blocks with 100% 2 MiB huge-page coverage. On PCIe 5.0 ×16, the isolated CPU→GPU (H2D) transfer comparison improved from **23.952 to 45.104 GB/s (+88.31%)** versus a single registration with 4 KiB pages. See the [performance history](docs/PERFORMANCE_HISTORY.md).

**Reaching this transfer rate requires a PCIe 5.0 GPU and a CPU/motherboard link operating at PCIe 5.0 ×16.** If a PCIe 4.0 or older link is already saturated, block pinning and huge pages provide little or no additional transfer throughput.

With this substantial increase in PCIe bandwidth, the project defaults to **GPU-only prefill and decode**, with no model-weight computation on the CPU. On the RTX PRO 6000 system described above, **GPU power draw is around 500 W** during inference.

On a server with **AVX-512, ample RAM and high memory bandwidth**, it is also worth testing **CPU execution of MoE experts during decode**, while keeping attention and other suitable work on the GPU.

## Build and launch

### One-click installers (Ubuntu & Windows)

Prebuilt installers are available on [GitHub Releases](https://github.com/yhfgyyf/strata-deepseek-v4.1-flash/releases) (SM89/SM120 native CUDA engine + CUDA 13.2 runtime libraries bundled; NVIDIA GPU driver required, no compiler or CUDA Toolkit install needed):

- **Ubuntu / Debian (x86-64)**: Install the `.deb` with `sudo apt install ./strata-deepseek-v4.1-flash_*_amd64.deb` (or extract the `.tar.gz` and run `./install-ubuntu.sh`), then open **Strata DeepSeek V4.1 Flash** from your application menu or run `strata-deepseek41`.
- **Windows (x64)**: Run `Strata-DeepSeek-V4.1-Flash-*-win64-setup.exe` (includes an embedded Python runtime; or extract the portable `.zip` and double-click `Strata-GUI.bat`).

In the Strata GUI (**http://127.0.0.1:30010**), pick a model (defaults to `GSQ-RCO-IQ2_XS-1214-Uncensored`) and storage folder, click **Save configuration**, then **Set up and start**. Missing model files are downloaded automatically with resume and SHA-256 verification before starting the service and web chat (**Open chat ↗**).

### Build from source

The single-card source launcher below targets Linux x86-64, Python 3.10+, a C++20 compiler, CMake 3.24+, and CUDA 13.2 / SM120. The indexer and CAKE objects use SM120a. Existing CUDA/huge-page prerequisites remain necessary; the launcher does not change system settings.

```bash
git clone https://github.com/yhfgyyf/strata-deepseek-v4.1-flash.git
cd strata-deepseek-v4.1-flash
./start.sh
```

The local management page opens at **http://127.0.0.1:30010**. Choose a model and storage directory, click **Use model paths** to save its paths, inspect the download plan, then select **Set up and start**. It creates a private Python environment, builds the engine, resumes missing downloads and verifies SHA256. Existing files can be selected in the same page. Start/stop, progress, logs and the chat link remain available there.

For a terminal or AI agent (supports both 1214 and 1017 packs):

```bash
# 1214 7-shard PLE (hosted on Hugging Face / HF Mirror)
./start.sh configure --model GSQ-RCO-IQ2_XS-1214-Uncensored --data-dir /path/to/models --source huggingface
./start.sh plan --json
./start.sh launch --yes --json
# Later: ./start.sh start | status | stop | logs

# 1017 GSQ-RCO (ModelScope / Hugging Face / HF Mirror)
./start.sh configure --config config.1017.json --model GSQ-RCO-IQ2_XS --data-dir /path/to/models
```

For manual 1214 configs, start from [examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json](examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json) (`"variant": "GSQ-RCO-IQ2_XS-1214-Uncensored"`, paired with the 1214 DSpark/mmproj and `data/dspark-costs-rtxpro6000-1214.txt`). For 1017 Uncensored, run `./start.sh configure --config config.uncensored.json --model GSQ-RCO-IQ2_XS-Uncensored --data-dir /path/to/models --source huggingface` and pass `--config config.uncensored.json` to subsequent commands.

Downloads default to ModelScope; `--source huggingface` and `--source hf-mirror` are explicit alternatives with the same required hashes. The manager stays on localhost, preserves interrupted downloads and controls only its own service. The API and existing web chat use port **30011** by default. The original `serve_experimental.py --config FILE` entry remains supported.

**Dual L20 launch:** follow the [installation instructions](docs/INSTALL.md#dual-l20-mask479) to build the dedicated SM89 engine, copy the [example config](examples/l20-dual.gsq-rco-iq2-xs.json) to `examples/local-l20.json`, and fill in your model paths. Then run:

```bash
STRATA_PYTHON=.venv/bin/python ./start-l20-mask479.sh --config examples/local-l20.json
```

The dual L20 API listens on `127.0.0.1:10002` by default. It runs in the foreground; press `Ctrl+C` to stop.

Supports **OpenAI Chat Completions / Responses** and **Anthropic Messages** compatible APIs.

[Launcher and GUI](docs/LAUNCHER.md) · [AI setup](docs/AI_SETUP.md) · [manual installation](docs/INSTALL.md) · [configuration](docs/CONFIGURATION.md) · [API examples](docs/API.md).

## DeepSeek-specific additions to Strata

| Addition | Implementation |
|---|---|
| Native DeepSeek runtime | Compressed/indexed attention, KV ownership, hyper-connections, routed experts and CED prompt/tail replay. |
| Original GSQ-RCO GGUF support | Four main shards, external IQ4_NL Engram, mixed IQ2/IQ3 experts, Q5_K projections and automatic GPU expert budgeting. |
| Original Unsloth GGUF support | Seven-shard loading, mixed IQ3/Q2_K/Q6_K expert formats, shared main/draft vocabulary tensors and original BF16 vision files. |
| DSpark | Five-token proposals, confidence-adaptive greedy verification, incremental KV, accepted-prefix commit and selected vocabulary rows. |
| SM120 operators | Tensor-core routed MoE (including `Q3_K` fused BF16 prefill and TMA + BF16 HMMA decode), algebraic `PRMT` BF16 `Q5_K` LM/draft head, 3-stage SMEM `hc_project`, dual BF16 residuals and q_b projection, TF32 F32 GEMM, mixed-format expert dequantization, bounded grouped GEMM, short-row IQ/MMVQ verification, grouped projections, boundary fusions, indexer and CAKE attention paths. |
| CUDA Graphs | Accepted decode output/router/KV segments (`mask=3`), shared-expert early submission, fused `hc_pre+rms_q8` and compact route handoff, with dynamic routing and migration boundaries retained. |
| Residency and Engram | Online Maya adaptation within format groups, copy-free migration rotation, decode-time expert cache extension, expert lookahead, SSD row cache, asynchronous I/O and 40-segment block-pinned memory with 100% huge-page admission. |
| APIs and images | DeepSeek message/tokenizer integration, thinking/tool encoding, automatic text-prefix checkpoints, cancellation recovery, image preprocessing and native vision encoder. |
| Setup and management | Shared CLI/browser configuration, resumable verified downloads, local build, identified service processes, health checks, start/stop and logs. |

Expert caching, offload, speculation, image input and compatible APIs already exist in upstream Strata. These are DeepSeek-specific implementations and integrations. [third-party notices](docs/THIRD_PARTY.md) · [MIT license](LICENSE).
