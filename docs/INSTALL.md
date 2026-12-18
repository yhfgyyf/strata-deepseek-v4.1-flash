# Build and model setup

For guided installation and service management, run `./start.sh` from the repository root. The browser manager handles a private Python environment, the build and resumable model downloads. See [Launcher and GUI](LAUNCHER.md) or [AI setup](AI_SETUP.md). The manual equivalent remains below.

## Requirements

Tested on Linux x86-64, GCC 11.4, Python 3.10, CMake 3.27.8, CUDA Toolkit 13.2.51, driver 595.104.02 and one RTX PRO 6000 Blackwell 96GB, with i7-14700KF and 192GB DDR5-4800. Python runtime packages are in [requirements.txt](../requirements.txt).

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_DEEPSEEK41_TESTS=ON
cmake --build build --parallel 2 --target \
  strata-deepseek41 strata-deepseek41-experimental strata-deepseek41-inspect
```

CMake uses llama.cpp/ggml commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`. To reuse that revision, pass `-DSTRATA_GGML_DIR=/path/to/llama.cpp`. Architecture-specific indexer/CAKE objects use SM120a. Prebuilt bounded GEMM cubins are included; Triton 3.6.0 is only needed to regenerate them, not to build or serve normally.

## Model assets

Download the 1214 Uncensored 7-shard PLE checkpoint (plus 1214 DSpark and BF16 mmproj) from [AtomicChat on Hugging Face](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3); its file sizes and SHA256 digests are pinned in [models-gsq-rco-uncensored-1214.json](../data/models-gsq-rco-uncensored-1214.json). Download the 1017 UD models and original 1017 DSpark/mmproj from [Hugging Face](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/60ad3651641b5c97679c807e064ab1d7a3ca1455) or [ModelScope](https://modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/files) ([models-1017.json](../data/models-1017.json)). Download 1017 GSQ-RCO from [ISTA-DASLab on Hugging Face](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/cb02422c900df489cea5833e8a92171224059b3c) ([models-gsq-rco-1017.json](../data/models-gsq-rco-1017.json)). The [1017 Uncensored manifest](../data/models-gsq-rco-uncensored-1017.json) pins the four [AtomicChat 1017 shards](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF/tree/b8bca19979431f96126ceac8cbe0ee7160a28f8a). Place them in a separate directory with the original GSQ Engram.

| Asset | Required files |
|---|---|
| Main model, choose one | All seven `GSQ-RCO-IQ2_XS-1214-Uncensored` PLE shards, all seven 1017 `UD-IQ3_XXS` shards, all seven 1017 `UD-Q2_K_XL` shards, **or** all four shards of the selected 1017 GSQ variant plus `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`. Keep names/directory together and configure shard 00001. |
| DSpark | For 1214: `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (SHA256 `d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c`). For 1017: `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (SHA256 `6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a`). |
| Image encoder, optional | For 1214: `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (SHA256 `f64f55130b490ef480df81e86a6cfcdc03e644e0213168428633bc1cca7d1437`). For 1017: `mmproj-BF16.gguf` (SHA256 `9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9`). |
| Tokenizer | [Official tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json), SHA256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` (identical between 1017 and 1214) |

Keep model files on local NVMe storage.

## One launch script for all models

```bash
cp examples/rtxpro6000.gsq-rco-iq2-xs-uncensored-1214.json examples/local.json
# For 1017 models, copy examples/rtxpro6000.gsq-rco-iq2-xs.json, ud-q2-k-xl.json, or ud-iq3-xxs.json instead.
# Fill in the model, draft, tokenizer and optional mmproj paths.
python tools/deepseek41/serve_experimental.py --config examples/local.json
```

The script starts the native engine and HTTP frontend with 1,048,576 context, chunk 8192, 32768 default maximum output and DSpark. Relative asset paths are resolved from the JSON configuration file.

Optional preflight, without writes, hashing or GPU access:

```bash
python tools/deepseek41/serve_experimental.py --config examples/local.json --check-config
```

Default endpoint: `http://127.0.0.1:30011/v1`. Stop with `Ctrl+C`. Set a private `api_key` for a non-loopback bind. All four profiles enable image input. For manual GSQ installs, place the publisher’s [exp_probs_b_vl.f32](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/blob/65d53bc8be65123e255ff02f3ded958b6dbf54fd/exp_probs_b_vl.f32) next to the configured mmproj. The managed install includes it automatically. To serve text only, set `vision: false`. The process requires sufficient available host RAM/VRAM and 100% huge-page backing for its registered expert blocks; it does not alter system huge-page policy or stop other processes. [Configuration details](CONFIGURATION.md).

## Dual L20 mask479

Use this separate profile for two NVIDIA L20 48GB cards with peer access, available host RAM and local NVMe. It retains the C37 implementation and adds the validated CED pipeline and SM89 dispatches. The ordinary-page choice is specific to this L20 profile; the existing PRO 6000 examples still require 40 blocks and 100% huge-page coverage.

With the Python requirements above already installed, build from the repository root:

```bash
cmake -S . -B build-l20 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_DEEPSEEK41_TESTS=ON
cmake --build build-l20 --parallel 2 --target strata-deepseek41-l20-mask479
cp examples/l20-dual.gsq-rco-iq2-xs.json examples/local-l20.json
# Edit model, draft and tokenizer paths in examples/local-l20.json.
STRATA_PYTHON=.venv/bin/python ./start-l20-mask479.sh --config examples/local-l20.json --check-config
STRATA_PYTHON=.venv/bin/python ./start-l20-mask479.sh --config examples/local-l20.json
```

The foreground service listens on `127.0.0.1:10002`; Ctrl+C stops it. Use this script with the `strata-deepseek41-l20-mask479` binary so both the process settings and native dispatch switches match. This custom binary is built by the command above, rather than by the generic launcher's install step. The existing `start.sh` and `rtxpro6000.*.json` examples remain the single-card entry.

This example selects the six-shard GSQ PLE layout pinned in [models-gsq-rco-ple-1017.json](../data/models-gsq-rco-ple-1017.json): five main shards plus the IQ4_NL Engram file exposed as shard 00006. Keep all six names together; use a link or copy for the publisher's separately named Engram file, without merging or requantizing it. This pack and the older four-shard GSQ pack have different digests; do not mix them. The native proof validates all six files. DSpark and the tokenizer are unchanged. The L20 pipeline currently supports text only.

The script selects devices 0 and 1, CED overlap and P2P, GPU cold experts, Maya, DSpark5, chunk8192, mHC/Gate-Up/shared-input reuse, Q5 N6, N1 warp, Q5 output-A batching, GU16 N3 Tile3 and shared GU Q5 N6. Grouped full-model dispatch stays off; its cp.async implementation remains available in the source. Rejected N2/N4 dispatches and the Maya 1.5 threshold are not enabled.

The example can generate an uncalibrated starter profile. To reproduce an existing calibrated run, supply its matching `profile`, `heat` and `costs` paths; a starter ranking does not reproduce benchmark residency. The logical context capacity is 1M, but the latest five-request validation used 16,180 input and 512 output tokens. Historical operator/request checks and the HTTP smoke test do not establish broad model quality, concurrent capacity or long-term stability. The source publication is not a running deployment.
