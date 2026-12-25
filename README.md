**English** · [Русский](README.ru.md)

![Muse Glimmer 1.5 30B on one RTX 3090. With IQ3_S and a 512K window, niksan/Strata decoded 207.93 tok/s, 71.07% faster than official Strata 0.2.42. All 40 coding tasks passed.](docs/media/muse-3090.svg?v=20261225-20793)

# Muse Glimmer 1.5 30B on one RTX 3090

[Benchmark results and CUDA flags](#experimental-muse-optimizations-on-cuda)

Run Muse locally with packed INT4 or GSQ-RCO IQ3_S weights and DFlash‑2. On one RTX 3090, the optimized IQ3_S configuration passed **40/40 coding tasks** and averaged **207.93 tok/s at decode** and **2,171.16 tok/s at prefill** with a 512K window. With [507,888 input tokens](#prefill-and-cache-reuse-at-512k), prefill averaged **1,357.48 tok/s**.

The CUDA launcher uses 256-row prefill blocks by default. In a separate [1M retrieval test](docs/muse-3090/README.md), Muse found all five codes in a document with **1,032,176 input tokens**. Each new question reused 1,031,936 tokens.

**On Apple Silicon**, see the [experimental macOS instructions](#macos). The table and benchmarks below apply to CUDA.

| Preset | Context slots | Max input with 16,384 reserved for output | Prompt prefix reuse |
|---|---:|---:|---|
| `64k` | 65,536 | 49,136 | Yes |
| `512k` | 524,288 | 507,888 | Yes, with checkpoints |
| `1m` | 1,048,576 | 1,032,176 | Yes, with checkpoints |

The experimental `512k` and `1m` presets reuse the previous request in the same server process. IQ3_S can also reuse the generated reply on an exact continuation. Packed INT4 reads the reply again from a prompt checkpoint to preserve rounding. After an edit it resumes at a saved position before the change. Always send the full conversation. Chat formatting counts toward the input length. Speculative decoding reserves another 16 slots.

## Quick start

### Linux and Windows with NVIDIA

<details>
<summary><strong>Windows via WSL 2 and Ubuntu</strong> · experimental</summary>

There is no native Windows build of this Muse runner. We measured 512K and 1M on Linux. We haven’t tested the fork on WSL.

1. Update the NVIDIA driver in Windows. In [PowerShell as Administrator](https://learn.microsoft.com/en-us/windows/wsl/install), run `wsl --install -d Ubuntu-24.04`. After rebooting, run `wsl -l -v` and check that Ubuntu uses WSL **2**.
2. Open Ubuntu. If `nvidia-smi` lists your GPU, install the [CUDA Toolkit for WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Keep the GPU driver on the Windows side only.

```bash
cd ~
nvidia-smi
sudo apt update
sudo apt install -y git wget build-essential cmake libssl-dev python3-venv
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update && sudo apt install -y cuda-toolkit-13-3
export PATH="/usr/local/cuda-13.3/bin:$PATH"
nvcc --version
```

In the same Ubuntu shell, follow the commands below starting with `git clone`. Start with `64k`. From Windows, [check the server](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost) at `http://localhost:18000/health`. WSL limits the amount of pinned system memory available to applications.

</details>

Tested on Linux x86‑64 with one 24 GB RTX 3090 and 32 GB of system RAM. You need a compatible NVIDIA driver, CUDA Toolkit 13 with `nvcc` on PATH, CMake 3.20+, a C++20 compiler with OpenMP, OpenSSL development headers and Python 3.10+ with `venv`. On Ubuntu the host build packages are `build-essential`, `cmake`, `libssl-dev` and `python3-venv`.

```bash
git clone https://github.com/niksan/Strata.git Strata-Muse
cd Strata-Muse
./muse.sh setup
./muse.sh download
./muse.sh serve 64k
```

[The launcher](muse.sh) builds the standalone runner in `engine/src/glimmer15/build` and creates a Python environment next to it in `.venv`. No `sudo` is required. The script leaves the driver and other Strata installations alone.

- Run `./muse.sh download --dry-run` to check the download size. The [pinned package](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1e3cad120af5eb8b54b021ffd9ad09233bb64f55) takes about 17.8 GB under `models/glimmer`. Review the model license and usage policy.
- **Already have the weights?** Skip the download and run `export MODEL_DIR=/path/to/model` in each terminal. That directory must contain `packed-int4` and `packed-int4-assistant`.
- Stop the server with Ctrl+C before switching presets. Pick one of the commands below for interactive chat or a longer context.

```bash
./muse.sh chat 64k --prompt 'What is 37 times 19?'
./muse.sh serve 512k
./muse.sh serve 1m --host-embed
```

### IQ3_S at 512K and 1M

For a new checkout, follow the quick start through the weight download. To update an existing checkout, run `git pull --ff-only` and rerun `./muse.sh setup`.

Keep the same model root for the tokenizer. Download the [IQ3_S target and Q4_K draft](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1558021f127af3bf4450b05a541c8497537e610c/gsq-rco-gguf) separately or reuse local copies. Point `GGUF` at their directory. For 512K, replace `1m` with `512k`. GGUF uses host memory for input embeddings by default. Omit `--host-embed`.

```bash
GGUF=/path/to/gsq-rco-gguf
./muse.sh serve 1m --reasoning-effort high --max-tokens 0 \
  --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --kv-type int8
```

### macOS

**Experimental. We haven’t tested this integration on a Mac.** You need Apple Silicon, macOS 15 or later, Git and native arm64 Python 3.10+ with `venv`. Intel Macs and Python under Rosetta are unsupported.

```bash
git clone https://github.com/niksan/Strata.git Strata-Muse
cd Strata-Muse
./muse.sh setup
./muse.sh download
./muse.sh chat 64k --reasoning-effort high --prompt 'What is 37 times 19?'
./muse.sh serve 64k --reasoning-effort high
```

The launcher selects Metal automatically. You can skip CUDA and the Strata desktop installer. `setup` verifies the SHA‑256 of the [Strata Glimmer 0.1.91 component](https://github.com/Niko1221/Strata/releases/download/v0.2.39/strata-glimmer-0.1.91-macos-arm64-metal.tar.gz), runs `--version` and installs it inside the checkout. `download` fetches the tokenizer, chat template and [IQ3_S weights with the Q4_K DFlash‑2 draft](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1). The download is about 15.1 GB. Allow additional unified memory for the cache and working buffers.

Once the server is ready, open a second terminal in the checkout and run `./muse.sh check 64k --input-tokens 4096 --reasoning-effort high`. Follow [Connect a client](#connect-a-client) for the API. Look for `timings.mode` set to `metal` in the response.

- Text only, one request at a time. Defaults are `temperature=1.0`, `top_p=0.95` and `top_k=64`. Add `--no-draft` to `chat` or `serve` to save memory.
- Start with `64k`. You can request `512k` or `1m`, but the usable context depends on available memory. `--max-tokens 0` can allocate space for the entire window up front.
- Metal manages its own cache and may reread an edited prompt. CUDA checkpoints, packed INT4, `--host-embed`, `--cvec` and `--serial-sampling` are unavailable here.

## Connect a client

Use `http://127.0.0.1:18000/v1` as the OpenAI-compatible base URL and `muse-glimmer` as the model ID. By default the server listens on localhost. Wait for the weights to load and for the server to print `Serving on`, then open another terminal.

```bash
curl -sS http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"What is 37 times 19?"}]}'
```

### DFlash‑2 with sampling on CUDA

On one GPU the draft stays active at **any temperature from 0 to 2**. Chat and API requests use [Meta’s recommended Muse Glimmer 1.5 settings](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by default — **`temperature=1.0`, `top_p=0.95`, `top_k=64`**. For greedy decoding, pass `--temperature 0` at startup or send `"temperature": 0` in the request.

The [alesha-pro revision this fork builds on](https://github.com/alesha-pro/Strata/blob/bf172658fe448c9697a03ee63ec41270eeee2924/engine/src/glimmer15/runner/glimmer_runner.cu#L1384) switches Muse to single-token decoding at every positive temperature. Here DFlash‑2 continues to propose tokens, and Muse samples the final output.

This example uses the default sampling settings with high reasoning effort.

```bash
./muse.sh serve 512k --reasoning-effort high --max-tokens 0
```

API requests override individual settings. With a positive temperature, look for `timings.sample_dflash: true` and `timings.mode: "graph"`. The average tokens per round appear in `timings.tau`. Use `--serial-sampling` to compare against single-token sampling. With multiple GPUs or `--no-draft`, positive temperatures use serial sampling automatically.

The launcher defaults to `xhigh` and an output budget of 16,384 tokens including reasoning. Use `--reasoning-effort high --max-tokens 0` to select high and let the response use the rest of the window, less 16 slots. A client can still specify a smaller budget. Both chat and the API report prefill and generation speed. In API responses, `timings.prefill_tok_s` counts newly processed input tokens and `timings.tok_s` excludes the first output token.

### Experimental Muse optimizations on CUDA

This is the configuration tested on a single 24 GB RTX 3090. Set `GGUF` to the directory containing both files. The tokenizer still comes from the model directory.

```bash
./muse.sh serve 512k --reasoning-effort high --max-tokens 0 \
  --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" \
  --kv-type int8 --draft-pair-scale 0.5 --fast-tree-attention --adaptive-prefill
```

- `--draft-pair-scale 0.5` halves the weight DFlash‑2 gives to adjacent token pairs when ranking proposals. The default weight is 1.
- `--fast-tree-attention` includes `--draft-tree`. Muse verifies several continuations in one round. The kernel handles the history shared by all branches separately and keeps only the path Muse selects.
- `--adaptive-prefill` includes `--fast-prefill`. It reads text in 512-row blocks where possible and uses smaller blocks near the end to preserve cache checkpoints. At 512K this used about **73 MiB** more VRAM than the 256-row setting.

All options are off by default. The two new flags require one CUDA GPU, GGUF target and draft files, INT8 KV and no `--vram-budget`. You can enable either one independently. On other GPUs, try one flag at a time with the same prompt and seed. Check `timings.fast_tree_attention` and `timings.adaptive_prefill` in the API response. [Runner details and GPU checks](engine/src/glimmer15/runner/README.md#tree-verification-and-wide-prompt-tails)

#### 40 coding tasks

With the command above, niksan/Strata was **71.07% faster at decode** and **64.68% faster at prefill** than [official Strata 0.2.42](https://github.com/Niko1221/Strata/releases/tag/v0.2.42). The 512K setting is the window size. The coding prompts used 620–1,143 tokens.

![Decode and prefill on one RTX 3090, in tok/s. Official Strata 0.2.42 reached 121.54 and 1,318.37. The previous build reached 191.85 and 1,991.97. The optimized fork reached 207.93 and 2,171.16. All three passed 40/40 tasks.](docs/media/muse-coding-en.svg?v=20261225-20793)

<details>
<summary>Measurements and method · gains relative to official Strata 0.2.42</summary>

| Build | Decode, tok/s | Prefill, tok/s | Total response time | Passed |
|---|---:|---:|---:|---:|
| Official Strata 0.2.42 | 121.54 | 1,318.37 | 37 min 09 s | 40/40 |
| niksan/Strata [24d922c2](https://github.com/niksan/Strata/tree/24d922c2428e134f17bbe7e110ee17f02d293681) | 191.85 (+57.84%) | 1,991.97 (+51.09%) | 23 min 45 s | 40/40 |
| **niksan/Strata optimized** | **207.93 (+71.07%)** | **2,171.16 (+64.68%)** | **21 min 55 s** | **40/40** |

We sent the same 40 prompts to each build on one RTX 3090 with IQ3_S weights, a Q4_K DFlash‑2 draft, a 512K window, one client, high reasoning, temperature 1.0, top‑p 0.95, top‑k 64 and seed 42. Every request started with zero cached tokens and no separate output limit. Official Strata selected `Q4_1` for global KV. Both fork runs used INT8 KV. Prompt lengths after formatting were 620–1,132 tokens on official Strata and 631–1,143 on the fork.

The first two rows use results recorded earlier on the same card. The previous fork used `--draft-pair-scale 0.5 --draft-tree --fast-prefill`. Both fork runs produced identical answers and reasoning, with 270,161 output tokens and 54,875 DFlash‑2 rounds each. Official Strata generated 267,897 tokens. Each solution passed the tests under 16 different Python hash seeds.

For each stage we divided total tokens by total time. Official Strata counts the first output token in decode. The fork excludes it. Gains use unrounded rates. Total response time is the sum of client request times, excluding model loading and grading.

**Same-build check.** To isolate the effect of the two new flags, we also ran four full tasks twice on the same binary. Decode went from 201.65 to 207.30 tok/s and prefill from 2,016.08 to 2,074.78 tok/s. All 22,434 output token IDs matched. GPU clocks and other run conditions also affect the difference between the two 40-task runs.

[Aggregate counters (CSV)](docs/muse-3090/coding-40.csv) · [Per-task measurements (CSV)](docs/muse-3090/coding-40-tasks.csv)

</details>

<details>
<summary>DFlash‑2 and serial sampling · two short prompts</summary>

On the same RTX 3090, we warmed up each mode and measured one uncached request per prompt with the settings above. Serial sampling and DFlash‑2 produced identical token IDs on both prompts.

| Prompt | Output tokens | Serial, tok/s | DFlash‑2, tok/s |
|---|---:|---:|---:|
| Count from 1 to 50 | 604 | 54.53 | 366.81 |
| Python function | 826 | 54.24 | 209.18 |

Speed varies with the prompt. [Reproduce the check](engine/src/glimmer15/runner/README.md#tree-verification-and-wide-prompt-tails)

</details>

#### Prefill and cache reuse at 512K

We asked Muse to find a key in the same long document, once per build with an empty cache. All three found it. The optimized fork read 507,888 tokens in **6 min 14 s**. Official Strata read the same text in **10 min 18 s**. The chat templates account for the 11-token difference.

![Cold prefill near 512K. Official Strata 0.2.42 read 821.16 tok/s, the previous fork 1,257.10 tok/s and the optimized fork 1,357.48 tok/s.](docs/media/muse-window-en.svg?v=20261225-20793)

We also measured **time to the first token** on three documents of about 131,000 tokens each. The table shows medians in seconds, including the first reasoning token. All three builds returned the correct key on all 12 requests.

| Request | Official 0.2.42 | Fork 24d922c2 | Optimized fork |
|---|---:|---:|---:|
| Open a new document | 100.074 | 75.621 | **66.920** |
| Continue the conversation | **0.543** | 0.582 | 0.546 |
| Replace the final question | **0.362** | 0.530 | 0.492 |
| Edit a record inside the document | 99.811 | 40.976 | **36.394** |

When only the question changed, official Strata processed just 14 new tokens. After an edit inside the document it reread the entire input. The fork reused 32,768–65,536 tokens from checkpoints.

[Cold prefill measurements (CSV)](docs/muse-3090/retrieval-512k.csv) · [Cache measurements (CSV)](docs/muse-3090/cache-512k.csv)

## Memory use on CUDA

![Global KV memory on packed INT4 and IQ3_S](docs/media/muse-memory-en.svg)

`--host-embed` maps the packed input embedding table, including its scales and offsets, from pinned system RAM. This saves 693,428,736 bytes of VRAM. The output projection, remaining layer weights and global KV cache stay on the GPU. Use this flag with packed INT4 only. If the model still runs out of VRAM, try a smaller window.

### Reusing long prompts

At 512K and 1M the engine saves local attention and draft state in system RAM near the end of the prompt and roughly every 32,768 tokens. The maximum storage for these snapshots is 1.85 GiB at 512K with packed INT4, 3.69 GiB at 1M, or 1.28 GiB at 512K and 2.55 GiB at 1M with IQ3_S. These figures exclude weights and other buffers. Snapshots are allocated as needed and their memory is retained until shutdown.

Check `timings.cached_tokens` for the number of input tokens reused and `timings.prefix_bytes` for allocated snapshot storage. A change to the beginning of a document can require a full read. To force a cold read, send `"prefix_cache": false`. In extended mode this also discards the previous entry and skips saving the current one. For a GPU validation see [the runner guide](engine/src/glimmer15/runner/README.md#extended-text-context-on-one-gpu).

## Measurements on one RTX 3090

**Earlier IQ3_S test at 1M with prompt reuse.** The first request with 1,032,176 input tokens took 19 min 43 s. Prefill averaged 876.42 tok/s. After changing only the question at the end, median time to the complete reply was 5.75 seconds. The model returned 5 of 5 random codes exactly. [All five requests and memory use](docs/muse-3090/README.md)

The packed INT4 measurements below predate extended prompt reuse. Each row is one cold request to find a random key near the middle of a numbered list. The tests used `xhigh`, DFlash‑2, temperature 0, mapped input embeddings and the optional control vector from the model package. The launcher leaves the vector off by default.

| Preset | Input tokens | Prefill, tok/s | Decode, tok/s | Exact key |
|---|---:|---:|---:|:---:|
| 64K | 49,136 | 1,495.81 | 152.20 | Yes |
| 512K | 507,888 | 574.23 | 63.06 | Yes |
| 1M | 1,032,176 | 346.11 | 35.06 | Yes |

With packed INT4, prefill took **49 min 42 s** for 1,032,176 tokens. The full HTTP request took **50 min 31 s**.

The chart shows two separate 1M key retrieval runs. IQ3_S and packed INT4 used different reasoning, control vector and cache settings.

![Prefill over 1,032,176 tokens. Left, cumulative average. Right, speed per block. IQ3_S averaged 876.42 tok/s and packed INT4 averaged 346.11 tok/s.](docs/media/muse-prefill-en.svg)

[Method, timings, peak VRAM and chart data](docs/muse-3090/README.md)

## Check the context window

Start the server, then run a check from the repository root in another terminal. Use the same preset in both. For a server started with `./muse.sh serve 1m --host-embed`, run the following commands.

```bash
./muse.sh check 1m --input-tokens 4096
./muse.sh check 1m
```

The first command sends a short input. The second fills the available input budget and can take over an hour. [The test](engine/src/glimmer15/tests/check_context.py) generates a fresh key, sizes the prompt with the model tokenizer and compares the visible answer with that key.

- `exact` reports a match. The check exits with code 1 on a mismatch.
- `prefill_tok_s` reports the prefill rate for newly processed tokens. `timings.pp_s` is the prefill duration in seconds.
- `timings.tok_s` reports decode speed after the first token. `http_s` includes the full HTTP round trip.

### Check five keys and prompt reuse on CUDA

Start the IQ3_S server above with `1m` and leave it idle until the check.
Run this in another terminal with the same model directory.

```bash
./muse.sh check 1m --reasoning-effort high --check-reuse
```

The check puts random codes at 5%, 25%, 50%, 75% and 95% of the records. It asks for the middle key first, then replaces just the final question four times. Each JSON line reports a result. The first request must start cold. The other four must reuse the document to within 1,024 tokens of the end. Use `--input-tokens 73728` for a shorter check. Restart the server before another reuse check. The check command defaults to `xhigh` unless you specify the effort.

## Scope and credits

This fork builds on [alesha-pro/Strata at bf17265](https://github.com/alesha-pro/Strata/tree/bf172658fe448c9697a03ee63ec41270eeee2924) and [Niko1221/Strata](https://github.com/Niko1221/Strata). [Meta's model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) describes long-context support. The upper limit here comes from `max_position_embeddings` in the text model configuration.

On CUDA, contexts above 256K require one GPU and DFlash‑2. Both packed INT4 with q4 KV and GGUF with INT8 KV support up to 1M. Multi-GPU and offline plans retain the earlier cap. The desktop app and `strata launch` do not select this backend. The original Qwen code is also in this repository.

[Runner reference](engine/src/glimmer15/runner/README.md) · [Glimmer manual and upstream benchmarks](GLIMMER.md) · [Upstream Qwen guide](QWEN.md) · [Engine license](engine/src/glimmer15/LICENSE)
