**English** · [Русский](README.ru.md)

![niksan / Strata — Muse Glimmer 1.5 30B on a single RTX 3090](docs/media/muse-3090.svg)

# Muse Glimmer 1.5 30B on one RTX 3090

Run Muse locally with its original packed INT4 weights and DFlash‑2 assistant. One build offers three context presets, all with a prefill width of 256. In a [single-card retrieval test](docs/muse-3090/README.md), Muse recovered a random key from the middle of **1,032,176 input tokens**. Reading that prompt took 49 minutes and 42 seconds.

| Preset | Context slots | Max input with 16,384 reserved for output | Prompt prefix reuse |
|---|---:|---:|---|
| `64k` | 65,536 | 49,136 | Yes |
| `512k` | 524,288 | 507,888 | No |
| `1m` | 1,048,576 | 1,032,176 | No |

**Start with `64k` for conversation.** The experimental `512k` and `1m` presets suit single requests over large documents. They read the full chat history again on every turn. Chat formatting counts toward the input length. Speculative decoding reserves another 16 slots.

## Quick start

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

## Connect a client

Use `http://127.0.0.1:18000/v1` as the OpenAI-compatible base URL and `muse-glimmer` as the model ID. By default the server listens on localhost. Wait for the weights to load and for the server to print `Serving on`, then open another terminal.

```bash
curl -sS http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"What is 37 times 19?"}],"temperature":0}'
```

Set `temperature` to **0** for greedy DFlash‑2 decoding. Positive temperatures use serial sampling. The launcher defaults to `xhigh` and an output budget of 16,384 tokens including reasoning. Override the effort with `--reasoning-effort high`, for example. Both chat and the API report prefill and generation speed. In API responses, `timings.prefill_tok_s` counts newly processed input tokens and `timings.tok_s` excludes the first output token.

## Memory use

![Global KV cache and optional 661 MiB input embedding offload](docs/media/muse-memory-en.svg)

`--host-embed` maps the packed input embedding table, including its scales and offsets, from pinned system RAM. This saves 693,428,736 bytes of VRAM. The output projection, remaining layer weights and KV cache stay on the GPU. You can use this flag with any of the three presets. If the model still runs out of VRAM, try a smaller window.

Above 262,144 slots, the engine stops saving and restoring prompt snapshots. A full 1M history would otherwise use about 59 GiB of host RAM just for snapshots. Attention uses 1,024-token chunks and a bounded workspace. The original weights and positional encoding settings are unchanged.

## Measurements on one RTX 3090

Each row is one cold request to find a random key near the middle of a numbered list. The tests used `xhigh`, DFlash‑2, temperature 0, mapped input embeddings and the optional control vector from the model package. The launcher leaves the vector off by default.

| Preset | Input tokens | Prefill, tok/s | Decode, tok/s | Exact key |
|---|---:|---:|---:|:---:|
| 64K | 49,136 | 1,495.81 | 152.20 | Yes |
| 512K | 507,888 | 574.23 | 63.06 | Yes |
| 1M | 1,032,176 | 346.11 | 35.06 | Yes |

The full 1M HTTP request took **50 min 31 s** after the model was loaded. The chart tracks prefill within that one request. These measurements cover key retrieval. Coding and reasoning quality require a separate benchmark.

![Average and interval prefill rates during the 1M request](docs/media/muse-prefill-en.svg)

[Method, timings, peak VRAM and chart data](docs/muse-3090/README.md)

## Check the context window

Start the server, then run a check from the repository root in another terminal. Use the same preset in both. For a server started with `./muse.sh serve 1m --host-embed`, run the following commands.

```bash
./muse.sh check 1m --input-tokens 4096
./muse.sh check 1m
```

The first command sends a short input. The second fills the available input budget and can take over an hour. [The test](engine/src/glimmer15/tests/check_context.py) generates a fresh key, sizes the prompt with the model tokenizer and compares the visible answer with that key.

- `exact` reports a match. The check exits with code 1 on a mismatch.
- `prefill_tok_s` reports the cold prefill rate. `timings.pp_s` is the prefill duration in seconds.
- `timings.tok_s` reports decode speed after the first token. `http_s` includes the full HTTP round trip.

## Scope and credits

This fork builds on [alesha-pro/Strata at bf17265](https://github.com/alesha-pro/Strata/tree/bf172658fe448c9697a03ee63ec41270eeee2924) and [Niko1221/Strata](https://github.com/Niko1221/Strata). [Meta's model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) describes long-context support. The upper limit here comes from `max_position_embeddings` in the text model configuration.

Contexts above 256K target single-GPU text inference with packed INT4, DFlash‑2 and q4 KV. GGUF, multi-GPU and offline plans retain the earlier cap. The desktop app and `strata launch` do not select this backend. The original Qwen code is also in this repository.

[Runner reference](engine/src/glimmer15/runner/README.md) · [Glimmer manual and upstream benchmarks](GLIMMER.md) · [Upstream Qwen guide](QWEN.md) · [Engine license](engine/src/glimmer15/LICENSE)
