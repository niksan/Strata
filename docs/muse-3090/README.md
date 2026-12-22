**English** · [Русский](README.ru.md)

# Context retrieval on a single RTX 3090

On December 22, 2026, we ran one short request and one full-budget request per preset. Each prompt included a new random key near the middle of a numbered list. A pass required the visible answer to match the key exactly after trimming whitespace.

[Responses and timings (JSON)](measurements.json) · [1M prefill trace (CSV)](prefill-1m.csv) · [Test code](../../engine/src/glimmer15/tests/check_context.py)

## Maximum input for each preset

| Preset | Input | Output | Prefill, s | Prefill, tok/s | Decode, tok/s | HTTP, s | Peak MiB | Exact key |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K | 49,136 | 943 | 32.85 | 1,495.81 | 152.20 | 39.14 | 16,848 | Yes |
| 512K | 507,888 | 779 | 884.47 | 574.23 | 63.06 | 897.88 | 18,919 | Yes |
| 1M | 1,032,176 | 1,621 | 2,982.25 | 346.11 | 35.06 | 3,030.98 | 20,891 | Yes |

HTTP time covers the round trip after loading the weights. Prefill speed equals new input tokens divided by `pp_s`. The engine reports `tok_s` for generation after the first token. Output tokens include reasoning, so a short visible answer may still take hundreds or thousands of tokens.

Peak VRAM is the highest device-wide `memory.used` reading during the entire server session, including model loading, both requests and desktop use. Sampling with `nvidia-smi` every two seconds can miss shorter peaks.

## How prefill slows down

![Throughput from the start and in each interval of the 1M request](../media/muse-prefill-en.svg)

Reading the first 32,768 tokens took 19.32 seconds. Reading the same number from 983,040 to 1,015,808 took 166.66 seconds. Near the end of the prompt, each new block attends to almost a million previous tokens in the global attention layers. The prefill width stayed at 256 throughout.

The green line shows the running average. The dashed line shows throughput between consecutive progress readings. The runner reports elapsed time every 128 prefill blocks. The last point uses the final `pp_s` reading and includes the end of prefill. The final interval covers 16,368 tokens.

## Short requests on the same servers

| Preset | Input | Output | Prefill, s | Prefill, tok/s | Decode, tok/s | HTTP, s | Exact key |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 64K | 4,096 | 1,189 | 2.24 | 1,828.34 | 163.82 | 9.51 | Yes |
| 512K | 4,096 | 847 | 2.10 | 1,952.18 | 151.82 | 7.68 | Yes |
| 1M | 4,096 | 789 | 2.11 | 1,945.58 | 192.14 | 6.22 | Yes |

The short request ran first on each server, followed by the long request with prefix reuse disabled. Random keys and reasoning lengths vary. Each result represents one completion. These runs measure latency and key retrieval. They do not establish coding or reasoning quality.

## Reproduce the test

- Linux x86‑64, AMD Ryzen 5 3600, 32 GB RAM, one RTX 3090 24 GB, driver 580.196.07, CUDA Toolkit 13.4.92, Python 3.14.4.
- [Pinned weights](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1e3cad120af5eb8b54b021ffd9ad09233bb64f55) in the original packed INT4 format, DFlash‑2, q4 KV, A8, FP32 and one client. The measured runs enabled the optional control vector at scale 1.0 on layers 1–51. The launcher leaves it off by default.
- `xhigh`, temperature 0, `top_k=1`, `prefix_cache=false`, 16,384 tokens reserved for output and another 16 slots for speculative decoding. Prefill width 256, attention chunks of 1,024 tokens. All three profiles mapped input embeddings from host RAM.
- The 1M server used [b18f06b](https://github.com/niksan/Strata/tree/b18f06be58460ffb15d9200eb306c956260e1c78). The 64K and 512K servers used [4ce4662](https://github.com/niksan/Strata/tree/4ce46629ba90577faec6f2be4e234f93f9aa5b67), which adds API throughput reporting, a download preview and documentation. Both commits use the same CUDA code and context test. An initial 64K run stopped before the long response. The tables use the complete rerun.

After [setup](../../README.md#quick-start), start the server from the repository root. To try the other presets, substitute `64k` or `512k` for `1m` in both terminals. Stop the previous server with Ctrl+C before changing profiles.

```bash
export CUDA_VISIBLE_DEVICES=0 CUDA_MODULE_LOADING=EAGER OMP_NUM_THREADS=8
export MODEL_DIR="${MODEL_DIR:-$PWD/models/glimmer}"
./muse.sh serve 1m --host-embed --port 18457 \
  --cvec "$MODEL_DIR/Muse-Glimmer-1.5-30B-refusal-direction.gguf" \
  --cvec-scale 1.0 --cvec-layers 1:51
```

Open another terminal in the same directory. Set the same `MODEL_DIR` if you keep weights elsewhere.

```bash
./muse.sh check 1m --port 18457 --input-tokens 4096
./muse.sh check 1m --port 18457
```

Each request generates a fresh key. To record device memory, run `nvidia-smi --query-gpu=timestamp,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv,nounits -l 2` in a separate terminal and stop it after the response.
