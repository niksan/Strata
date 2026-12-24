**English** · [Русский](README.ru.md)

# Context retrieval on a single RTX 3090

## IQ3_S at 1M with prompt reuse

December 23, 2026 · [e93fe610d](https://github.com/niksan/Strata/tree/e93fe610d56b15e5988c2da121c47365be6fb2f6) · one 24 GB RTX 3090 · 32 GB of system RAM

We put five random codes in a numbered list. The first request had 1,032,176 input tokens and asked for the middle code. The next four changed only the question at the end of the list. Each request omitted all previous answers. Positions refer to the number of records. **5/5** is the exact-match count on this single document.

[Answers, counters and cache checks](iq3-s-1m.json) · [Prefill intervals](iq3-s-1m-prefill.csv)

| Record position | Input | Reused | Prefill, s | Output | Decode, tok/s | HTTP, s | Exact |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 50% | 1,032,176 | 0 | 1,177.72 | 230 | 77.53 | 1,183.16 | Yes |
| 5% | 1,032,175 | 1,031,936 | 0.59 | 268 | 81.80 | 6.33 | Yes |
| 25% | 1,032,175 | 1,031,936 | 0.62 | 290 | 71.89 | 7.23 | Yes |
| 75% | 1,032,175 | 1,031,936 | 0.61 | 188 | 95.51 | 5.17 | Yes |
| 95% | 1,032,175 | 1,031,936 | 0.61 | 188 | 95.29 | 5.12 | Yes |

The first prefill took **19 min 38 s** at **876.42 tok/s** on average. The full first HTTP request took 19 min 43 s. Each changed question reused 1,031,936 tokens and processed just 239 new ones. Median time to the end of the reply across the four requests was 5.75 s. HTTP time includes server tokenization, prefill and generation with reasoning. It excludes client document preparation. The first 32,768 tokens took 15.56 s, and the last full block of the same size took 54.87 s.

Peak device memory including the desktop was 21,156 MiB. The runner process alone peaked at 20,048 MiB. We sampled nvidia-smi every 2 and 3 seconds respectively. Shorter spikes may have been missed. The runner allocated 2.55 GiB of system RAM for checkpoints.

A separate 73,728-token replay checked exact continuation, question replacement and an edited code inside the document. All three returned the same output token IDs as their cold controls. After the record edit, the engine restored 32,768 tokens and returned the updated code.

To reproduce, follow the [IQ3_S setup](../../README.md) with the `1m` preset. With a fresh server, run these checks in a second terminal.

```bash
./muse.sh check 1m --reasoning-effort high --input-tokens 4096 --temperature 0
./muse.sh check 1m --reasoning-effort high --check-reuse --temperature 0
```

**Settings for this run** · IQ3_S GGUF · DFlash-2 Q4_K · INT8 KV · high · temperature 0 · top_k 1 · prefill 256 · CUDA Graph · control vector off.

The packed INT4 runs below used a different effort, control vector and cache configuration. These timings describe separate experiments.

## Earlier packed INT4 runs

On December 22, 2026, we ran one short request and one full-budget request per preset. Each prompt included a new random key near the middle of a numbered list. A pass required the visible answer to match the key exactly after trimming whitespace.

[Responses and timings (JSON)](measurements.json) · [1M prefill trace (CSV)](prefill-1m.csv) · [Test code](../../engine/src/glimmer15/tests/check_context.py)

### Maximum input for each preset

| Preset | Input | Output | Prefill, s | Prefill, tok/s | Decode, tok/s | HTTP, s | Peak MiB | Exact key |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K | 49,136 | 943 | 32.85 | 1,495.81 | 152.20 | 39.14 | 16,848 | Yes |
| 512K | 507,888 | 779 | 884.47 | 574.23 | 63.06 | 897.88 | 18,919 | Yes |
| 1M | 1,032,176 | 1,621 | 2,982.25 | 346.11 | 35.06 | 3,030.98 | 20,891 | Yes |

HTTP time covers the round trip after loading the weights. Prefill speed equals new input tokens divided by `pp_s`. The engine reports `tok_s` for generation after the first token. Output tokens include reasoning, so a short visible answer may still take hundreds or thousands of tokens.

Peak VRAM is the highest device-wide `memory.used` reading during the entire server session, including model loading, both requests and desktop use. Sampling with `nvidia-smi` every two seconds can miss shorter peaks.

### How prefill slows down

![Prefill over 1,032,176 tokens. Left, cumulative average. Right, speed per block. IQ3_S averaged 876.42 tok/s and packed INT4 averaged 346.11 tok/s.](../media/muse-prefill-en.svg)

The left panel shows the average since the start of the prompt. The right panel shows the rate for each interval. The solid line tracks [packed INT4](prefill-1m.csv) and the dashed line tracks [IQ3_S](iq3-s-1m-prefill.csv). The runs used different reasoning, control vector and cache settings.

With packed INT4, the first 32,768 tokens took 19.32 seconds and the last full interval of the same size took 166.66 seconds. With IQ3_S those intervals took 15.56 and 54.87 seconds respectively. Near the end of prefill, each new block attends to almost a million previous tokens in the global attention layers.

The engine logged elapsed time every 128 blocks of 256 tokens. Each interval rate uses the difference between adjacent timestamps. The last interval covers 16,368 tokens and ends at the final `pp_s` reading.

### Short requests on the same servers

| Preset | Input | Output | Prefill, s | Prefill, tok/s | Decode, tok/s | HTTP, s | Exact key |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 64K | 4,096 | 1,189 | 2.24 | 1,828.34 | 163.82 | 9.51 | Yes |
| 512K | 4,096 | 847 | 2.10 | 1,952.18 | 151.82 | 7.68 | Yes |
| 1M | 4,096 | 789 | 2.11 | 1,945.58 | 192.14 | 6.22 | Yes |

The short request ran first on each server, followed by the long request with prefix reuse disabled. Random keys and reasoning lengths vary. Each result represents one completion. These runs measure latency and key retrieval. They do not establish coding or reasoning quality.

### Reproduce the test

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
./muse.sh check 1m --port 18457 --input-tokens 4096 --temperature 0
./muse.sh check 1m --port 18457 --temperature 0
```

Each request generates a fresh key. To record device memory, run `nvidia-smi --query-gpu=timestamp,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv,nounits -l 2` in a separate terminal and stop it after the response.
