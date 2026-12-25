# Glimmer runner

Build the standalone CMake project one level above this directory. Keep
`tp_probe` beside `glimmer_runner` for peer access detection. CUDA ordinals
refer to the devices visible to the process.

## Native mixed GGUF (optional)

Select `-DGLIMMER_GGUF=ON` and use the full Strata tree: the reader and
quantization tables come from `engine/include/strata`. This backend
targets the 52-layer Muse Glimmer 1.5 30B GSQ-RCO files and the matching
Q4_K DFlash-2 draft, not arbitrary GGUF architectures.

```sh
cmake -S engine/src/glimmer15 -B build -DCMAKE_BUILD_TYPE=Release \
  -DNVCC="$CUDA_ROOT/bin/nvcc" -DGLIMMER_GGUF=ON
cmake --build build --target runner -j8
build/glimmer_runner "$MODEL_ROOT" 1 graph a16 fp32 128 ids.json \
  --gguf "$TARGET" --draft-gguf "$DRAFT"
python engine/src/glimmer15/glimmer_serve.py serve --model-dir "$MODEL_ROOT" \
  --runner build/glimmer_runner --gguf "$TARGET" --draft-gguf "$DRAFT"
```

The loader reorders each matrix into tiles of 8 rows by 256 columns. The
codes and their total size do not change. The kernels quantize the BF16
inputs to 8 bits with one scale per 256 columns, whatever precision the
plan names. Token embeddings live in mapped pinned host memory by default.
Each rank has its own copy. Pass `--gpu-embed` to store them on the GPU.

| Option | Effect |
| --- | --- |
| `--max-ctx N` | Standard context up to 262144, experimental GGUF up to 1048576 on one GPU with INT8 KV and a GGUF draft. The KV cache is allocated in full at startup. |
| `--kv-type q4`, `int8`, `auto` | Global KV cache. With GGUF weights `int8` (the default) takes 6968 bytes per token on one GPU, and `q4` stores the values in 4 bits, 5512 bytes. Packed INT4 defaults to its own `q4` format, 4160 bytes. |
| `--vram-budget 12G` | Pick the KV type and prefill width that fit in 96% of the budget on each GPU, or fail before loading. |
| `--no-draft` | Run the target alone in server mode. |
| `--draft-pair-scale S` | Experimental CUDA stdio option. Scale the pair score in DFlash-2 proposal ranking from 0 to 1 (default 1). Requires a draft. |
| `--draft-tree` | Experimental CUDA stdio tree verification with DFlash-2. |
| `--fast-tree-attention` | Experimental CUDA tree attention with a separate path for shared history. Includes `--draft-tree`. |
| `--adaptive-prefill` | Experimental CUDA scheduling of 512- and 256-row passes. Includes `--fast-prefill`. |
| `--fast-prefill` | Experimental CUDA stdio prompt tail packing. |
| `--serial-sampling` | Use single-token sampling when temperature is positive. Greedy requests still use the draft. |

One RTX 3090 processed 260656 input tokens with IQ3_XXS and no draft in
11760 MiB of process memory (`--vram-budget 12G`), and with the draft in
14104 MiB (`--vram-budget 16G`).

Attention multiplies the 8-bit cache with INT8 tensor cores and never expands
it to BF16. All projection, attention and norm kernels return the same bits
for a row whatever the number of rows in the launch. Greedy text is therefore
the same with and without the draft, and a fixed seed repeats whatever the
state of the prefix cache. Results still depend on the number of GPUs, because
partial sums are rounded for the exchange.

Omit `--draft-gguf` to use `MODEL_ROOT/packed-int4-assistant` in graph
mode. A serial-only plan does not load either draft. The HTTP frontend
uses the official tokenizer, chat template and optional vision tower
from `MODEL_ROOT/packed-int4`. It does not load a GGUF projector.
The image path and the control-vector options are unchanged.

For the numerical test, add `-DGLIMMER_LLAMA_ROOT=/path/to/llama.cpp`
at configure time. This tree must have a matching `build/bin/libggml-base.so`
with Q2_0 support. Build the `gguf_parity` target and run
`CUDA_VISIBLE_DEVICES=0 build/check_gguf`. The test compares the 15
projection formats with ggml at M=1 through 16, 64 and 128, with the
half-block offset of TP4 down projections. It also runs four ranks on the
visible devices, which they share if there are fewer: the exchanges and the
fused norm, and an LM head of four shards with 50512 rows. `test_attention`
compares 8-bit attention with a double-precision reference. The inference
binary itself does not link llama.cpp or ggml.

## Plan mode

Run `build/glimmer_runner MODEL_ROOT PLAN.txt`. Each non-comment line is
`topology mode precision wire max_tokens token_file`. Whitespace separates
the fields. The token file contains integer IDs as a flat JSON array or
whitespace-separated text. Example plans for each device count follow.

```text
1 graph a8 fp32 1024 input.json
2 graph mix bf16 1024 input.json
4 graph mix bf16 1024 input.json
```

For multi-GPU plans set `GLIMMER_DRAFT_TP=2`. The equivalent single-case
invocation is `build/glimmer_runner MODEL_ROOT 1 graph a8 fp32 1024 input.json`.
Use `serial` instead of `graph` for single-token target decoding. Plan mode
keeps its original minimum of two output tokens. In both modes the graph
captures one round per device and may be recaptured as the context grows.

## Resident mode

```sh
build/glimmer_runner MODEL_ROOT --serve-stdio --gpus 1 --capacity 12288
```

The runner first verifies and packs the weights, then emits a JSON ready
record. Send a single object per line on stdin. For example, the following
is a transport check with a beginning-of-text token. Use the Python
frontend for chat formatting.

```json
{"ids":[200000],"max_tokens":16,"seed":42}
```

Every response is a JSON line. A successful line includes the generated
`ids`, input length `n`, `setup_s`, `pp_s`, decode `seconds`, `rounds`,
`ms` per round, `tok_s`, and total `wall_s`. Decode timing excludes the
first token. Statistics exclude the initial weight load. Invalid input
returns an error object. An inference failure exits the process. Diagnostics
go to stderr. Send a line containing `QUIT` between requests or close stdin to release all ranks.

The stdio protocol takes a positive integer output budget. With the Python frontend, `--max-tokens 0` computes the remaining budget after tokenization. Input length plus the output budget plus
16 speculative slots must fit the configured capacity. Use `--capacity`
or `--max-context` (default 12288, minimum 32). Standard configurations and
offline plans are limited to 262144. Above 32768 the runner uses
the tiled global attention fallback and checks free VRAM on each device
before allocating the split workspace. If startup fails, choose a smaller
capacity. A single RTX 3090 ran a 36864-token input at capacity 65536.
This checks allocation and execution, not long-context answer quality.

For packed INT4 on one rank, global q4 KV uses 4160 bytes per capacity
slot (13 layers, two heads, K and V, 80 bytes each). With 512-row prefill
and 256-token chunks, the unbounded attention workspace uses 8519680
bytes per split (512 rows, 32 heads, 520 bytes per partial), with
`ceil(max(capacity, 2432) / 256)` splits. Above 65536 the runner folds
splits in waves to bound the workspace (48 MiB by default, subject to a
minimum for local attention and single-row queries).
At capacities up to 32768 the decoded K/V buffers also use 1024 bytes per slot.
The prompt ID buffer adds four bytes per slot. These figures exclude the
weights, fixed rings, other scratch, graphs and the optional image encoder.

### Extended text context on one GPU

The resident runner accepts **262145 to 1048576** slots on one GPU
with either of these DFlash-2 configurations.

| Model | Draft | Global KV | Global KV at 1M | Host checkpoints at 1M |
|---|---|---|---:|---:|
| packed INT4 | packed | q4 | 4,160 MiB | up to 3.69 GiB |
| IQ3_S GGUF | Q4_K GGUF | int8 | 6,968 MiB | up to 2.55 GiB |

For GGUF the number of global attention splits stays at or below 128.
At 1M each split covers 8192 positions instead of 4096 at 512K. The
grouping can affect rounding. Compare warm and cold requests at the
same capacity. Extended mode does not support `--vram-budget`.
The runner sets `GLIMMER_PREFILL=256` if unset and requires `GLIMMER_CHUNK=1024`
to keep single-row attention within 1024 splits. It grows the prefill
grid as the prompt advances. The global KV cache stays on the GPU.

Use `--host-embed` to map the input embedding table from pinned host RAM
on a single GPU with packed INT4. The table occupies 693428736 bytes,
including scales and offsets. The LM head remains on the GPU.
This option is independent of capacity. See the [launcher](../../../../muse.sh).

In extended mode send the full history with each request. When every
committed token matches, greedy GGUF decoding reuses live target and draft KV,
including the generated reply except its last token. The last emitted token
has no KV until the next round. Packed INT4 uses a prompt checkpoint even for
an exact continuation. A8 decode and wide prefill can round differently.
Ordinary chat templates often omit reasoning
or replace control tokens. On a partial match the runner restores a local
snapshot from at or before the first difference. It saves one near the end
of prefill and one per 32768 positions. A miss starts from zero.
Snapshots contain the preceding 2048 local target and draft rows, including
any partial INT8 blocks. At most 16 slots at 512K or 32 at 1M are allocated.
`prefix_bytes` counts allocated host snapshot storage. `cached_tokens` counts
reused input. Setting `"reuse": false` (HTTP `"prefix_cache": false`) invalidates
the entry and disables snapshot writes for that request in extended mode.

The target processes every new token. During extended prefill the runner skips
draft projections that will leave the draft window before any snapshot or
proposal can use them. `draft_skipped` counts those rows. Set
`GLIMMER_NO_DRAFT_SKIP=1` to compute all draft rows for comparison.

To check continuation, an edited record, a different document and cold
controls with the packed model, stop other servers and run from this
directory with `MODEL_DIR` pointing to the model root.

```bash
GLIMMER_CHUNK=1024 GLIMMER_PREFILL=256 ../.venv/bin/python ../tests/check_reuse.py \
  --runner ../build/glimmer_runner --model-dir "$MODEL_DIR" --capacity 524288 \
  --length 73728 --host-embed --edit
```

For IQ3_S at 1M use the same test with the GGUF pair and INT8 KV.
Set `GGUF` to the directory containing the two files.

```bash
GLIMMER_CHUNK=1024 GLIMMER_PREFILL=256 ../.venv/bin/python ../tests/check_reuse.py \
  --runner ../build/glimmer_runner --model-dir "$MODEL_DIR" --capacity 1048576 \
  --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --length 73728 --edit
```

Pass `--temperature 1` to either reuse test to check sampled DFlash-2
with `top_k=64`, `top_p=0.95` and a fixed seed.

### How single-GPU sampling works

The host samples the first token after prefill. Each CUDA Graph round
scores the draft path with the target and samples independently at all
16 positions. A matching token keeps the next prefix valid. At the first
mismatch the runner emits the target draw and discards all later rows.
When all 15 proposals match, the final row supplies a bonus token.
The draft decides how many rows can be reused. Each emitted token comes
from the filtered target distribution.

Random draws are indexed by output position, so discarded rows never
advance the sequence. A two-page buffer spans graph replays and wraps
every 8,192 positions. GPU sampling storage is allocated on the first
positive-temperature request. The VRAM planner allows 80 MiB for it.

To compare throughput and token IDs, stop the server and run this check
from the engine directory (`engine/src/glimmer15`). It loads the weights
twice, warms up each mode, then measures three uncached runs per prompt.
It uses high reasoning, temperature 1, top‑k 64, top‑p 0.95 and seed 42.

```bash
GLIMMER_CHUNK=1024 GLIMMER_PREFILL=256 .venv/bin/python tests/check_sampling.py \
  --runner build/glimmer_runner --model-dir "$MODEL_DIR" \
  --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
```

### DFlash-2 proposal ranking

The selector adds a learned score for each predecessor and candidate pair to
the candidate’s own score. With `--draft-pair-scale 0.5` it adds half the
pair score. With `0` it ranks by the candidate’s own score alone. This
changes the proposed sequence. Target logits, filters, random draws,
verification and commit rules stay the same.

Try the sampling check above with and without `--draft-pair-scale 0.5`.
Compare the output hashes, tokens per round (`tau`) and median generation
rates for each prompt. The option applies to the graph run. Each run also
checks all generated IDs against serial sampling. The server reports
`timings.draft_pair_scale` when a non-default scale is active.
For a GPU check without weights, run `build/test_block_de --pair-scale`
from the engine directory.

### Tree verification and wide prompt tails

These options are off by default. They require a single CUDA GPU, GGUF target
and draft files, and INT8 KV. Leave out `--vram-budget`. The tree and prefill
options work independently of each other and of `--draft-pair-scale`.

With `--draft-tree` a round has one anchor and 15 proposal slots. The
drafter expands the highest-scoring paths using cumulative log probabilities
from its candidate scores. The target evaluates each node with its own
ancestors in logical order. Sibling nodes use the same output position for
RoPE and sampling. The target follows its own draws until there is no
matching child, a stop token appears or the budget runs out. The runner
compacts the accepted KV rows and the five sets of hidden states that
condition the next draft. A non-speculative request skips tree verification.
The extra tree workspace occupies about 0.53 MiB.

With `--fast-prefill`, eligible text tails use one 128- or 256-row block.
Causal attention isolates the padding and the draft cache accepts only the
real rows. The runner keeps the previous path when space is tight, a
checkpoint would be skipped, or a request has images. This mainly helps
uneven prompt lengths and some follow-up requests.

With `--fast-tree-attention`, the tree uses a specialized kernel for complete
64-position tiles that precede every proposed token. The kernel reads those
tiles directly from shared memory and checks ancestors only for tiles that
can contain proposed tokens. It preserves the original masking, accumulator
order and split boundaries. Look for `timings.fast_tree_attention` when tree
verification runs.

With `--adaptive-prefill`, the runner reserves a 512-row workspace at startup.
This used about 73 MiB more GPU memory than the 256-row launcher setting on
the tested RTX 3090 at 512K. The runner schedules 512-row passes for the bulk
of a text prompt, then uses 256-row passes as needed to keep the tail short
and preserve the existing cache checkpoints. When resuming at an unaligned
checkpoint it falls back to 256 rows. Image requests use at most 256 rows.
The response reports `timings.adaptive_prefill`, `timings.prefill` and the
number of intermediate 256-row passes in `timings.prefill_half_blocks`.

Run the GPU checks from `engine/src/glimmer15` after setup. The first
three executables need no model files. The last two commands use the
tokenizer directory and GGUF files from the example above.

```bash
cmake --build build --target tree_parity sampling_parity
build/test_block_de --pair-scale
build/test_draft_tree
build/test_sampling
for check in check_sampling check_reuse; do
  GLIMMER_CHUNK=1024 GLIMMER_PREFILL=256 .venv/bin/python "tests/$check.py" \
    --runner build/glimmer_runner --model-dir "$MODEL_DIR" \
    --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
    --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" \
    --draft-pair-scale 0.5 --draft-tree --fast-prefill
done
```

To test the two additional paths, replace `--draft-tree --fast-prefill`
in the example with `--fast-tree-attention --adaptive-prefill`. To match the
short sampling check in the main README, add `--repeats 1` to the
`check_sampling.py` command only.

The sampling check compares token IDs against serial decoding. The reuse
check defaults to greedy decoding. Add `--temperature 1` to `check_reuse.py`
for sampling or `--length 73728 --edit` for a checkpoint and edit test.

### Prefix reuse up to 262144 slots

Supply the full history for each request. The runner compares token IDs
with the previous prompt and restores the longest common prefix. At least
one input token always runs to recover next-token logits. Global target KV
stays in device memory. Local target and draft KV use different rings.
The runner copies completed prompt windows to host RAM before they wrap,
then restores the last 2048 rows ending at the match. It excludes speculative
and generated rows. Host storage grows in 2048-token pages up to the largest
prompt seen (about 59 KiB per token on one rank, 39.5 KiB per token per rank
with split attention). Use `"reuse":false` for a cold pass. The resulting
prompt still becomes the next cache entry. `cached_tokens` reports the actual
match used. `setup_s` includes restoration, `pp_s` includes new snapshots.

The following JSON fields are optional.

- Requests default to `temperature=1.0`, `top_p=0.95`, `top_k=64` and
  `min_p=0`. Set `temperature=0` for greedy DFlash-2. Positive values up to 2
  keep the draft active on a single GPU. The response includes
  `"sample_dflash":true` for this path. Multiple GPUs, `--no-draft` and
  `--serial-sampling` select the host sampler at positive temperatures.
- Filters are `top_k` (0 to vocabulary size), `min_p` (0 to 1), `top_p`
  (greater than 0 through 1), in that order. `seed` sets the per-request RNG.
  For a fixed `top_k` smaller than the vocabulary and `top_p=1`, the CPU
  and GPU may enumerate the same candidates in different orders, giving
  different sequences with the same seed.
- `stream:true` sends a `{"delta":[...]}` line after the first token and
  each decode round, followed by the normal final record with all IDs.
  With `feedback:true` the runner waits for a line containing `next` or
  `stop` after **every** delta. The HTTP frontend uses this only for stop
  strings. A client must drain the final record before the next request.
- For local parity tests, setting `GLIMMER_STDIO_LOGITS` to a writable file
  appends 202048 FP32 first-token scores per greedy request. Use a fresh
  file and disable this diagnostic for normal serving.

The [Python frontend](../glimmer_serve.py) renders tool definitions and
assistant/tool history with the installed chat template. The template
supports `low`, `medium`, `high` and `xhigh`. Recipient priming implements
`enable_thinking`. Self messages become `reasoning_content`, commentary and
user messages become `content`, and ATEM invocations become `tool_calls`.
The frontend accepts auto, none, required and named tool choices. It
serializes requests and can stream SSE deltas while the model runs. See
the [HTTP examples](../../../../GLIMMER.md#local-openai-compatible-api).

## Image prefill

For HTTP use [image content arrays](../../../../GLIMMER.md#images). The frontend
uses the native template, expands each patch marker between the image start and
end tokens, and runs the packed 50-layer vision tower, adapter, projection and
perception RMS norm on demand. The CPU path computes in FP32 with BF16-rounded
weights. The GPU path uses BF16. Both send normalized BF16 rows to the runner.

For a direct stdio client include `image_rows` from 1 to 8192. The prompt
must contain exactly that many patch IDs (200092). Wait for the runner's
`{"image_bytes":N}` line, then write exactly N bytes with no delimiter:
6656 little-endian BF16 values per row, in prompt order. Do not send binary
data on a validation error. Each rank scatters those rows before target
prefill. The prefix match compares the row bytes as well as token IDs.
The frontend also keeps one image batch in host memory; `prefix_cache: false`
disables KV reuse, not reuse of these independent image features.

## Optional projection

Both modes accept `--cvec FILE.gguf`, `--cvec-scale 1.0` and
`--cvec-layers 1:51`. Their environment equivalents are `GLIMMER_CVEC`,
`GLIMMER_CVEC_SCALE` and `GLIMMER_CVEC_LAYERS`. Explicit flags take
precedence. Settings stay fixed for the life of the process.

Use a little-endian GGUF v3 controlvector with 32-byte alignment and
51 contiguous F32 vectors of length 6656 named `direction.1` through
`direction.51`. The loader requires the architecture and layer count,
checks the optional model hint (`muse-glimmer`) and accepts string or
uint32 metadata. NCV1 files are unsupported.

The block index is zero-based. The inclusive range starts at index 1
(the second block). The host normalizes each direction once. For each
selected block the GPU computes `h -= scale * dot(h, v) * v` in FP32,
rounds to the BF16 residual format and recomputes the next normalized
input and quantization before the draft taps or final head. Each rank
uses the replicated residual after the existing sum. No extra transfer
is needed. With no vector or zero scale, no projection kernel is captured.
