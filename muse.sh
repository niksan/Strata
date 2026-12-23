#!/usr/bin/env bash
# Standalone Glimmer. Both backends are installed inside the checkout.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
engine="$root/engine/src/glimmer15"
python="$engine/.venv/bin/python"
model="${MODEL_DIR:-$root/models/glimmer}"
revision=1e3cad120af5eb8b54b021ffd9ad09233bb64f55
platform="$(uname -s)"

usage() {
    if [[ "$platform" == Darwin ]]; then
        cat <<'HELP'
Experimental Metal backend · Apple Silicon · macOS 15+ · text only
./muse.sh setup                        Install the pinned Metal engine and local Python environment
./muse.sh download [--dry-run]         Download the tokenizer, GGUF IQ3_S target and Q4_K draft
HELP
    else
        cat <<'HELP'
./muse.sh setup                        Build the INT4 + GGUF runner and local Python environment
./muse.sh download [--dry-run]         Download pinned INT4 weights and DFlash-2
HELP
    fi
    cat <<'HELP'
./muse.sh serve 64k|512k|1m [options]   Local API on 127.0.0.1:18000
./muse.sh chat  64k|512k|1m [options]   Interactive chat or --prompt TEXT
./muse.sh check 64k|512k|1m [options]   Test retrieval through a running local API

Set MODEL_DIR to reuse an existing model directory. On CUDA, --host-embed
maps packed input embeddings from RAM. With serve or chat, --max-tokens 0 uses the
remaining window. Chat and API defaults are --temperature 1.0 --top-k 64
--top-p 0.95. DFlash-2 stays active on one GPU. Use --temperature 0 for
greedy decoding. On CUDA, --serial-sampling provides a sampling baseline.
The check command fills the whole window
unless you pass --input-tokens N. A full 1m check can take over an hour.
On a fresh CUDA server at 512k or 1m, --check-reuse tests five keys in one
document. Match --reasoning-effort between the check and the server.
HELP
}

case "${1:-}" in
    setup)
        tools=(python3 cmake nvcc)
        if [[ "$platform" == Darwin ]]; then
            tools=(python3)
        fi
        for tool in "${tools[@]}"; do
            command -v "$tool" >/dev/null || { echo "Missing $tool on PATH" >&2; exit 1; }
        done
        if [[ "$platform" == Darwin ]]; then
            python3 -B "$engine/glimmer_metal.py" preflight
        fi
        python3 -m venv "$engine/.venv"
        "$python" -m pip install --disable-pip-version-check 'tokenizers==0.22.2' 'jinja2==3.1.6' 'huggingface_hub==1.33.0'
        if [[ "$platform" == Darwin ]]; then
            exec "$python" -B "$engine/glimmer_metal.py" setup
        fi
        cmake -S "$engine" -B "$engine/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
        cmake --build "$engine/build" --target runner test_requests test_prefix check_layout -j "${JOBS:-3}"
        ctest --test-dir "$engine/build" --output-on-failure
        exit 0 ;;
    download|serve|chat|check) ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[[ -x "$python" ]] || { echo 'Run ./muse.sh setup first' >&2; exit 1; }
if [[ "$1" == download ]]; then
    shift
    if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --dry-run ]]; then
        usage >&2
        exit 2
    fi
    if [[ "$platform" == Darwin ]]; then
        exec "$python" -B "$engine/glimmer_metal.py" download "$model" "$revision" "$@"
    fi
    exec "$engine/.venv/bin/hf" download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata \
        --revision "$revision" --local-dir "$model" "$@"
fi
command="$1"
case "${2:-}" in
    64k|64K|65536) capacity=65536 ;;
    512k|512K|524288) capacity=524288 ;;
    1m|1M|1048576) capacity=1048576 ;;
    *) usage >&2; exit 2 ;;
esac
shift 2
if [[ ! -f "$model/packed-int4/tokenizer.json" ||
      ( "$platform" == Darwin && ( ! -f "$model/packed-int4/tokenizer_config.json" || ! -f "$model/packed-int4/chat_template.jinja" ) ) ||
      ( "$platform" != Darwin && ! -d "$model/packed-int4-assistant" ) ]]; then
    echo 'Set MODEL_DIR to the model root or run ./muse.sh download' >&2
    exit 1
fi
export TOKENIZERS_PARALLELISM=false
if [[ "$command" == check ]]; then
    exec "$python" -Bu "$engine/tests/check_context.py" --model-dir "$model" --capacity "$capacity" "$@"
fi
if [[ "$platform" == Darwin ]]; then
    exec "$python" -Bu "$engine/glimmer_serve.py" "$command" --model-dir "$model" \
        --max-context "$capacity" --max-tokens 16384 --reasoning-effort xhigh "$@"
fi
export GLIMMER_CHUNK=1024 GLIMMER_PREFILL=256
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec "$python" -Bu "$engine/glimmer_serve.py" "$command" --runner "$engine/build/glimmer_runner" \
    --model-dir "$model" --gpus 1 --max-context "$capacity" --max-tokens 16384 --reasoning-effort xhigh "$@"
