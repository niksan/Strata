"""Compare seeded, single-GPU IQ3_S sampling with and without DFlash-2."""
import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

from check_context import ChatFormat


PROMPTS = {
    "count": "Write the integers from 1 to 50 in order, comma-separated, on one line. Output only the numbers and the commas.",
    "python": "Write a Python function to remove duplicates from a list while preserving order. Include a short example.",
}


def run(args, requests, serial):
    cmd = [args.runner, args.model_dir, "--serve-stdio", "--capacity", "524288", "--gpus", "1",
           "--gguf", args.gguf, "--draft-gguf", args.draft_gguf, "--kv-type", "int8"]
    if not serial and args.fast_prefill:
        cmd.append("--fast-prefill")
    if args.adaptive_prefill:
        cmd.append("--adaptive-prefill")
    if not serial and args.fast_tree_attention:
        cmd.append("--fast-tree-attention")
    if not serial and args.draft_tree:
        cmd.append("--draft-tree")
    if serial:
        cmd.append("--serial-sampling")
    elif args.draft_pair_scale is not None:
        cmd.extend(["--draft-pair-scale", str(args.draft_pair_scale)])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert json.loads(proc.stdout.readline())["capacity"] == 524288
            def ask(request):
                print(json.dumps(request), file=proc.stdin, flush=True)
                reply = json.loads(proc.stdout.readline())
                assert "error" not in reply, reply.get("error")
                assert reply["mode"] == ("serial" if serial else "graph")
                assert bool(reply.get("sample_dflash")) == (not serial)
                assert bool(reply.get("draft_tree")) == (args.draft_tree and not serial)
                assert bool(reply.get("fast_tree_attention")) == (args.fast_tree_attention and not serial)
                assert bool(reply.get("adaptive_prefill")) == args.adaptive_prefill
                assert reply["cached_tokens"] == 0
                return reply
            # Warm the kernels and sampling workspace, then time uncached prompts.
            ask(dict(requests["count"], max_tokens=16))
            results = {name: [] for name in requests}
            for _ in range(args.repeats):
                for name, request in requests.items():
                    reply = ask(request)
                    results[name].append(reply)
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
        assert proc.wait(timeout=45) == 0
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--draft-gguf", type=Path, required=True)
    parser.add_argument("--draft-tree", action="store_true")
    parser.add_argument("--fast-prefill", action="store_true")
    parser.add_argument("--adaptive-prefill", action="store_true")
    parser.add_argument("--fast-tree-attention", action="store_true")
    parser.add_argument("--draft-pair-scale", type=float, help="Change only DFlash-2 proposals")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.draft_tree |= args.fast_tree_attention
    args.fast_prefill |= args.adaptive_prefill
    if args.draft_pair_scale is not None and not 0 <= args.draft_pair_scale <= 1:
        parser.error("--draft-pair-scale must be between 0 and 1")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    fmt = ChatFormat(args.model_dir)
    requests = {}
    for name, prompt in PROMPTS.items():
        ids = fmt.encode([dict(role="user", content=prompt)], "high", date="2026-12-23")
        requests[name] = dict(ids=ids, temperature=1, top_k=64, top_p=0.95, seed=42,
                              max_tokens=524288-len(ids)-16, reuse=False)
    serial = run(args, requests, True)
    graph = run(args, requests, False)
    for name, request in requests.items():
        ids = serial[name][0]["ids"]
        assert ids[-1] in (200001, 200008)
        assert all(r["ids"] == ids for r in serial[name] + graph[name]), name
        a, b = [statistics.median(r["tok_s"] for r in runs[name]) for runs in (serial, graph)]
        print(json.dumps(dict(prompt=name, input_tokens=len(request["ids"]), output_tokens=len(ids),
                              sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                              serial_tok_s=a, dflash_tok_s=b, speedup=b/a,
                              draft_tree=args.draft_tree, fast_prefill=args.fast_prefill,
                              draft_pair_scale=graph[name][0].get("draft_pair_scale", 1.0),
                              serial=[r["tok_s"] for r in serial[name]],
                              dflash=[r["tok_s"] for r in graph[name]],
                              tau=graph[name][0]["tau"])), flush=True)


if __name__ == "__main__":
    main()
