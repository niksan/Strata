"""Exercise the actual resident runner. Requires a GPU, the tokenizer and local weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from check_context import ChatFormat, make_request


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def common_prefix(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=524288)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--draft-gguf", type=Path)
    parser.add_argument("--host-embed", action="store_true")
    parser.add_argument("--draft-tree", action="store_true")
    parser.add_argument("--draft-pair-scale", type=float)
    parser.add_argument("--fast-prefill", action="store_true")
    parser.add_argument("--adaptive-prefill", action="store_true")
    parser.add_argument("--fast-tree-attention", action="store_true")
    parser.add_argument("--temperature", type=float, default=0, help="Positive values test sampled DFlash-2")
    parser.add_argument("--edit", action="store_true", help="Also edit an interior record and replace the document.")
    args = parser.parse_args()
    args.draft_tree |= args.fast_tree_attention
    args.fast_prefill |= args.adaptive_prefill
    if args.edit and args.length < 70000:
        parser.error("--edit needs at least 70000 tokens to test an interior checkpoint")
    class High(ChatFormat):
        def encode(self, messages, effort, *a, **kw):
            kw.setdefault("date", "2026-12-22")  # Stable regression fixture across UTC midnight.
            return super().encode(messages, "high", *a, **kw)
    fmt = High(args.model_dir)
    key = "VAULT-691753"
    doc = make_request(fmt, args.length, 16384, key)["messages"][0]["content"]
    follow = doc.replace("Reply with just the archive key.", "What is the archive key? Reply with the key only.")
    cmd = [args.runner, args.model_dir, "--serve-stdio", "--capacity", str(args.capacity), "--gpus", "1"]
    if args.gguf and args.draft_gguf:
        cmd += ["--gguf", args.gguf, "--draft-gguf", args.draft_gguf]
    if args.draft_tree:
        cmd.append("--draft-tree")
    if args.fast_prefill:
        cmd.append("--fast-prefill")
    if args.adaptive_prefill:
        cmd.append("--adaptive-prefill")
    if args.fast_tree_attention:
        cmd.append("--fast-tree-attention")
    if args.draft_pair_scale is not None:
        cmd.extend(["--draft-pair-scale", str(args.draft_pair_scale)])
    if args.host_embed:
        cmd.append("--host-embed")
    previous = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        assert json.loads(proc.stdout.readline())["capacity"] == args.capacity
        def ask(label, text, reuse, minimum, expected):
            nonlocal previous
            ids = text if isinstance(text, list) else fmt.encode([dict(role="user", content=text)], "high")
            shared = common_prefix(previous, ids)
            req = dict(ids=ids, max_tokens=args.capacity-len(ids)-16, temperature=args.temperature,
                       top_p=0.95 if args.temperature else 1, top_k=64 if args.temperature else 1,
                       seed=42, reuse=reuse)
            start = time.monotonic()
            print(json.dumps(req), file=proc.stdin, flush=True)
            out = json.loads(proc.stdout.readline())
            wall = time.monotonic() - start
            assert "error" not in out, out.get("error")
            if args.temperature:
                assert out["sample_dflash"] and out["mode"] == "graph"
            assert bool(out.get("draft_tree")) == args.draft_tree
            assert bool(out.get("fast_tree_attention")) == args.fast_tree_attention
            assert bool(out.get("adaptive_prefill")) == args.adaptive_prefill
            cached = out["cached_tokens"]
            answer_ids = out.pop("ids")
            answer = fmt.decode(answer_ids)
            ok = (answer.get("content") or "").strip() == expected
            record = dict(probe=label, n=len(ids), common=shared, cached=cached, pp_s=out["pp_s"],
                          setup_s=out["setup_s"], wall_s=round(wall,4), tokens=len(answer_ids),
                          output_sha256=digest(answer_ids), exact=ok, host_bytes=out.get("prefix_bytes"))
            print(json.dumps(record), flush=True)
            assert out["n"] == len(ids) and 0 <= cached <= min(shared, len(ids)-1)
            assert cached >= minimum, (label, "reprocessed too much of the identical prefix", cached, minimum)
            if not reuse:
                assert cached == 0
            assert ok, (label, "wrong archive key")
            previous = ids + answer_ids[:-1]
            return answer_ids
        try:
            ask("initial", doc, True, 0, key)
            repeated = ask("changed question", follow, True, args.length-1024, key)
            # Feed the exact committed sequence back, including every generated token.
            # The last token has no KV entry yet and must be read as part of the suffix.
            combined = previous + [repeated[-1]] + fmt.tok.encode(
                "<|start|>user<|message|>Confirm the key, return only the code.<|eot|><|start|>assistant",
                add_special_tokens=False).ids
            # GGUF can reuse all committed rows. Packed A8 must replay the
            # generated part through wide prefill to preserve greedy token IDs.
            minimum = len(previous) if args.gguf else args.length - 1024
            continuation = ask("exact continuation", combined, True, minimum, key)
            if args.edit:
                other = "VAULT-208496"
                edited = follow.replace(key, other)
                changed = ask("changed record", edited, True, 32768, other)
                assert changed == ask("changed record cold", edited, False, 0, other)
                ask("different first line", "New file.\n"+doc, True, 0, key)
            assert repeated == ask("changed question cold", follow, False, 0, key)
            assert continuation == ask("continuation cold", combined, False, 0, key)
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.wait(timeout=45)
    assert proc.returncode == 0


if __name__ == "__main__":
    main()
