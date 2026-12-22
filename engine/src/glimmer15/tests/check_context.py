"""One cold HTTP archive-key retrieval, with exact prompt and output budgets."""
import argparse
import json
import secrets
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_serve import ChatFormat


def make_request(fmt, length, budget, key):
    # Numbered records use roughly ten tokens each in Glimmer's tokenizer.
    records = (length - 180) // 10
    base = "".join(
        f"Archive key is {key}.\n" if i == records // 2 else
        f"Record {i:04d} belongs to group {i % 37}.\n"
        for i in range(records)
    )
    padding = 0
    for _ in range(5):
        prompt = base + " data" * padding + "\nReply with just the archive key."
        messages = [dict(role="user", content=prompt)]
        count = len(fmt.encode(messages, "xhigh"))
        if count == length:
            return dict(model="muse-glimmer", messages=messages, temperature=0, top_k=1,
                        reasoning_effort="xhigh", max_tokens=budget, prefix_cache=False)
        padding += length - count
        if padding < 0:
            break
    raise ValueError(f"could not fit {length} tokens, got {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--capacity", required=True, type=int)
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument("--max-tokens", type=int, default=16384)
    args = parser.parse_args()
    limit = args.capacity - args.max_tokens - 16
    length = limit if args.input_tokens is None else args.input_tokens
    if not 1 <= args.max_tokens <= 16384 or not 512 <= length <= limit:
        parser.error("input must be >=512, output 1..16384, with 16 more slots available")

    url = f"http://127.0.0.1:{args.port}"
    http = build_opener(ProxyHandler({}))
    with http.open(url + "/health", timeout=10) as response:
        health = json.load(response)
    if health.get("capacity") != args.capacity:
        parser.error("use the same context preset as the running server")
    key = f"VAULT-{secrets.randbelow(900000) + 100000}"
    data = make_request(ChatFormat(args.model_dir), length, args.max_tokens, key)
    print(f"Sending {length} input tokens, reserving {args.max_tokens} + 16", file=sys.stderr)
    request = Request(url + "/v1/chat/completions", json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
    start = time.monotonic()
    with http.open(request, timeout=21600) as response:
        result = json.load(response)
    wall = time.monotonic() - start
    usage, timing = result["usage"], result["timings"]
    if not (usage["prompt_tokens"] == timing["n"] == length and timing["cached_tokens"] == 0
            and timing["mode"] == "graph" and timing["prefill"] == 256):
        raise RuntimeError("unexpected prompt length, cache, decoding mode or prefill width")
    choice = result["choices"][0]
    answer = (choice["message"]["content"] or "").strip()
    print(json.dumps(dict(capacity=args.capacity, input_tokens=length, budget=args.max_tokens,
                          output_tokens=usage["completion_tokens"], expected=key, answer=answer,
                          exact=answer == key, finish=choice["finish_reason"], http_s=round(wall, 3),
                          prefill_tok_s=round(length / timing["pp_s"], 2), timings=timing),
                     ensure_ascii=False))
    return 0 if answer == key else 1


if __name__ == "__main__":
    sys.exit(main())
