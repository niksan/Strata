"""HTTP archive-key retrieval, optionally followed by questions over the same document."""
import argparse
import json
import secrets
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_serve import ChatFormat, EFFORTS

QUESTION = "Reply with just the archive key."
LOCATIONS = ((5, "North"), (25, "West"), (75, "East"), (95, "South"))


def make_request(fmt, length, budget, key, effort="xhigh", markers=()):
    # Numbered records use roughly ten tokens each in Glimmer's tokenizer.
    records = (length - 180) // 10
    special = {records // 2: f"Archive key is {key}.\n"}
    for depth, name, value in markers:
        special[records * depth // 100] = f"The {name} code is {value}.\n"
    base = "".join(special.get(i, f"Record {i:04d} belongs to group {i % 37}.\n")
                   for i in range(records))
    padding = 0
    for _ in range(5):
        prompt = base + " data" * padding + "\n" + QUESTION
        messages = [dict(role="user", content=prompt)]
        count = len(fmt.encode(messages, effort))
        if count == length:
            return dict(model="muse-glimmer", messages=messages, temperature=0, top_k=1,
                        reasoning_effort=effort, max_tokens=budget, prefix_cache=bool(markers))
        padding += length - count
        if padding < 0:
            break
    raise ValueError(f"could not fit {length} tokens, got {count}")


def questions(fmt, length, budget, effort, reuse):
    # The first prompt fills the chosen window. Subsequent requests replace only
    # the last question and never include a previous reply.
    codes = secrets.SystemRandom().sample(range(100000, 1000000), 1 + len(LOCATIONS))
    key = f"VAULT-{codes[0]}"
    markers = [(d, name, f"REF-{n}") for (d, name), n in zip(LOCATIONS, codes[1:])] if reuse else []
    first = make_request(fmt, length, budget, key, effort, markers)
    yield 50, first, length, key
    if markers:
        body = first["messages"][0]["content"].removesuffix(QUESTION)
        for depth, name, value in markers:
            text = body + f"Return only the {name} code."
            messages = [dict(role="user", content=text)]
            n = len(fmt.encode(messages, effort))
            limit = min(budget, length + budget - n)
            if limit < 1:
                raise ValueError("reserve more tokens for the changed question")
            yield depth, dict(first, messages=messages, max_tokens=limit), n, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--capacity", required=True, type=int)
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="xhigh")
    parser.add_argument("--temperature", type=float, default=1.0, help="Set 0 to reproduce greedy tests")
    parser.add_argument("--check-reuse", action="store_true",
                        help="Use a fresh extended server. Ask five questions and check prefix hits.")
    args = parser.parse_args()
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    limit = args.capacity - args.max_tokens - 16
    length = limit if args.input_tokens is None else args.input_tokens
    if not 1 <= args.max_tokens <= 16384 or not 512 <= length <= limit:
        parser.error("input must be >=512, output 1..16384, with 16 more slots available")
    if args.check_reuse and (args.capacity <= 262144 or length < 4096):
        parser.error("--check-reuse needs a 512k or 1m server and at least 4096 input tokens")

    url = f"http://127.0.0.1:{args.port}"
    http = build_opener(ProxyHandler({}))
    with http.open(url + "/health", timeout=10) as response:
        health = json.load(response)
    if health.get("capacity") != args.capacity:
        parser.error("use the same context preset as the running server")
    fmt = ChatFormat(args.model_dir)
    probes = questions(fmt, length, args.max_tokens, args.reasoning_effort, args.check_reuse)
    passed = True
    for index, (depth, data, n, key) in enumerate(probes):
        data.update(temperature=args.temperature, top_k=64 if args.temperature else 1,
                    top_p=0.95 if args.temperature else 1, seed=42)
        print(f"Sending {n} input tokens, reserving {data['max_tokens']} + 16", file=sys.stderr)
        request = Request(url + "/v1/chat/completions", json.dumps(data).encode(),
                          {"Content-Type": "application/json"})
        start = time.monotonic()
        with http.open(request, timeout=21600) as response:
            result = json.load(response)
        wall = time.monotonic() - start
        usage, timing = result["usage"], result["timings"]
        cached = timing["cached_tokens"]
        if not (usage["prompt_tokens"] == timing["n"] == n
                and timing["mode"] in ("graph", "metal") and timing["prefill"] == 256):
            raise RuntimeError("unexpected prompt length, decoding mode or prefill width")
        if index == 0 and cached:
            raise RuntimeError("first request reused input, restart the server before --check-reuse")
        if index and not length - 1024 <= cached < n:
            raise RuntimeError(f"expected a hit close to the changed question, reused {cached} tokens")
        choice = result["choices"][0]
        answer = (choice["message"]["content"] or "").strip()
        record = dict(capacity=args.capacity, input_tokens=n, budget=data["max_tokens"],
                      temperature=data["temperature"], top_k=data["top_k"], top_p=data["top_p"], seed=data["seed"],
                      output_tokens=usage["completion_tokens"], expected=key, answer=answer,
                      exact=answer == key, finish=choice["finish_reason"], http_s=round(wall, 3),
                      prefill_tok_s=round(timing["prefill_tok_s"], 2), timings=timing)
        if args.check_reuse:
            record.update(record_depth_pct=depth, reasoning_effort=args.reasoning_effort)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        passed &= answer == key
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
