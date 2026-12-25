#!/usr/bin/env python3
"""Chat with a packed INT4 or GGUF target, image encoder and DFlash-2 assistant."""
import argparse
import json
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from glimmer_protocol import Channels, Policy, fail, history

if sys.platform == "darwin":
    import glimmer_metal as metal
else:
    metal = None

MODEL = "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")


def add_prefill_stats(row):
    # Graph preparation and prefix restoration are billed to setup_s.
    row["prefill_ms"] = row["pp_s"] * 1000
    tokens = row["n"] - row["cached_tokens"]
    row["prefill_tok_s"] = tokens / row["pp_s"] if row["pp_s"] > 0 else 0.0


class ChatFormat:
    def __init__(self, root):
        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text())["bos_token"]
        source = (target / "chat_template.jinja").read_text()
        # Generation spans mark training labels only. Retain their whitespace rules.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(source)

    def encode(self, messages, effort, date=None, policy=None, images=None):
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        policy = policy or Policy({})
        messages = history(messages, images)
        # The native template has no tool_choice or thinking switch.
        # Restrict available schemas and prime the corresponding recipient.
        if policy.required:
            messages.append(dict(role="developer", content=(
                "You must call the appropriate provided function(s) now. "
                "Use a separate message for each call. Do not answer directly.")))
        if policy.tools and not policy.parallel:
            messages.append(dict(role="developer", content="Use at most one function call in this turn."))
        text = self.template.render(
            messages=messages, tools=policy.tools,
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode(text + policy.prefix, add_special_tokens=False).ids

    def decode(self, ids, policy=None):
        channels = Channels(policy or Policy({}), lambda delta: None)
        channels.feed(self.tok.decode(ids, skip_special_tokens=False))
        return channels.finish()[0]


class Runner:
    @staticmethod
    def cuda_command(args):
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio",
               "--gpus", str(args.gpus), "--capacity", str(args.capacity)]
        if getattr(args, "gpu_embed", False):
            cmd.append("--gpu-embed")
        if getattr(args, "host_embed", False):
            cmd.append("--host-embed")
        if getattr(args, "no_draft", False):
            cmd.append("--no-draft")
        if getattr(args, "draft_tree", False):
            cmd.append("--draft-tree")
        if getattr(args, "fast_prefill", False):
            cmd.append("--fast-prefill")
        if getattr(args, "fast_tree_attention", False):
            cmd.append("--fast-tree-attention")
        if getattr(args, "adaptive_prefill", False):
            cmd.append("--adaptive-prefill")
        if getattr(args, "serial_sampling", False):
            cmd.append("--serial-sampling")
        for flag in ("cvec", "cvec_scale", "cvec_layers", "gguf", "draft_gguf", "kv_type", "vram_budget",
                     "draft_pair_scale"):
            value = getattr(args, flag, None)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        return cmd

    def __init__(self, args):
        self.args = args
        cmd = metal.command(args) if metal else self.cuda_command(args)
        self.format = ChatFormat(args.model_dir)
        self.vision = None
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        try:
            ready = self.read()
            if not ready.get("ready"):
                raise RuntimeError("runner failed to initialize")
            if metal and ready.get("capacity") != args.capacity:
                raise RuntimeError("Metal runner reported a different context size")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited")
        return json.loads(line)

    def close(self):
        try:
            if not metal and self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
        except BrokenPipeError:
            pass
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def complete(self, request, send=None):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        if request.get("model", MODEL) != MODEL:
            fail("unknown model")
        if request.get("n", 1) != 1 or request.get("response_format"):
            fail("expected one completion without response_format")
        stream = request.get("stream", False)
        opts = request.get("stream_options")
        if opts is None:
            opts = {}
        if type(stream) is not bool or not isinstance(opts, dict):
            fail("invalid stream options")
        if type(opts.get("include_usage", False)) is not bool:
            fail("include_usage must be boolean")
        if stream and send is None:
            fail("stream requires an event sink")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or limit < 0:
            fail("max_tokens must be a non-negative integer")
        policy = Policy(request)
        effort = request.get("reasoning_effort", self.args.reasoning_effort)
        urls = []
        ids = self.format.encode(request.get("messages"), effort, policy=policy, images=urls)
        if urls:
            if metal:
                fail("The experimental Metal runner accepts text only")
            if self.vision is None:
                from glimmer_vision import Vision
                self.vision = Vision(self.args.model_dir, self.args.vision_device)
            ids, images = self.vision.prepare(ids, urls, self.format.tok)
        # A zero server budget allows the response to use the rest of the window.
        if limit == 0:
            limit = self.args.capacity - len(ids) - 16
        if limit < 1 or len(ids) + limit + 16 > self.args.capacity:
            fail("prompt and output exceed capacity minus 16 reserved tokens")
        params = {}
        for key in ("temperature", "top_k", "top_p", "min_p", "seed"):
            value = request.get(key)
            if value is None:
                value = getattr(self.args, key, None)
            if value is not None:
                params[key] = value
        if "seed" in params and (type(params["seed"]) is not int or
                                 not -(2**63) <= params["seed"] < 2**64):
            fail("seed must be a 64-bit integer")
        feedback = bool(policy.stops)
        params.update(ids=ids, max_tokens=limit, stream=stream or feedback,
                      feedback=feedback, reuse=request.get("prefix_cache", True))
        if metal:
            metal.prepare(params)
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL)

        def chunk(delta, finish=None):
            if stream:
                send(dict(**meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        channels = Channels(policy, chunk)
        decoder = DecodeStream(skip_special_tokens=False)
        if urls:
            params["image_rows"] = sum(h * w for _, _, (h, w) in images)
            payload, vision_stats = self.vision.features(images)
            if len(payload) != params["image_rows"] * 6656 * 2:
                raise RuntimeError("unexpected image embedding size")
        self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
        row = self.read()
        if "error" in row:
            fail(row["error"])
        if urls:
            if row.get("image_bytes") != len(payload):
                raise RuntimeError("incompatible image protocol")
            self.proc.stdin.buffer.write(payload)
            self.proc.stdin.buffer.flush()
            row = self.read()
        # Always drain the current response on disconnect or malformed output.
        # A subsequent client must never consume the previous turn's IDs.
        try:
            chunk({"role": "assistant"})
            while "delta" in row:
                text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                channels.feed(text)
                if feedback:
                    self.proc.stdin.write("stop\n" if channels.stopped else "next\n")
                row = self.read()
        finally:
            while "delta" in row and self.proc.poll() is None:
                if feedback:
                    self.proc.stdin.write("stop\n")
                row = self.read()
        output = row.pop("ids")
        if not params["stream"]:
            channels.feed(self.format.tok.decode(output, skip_special_tokens=False))
        message, finish = channels.finish()
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=row["cached_tokens"]))
        if metal:
            row.update(mode="metal", prefill=metal.PREFILL, dflash_enabled=not self.args.no_draft)
        add_prefill_stats(row)
        if urls:
            row.update(vision_stats)
        if stream:
            chunk({}, finish)
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=row))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=row)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # A client can leave while queued behind another completion.
            self.close_connection = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "code": status}})

    def do_GET(self):
        if self.path == "/health":
            ok = self.server.runner.proc.poll() is None
            self.reply(200 if ok else 503, {"status": "ok" if ok else "offline",
                                            "capacity": self.server.runner.args.capacity})
        elif self.path == "/v1/models":
            self.reply(200, dict(object="list", data=[
                dict(id=MODEL, object="model", created=0, owned_by="local")]))
        else:
            self.error(404, "unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "unknown endpoint")
        started = False

        def event(value):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 << 20:
                fail("expected a nonempty request up to 16 MiB")
            result = self.server.runner.complete(json.loads(self.rfile.read(size)), event)
            if started:
                return event(None)
        except (ValueError, RecursionError) as exc:
            if started:
                event(dict(error=dict(message=str(exc), code=400)))
                return event(None)
            return self.error(400, str(exc))
        except (RuntimeError, OSError) as exc:
            if started:
                return
            return self.error(503, str(exc))
        self.reply(200, result)


def chat(runner, prompt):
    history = []
    while True:
        try:
            text = prompt if prompt is not None else input("> ")
        except EOFError:
            return
        history.append({"role": "user", "content": text})
        try:
            response = runner.complete({"messages": history})
        except ValueError as exc:
            history.pop()
            if prompt is not None:
                raise
            print(exc, file=sys.stderr)
            continue
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        print(answer, flush=True)
        stats = response["timings"]
        print(f"{stats['n'] - stats['cached_tokens']} new input tokens, "
              f"{stats['prefill_tok_s']:.2f} tok/s prefill, "
              f"{response['usage']['completion_tokens']} output tokens, {stats['tok_s']:.2f} tok/s decode, "
              f"{stats['wall_s']:.3f} s total, {choice['finish_reason']}", file=sys.stderr)
        if prompt is not None:
            return
        history.append(dict(role="assistant", content=answer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--gguf", type=Path, help="Target GGUF; the tokenizer still comes from --model-dir")
    parser.add_argument("--draft-gguf", type=Path, help="DFlash-2 Q4_K instead of packed-int4-assistant")
    parser.add_argument("--temperature", type=float, help="Chat or API default 1.0, range 0 (greedy) to 2")
    parser.add_argument("--top-k", type=int, help="Candidate limit, default 64, 0 uses the full vocabulary")
    parser.add_argument("--top-p", type=float, help="Nucleus probability, default 0.95")
    parser.add_argument("--min-p", type=float, help="Minimum probability relative to the peak, default 0")
    parser.add_argument("--seed", type=int, help="Seed each request for repeatable sampling")
    if not metal:
        parser.add_argument("--draft-tree", action="store_true",
                            help="Experimental DFlash-2 tree verification, one CUDA GPU and INT8 KV")
        parser.add_argument("--fast-prefill", action="store_true",
                            help="Experimental wide GGUF prompt tails, one CUDA GPU and INT8 KV")
        parser.add_argument("--fast-tree-attention", action="store_true",
                            help="Experimental shared-history attention, includes --draft-tree")
        parser.add_argument("--adaptive-prefill", action="store_true",
                            help="Experimental 512/256-row GGUF prefill, includes --fast-prefill and uses extra VRAM")
        parser.add_argument("--draft-pair-scale", type=float,
                            help="Experimental DFlash-2 token-pair score weight, 0 to 1 (default 1)")
    parser.add_argument("--serial-sampling", action="store_true",
                        help="Disable DFlash-2 for requests with positive temperature")
    parser.add_argument("--no-draft", action="store_true", help="GGUF target alone, saves about 2.2 GiB")
    parser.add_argument("--kv-type", choices=("q4", "int8", "auto"), help="Global KV cache. int8 by default for GGUF, q4 for packed INT4")
    parser.add_argument("--vram-budget", help="Fit the KV type and prefill width, for example 12G")
    embed = parser.add_mutually_exclusive_group()
    embed.add_argument("--gpu-embed", action="store_true", help="Keep GGUF token embeddings on each device")
    embed.add_argument("--host-embed", action="store_true", help="Map packed INT4 input embeddings from RAM (one GPU)")
    parser.add_argument("--runner", type=Path, default=metal.ENGINE if metal else Path("build/glimmer_runner"))
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--vision-device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--capacity", "--max-context", "--max-ctx", type=int, default=12288)
    parser.add_argument("--max-tokens", type=int, default=2048, help="0 uses the remaining context")
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="low")
    parser.add_argument("--cvec", type=Path)
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers")
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    if getattr(args, "draft_pair_scale", None) is not None:
        if not 0 <= args.draft_pair_scale <= 1:
            parser.error("--draft-pair-scale must be between 0 and 1")
        if args.no_draft:
            parser.error("--draft-pair-scale requires a draft")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    if args.top_k is not None and not 0 <= args.top_k <= 202048:
        parser.error("--top-k must be between 0 and 202048")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1")
    if args.min_p is not None and not 0 <= args.min_p <= 1:
        parser.error("--min-p must be between 0 and 1")
    if args.seed is not None and not -(2**63) <= args.seed < 2**64:
        parser.error("--seed must be a 64-bit integer")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if metal:
        try:
            metal.check_platform()
            runner = Runner(args)
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(f"Metal: {exc}")
    else:
        runner = Runner(args)
    try:
        if args.command == "chat":
            chat(runner, args.prompt)
        else:
            with HTTPServer((args.host, args.port), Handler) as server:
                server.runner = runner
                print(f"Serving on {server.server_address}", file=sys.stderr, flush=True)
                server.serve_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
