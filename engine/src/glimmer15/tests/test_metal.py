"""Offline checks for the experimental Muse Metal launcher and stdio adapter."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import glimmer_metal as metal
import glimmer_serve as server


class MetalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Muse test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "build" / "strata-glimmer"
        self.exe.parent.mkdir()
        self.exe.write_bytes(b"old")
        weights = self.root / "gsq-rco-gguf"
        weights.mkdir()
        self.target, self.draft = weights / metal.TARGET, weights / metal.DRAFT
        self.target.touch()
        self.draft.touch()
        self.args = SimpleNamespace(runner=self.exe, model_dir=self.root, capacity=65536,
                                    gpus=1, kv_type=None, no_draft=False, gguf=None,
                                    draft_gguf=None, seed=None, reasoning_effort="high", max_tokens=0)

    def test_native_mac_only(self):
        with patch.object(sys, "platform", "darwin"), patch.object(metal.platform, "machine") as arch, \
                patch.object(metal.platform, "mac_ver") as ver:
            arch.return_value, ver.return_value = "arm64", ("15.0", (), "")
            metal.check_platform()
            arch.return_value = "x86_64"
            with self.assertRaisesRegex(ValueError, "arm64"):
                metal.check_platform()
            arch.return_value, ver.return_value = "arm64", ("14.7", (), "")
            with self.assertRaisesRegex(ValueError, "macOS 15"):
                metal.check_platform()

    def test_install_checks_hash_paths_and_version_before_replacement(self):
        for entry in ("bad hash", "../escape", "bad version", "ok"):
            payload = io.BytesIO()
            with tarfile.open(fileobj=payload, mode="w:gz") as archive:
                for name in (self.exe.name, "../escape" if entry == "../escape" else "licenses/LICENSE"):
                    info = tarfile.TarInfo(name)
                    info.size = 3
                    archive.addfile(info, io.BytesIO(b"new"))
            digest = hashlib.sha256(payload.getvalue()).hexdigest()
            payload.seek(0)
            with self.subTest(entry), patch.object(metal, "urlopen", return_value=payload), \
                    patch.object(metal, "SHA256", "" if entry == "bad hash" else digest), \
                    patch.object(metal.subprocess, "run") as run:
                if entry == "bad version":
                    run.side_effect = OSError("wrong architecture")
                if entry == "ok":
                    metal.install(self.exe)
                    self.assertEqual(run.call_args.args[0][1:], ["--version"])
                    self.assertTrue(run.call_args.kwargs["check"])
                    self.assertEqual(self.exe.read_bytes(), b"new")
                    self.assertTrue(self.exe.stat().st_mode & 0o100)
                    self.assertTrue((self.exe.parent / "licenses/LICENSE").is_file())
                else:
                    with self.assertRaises((ValueError, OSError)):
                        metal.install(self.exe)
                    if entry != "bad version":
                        run.assert_not_called()
                    self.assertEqual(self.exe.read_bytes(), b"old")
                    self.assertFalse((self.exe.parent / "escape").exists())

    def test_pinned_download(self):
        with patch.object(metal.subprocess, "run") as run:
            metal.download(self.root, "tokenizer-revision", True)
        tok, gguf = [call.args[0] for call in run.call_args_list]
        self.assertIn("tokenizer-revision", tok)
        self.assertEqual(tok[3:6], ["packed-int4/" + f for f in metal.TOKENIZER])
        self.assertEqual(gguf[2:], [metal.REPO, metal.TARGET, metal.DRAFT, "--revision",
                                    metal.REVISION, "--local-dir", str(self.target.parent), "--dry-run"])
        self.assertIn("--dry-run", tok)

    def test_context_and_weights(self):
        for capacity in (65536, 524288, 1048576):
            self.args.capacity = capacity
            cmd = metal.command(self.args)
            for flag, value in (("--ctx", capacity), ("--model", self.target), ("--draft", self.draft),
                                ("--parallel", 1), ("--prefill-chunk", 256), ("--kv", "auto")):
                self.assertEqual(cmd[cmd.index(flag) + 1], str(value))
            self.assertIn("--serve-stdio", cmd)
        self.draft.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            metal.command(self.args)
        self.args.no_draft = True
        self.args.kv_type = "int8"
        cmd = metal.command(self.args)
        self.assertNotIn("--draft", cmd)
        self.assertIn("q8_0", cmd)

    def test_incompatible_flags(self):
        for name, value in (("serial_sampling", True), ("host_embed", True), ("cvec_scale", 0.0),
                            ("gpus", 2), ("kv_type", "q4"), ("seed", 2**53)):
            args = SimpleNamespace(**{**vars(self.args), name: value})
            with self.subTest(name), self.assertRaises(ValueError):
                metal.command(args)

    def test_sampling_validation(self):
        opts = dict(temperature=0, seed=0, min_p=0.1, top_k=0, top_p=1.0, reuse=False)
        params = opts.copy()
        metal.prepare(params)
        self.assertEqual(params, opts)
        for key, bad in (("temperature", False), ("temperature", float("nan")), ("top_k", 1.5),
                         ("top_p", 0), ("min_p", -0.5), ("reuse", 1), ("seed", -1)):
            with self.subTest(key), self.assertRaises(ValueError):
                metal.prepare({**opts, key: bad})

    @patch.object(server, "metal", metal)
    @patch.object(server, "ChatFormat")
    @patch.object(server.subprocess, "Popen")
    def test_stdio(self, popen, fmt):
        proc = popen.return_value
        proc.poll.return_value = None
        proc.stdout = io.StringIO('{"ready":true,"capacity":65536}\n'
                                  '{"ids":[7],"n":3,"cached_tokens":1,"pp_s":0.5}\n')
        fmt.return_value.encode.return_value = [1, 2, 3]
        fmt.return_value.tok.decode.return_value = "<|message|>703<|eot|>"
        runner = server.Runner(self.args)
        try:
            reply = runner.complete({})
            params = json.loads(proc.stdin.write.call_args.args[0])
            self.assertEqual([params[k] for k in ("temperature", "top_p", "top_k")], [1.0, 0.95, 64])
            self.assertTrue(0 < params["seed"] < 2**53)
            self.assertTrue(params["reuse"])
            self.assertEqual(params["max_tokens"], 65536 - 3 - 16)
            self.assertEqual(reply["choices"][0]["message"]["content"], "703")
            self.assertEqual(reply["timings"]["mode"], "metal")
            self.assertTrue(reply["timings"]["dflash_enabled"])
            self.assertEqual(reply["timings"]["prefill_tok_s"], 4)
            fmt.return_value.encode.side_effect = lambda *a, images, **kw: images.append("image")
            with self.assertRaisesRegex(ValueError, "text only"):
                runner.complete({})
        finally:
            runner.close()
        proc.stdin.write.assert_called_once()
        proc.stdin.close.assert_called_once()

    def test_cuda_experiments_are_opt_in(self):
        for flag in ("--fast-prefill", "--draft-tree", "--adaptive-prefill", "--fast-tree-attention"):
            self.assertNotIn(flag, server.Runner.cuda_command(self.args))
        self.args.fast_prefill = self.args.draft_tree = True
        self.args.adaptive_prefill = self.args.fast_tree_attention = True
        cmd = server.Runner.cuda_command(self.args)
        self.assertIn("--draft-tree", cmd)
        self.assertIn("--adaptive-prefill", cmd)
        self.assertIn("--fast-tree-attention", cmd)
        self.assertIn("--fast-prefill", cmd)

    def test_cuda_forwards_zero_pair_scale(self):
        self.args.draft_pair_scale = 0.0
        cmd = server.Runner.cuda_command(self.args)
        self.assertEqual(cmd[cmd.index("--draft-pair-scale") + 1], "0.0")

    @patch.object(server, "metal", None)
    @patch.object(server, "ChatFormat")
    @patch.object(server.subprocess, "Popen")
    def test_cuda_keeps_its_own_launch_flags_and_protocol(self, popen, fmt):
        self.args.gguf, self.args.draft_gguf = self.target, self.draft
        self.args.kv_type = "int8"
        proc = popen.return_value
        proc.poll.return_value = None
        proc.stdout = io.StringIO('{"ready":true}\n'
                                  '{"ids":[7],"n":1,"cached_tokens":0,"pp_s":0.1,"mode":"graph"}\n')
        fmt.return_value.encode.return_value = [1]
        fmt.return_value.tok.decode.return_value = "<|message|>703<|eot|>"
        runner = server.Runner(self.args)
        try:
            self.assertEqual(popen.call_args.args[0], [
                str(self.exe.resolve()), str(self.root), "--serve-stdio", "--gpus", "1",
                "--capacity", "65536", "--gguf", str(self.target), "--draft-gguf", str(self.draft),
                "--kv-type", "int8"])
            reply = runner.complete({})
            self.assertEqual(reply["timings"]["mode"], "graph")
            self.assertEqual(json.loads(proc.stdin.write.call_args.args[0]), dict(
                ids=[1], max_tokens=65519, stream=False, feedback=False, reuse=True))
        finally:
            runner.close()
        proc.stdin.write.assert_called_with("QUIT\n")

    @patch.object(server, "metal", metal)
    @patch.object(server, "ChatFormat")
    @patch.object(server.subprocess, "Popen")
    def test_capacity_mismatch(self, popen, fmt):
        popen.return_value.stdout = io.StringIO('{"ready":true,"capacity":4096}\n')
        with self.assertRaisesRegex(RuntimeError, "context size"):
            server.Runner(self.args)
        popen.return_value.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
