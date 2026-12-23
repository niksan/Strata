"""Experimental Apple Silicon backend for the standalone Muse text frontend."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import platform
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


# Pinned by Strata v0.2.40's strata-feed.json, shape_engines / glimmer / macos-arm64.
VERSION = "0.1.91"
URL = ("https://github.com/Niko1221/Strata/releases/download/v0.2.39/"
       f"strata-glimmer-{VERSION}-macos-arm64-metal.tar.gz")
SHA256 = "a8a6ec3dc3a547da441f641be5aee2e513c7bb498fea6afdff0af2bc8779d1d4"
ENGINE = Path(__file__).resolve().parent / "build" / f"metal-{VERSION}" / "strata-glimmer"
REPO = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
REVISION = "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1"
TARGET = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
DRAFT = "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
PREFILL = 256


def check_platform():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("Muse Metal needs Apple Silicon and native arm64 Python (no Intel or Rosetta)")
    if int(platform.mac_ver()[0].split(".")[0] or 0) < 15:
        raise ValueError("Muse Metal requires macOS 15 or later")
    if sys.version_info < (3, 10):
        raise ValueError("Muse Metal requires Python 3.10 or later")


def install(engine=ENGINE):
    # Read a bounded archive into memory, authenticate it before extracting or executing anything.
    print(f"Downloading Strata Glimmer {VERSION} for Apple Silicon", flush=True)
    with urlopen(URL, timeout=90) as response:
        payload = response.read(2 << 20)
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Metal component SHA-256 mismatch. No files installed.")
    engine.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=engine.parent) as tmp:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive:
                path = Path(member.name)
                if not member.isfile() or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unexpected Metal archive entry: {member.name}")
                dest = Path(tmp) / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        exe = Path(tmp) / engine.name
        exe.chmod(0o755)
        # Smoke-test the actual executable before replacing any installed copy.
        subprocess.run([str(exe), "--version"], check=True)
        for src in Path(tmp).rglob("*"):
            if src.is_file() and src != exe:
                dst = engine.parent / src.relative_to(tmp)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
        os.replace(exe, engine)
    print(f"Experimental Metal runner installed at {engine}")


def download(root, tokenizer_revision, dry_run):
    # The GGUF's exported tokenizer.json is not the Hugging Face format used by ChatFormat.
    hf = str(Path(sys.executable).parent / "hf")
    for repo, rev, folder, files in (
        ("alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata", tokenizer_revision,
         root, [f"packed-int4/{name}" for name in TOKENIZER]),
        (REPO, REVISION, root / "gsq-rco-gguf", [TARGET, DRAFT]),
    ):
        subprocess.run([hf, "download", repo, *files, "--revision", rev, "--local-dir", str(folder)]
                       + (["--dry-run"] if dry_run else []), check=True)


def command(args):
    """Translate the fork's flags to the Metal engine's JSON stdio protocol."""
    unsupported = ["--" + name.replace("_", "-") for name in (
        "host_embed", "gpu_embed", "serial_sampling", "vram_budget", "cvec", "cvec_scale", "cvec_layers"
    ) if getattr(args, name, None) is not None and getattr(args, name) is not False]
    if args.gpus != 1:
        unsupported.append("--gpus other than 1")
    if args.kv_type == "q4":
        unsupported.append("--kv-type q4")
    if unsupported:
        raise ValueError("Unsupported with Metal: " + ", ".join(unsupported))
    if args.seed is not None:
        check_seed(args.seed)
    if args.no_draft and args.draft_gguf:
        raise ValueError("Use either --draft-gguf or --no-draft")
    if not 512 <= args.capacity <= 1048576:
        raise ValueError("Metal capacity must be between 512 and 1048576")
    folder = args.model_dir / "gsq-rco-gguf"
    target = args.gguf or folder / TARGET
    draft = args.draft_gguf or folder / DRAFT
    if not args.runner.is_file():
        raise ValueError("Missing Metal engine. Run ./muse.sh setup first")
    for path in [target] + ([] if args.no_draft else [draft]):
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run ./muse.sh download or specify your GGUF paths")
    cmd = [str(args.runner.resolve()), "--serve-stdio", "--model", str(target),
           "--ctx", str(args.capacity), "--parallel", "1", "--prefill-chunk", str(PREFILL),
           "--kv", "q8_0" if args.kv_type == "int8" else "auto", "--suffix", "0"]
    if not args.no_draft:
        cmd.extend(["--draft", str(draft)])
    return cmd


def check_seed(seed):
    # The native JSON reader parses numbers through double before converting to uint64_t.
    if type(seed) is not int or not 0 <= seed < (1 << 53):
        raise ValueError("Metal requires a seed between 0 and 9007199254740991")


def prepare(params):
    # This engine's stdio defaults are greedy and a fixed RNG seed. Match the fork.
    for key, default in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 64), ("min_p", 0.0)):
        params.setdefault(key, default)
    for key in ("temperature", "top_p", "min_p"):
        if type(params[key]) not in (float, int) or not 0 <= params[key] <= (2 if key == "temperature" else 1):
            raise ValueError(f"Invalid {key} for Metal")
    if params["top_p"] == 0:
        raise ValueError("top_p must be positive")
    if type(params["top_k"]) is not int or not 0 <= params["top_k"] <= 202048:
        raise ValueError("Invalid top_k for Metal")
    if type(params["reuse"]) is not bool:
        raise ValueError("prefix_cache must be boolean")
    if "seed" not in params:
        params["seed"] = secrets.randbelow((1 << 53) - 1) + 1
    check_seed(params["seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("preflight")
    sub.add_parser("setup")
    dl = sub.add_parser("download")
    dl.add_argument("root", type=Path)
    dl.add_argument("tokenizer_revision")
    dl.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    check_platform()
    if args.action == "setup":
        install()
    elif args.action == "download":
        download(args.root, args.tokenizer_revision, args.dry_run)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Muse Metal: {exc}")
