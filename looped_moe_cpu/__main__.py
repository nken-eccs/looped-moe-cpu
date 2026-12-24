"""Fetch the pinned checkpoints, compile for this CPU, then start one local session."""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "nken1007/looped-moe-cpu-gguf"
REV = "60ea92be5326da0be6129c25b06f08b45128a06e"
CACHE = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "looped-moe-cpu"
LICENSE = "https://huggingface.co/" + REPO + "/blob/main/LICENSE"
FEATURES = {
    "avx2",
    "avx512f",
    "avx512dq",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_vbmi2",
    "fma",
    "f16c",
}


def check_host():
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "amd64"):
        raise SystemExit("This release requires x86-64 Linux.")
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    rows = dict(
        (k.strip(), v.strip()) for k, v in (line.split(":", 1) for line in cpu.splitlines() if ":" in line)
    )
    flags = set(rows.get("flags", "").split())
    missing = sorted(FEATURES - flags)
    if missing:
        raise SystemExit("Unsupported CPU. Missing " + ", ".join(missing))
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 35):
        raise SystemExit("glibc >= 2.35 is required for the vector math kernels.")
    return rows.get("model name", "x86_64") + " " + " ".join(sorted(flags)) + " " + version


@contextmanager
def setup_lock(cache):
    import fcntl

    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (cache / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def build_engine(cache, host, verify):
    source = ROOT / "native"
    digest = sha256((host + str(verify)).encode())
    for f in sorted(source.iterdir()):
        if f.is_file():
            digest.update(f.name.encode())
            digest.update(f.read_bytes())
    lib = cache / ("engine-" + digest.hexdigest()[:24] + ".so")
    if lib.is_file():
        return lib

    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    for tool in ("gcc", "g++", "cmake", "ninja"):
        if not shutil.which(tool, path=env["PATH"]):
            raise SystemExit(f"Missing {tool}. Install GCC/G++ 12+ and use uvx or run.sh.")
    env["CC"], env["CXX"] = "gcc", "g++"
    print("Building the native CPU engine. This step is cached.", flush=True)
    with tempfile.TemporaryDirectory(prefix="compile-", dir=cache) as work:
        subprocess.run(
            [
                "cmake",
                "-S",
                source,
                "-B",
                work,
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLOOPED_VERIFY=" + ("ON" if verify else "OFF"),
            ],
            check=True,
            env=env,
        )
        subprocess.run(["cmake", "--build", work, "--target", "engine", "-j", "2"], check=True, env=env)
        os.replace(Path(work) / "engine.so", lib)
    return lib


def fingerprint(path):
    stat = path.stat()
    return "-".join(
        str(x) for x in (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns)
    )


def verify_file(path, expected, cache):
    stamp = cache / (expected + ".checked")
    before = fingerprint(path)
    if stamp.exists() and stamp.read_text() == before:
        return
    print("Checking", path.name, flush=True)
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected or before != fingerprint(path):
        raise SystemExit(f"Checksum mismatch for {path}. Move it aside before retrying.")
    stamp.write_text(before)


def get_models(cache, local=None):
    folder = local if local else cache / "models" / REV
    print(f"Powered by Neutrino, Fermion Research\nFermion Community License 1.1 — {LICENSE}", flush=True)
    # Read the license and provenance before the weights. All hashes are
    # packaged with the engine, independently of the model download.
    expected = {line.split()[1]: line.split()[0] for line in (ROOT / "SHA256SUMS").read_text().splitlines()}
    for name in sorted(expected, key=lambda f: (f.endswith(".gguf"), f)):
        path = folder / name
        if not path.is_file():
            if local:
                raise SystemExit(f"Missing model file: {path}")
            from huggingface_hub import hf_hub_download

            print(f"Downloading {name} from {REPO}", flush=True)
            hf_hub_download(REPO, name, revision=REV, token=False, local_dir=folder)
        verify_file(path, expected[name], cache)
    return folder


def integer(lo, hi):
    def parse(value):
        n = int(value)
        if not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"Expected a number in [{lo}, {hi}].")
        return n

    return parse


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=integer(1, 65535), default=3000)
    cli.add_argument("--threads", type=integer(1, 16), default=4)
    cli.add_argument(
        "--slots",
        type=integer(0, 40),
        default=35,
        help="decoded expert cache budget, use 0 on low-memory machines",
    )
    cli.add_argument("--no-draft", action="store_true", help="disable speculative decoding")
    cli.add_argument("--model-dir", type=Path, help="use an existing local copy of the model repo")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prompt", help="answer a single question on stdout and exit")
    mode.add_argument("--build-only", action="store_true", help="compile without fetching weights")
    mode.add_argument("--build-verifier", action="store_true", help="build the offline test library")
    cli.add_argument("--max-tokens", type=integer(1, 512), default=128, help="output limit for --prompt")
    args = cli.parse_args()
    host = check_host()
    cache = CACHE.expanduser().resolve()
    os.environ.update(
        N2_THREADS=str(args.threads), N2_SLOTS=str(args.slots), N2_DRAFT="0" if args.no_draft else "4"
    )
    with setup_lock(cache):
        lib = build_engine(cache, host, args.build_verifier)
        if args.build_only or args.build_verifier:
            print(lib)
            return
        models = get_models(cache, args.model_dir)
    if args.prompt is not None:
        from threading import Event

        from .model import Chat

        if not args.prompt.strip():
            cli.error("--prompt needs non-empty text")
        chat = Chat(lib, models)
        ids = chat.encode([{"role": "user", "content": args.prompt}])
        for part in chat.stream(ids, args.max_tokens, Event()):
            if part:
                print(part, end="", flush=True)
        print()
        return
    from .serve import serve

    try:
        serve(lib, models, args.port)
    except OSError as err:
        if err.errno == 98:
            raise SystemExit(f"Port {args.port} is busy. Use --port to select another.")
        raise


if __name__ == "__main__":
    main()
