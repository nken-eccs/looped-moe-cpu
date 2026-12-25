"""Fetch the pinned checkpoints, compile for this CPU, then start one local session."""

import argparse
import errno
import os
import platform
import re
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
X86 = {"avx2", "fma", "f16c", "sse4_2"}
BACKENDS = {
    "avx512": X86 | {"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni", "avx512_vbmi2"},
    "avx2-vnni": X86 | {"avx_vnni"},
    "avx512vl": X86 | {"avx512f", "avx512vl", "avx512_vnni"},
    "avx2": X86,
    "neon": {"asimd", "asimddp"},
}


def sysctl(key, fallback):
    try:
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", key], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return fallback


def select_backend(machine, flags, requested):
    arm = machine in ("aarch64", "arm64")
    if not arm and machine not in ("x86_64", "amd64"):
        raise SystemExit(f"Unsupported CPU architecture: {machine}")
    for backend, required in BACKENDS.items():
        if (backend == "neon") != arm or requested not in ("auto", backend):
            continue
        if flags >= required:
            return backend
    target = requested if requested != "auto" else ("neon" if arm else "avx2")
    missing = ", ".join(sorted(BACKENDS[target] - flags))
    raise SystemExit(f"Unsupported CPU for {target}. Missing {missing}.")


def linux_defaults():
    # Count physical cores visible to this process. Leave enough memory for
    # file-backed GGUF pages, the packed projections, and the operating system.
    affinity = os.sched_getaffinity(0)
    workers = len(affinity)
    try:
        workers = len(
            {
                Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text().strip()
                for i in affinity
            }
        )
    except OSError:
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            workers = min(workers, int(quota) // int(period))
    except (ValueError, OSError, ZeroDivisionError):
        pass
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        memory = min(memory, int(Path("/sys/fs/cgroup/memory.max").read_text()))
    except (ValueError, OSError):
        pass
    slots = 35 if memory >= 15 << 30 else 12 if memory >= 12 << 30 else 0
    return max(1, min(workers, 8)), slots


def available_mac_bytes():
    # vm_stat includes file-backed pages that can be reclaimed. Avoid
    # reserving the full decoded cache when other apps already use the RAM.
    try:
        stats = subprocess.check_output(
            ["/usr/bin/vm_stat"],
            text=True,
            stderr=subprocess.DEVNULL,
            env={"LC_ALL": "C"},
            timeout=2,
        )
        size = int(re.search(r"page size of (\d+) bytes", stats)[1])
        pages = sum(
            int(re.search(rf"Pages {key}:\s+(\d+)", stats)[1]) for key in ("free", "inactive", "speculative")
        )
        return size * pages
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired):
        return None


def mac_slots(gib, available):
    if gib < 16:
        return 0
    # 182.25 MiB per slot. Reserve space for the GGUF pages, the
    # repacked projections, the context, macOS and other applications.
    slots = 128 if gib >= 48 else 88 if gib >= 32 else 52 if gib >= 24 else 20
    if available is None:
        # Keep the previous conservative limits on unusual vm_stat output.
        return 35 if gib >= 24 else 16
    slot_bytes = 24 * 2304 * (2304 + 1152)
    return min(slots, max(0, available - (8 << 30)) // slot_bytes)


def mac_helpers(threads, explicit_threads):
    # Keep the barrier-heavy parts on the primary cluster. Only expert row
    # work may borrow cores from the second cluster, after a local trial.
    if sys.platform != "darwin" or explicit_threads is not None:
        return 0
    try:
        extra = int(sysctl("hw.perflevel1.physicalcpu", "0"))
        total = int(sysctl("hw.physicalcpu", "0"))
    except ValueError:
        return 0
    return max(0, min(extra, total - threads, 16 - threads, 6))


def check_host(requested):
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        if machine != "arm64":
            raise SystemExit("macOS requires Apple Silicon. Run the arm64 version of uv outside Rosetta.")
        backend = select_backend(machine, BACKENDS["neon"], requested)
        host = platform.mac_ver()[0] + " " + sysctl("machdep.cpu.brand_string", "Apple Silicon")
        cores = int(sysctl("hw.perflevel0.physicalcpu", "4"))
        gib = int(sysctl("hw.memsize", "0")) >> 30
        slots = mac_slots(gib, available_mac_bytes())
        return backend, host, max(1, min(cores, 16)), slots
    if sys.platform != "linux":
        raise SystemExit("Use macOS on Apple Silicon or Linux on x86-64 or ARM64.")
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    rows = {
        k.strip().lower(): v.strip()
        for k, v in (line.split(":", 1) for line in cpu.splitlines() if ":" in line)
    }
    flags = set(rows.get("flags", rows.get("features", "")).split())
    backend = select_backend(machine, flags, requested)
    libc, version = platform.libc_ver()
    if backend != "neon" and (libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 35)):
        raise SystemExit("glibc >= 2.35 is required for the x86 vector math kernels.")
    host = rows.get("model name", machine) + " " + " ".join(sorted(flags)) + " " + libc + version
    return backend, host, *linux_defaults()


@contextmanager
def setup_lock(cache):
    import fcntl

    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (cache / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def build_engine(cache, backend, host, verify):
    source = ROOT / "native"
    darwin = sys.platform == "darwin"
    suffix = ".dylib" if darwin else ".so"
    digest = sha256(repr((sys.platform, backend, host, verify)).encode())
    for f in sorted(source.iterdir()):
        if f.is_file():
            digest.update(f.name.encode())
            digest.update(f.read_bytes())
    lib = cache / ("engine-" + digest.hexdigest()[:24] + suffix)
    if lib.is_file():
        return lib

    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    cc, cxx = ("clang", "clang++") if darwin else ("gcc", "g++")
    tools = "Xcode Command Line Tools" if darwin else "GCC/G++ 12+"
    for tool in (cc, cxx, "cmake", "ninja"):
        if not shutil.which(tool, path=env["PATH"]):
            raise SystemExit(f"Missing {tool}. Install {tools} and use uvx or run.sh.")
    env["CC"], env["CXX"] = cc, cxx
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
                "-DLOOPED_BACKEND=" + backend,
                "-DLOOPED_VERIFY=" + ("ON" if verify else "OFF"),
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            ["cmake", "--build", work, "--target", "engine", "-j", "2"],
            check=True,
            env=env,
        )
        os.replace(Path(work) / ("engine" + suffix), lib)
    return lib


def fingerprint(path):
    stat = path.stat()
    return "-".join(
        str(x)
        for x in (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_ctime_ns,
            stat.st_mtime_ns,
        )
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
    print(
        f"Powered by Neutrino, Fermion Research\nFermion Community License 1.1 — {LICENSE}",
        flush=True,
    )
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
    cli.add_argument(
        "--backend",
        choices=["auto", *BACKENDS],
        default="auto",
        help="CPU kernel selection",
    )
    cli.add_argument("--threads", type=integer(1, 16), help="override the automatic worker count")
    cli.add_argument(
        "--slots",
        type=integer(0, 128 if sys.platform == "darwin" else 40),
        help="decoded expert cache budget, use 0 on low-memory machines",
    )
    cli.add_argument("--no-draft", action="store_true", help="disable speculative decoding")
    cli.add_argument("--model-dir", type=Path, help="use an existing local copy of the model repo")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--benchmark",
        nargs="?",
        const="chat",
        choices=("chat", "count"),
        help="time three chat prompts or a 256-token counting task after warm-up",
    )
    cli.add_argument("--repeat", type=integer(1, 20), help="number of measured benchmark passes (1 to 20)")
    mode.add_argument("--prompt", help="answer a single question on stdout and exit")
    mode.add_argument("--build-only", action="store_true", help="compile without fetching weights")
    mode.add_argument("--build-verifier", action="store_true", help="build the offline test library")
    cli.add_argument(
        "--max-tokens",
        type=integer(1, 512),
        default=128,
        help="output limit for --prompt",
    )
    args = cli.parse_args()
    if args.repeat is not None and not args.benchmark:
        cli.error("--repeat requires --benchmark")
    backend, host, threads, slots = check_host(args.backend)
    threads = args.threads or threads
    slots = args.slots if args.slots is not None else slots
    helpers = mac_helpers(threads, args.threads)
    details = f" | Trial expert workers: {helpers}" if helpers else ""
    print(
        f"CPU backend: {backend} | Threads: {threads} | Cache slots: {slots}{details}",
        file=sys.stderr,
    )
    cache = CACHE.expanduser().resolve()
    os.environ.update(
        N2_THREADS=str(threads),
        N2_HELPERS=str(helpers),
        N2_SLOTS=str(slots),
        N2_DRAFT="0" if args.no_draft else "4",
    )
    with setup_lock(cache):
        lib = build_engine(cache, backend, host, args.build_verifier)
        if args.build_only or args.build_verifier:
            print(lib)
            return
        models = get_models(cache, args.model_dir)
    if args.benchmark:
        from .benchmark import run
        from .model import Chat

        if sys.platform == "darwin":
            print(f"Mac: {host} | {int(sysctl('hw.memsize', '0')) >> 30} GiB")
        run(Chat(lib, models), backend, args.repeat or 1, args.benchmark)
        return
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
        if err.errno == errno.EADDRINUSE:
            raise SystemExit(f"Port {args.port} is busy. Use --port to select another.")
        raise


if __name__ == "__main__":
    main()
