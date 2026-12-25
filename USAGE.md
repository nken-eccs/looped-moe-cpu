# Usage

[Quick start](README.md) · [Model files](https://huggingface.co/nken1007/looped-moe-cpu-gguf) · [Validation](VALIDATION.md)

## Requirements

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Use the same [startup command](README.md) on every supported CPU. The first launch builds a local library. Subsequent runs reuse the build and model files.

| Platform | Requirements | Default workers |
| --- | --- | --- |
| macOS | Apple Silicon (including M5), native arm64 terminal, Xcode Command Line Tools (`xcode-select --install`) | Primary cores and up to 6 optional expert workers, 16 total at most |
| Linux x86-64 | AVX2, FMA, F16C, SSE4.2, glibc 2.35+, GCC/G++ 12+ with OpenMP | Available physical cores, up to 8 |
| Linux ARM64 | ARMv8.2-A with NEON and integer dot products (`asimddp`), GCC/G++ 12+ | Available physical cores, up to 8 |

The launcher selects NEON on ARM. On Apple Silicon, it chooses the newest scheduling target the installed compiler supports up to the detected chip generation. On x86 it uses AVX-512 with VNNI and VBMI2 when available, then 256-bit VNNI, then AVX2. The selected backend, threads and expert cache budget appear at startup. The CPU kernels use the same model and tokenizer on all platforms. No GPU or Metal setup is required.

Each expert cache slot needs up to 182.25 MiB. The launcher disables this cache below 16 GiB on Mac or 12 GiB on Linux. Linux starts at 12 slots and allows 35 from 15 GiB. It checks the cgroup v2 CPU and memory limits.

### Apple Silicon

With automatic threading, the primary cores run the full model. On a Mac with a second CPU cluster, up to six extra workers can handle expert rows. macOS controls scheduling. The first eligible prompt and generation batches take a little longer to calibrate. The engine enables extra workers separately for prompts and two levels of expert cache reuse. Each requires bitwise agreement and more than 10% lower median time on the same projection. Idle helpers sleep. Set `--threads` to use a fixed team without these trials.

On a supported chip such as M5, the launcher can build an extra CPU kernel using Arm Scalable Matrix Extension (SME). It checks the compiler, runtime and streaming width before use. For each prompt size range starting at 16, 32, 64 and 128 tokens, the engine compares a sample of real Q8 projections on all workers. It selects SME only when results match NEON bit for bit and the median tile time drops by more than 10%. Single-token generation and short batches use NEON. All paths use the same model files.

| Installed RAM | Maximum automatic slots |
| --- | ---: |
| 16 GiB | 20 |
| 24 GiB | 52 |
| 32 GiB | 88 |
| 48 GiB or more | 128 |

At launch, the cache budget leaves 8 GiB of estimated available memory for the model and other work. If macOS memory statistics are unavailable the limits drop to 16 or 35 slots. Manual `--slots` overrides the budget. Reduce it if the system starts swapping. With zero slots, ARM64 reads the vocabulary projection directly from the GGUF during normal chat, saving about 495 MiB of private memory. It keeps the v0.3.0 Trellis bit reader and Q8 row traversal in this mode.

### Benchmark your CPU

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.4.0 looped-moe-cpu --benchmark --repeat 3
```

Close other instances first. This runs three English questions with a 24-token limit, then measures three passes. Omit `--repeat 3` for one measured pass. Each row shows time to first text and subsequent generation speed. The pooled rate divides all measured tokens by total generation time. It excludes the first text chunk, startup, downloads and HTTP overhead.

On Mac, the report lists the chip, memory, prompt kernel and any expert worker trials. `shared` means the extra workers were selected for that workload. `primary` uses the main team. `untested` means the workload has not occurred yet.

For a separate long decode test use `--benchmark count`. It warms up on 24 tokens, then counts upward with a 256-token limit (the model can stop early), timing from the first token until the stream ends. This uses the counting prompt from the public [Fermion CLI](https://pypi.org/project/fermion-research/0.3.33/). The published 17.3 tok/s CPU result has no matching public protocol. See [validation](VALIDATION.md#apple-silicon-in-v040).

## Local chat

The [startup command](README.md) checks CPU support, builds the engine and verifies downloads against the packaged [SHA-256 hashes](looped_moe_cpu/SHA256SUMS). No account is required. The cache defaults to `~/.cache/looped-moe-cpu` and respects `XDG_CACHE_HOME`.

Open [http://127.0.0.1:3000/](http://127.0.0.1:3000/) on the same machine. The server listens on loopback without authentication. Press Ctrl+C to stop it.

For a single answer, append `--prompt` to the startup command.

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.4.0 looped-moe-cpu --prompt 'What is a neutrino?'
```

## Options

| Flag | Effect |
| --- | --- |
| `--prompt 'What is a neutrino?'` | Print one answer and exit |
| `--max-tokens 64` | Limit the terminal answer, default 128 and maximum 512 |
| `--benchmark` | Measure short chat requests and exit |
| `--benchmark count` | Measure a single-stream counting workload |
| `--repeat 3` | Repeat the selected benchmark after warm-up, from 1 to 20 passes |
| `--port 8080` | Change the local port from 3000 |
| `--backend avx2` | Override automatic selection with `avx2`, `avx2-vnni`, `avx512vl`, `avx512` or `neon` |
| `--threads 4` | Override the worker count, from 1 to 16 |
| `--slots 0` | Disable the decoded expert cache to save RAM. Manual range 0–128 on Mac and 0–40 on Linux |
| `--no-draft` | Disable speculative decoding. Both files are still downloaded |
| `--model-dir /path/to/files` | Verify and use a local copy of all files in the manifest |
| `--build-only` | Compile the engine without downloading the model |

## HTTP API

```sh
curl -sS http://127.0.0.1:3000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"What is a neutrino?"}],"max_tokens":32}'
```

Add `"stream":true` to the request body for streaming. Use `GET /health` to check availability and `GET /v1/models` to list the model.

The server handles one request at a time. The 4,096-token context includes system messages and the reply. Each reply is limited to 512 tokens. The runner accepts text only, with thinking disabled.

## Run from a checkout

With Python 3.10+, venv and pip, you can also run from source. The script uses uv when available and otherwise installs into a local virtual environment.

```sh
git clone --depth 1 --branch v0.4.0 https://github.com/nken-eccs/looped-moe-cpu.git && ./looped-moe-cpu/run.sh
```

## Engine and model

This unofficial C++17 engine uses ggml for GGUF loading and selected CPU kernels. The 26.4B-parameter model visits the first six layers once, the middle twelve three times and the last six once. Each of the 48 visits has its own state. Each token uses eight of 128 experts per visit.

The engine reads packed Trellis experts and uses Q8_0 for major dense projections. The main model checks draft tokens against its greedy predictions. Only the linked checkpoints are supported. Generated answers can be inaccurate.

The [MIT license](LICENSE) covers the engine. Preserve the [third-party notices](THIRD_PARTY.md) when redistributing. The [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) covers the model, draft head and tokenizer. Commercial use may require registration or a separate license.

Powered by Neutrino, Fermion Research
