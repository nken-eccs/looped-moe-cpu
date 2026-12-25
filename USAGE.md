# Usage

[Quick start](README.md) · [Model files](https://huggingface.co/nken1007/looped-moe-cpu-gguf) · [Validation](VALIDATION.md)

## Requirements

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Use the same [startup command](README.md) on every supported CPU. The first launch builds a local library. Subsequent runs reuse the build and model files.

| Platform | Requirements | Default workers |
| --- | --- | --- |
| macOS | Apple Silicon, native arm64 terminal, Xcode Command Line Tools (`xcode-select --install`) | Performance cores, up to 16 |
| Linux x86-64 | AVX2, FMA, F16C, SSE4.2, glibc 2.35+, GCC/G++ 12+ with OpenMP | Available physical cores, up to 8 |
| Linux ARM64 | ARMv8.2-A with NEON and integer dot products (`asimddp`), GCC/G++ 12+ | Available physical cores, up to 8 |

The launcher selects NEON on ARM. On x86 it uses AVX-512 with VNNI and VBMI2 when available, then 256-bit VNNI, then AVX2. The selected backend, threads and expert cache budget appear at startup. The CPU kernels use the same model and tokenizer on all platforms. No GPU or Metal setup is required.

A decoded expert cache slot uses up to 182.25 MiB across the model. On macOS the cache starts at 16 slots for 16 GiB of RAM and grows to 35 slots at 24 GiB. On Linux it starts at 12 slots for 12 GiB of RAM and grows to 35 slots at 15 GiB. Below those thresholds the cache is off. The Linux launcher checks the cgroup v2 CPU and memory limits. Reduce `--slots` if the system starts swapping.

## Local chat

The [startup command](README.md) checks CPU support, builds the engine and verifies downloads against the packaged [SHA-256 hashes](looped_moe_cpu/SHA256SUMS). No account is required. The cache defaults to `~/.cache/looped-moe-cpu` and respects `XDG_CACHE_HOME`.

Open [http://127.0.0.1:3000/](http://127.0.0.1:3000/) on the same machine. The server listens on loopback without authentication. Press Ctrl+C to stop it.

For a single answer, append `--prompt` to the startup command.

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.2.0 looped-moe-cpu --prompt 'What is a neutrino?'
```

## Options

| Flag | Effect |
| --- | --- |
| `--prompt 'What is a neutrino?'` | Print one answer and exit |
| `--max-tokens 64` | Limit the terminal answer, default 128 and maximum 512 |
| `--port 8080` | Change the local port from 3000 |
| `--backend avx2` | Override automatic selection with `avx2`, `avx2-vnni`, `avx512vl`, `avx512` or `neon` |
| `--threads 4` | Override the worker count, from 1 to 16 |
| `--slots 0` | Disable the decoded expert cache to save RAM |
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
git clone --depth 1 --branch v0.2.0 https://github.com/nken-eccs/looped-moe-cpu.git && ./looped-moe-cpu/run.sh
```

## Engine and model

This unofficial C++17 engine uses ggml for GGUF loading and selected CPU kernels. The 26.4B-parameter model visits the first six layers once, the middle twelve three times and the last six once. Each of the 48 visits has its own state. Each token uses eight of 128 experts per visit.

The engine reads packed Trellis experts and uses Q8_0 for major dense projections. The main model checks draft tokens against its greedy predictions. Only the linked checkpoints are supported. Generated answers can be inaccurate.

The [MIT license](LICENSE) covers the engine. Preserve the [third-party notices](THIRD_PARTY.md) when redistributing. The [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) covers the model, draft head and tokenizer. Commercial use may require registration or a separate license.

Powered by Neutrino, Fermion Research
