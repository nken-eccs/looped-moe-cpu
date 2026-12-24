# Usage

[Quick start](README.md) · [Model files](https://huggingface.co/nken1007/looped-moe-cpu-gguf) · [Validation](VALIDATION.md)

## Local chat

The [startup command](README.md) checks CPU support, builds the engine and verifies downloads against the packaged [SHA-256 hashes](looped_moe_cpu/SHA256SUMS). No account is required. The cache defaults to `~/.cache/looped-moe-cpu` and respects `XDG_CACHE_HOME`.

Open [http://127.0.0.1:3000/](http://127.0.0.1:3000/) on the same machine. The server listens on loopback without authentication. Press Ctrl+C to stop it.

For a single answer, append `--prompt` to the startup command.

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.1.1 looped-moe-cpu --prompt 'What is a neutrino?'
```

## Options

| Flag | Effect |
| --- | --- |
| `--prompt 'What is a neutrino?'` | Print one answer and exit |
| `--max-tokens 64` | Limit the terminal answer, default 128 and maximum 512 |
| `--port 8080` | Change the local port from 3000 |
| `--threads 4` | Set the worker count, default 4 |
| `--slots 0` | Disable the decoded expert cache to save RAM, default 35 slots |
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
git clone --depth 1 --branch v0.1.1 https://github.com/nken-eccs/looped-moe-cpu.git && ./looped-moe-cpu/run.sh
```

## Engine and model

This unofficial C++17 engine uses ggml for GGUF loading and selected CPU kernels. The 26.4B-parameter model visits the first six layers once, the middle twelve three times and the last six once. Each of the 48 visits has its own state. Each token uses eight of 128 experts per visit.

The engine reads packed Trellis experts and uses Q8_0 for major dense projections. The main model checks draft tokens against its greedy predictions. Only the linked checkpoints are supported. Generated answers can be inaccurate.

The [MIT license](LICENSE) covers the engine. Preserve the [third-party notices](THIRD_PARTY.md) when redistributing. The [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) covers the model, draft head and tokenizer. Commercial use may require registration or a separate license.

Powered by Neutrino, Fermion Research
