# Looped MoE CPU

[日本語](README.md) · [Model files](https://huggingface.co/nken1007/looped-moe-cpu-gguf) · [Validation](VALIDATION.md)

**Powered by Neutrino, Fermion Research**

An unofficial CPU-only engine for Neutrino-2 from Fermion Research. Run a local chat UI, answer a question in the terminal or use a small HTTP API. A dedicated C++17 loop handles the 48 layer visits, packed Trellis experts and speculative decoding. It uses ggml for GGUF loading and selected CPU kernels.

## Start a chat

Use x86-64 Linux with glibc 2.35+, GCC and G++ 12+, Git and [uv](https://docs.astral.sh/uv/). The CPU must support AVX-512 VNNI and VBMI2. The launcher checks all required flags before compiling. Allow at least 16 GiB RAM and 8 GB free disk space for the default settings.

Read the [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) first. Downloading, installing or using the model constitutes acceptance.

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.1.0 looped-moe-cpu
```

When the terminal prints `Chat ready`, open [http://127.0.0.1:3000/](http://127.0.0.1:3000/). Stop with Ctrl+C. The server listens on loopback and has no authentication. Keep it local.

The first run installs Python dependencies, builds the CPU engine and fetches about 6.17 GB from Hugging Face without an account. The launcher checks SHA-256 hashes against its packaged manifest. The default cache is `~/.cache/looped-moe-cpu` and respects `XDG_CACHE_HOME`. Inference runs locally.

With Python 3.10+, venv and pip, you can also use a checkout. The script prefers uv when present and otherwise installs into a local virtual environment.

```sh
git clone --depth 1 --branch v0.1.0 https://github.com/nken-eccs/looped-moe-cpu.git && ./looped-moe-cpu/run.sh
```

## Options

Append flags to the startup command.

| Flag | Effect |
| --- | --- |
| `--prompt 'What is the capital of Japan?'` | Print one answer and exit |
| `--max-tokens 64` | Limit the terminal answer, default 128 and maximum 512 |
| `--port 8080` | Change the local port from 3000 |
| `--threads 4` | Set worker count, default 4 |
| `--slots 0` | Disable the decoded expert cache to save RAM, default 35 slots |
| `--no-draft` | Disable speculative decoding. Both files are still downloaded |
| `--model-dir /path/to/files` | Check and use a local copy of all files listed in the manifest |
| `--build-only` | Compile the engine without downloading the model |

## HTTP API

```sh
curl -sS http://127.0.0.1:3000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"What is the capital of Japan?"}],"max_tokens":32}'
```

The API supports `"stream":true`, `GET /health` and `GET /v1/models`. It handles a single request at a time, with a 4,096 token context including system messages and a 512 token output cap. The runner supports only the linked checkpoints and the text-only, zero-thinking-effort prompt format. The main model verifies draft candidates using greedy decoding. Outputs can be inaccurate.

## License

The engine code is [MIT licensed](LICENSE). Keep the [third-party notices](THIRD_PARTY.md) when redistributing. Model weights, the draft head and tokenizer remain subject to the Fermion Community License 1.1. Commercial use may require registration or a separate agreement. This project is independent of Fermion Research.
