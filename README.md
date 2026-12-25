# Looped MoE CPU

Unofficial [Neutrino-2](https://huggingface.co/nken1007/looped-moe-cpu-gguf) runner with local chat, CLI and HTTP API. CPU only.

Use [uv](https://docs.astral.sh/uv/), Git and one of the following [setups](USAGE.md#requirements). Allow 16 GiB RAM and 8 GB free disk space.

- **macOS** · Apple Silicon (including M5) with Xcode Command Line Tools
- **Linux** · AVX2, AVX-512 or ARM64 with dot product support and GCC/G++ 12+

By downloading the model (6.17 GB), you accept the [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE).

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.3.0 looped-moe-cpu
```

When you see `Chat ready`, open [http://127.0.0.1:3000](http://127.0.0.1:3000/).

[Usage](USAGE.md) · [Validation](VALIDATION.md) · [MIT license](LICENSE) · [Notices](THIRD_PARTY.md)

Powered by Neutrino, Fermion Research
