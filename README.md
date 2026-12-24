# Looped MoE CPU

Unofficial CPU runner for [Neutrino-2](https://huggingface.co/nken1007/looped-moe-cpu-gguf) with local chat, CLI and HTTP API.

Requires x86-64 Linux, AVX-512 VNNI and VBMI2, glibc 2.35+, GCC/G++ 12+, Git and [uv](https://docs.astral.sh/uv/). Allow 16 GiB RAM and 8 GB free disk space.

By downloading the model (6.17 GB), you accept the [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE).

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.1.1 looped-moe-cpu
```

When you see `Chat ready`, open [http://127.0.0.1:3000](http://127.0.0.1:3000/).

[Usage](USAGE.md) · [Benchmarks](VALIDATION.md) · [MIT license](LICENSE) · [Notices](THIRD_PARTY.md)

Powered by Neutrino, Fermion Research
