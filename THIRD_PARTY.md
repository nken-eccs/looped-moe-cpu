# Third-party notices

**Powered by Neutrino, Fermion Research**

The [MIT license](LICENSE) for this repository covers the project code. Preserve the following notices for upstream work.

| Project | Use | Notice |
| --- | --- | --- |
| [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0) | GGUF reader, CPU kernels and numerical reference. CMake downloads the pinned source archive, checks its SHA-256 and builds the ggml subdirectory. | [ggml authors](licenses/ggml-MIT.txt) |
| [neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan/tree/b2f73316b31148bb974b6c102c0ff1600ea58b9e) | Reference for Trellis and the model layout. A modified converter produced the separate GGUF files. The converter is outside this package. | [Daniel Oliveira and ggml authors](licenses/neutrino2-vulkan-MIT.txt) |
| [llamafile](https://github.com/mozilla-ai/llamafile) | Matrix multiplication routines included through ggml | [Mozilla Foundation](licenses/llamafile-MIT.txt) |
| [YaRN](https://github.com/jquesnelle/yarn) | Positional encoding work credited in the upstream implementation | [Jeffrey Quesnelle and Bowen Peng](licenses/yarn-MIT.txt) |
| [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines/tree/6af9c3ffa027a5095cea10cc920a969bffd93ba2/math/scalar/ha) | Scalar exponential coefficients and range reduction | [Arm Limited](licenses/Arm-MIT.txt) |
| [Intel SVML](https://github.com/numpy/SVML/blob/9a43e744b15006d63e8d1b57626dfbe6b984f5ee/linux/avx512/svml_z0_tanh_s_la.s) | Polynomial coefficients for vector tanh | [Intel and NumPy](licenses/SVML-BSD-3-Clause.txt) |

The Python packages listed in [pyproject.toml](pyproject.toml) are installed separately under their own licenses.

## Model materials

[Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) and its [draft head](https://huggingface.co/FermionResearch/Neutrino-2-Draft) are from Fermion Research. The original model derives from Inkling-2-Mini by Thinking Machines Lab. The runner fetches the [CPU conversion](https://huggingface.co/nken1007/looped-moe-cpu-gguf) separately. The model repository describes the conversion and includes the [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE), [NOTICE](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/NOTICE) and [Apache 2.0 terms](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE-APACHE-2.0.txt).
