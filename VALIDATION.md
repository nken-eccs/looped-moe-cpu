# Validation and benchmarks

## Numerical checks

On an AMD EPYC 9V74 with GCC 14.2 and `N2_SLOTS=0`, the release build matched all 162 reference vectors produced with the same quantized weights.

| Test | Coverage | Matching vectors |
| --- | --- | ---: |
| [Chat](tests/verify.py) | Eight requests covering Japanese, English, code, long prompts and a follow-up. Checks text, stop reasons, tokens and cache reuse. | 133/133 |
| [Cache](tests/boundary.py) | Nineteen checks on a 1,333-token prompt covering cache boundaries, sliding-window wraparound, decoding and state restoration. | 29/29 |

Each check compares the SHA-256 of 200,058 FP32 logits against the [chat](tests/reference.jsonl) or [cache](tests/boundary.json) reference. The tests cover these inputs only. They do not measure accuracy against the original server checkpoint. CPU, compiler or math library changes can affect the hashes.

Read the [model license](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) before downloading. Stop the server to save memory and run these commands from the repository root.

```sh
./run.sh --slots 0 --prompt 'What is the capital of Japan?'
lib=$(./run.sh --build-verifier | tail -n 1)
models="${XDG_CACHE_HOME:-$HOME/.cache}/looped-moe-cpu/models/60ea92be5326da0be6129c25b06f08b45128a06e"
N2_SLOTS=0 uv run --no-project --with . python tests/verify.py "$lib" "$models"
N2_SLOTS=0 uv run --no-project --with . python tests/boundary.py "$lib" "$models"
```

## Development benchmarks

These measurements compare an optimized llama.cpp implementation with a development build of Looped MoE CPU before release packaging. Both used the same Neutrino-2 main and draft weights on an AMD EPYC 9V74 with 4 vCPUs, 16 GiB RAM, 4 threads and 35 cache slots.

After one warm-up pass, a local HTTP client streamed three Japanese prompts three times each, with a 24-token output limit. All nine responses matched in text and stop reason.

| Metric | [llama.cpp baseline](benchmarks/ref-http.jsonl) | [Development build](benchmarks/new-http.jsonl) |
| --- | ---: | ---: |
| Median time to first text | 1.678 s | 1.297 s |
| Median generation speed | 6.298 tok/s | 7.174 tok/s |
| Pooled generation speed | 5.732 tok/s | 6.601 tok/s |
| Elapsed time for nine requests | 42.314 s | 35.795 s |

Generation speed uses the time from the first to the last text chunk and excludes the first token. Longer prompts and different machines may yield different results.

Run `python3 benchmarks/compare.py` to summarize the included logs. To measure a running server on port 3000, use a second terminal.

```sh
python3 tests/smoke.py --port 3000
python3 benchmarks/bench_http.py --repeat 1 --out /tmp/looped-warmup.jsonl
python3 benchmarks/bench_http.py --out /tmp/looped-current.jsonl
python3 benchmarks/compare.py benchmarks/ref-http.jsonl /tmp/looped-current.jsonl
```

Powered by Neutrino, Fermion Research
