# Validation and benchmarks

## Numerical checks

On an AMD EPYC 9V74 with GCC 14.2 and `N2_SLOTS=0`, v0.1.1 matched all 195 reference vectors from v0.1.0. Both versions used the same English prompts and quantized weights.

| Test | Coverage | Matching vectors |
| --- | --- | ---: |
| [Chat](tests/verify.py) | Eight requests covering factual questions, code, long prompts and a follow-up. Checks text, stop reasons, tokens and cache reuse. | 174/174 |
| [Cache](tests/boundary.py) | Nineteen checks on a 1,333-token prompt covering cache boundaries, sliding-window wraparound, decoding and state restoration. | 21/21 |

Each check compares the SHA-256 of 200,058 FP32 logits against the [chat](tests/reference.jsonl) or [cache](tests/boundary.json) reference. The tests cover these inputs only. They do not measure accuracy against the original server checkpoint. CPU, compiler or math library changes can affect the hashes.

Read the [model license](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) before downloading. Stop the server to save memory and run these commands from the repository root.

```sh
./run.sh --slots 0 --prompt 'What is the capital of France?'
lib=$(./run.sh --build-verifier | tail -n 1)
models="${XDG_CACHE_HOME:-$HOME/.cache}/looped-moe-cpu/models/60ea92be5326da0be6129c25b06f08b45128a06e"
N2_SLOTS=0 uv run --no-project --with . python tests/verify.py "$lib" "$models"
N2_SLOTS=0 uv run --no-project --with . python tests/boundary.py "$lib" "$models"
```

## HTTP benchmarks

Both the optimized llama.cpp baseline and Looped MoE CPU v0.1.1 used the same Neutrino-2 main and draft weights on an AMD EPYC 9V74 with 4 vCPUs, 16 GiB RAM and 4 threads. We disabled the decoded expert cache on both (`--slots 0`) to fit alongside an idle chat server. The default runner uses 35 slots.

After one warm-up pass, a local HTTP client streamed three [English prompts](tests/prompts.py) three times each with a 24-token output limit. All nine responses matched in text and stop reason.

| Metric | [llama.cpp baseline](benchmarks/ref-http.jsonl) | [Looped MoE CPU](benchmarks/new-http.jsonl) |
| --- | ---: | ---: |
| Median time to first text | 1.475 s | 1.359 s |
| Median generation speed | 4.923 tok/s | 5.121 tok/s |
| Pooled generation speed | 4.550 tok/s | 4.750 tok/s |
| Elapsed time for nine requests | 48.187 s | 45.278 s |

Generation speed uses the time from the first to the last text chunk and excludes the first token. Longer prompts and different machines may yield different results.

Run `python3 benchmarks/compare.py` to summarize the included logs. Start the server with `./run.sh --slots 0` and run the following from a second terminal. Use `--port` if you changed the default port of 3000.

```sh
python3 tests/smoke.py --port 3000
python3 benchmarks/bench_http.py --repeat 1 --out /tmp/looped-warmup.jsonl
python3 benchmarks/bench_http.py --out /tmp/looped-current.jsonl
python3 benchmarks/compare.py benchmarks/ref-http.jsonl /tmp/looped-current.jsonl
```

The [earlier measurements](https://github.com/nken-eccs/looped-moe-cpu/tree/v0.1.0/benchmarks) used different prompts and cache settings. Compare runs only within the same setup.

Powered by Neutrino, Fermion Research
