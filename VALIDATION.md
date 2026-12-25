# Validation and benchmarks

## Numerical checks

On an AMD EPYC 9V74 with GCC 14.2, four workers and `N2_SLOTS=0`, the AVX2 and AVX-512 paths each matched all 195 v0.1.0 reference vectors. Both used the same English prompts, tokenizer and quantized weights. The tests require identical FP32 bit patterns.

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

## Apple Silicon in v0.4.0

### Scope

[Fermion Research](https://www.fermionresearch.com/research/neutrino-2/) reports 17.3 tok/s on a 16 GB M5 MacBook Air with its ARM64 CPU engine. We have no physical M5 timing. The [released backends](https://www.fermionresearch.com/docs/backends/) for Neutrino-2 in fermion-research 0.3.33 use Metal or CUDA. The [CPU option](https://www.fermionresearch.com/docs/cli-reference/) applies to Neutrino-1. This runner keeps inference on CPU on every platform.

The [benchmark](USAGE.md#benchmark-your-cpu) reports both median and pooled generation speed. Measure chat and counting separately. The official CPU study does not specify a reproducible prompt mix or draft configuration. Numerical tests compare our previous GGUF scores. They do not establish equivalence with the official runtime.

### ARM kernel measurements

We ran [33 alternating pairs per case](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51744545677/job/159963004407) in one process on a virtual Apple M1, one worker, identical synthetic weights. These are medians of the candidate-to-v0.3.0 time ratios within pairs, expressed as changes in time. See the [full table](benchmarks/apple-neon-paired.jsonl) for all shapes, including those we did not select. The microsecond columns give the two separate medians.

| CPU operation | Inputs | Change in time |
| --- | --- | ---: |
| Cached Trellis projection, rate 6 | 1 / 2 / 3 | −7.7% / −23.3% / −27.4% |
| Decode and store Trellis weights, rates 4–8 | 1 | −6.1% to −10.0% |
| Decode without storing, rates 5–8 | 1 | −4.2% to −4.7% |
| Q8 projection | 1 / 2 | −6.0% / −5.7% |

The two-slab Q8 path lost speed at 4 and 5 inputs. We kept it for 1 and 2 only. Rate 4 without caching still uses the previous bit reader. These timings cover individual operations. Memory traffic, worker scheduling and draft acceptance all affect generation speed.

### Three workers and eight experts

The [mixed workload test](https://github.com/nken-eccs/looped-moe-cpu/blob/36c706e/benchmarks/mixed.cpp) runs the two expert projections for one token with synthetic data. It uses eight active experts, input widths of 2,304 and 1,152, all five rates and three CPU workers. It checks every output row against v0.3.0.

An [initial comparison](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51746668435) and [101 shuffled rounds with two prefetch distances](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51747203166) showed that processing two groups of rows together cost time when all eight experts were cached. The final version keeps the sequential reader for that case. We also dropped the explicit prefetch hints.

The table shows median changes in projection time across [101 alternating pairs](benchmarks/apple-experts-mixed.jsonl) per case on each virtual M1. Negative values mean less time. These measurements exclude routing, attention, sampling and the optional extra workers.

| Cache hits | Fills | Uncached | [macOS 15](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51747424167/job/159972257071) | [macOS 26](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51747424167/job/159972256718) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 2 | −2.3% | −2.0% |
| 7 | 0 | 1 | −0.4% | +1.3% |
| 8 | 0 | 0 | −0.6% | +1.9% |

The five-hit case took less time in 91 of 101 pairs on macOS 15 and 55 of 101 on macOS 26. The differences at higher hit rates were small and changed sign across machines.

### End-to-end generation with the expert cache off

The [first trial](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51744740222/job/159963630578) showed a slowdown with zero cache slots. ARM64 now uses the previous bit reader and Q8 row traversal in this mode. The [second trial](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51746317869/job/159968717061) reversed the order of the builds. Both trials ran on virtual M1 machines with macOS 15.8.3, 7 GiB RAM, three primary workers and no helpers. Each trial used one machine, but the machines differed between trials.

Each build ran twice. Each run included a warm-up pass and a measured pass over the same three English prompts with a 24-token cap. Both builds gave the same answers, lengths and stop reasons. Each timed sample below covers six requests and 104 tokens after first text. The pooled rate divides this token count by total generation time.

| Trial | Build | Median first text | Median tok/s | Pooled tok/s |
| --- | --- | ---: | ---: | ---: |
| [First](benchmarks/apple-compact-trial.jsonl) | v0.3.0 | 6.769 s | 2.44 | 2.29 |
| First | Initial candidate | 7.881 s | 1.86 | 1.80 |
| [Second](benchmarks/apple-compact-final.jsonl) | v0.3.0 | 1.923 s | 4.63 | 4.98 |
| Second | v0.4.0 without cache | 2.118 s | 4.93 | 4.94 |

The second trial predates the final change for fully cached experts, a path that cannot run with zero slots. Pooled throughput was essentially flat and median time to first text rose. These runs do not establish a generation speedup or predict M5 performance.

### CPU scheduling and correctness

On a Mac with a secondary CPU cluster, [expert workers](looped_moe_cpu/native/expert_team.hpp) may claim independent output rows from the same queue as the main thread pool. The engine uses three pairs of trials on identical inputs for each workload class. It checks every output bit and requires over 10% lower median projection time. The main team always completes the final trial. The calibration runs once per class in each process.

[Thread tests](tests/team.cpp) checked 3,000 queue handoffs, shutdown, restart and fallback after a deliberate mismatch under both ThreadSanitizer and AddressSanitizer with UndefinedBehaviorSanitizer on Linux. A Linux test build with two primary workers, two helpers and one cache slot exercised the shared path on the model and matched 174/174 chat vectors. Production Linux builds keep the existing thread policy.

We built all five native translation units for the Apple M5 target using Clang. ARM64 kernel tests under QEMU checked both expert widths, all five rates and one through five inputs against scalar references, including cache fills, reuse and the Q8 tail. Neither cross-compilation nor emulation measures M5 speed.

On a [virtual M1 running macOS 15.8.3](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51746317869/job/159968716676), the verifier used two primary workers and one additional worker, with zero expert cache slots. It selected the shared path for both prompt processing and uncached generation. The shared trials took 71% and 55% of the primary time on the two calibration projections. These are isolated samples. The eight chat cases matched all 174 target score vectors. The default three-worker launcher also passed the chat UI, HTTP and streaming checks. On Linux, AVX2 and AVX-512 each matched all 195 reference vectors, including the long-input tests.

A [macOS 26 build and kernel run](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51747424167/job/159972257004) also exercised full-width expert cache fills with two helper workers and reads using both thread configurations. It passed the scalar checks, thread tests and all 11 launcher and benchmark unit tests.

### Other Linux targets

The Linux ARM64 build linked and passed kernel checks under QEMU. The [Linux x86 checks](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51746129448/job/159968105733) also covered AVX2 and 256-bit VNNI with AVX-512VL. The separate VEX-encoded AVX-VNNI variant compiled. The available CPUs could not execute that encoding.

## Apple Silicon in v0.3.0

The [macOS 15 run](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51740097921/job/159948755377) on a virtual M1 matched all 174 chat vectors and passed the HTTP and streaming checks. The AVX2 and AVX-512 builds each matched all 195 vectors on Linux. The model files, tokenizer, eight selected experts and all 48 layer visits are unchanged.

We have no M5 hardware measurements. The [local benchmark](USAGE.md#benchmark-your-cpu) reports the kernels used on your Mac. The CPU checks below cover different parts of the implementation.

### Projection timings

We alternated v0.2.0 and the new NEON code on the [same virtual M1](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51738266847/job/159942926502) with macOS 26 and Apple Clang 21. The [single-worker benchmark](benchmarks/kernels.cpp) uses deterministic synthetic weights. For each shape we took the median of three timings per version, each itself a median of seven samples. The table gives the median percentage change in **time** across shapes. A negative value means less time. [Raw results in microseconds](benchmarks/apple-kernels.jsonl) show significant variation between runs.

| Operation | Shapes | Time change |
| --- | ---: | ---: |
| Q8 projection | 5 | −32.1% |
| Reuse a cached expert | 4 | −43.7% |
| Decode and cache an expert | 4 | −30.6% |
| Decode without caching | 8 | +8.4% |

These figures describe individual kernels before the low-memory change below. End-to-end speed also depends on the prompt, accepted draft tokens, active experts and available RAM.

### Low-memory mode

The first [same-machine comparison](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51738876116/job/159944861409) on a 7 GiB virtual M1 showed a regression from 2.01 to 1.47 tok/s with the expert cache disabled. We then added a direct output projection for ARM64 when the cache is off. It reads the original Q8 blocks and avoids allocating a second 518,555,520-byte copy of the vocabulary matrix. The kernel checks compare each of the five normal generation batch sizes and the partial final group against the packed implementation.

The [final comparison](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51740097921/job/159948755687) ran v0.3.0 first, then v0.2.0 on the same virtual M1 with macOS 15.8.3, 7 GiB RAM, three workers and `--slots 0`. Both used the same [three prompts](looped_moe_cpu/benchmark.py) and a 24-token cap. After a warm-up pass, each prompt ran once per version.

| Median across prompts | v0.2.0 | v0.3.0 |
| --- | ---: | ---: |
| Time to first text | 10.913 s | 7.860 s |
| Generation speed | 1.07 tok/s | 2.51 tok/s |

Even the v0.2.0 baseline varied substantially between jobs. These are observations from a single low-memory run. They cannot predict the speedup on an M5 or the effect of enabling the expert cache.

### Expert cache

We replayed the routes from the eight chat checks through the ARM64 cache planner. The table covers 103,366 expert matrix requests in batches of one to five tokens. Each row assumes enough available memory to use the stated slot limit. Hit rates count requests with a reusable decoded matrix and do not measure time. The new planner prioritizes frequently reused weights in the middle twelve layers and starts more expensive work earlier.

| Cache slots | v0.2.0 hit rate | v0.3.0 hit rate |
| --- | ---: | ---: |
| 16 | 56.83% | 60.41% |
| 20 | 62.36% | 66.12% |
| 35 | 76.81% | 79.89% |
| 52 | Unsupported | 88.04% |
| 88 | Unsupported | 96.36% |

### SME and fallback checks

ARM64 tests under QEMU compared 24 SME projection shapes against NEON bit for bit. A three-worker test also checked automatic selection and a mixed tile with 35 tokens and 1,031 output rows. We tested fallback with 256-bit and 1,024-bit streaming vectors and with SME disabled. The [SME implementation](looped_moe_cpu/native/apple_sme.cpp) is built separately. The [runtime check](looped_moe_cpu/native/apple_panels.hpp) requires matching results and more than 10% lower median tile time before it selects SME for a prompt size range. SME is limited to large projections during prompt processing. The virtual M1 used NEON throughout.

## Reproduce kernel checks

Use these commands from a checkout for the launcher and kernel tests. Choose `neon` on Apple Silicon or ARM64 Linux.

```sh
python3 -m unittest discover -s tests -p test_host.py
c++ -O2 -std=c++17 -pthread tests/team.cpp -o /tmp/looped-team-test && /tmp/looped-team-test
uv run --no-project --with . cmake -S looped_moe_cpu/native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLOOPED_BACKEND=avx2 -DLOOPED_KERNEL_TESTS=ON
uv run --no-project --with . cmake --build build --target check_kernels bench_kernels -j 2
./build/check_kernels
./build/bench_kernels
```

## CPU paths in v0.2.0

All paths read the same packed GGUF values. The new kernels keep the FP32 reduction order, use signed dot products on NEON and correct the unsigned weight offset when using VNNI. AVX2 bounds each intermediate byte pair to prevent signed saturation. The scalar tests cover activation rounding, extreme signed values, vocabulary tails, all five Trellis rates and cached weights.

The [Linux AVX2 job](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51733167895/job/159926658575) on an Intel Xeon Platinum 8573C and the [Apple Silicon job](https://github.com/nken-eccs/looped-moe-cpu/actions/runs/51734886269/job/159932127880) on a virtual Apple M1 each matched all 174 chat vectors. Both tested the launcher, downloads, web UI, HTTP responses and streaming.

On the virtual M1 with macOS 15, three workers, 7 GiB of RAM and zero expert cache slots, [three HTTP requests](benchmarks/apple-m1-http.jsonl) had a median generation speed of 3.076 tok/s. Each prompt ran once with a 24-token limit. Performance on M5 has not been measured.

We also tested Linux ARM64 and Haswell binaries under QEMU. A short three-decision check matched every logit on NEON, AVX2, AVX-512VL and AVX-512. The separate AVX-VNNI instruction encoding was compile-tested only.

## AVX2 measurements

We ran the [initial CPU port](https://github.com/nken-eccs/looped-moe-cpu/tree/42e116a70d0d2e88589b70000d295aa12190a61a) and the optimized AVX2 code on the same AMD EPYC 9V74 host. Both used four workers, speculative decoding, the verifier build and zero expert cache slots. After a warm-up, the HTTP client streamed the same three prompts three times each with a 24-token limit. All nine answers, token counts and stop reasons matched.

| Metric | [Initial AVX2](benchmarks/avx2-initial.jsonl) | [Optimized AVX2](benchmarks/avx2-http.jsonl) |
| --- | ---: | ---: |
| Median time to first text | 2.194 s | 2.017 s |
| Median generation speed | 3.487 tok/s | 3.740 tok/s |
| Pooled generation speed | 3.493 tok/s | 3.951 tok/s |
| Total time for nine requests | 65.030 s | 57.217 s |

Run `python3 benchmarks/compare.py benchmarks/avx2-initial.jsonl benchmarks/avx2-http.jsonl` to reproduce this summary. Results depend on the CPU, thread count, cache and prompts.

## HTTP benchmarks for v0.1.1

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
