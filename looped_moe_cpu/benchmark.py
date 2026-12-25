"""Warm, in-process timings on the user's CPU. No account or HTTP server needed."""

from statistics import median
from threading import Event

PROMPTS = {
    "capital": "What is the capital of France? Answer in one sentence.",
    "explain": "Explain what a neutrino is in one sentence a child can understand.",
    "code": "Write a short Python snippet to print the multiples of 3 from 1 through 100.",
}


# Decode task from the public fermion-research 0.3.33 CLI benchmark.
# Its workload is not specified for the separate 17.3 tok/s research result.
COUNT = {"count": "Count from 1 to 2000, one number per line, nothing else."}


def run(chat, backend, repeat=1, workload="chat"):
    stopped = Event()
    counting = workload == "count"
    prompts = COUNT if counting else PROMPTS

    def measure(prompt, limit):
        ids = chat.encode([{"role": "user", "content": prompt}])
        for _ in chat.stream(ids, limit, stopped):
            pass
        if counting and chat.count > 1 and chat.first is not None:
            # The count prompt emits plain ASCII. Match the CLI interval,
            # from the first token through the end of the stream.
            elapsed = chat.seconds - chat.first
            if elapsed > 0:
                n = chat.count - 1
                return chat.count, chat.first, n / elapsed, n, elapsed
        return chat.count, chat.first, chat.rate, chat.generation_tokens, chat.generation_seconds

    print(f"Warming up for the {workload} benchmark...", flush=True)
    for prompt in prompts.values():
        measure(prompt, 24)
    if backend == "neon" and hasattr(chat.lib, "n2_sme_status"):
        status = chat.lib.n2_sme_status()
        print("Prompt kernels:", ("NEON", "NEON (SME available but not selected)", "NEON and SME")[status])
    if backend == "neon" and hasattr(chat.lib, "n2_team_status"):
        status = chat.lib.n2_team_status()
        if status:
            names = ("untested", "primary", "shared")
            phases = ("prompt", "more misses", "more hits")
            print(
                "Expert workers:",
                ", ".join(f"{name}={names[status >> (2 * i) & 3]}" for i, name in enumerate(phases)),
            )
    print("Prompt       Tokens   First text   Generation", flush=True)
    speeds, firsts = [], []
    total_tokens, total_seconds = 0, 0.0
    for index in range(repeat):
        if repeat > 1:
            print(f"Pass {index + 1}/{repeat}", flush=True)
        for name, prompt in prompts.items():
            tokens, first, rate, measured, elapsed = measure(prompt, 256 if counting else 24)
            if first is not None:
                firsts.append(first)
            if rate and rate > 0:
                speeds.append(rate)
                total_tokens += measured
                total_seconds += elapsed
            latency = f"{first:.3f} s" if first is not None else "n/a"
            speed = f"{rate:.2f} tok/s" if rate and rate > 0 else "n/a"
            print(f"{name:<10} {tokens:>8} {latency:>12} {speed:>13}", flush=True)
    if firsts and speeds:
        print(f"Median first text {median(firsts):.3f} s | Median generation {median(speeds):.2f} tok/s")
        if total_seconds > 0:
            print(
                f"Pooled generation {total_tokens / total_seconds:.2f} tok/s "
                f"({total_tokens} tokens in {total_seconds:.3f} s)"
            )
    else:
        print("Insufficient output to measure generation speed.")
