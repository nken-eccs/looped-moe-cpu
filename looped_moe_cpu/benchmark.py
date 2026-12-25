"""Warm, in-process timings on the user's CPU. No account or HTTP server needed."""

from statistics import median
from threading import Event

PROMPTS = {
    "capital": "What is the capital of France? Answer in one sentence.",
    "explain": "Explain what a neutrino is in one sentence a child can understand.",
    "code": "Write a short Python snippet to print the multiples of 3 from 1 through 100.",
}


def run(chat, backend):
    stopped = Event()

    def measure(prompt):
        ids = chat.encode([{"role": "user", "content": prompt}])
        for _ in chat.stream(ids, 24, stopped):
            pass
        return chat.count, chat.first, chat.rate

    print("Warming up with three prompts...", flush=True)
    for prompt in PROMPTS.values():
        measure(prompt)
    if backend == "neon" and hasattr(chat.lib, "n2_sme_status"):
        status = chat.lib.n2_sme_status()
        print("Prompt kernels:", ("NEON", "NEON (SME available but not selected)", "NEON and SME")[status])
    print("Prompt       Tokens   First text   Generation", flush=True)
    speeds, firsts = [], []
    for name, prompt in PROMPTS.items():
        tokens, first, rate = measure(prompt)
        if first is not None:
            firsts.append(first)
        if rate and rate > 0:
            speeds.append(rate)
        latency = f"{first:.3f} s" if first is not None else "n/a"
        speed = f"{rate:.2f} tok/s" if rate and rate > 0 else "n/a"
        print(f"{name:<10} {tokens:>8} {latency:>12} {speed:>13}", flush=True)
    if firsts and speeds:
        print(f"Median first text {median(firsts):.3f} s | Median generation {median(speeds):.2f} tok/s")
    else:
        print("Insufficient output to measure generation speed.")
