"""Compare every main-model greedy decision, including stop and prefill."""

import argparse
import ctypes as c
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

cli = argparse.ArgumentParser()
cli.add_argument("library", type=Path)
cli.add_argument("models", type=Path)
args = cli.parse_args()
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from prompts import examples

from looped_moe_cpu.model import Chat

t = time.perf_counter()
chat = Chat(args.library.resolve(), args.models.resolve())
print("init", round(time.perf_counter() - t, 3), flush=True)
chat.lib.trace_data.restype = c.c_void_p
chat.lib.trace_count.restype = c.c_size_t
events = threading.Event()
cases = [
    ("capital", 32),
    ("explain", 64),
    ("code", 80),
    ("list", 24),
    ("en", 24),
    ("long", 8),
    ("math", 12),
    ("follow", 12),
]
expected = {r["name"]: r for r in map(json.loads, (here / "reference.jsonl").read_text().splitlines())}
if len(expected) != len(cases):
    raise ValueError("Incomplete reference")
history, text = [], ""
failures = []
matched = 0
for name, cap in cases:
    if name == "follow":
        history.extend(
            [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Add 9 to your answer. Reply with digits only."},
            ]
        )
    else:
        history = [{"role": "user", "content": examples[name]}]
    ids = chat.encode(history)
    chat.lib.trace_clear()
    text = "".join(x for x in chat.stream(ids, cap, events) if x)
    n = chat.lib.trace_count()
    assert n > 0
    data = chat.lib.trace_data()
    per = 200058 * 4
    scores = [hashlib.sha256(c.string_at(data + i * per, per)).hexdigest() for i in range(n)]
    tokens = chat.cache[len(ids) :]
    row = dict(
        name=name,
        text=text,
        completion=chat.count,
        finish=chat.finish,
        inputs=len(ids),
        reused=chat.reused,
        state=tokens,
        logits=scores,
    )
    reference = expected[name]
    matched += sum(a == b for a, b in zip(scores, reference["logits"]))
    if row != reference:
        diff = [k for k in row if row[k] != reference[k]]
        failures.append(f"{name} differs in {diff}")
        print(failures[-1], flush=True)
    print(
        name,
        "prompt",
        len(ids),
        "decoded",
        chat.count,
        "scores",
        n,
        "sec",
        round(chat.seconds, 3),
        "first",
        round(chat.first or 0, 3),
        "t/s",
        round(chat.rate or 0, 2),
        flush=True,
    )
total = sum(len(row["logits"]) for row in expected.values())
if failures:
    print(f"Bit-identical score vectors: {matched}/{total}")
    raise RuntimeError(" | ".join(failures))
print(f"PASS: {len(cases)} synthetic chat requests, {total} main-model score vectors")
