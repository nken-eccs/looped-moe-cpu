"""Compare paired benchmark JSON Lines measurements. Uses only the standard library."""

import json
import statistics
import sys
from pathlib import Path


def load(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    table = {(row["rep"], row["name"]): row for row in records}
    assert len(table) == len(records) and table
    return table


def stats(rows):
    first = statistics.median(row["ttft"] for row in rows)
    timed = [row for row in rows if row["ms"] and row["ms"] > 0]
    speed = statistics.median(1000 / row["ms"] for row in timed) if timed else float("nan")
    n = sum(row["completion"] - 1 for row in timed)
    total = sum(row["seconds"] for row in rows)
    pooled = 1000 * n / sum((row["completion"] - 1) * row["ms"] for row in timed) if timed else float("nan")
    return first, speed, pooled, total


if __name__ == "__main__":
    old, new = map(load, sys.argv[1:] or ("benchmarks/ref-http.jsonl", "benchmarks/new-http.jsonl"))
    assert old.keys() == new.keys()
    assert all(old[key]["prompt"] == new[key]["prompt"] for key in old)
    print("case        first seconds    median tok/s     pooled tok/s     total seconds    same text")
    for name in list(dict.fromkeys(k[1] for k in old)) + ["all"]:
        keys = [k for k in old if name == "all" or k[1] == name]
        a, b = [stats([obj[k] for k in keys]) for obj in (old, new)]
        same = sum(old[k]["text"] == new[k]["text"] and old[k]["finish"] == new[k]["finish"] for k in keys)
        print(f"{name:10}", " ".join(f"{x:7.3f} {y:7.3f}" for x, y in zip(a, b)), f"{same}/{len(keys)}")
        if name == "all":
            print(
                f"First {100 * (b[0] / a[0] - 1):+.1f}% | Median {b[1] / a[1]:.3f}x | Pooled {b[2] / a[2]:.3f}x | Total {a[3] / b[3]:.3f}x, {100 * (b[3] / a[3] - 1):+.1f}%"
            )
