"""Time a stream as it arrives at a local client, using the existing server."""

import argparse
import http.client
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from prompts import examples


def run_one(name, rep, cap, port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    data = json.dumps(
        dict(stream=True, max_tokens=cap, messages=[dict(role="user", content=examples[name])])
    ).encode()
    stamps, pieces = [], []
    final = None
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read().decode())
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            item = json.loads(line[6:])
            choice = item["choices"][0]
            chunk = choice["delta"].get("content")
            if chunk:
                stamps.append(time.perf_counter() - start)
                pieces.append(chunk)
            if choice.get("finish_reason"):
                final = item
        elapsed = time.perf_counter() - start
    finally:
        conn.close()
    if not final or not stamps:
        raise RuntimeError("Incomplete response")
    usage = final["usage"]
    n = usage["completion_tokens"]
    ms = round(1000 * (stamps[-1] - stamps[0]) / (n - 1), 4) if n > 1 else None
    return dict(
        rep=rep,
        name=name,
        prompt=usage["prompt_tokens"],
        completion=n,
        ttft=round(stamps[0], 5),
        ms=ms,
        seconds=round(elapsed, 4),
        text="".join(pieces),
        finish=final["choices"][0]["finish_reason"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--cases", default="capital,explain,code")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    with open(args.out, "w") as dest:
        for rep in range(args.repeat):
            for name in args.cases.split(","):
                row = run_one(name, rep, args.tokens, args.port)
                print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
                print(name, row["ttft"], row["ms"], flush=True)
