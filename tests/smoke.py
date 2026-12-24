"""Check a running instance with a synthetic prompt and no external services."""

import argparse
import http.client
import json

cli = argparse.ArgumentParser()
cli.add_argument("--port", type=int, default=3000)
args = cli.parse_args()


def request(path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    try:
        if data:
            conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
        else:
            conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read().decode()
    finally:
        conn.close()


status, body = request("/health")
assert status == 200 and json.loads(body)["status"] == "ok"
assert "Powered by Neutrino, Fermion Research" in request("/")[1]
assert request("/v1/chat/completions", {"messages": []})[0] == 400
payload = {
    "messages": [{"role": "user", "content": "日本の首都はどこですか？一文で答えてください。"}],
    "max_tokens": 24,
}
status, body = request("/v1/chat/completions", payload)
assert status == 200
response = json.loads(body)
text = response["choices"][0]["message"]["content"]
assert "東京" in text
payload["stream"] = True
status, body = request("/v1/chat/completions", payload)
assert status == 200 and body.endswith("data: [DONE]\n\n")
parts = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
assert "".join(p["choices"][0]["delta"].get("content", "") for p in parts) == text
assert parts[-1]["usage"] == response["usage"]
print("PASS", text, response["usage"])
