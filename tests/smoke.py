"""Check a running instance with a synthetic prompt and no external services."""

import argparse
import http.client
import json

from prompts import examples

cli = argparse.ArgumentParser()
cli.add_argument("--port", type=int, default=3000)
args = cli.parse_args()


def request(path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    try:
        if data is not None:
            conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
        else:
            conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read().decode()
    finally:
        conn.close()


status, body = request("/health")
assert status == 200 and json.loads(body)["status"] == "ok"
status, page = request("/")
assert status == 200 and '<html lang="en">' in page
assert "Powered by Neutrino, Fermion Research" in page
assert 'aria-label="New chat"' in page and 'aria-label="Stop generating"' in page
for data, message in (
    ({"messages": []}, "Provide a list of 1 to 512 messages."),
    ({"messages": [{"role": "user", "content": " "}]}, "Each message must contain non-empty text."),
    ({"max_tokens": 0}, "Set max_tokens to an integer between 1 and 512."),
    ({"model": "unknown"}, "Set the model to neutrino-2."),
):
    status, body = request("/v1/chat/completions", data)
    assert status == 400 and json.loads(body)["error"]["message"] == message
payload = {
    "messages": [{"role": "user", "content": examples["capital"]}],
    "max_tokens": 24,
}
status, body = request("/v1/chat/completions", payload)
assert status == 200
response = json.loads(body)
text = response["choices"][0]["message"]["content"]
assert "Paris" in text
payload["stream"] = True
status, body = request("/v1/chat/completions", payload)
assert status == 200 and body.endswith("data: [DONE]\n\n")
parts = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
assert "".join(p["choices"][0]["delta"].get("content", "") for p in parts) == text
assert parts[-1]["usage"] == response["usage"]
print("PASS", text, response["usage"])
