"""Exercise real KV and convolution states across cache padding and SWA wrap."""

import ctypes as c
import hashlib
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from looped_moe_cpu.model import Chat

m = Chat(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
m.lib.trace_data.restype = c.c_void_p
m.lib.trace_count.restype = c.c_size_t
m.lib.trace_clear()
start = time.perf_counter()
assert m.lib.restore_prefix() == len(m.static)
m.cache = m.static.copy()
body = m.tok.encode("Stars shine in the winter sky. Flowers bloom in the spring. ", add_special_tokens=False).ids
source = m.static + (body * 140)[: 1330 - len(m.static)] + [200010, 200001, 200004]
assert len(source) == 1333
positions = [159, 254, 257, 385, 513, 641, 769, 897, 1023, 1026, 1154, 1279, 1283, 1333]
rows = []


def save(name, ids):
    size = m.lib.trace_count()
    data = m.lib.trace_data()
    hashes = [hashlib.sha256(c.string_at(data + i * 800232, 800232)).hexdigest() for i in range(size)]
    rows.append(dict(case=name, ids=ids, scores=hashes))
    print(name, ids, hashes[-1][:16], round(time.perf_counter() - start, 2), flush=True)
    m.lib.trace_clear()


for end in positions:
    t = m.advance(source[len(m.cache) : end])
    save(f"prefill-{end}", [t])
p = len(m.cache)
for i in range(4):
    out = (c.c_int32 * 9)()
    n = m.lib.next_block(t, p, 4, out)
    assert 1 <= n <= 5
    t = out[n - 1]
    p += n
    save(f"decode-{i}", [out[8], *out[:n]])
assert m.lib.restore_prefix() == len(m.static)
m.cache = m.static.copy()
t = m.advance(source[len(m.cache) : positions[0]])
save("restore", [t])
assert rows[0]["scores"] == rows[-1]["scores"]
if rows != json.loads((root / "tests" / "boundary.json").read_text()):
    raise RuntimeError("A cache boundary score or token sequence changed")
total = sum(len(row["scores"]) for row in rows)
print(f"PASS: {len(rows)} cache checks, {total} main-model score vectors")
