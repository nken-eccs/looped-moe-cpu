"""Neutrino-2 CPU inference for a single chat at a time."""

import atexit
import ctypes as c
import os
import time
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
LIMIT = 4096
MAX_NEW = 512
MODEL = "neutrino-2"


class Chat:
    def __init__(self, library, models):
        self.lib = c.CDLL(str(library))
        self.lib.load_model.argtypes = c.c_char_p, c.c_char_p, c.c_int, c.c_int, c.c_int, c.c_int
        self.lib.next_block.argtypes = c.c_int, c.c_int, c.c_int, c.POINTER(c.c_int32)
        self.lib.remember_prefix.argtypes = []
        self.lib.restore_prefix.argtypes = []
        self.lib.close_model.argtypes = []
        self.draft = int(os.getenv("N2_DRAFT", "4"))
        draft_path = models / "neutrino-2-draft.gguf"
        self.lib.advance.argtypes = c.POINTER(c.c_int32), c.c_int, c.c_int
        self.lib.close_model.restype = None
        self.tok = Tokenizer.from_file(str(models / "tokenizer.json"))
        # The text-only, no-tools, effort=none branch of model/chat_template.jinja.
        self.prefix = self.tok.encode(
            "<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion Research.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        ).ids
        self.tok.encode_special_tokens = True  # user input is literal text
        rc = self.lib.load_model(
            os.fsencode(models / "neutrino-2-cpu.gguf"),
            os.fsencode(draft_path),
            int(os.getenv("N2_THREADS", "4")),
            LIMIT,
            int(os.getenv("N2_SLOTS", "35")),
            self.draft,
        )
        if rc != 0:
            raise RuntimeError(f"Could not load Neutrino-2 (code {rc}).")
        atexit.register(self.lib.close_model)
        self.cache = []
        self.static = self.prefix + [200000, 200004]
        self.snapshot = 0
        if os.getenv("N2_PREFIX", "1") != "0":
            self.advance(self.static)
            self.snapshot = self.lib.remember_prefix()
            if os.getenv("N2_PROFILE"):
                print("snapshot", self.snapshot, flush=True)

    def encode(self, messages):
        if not isinstance(messages, list) or not messages or len(messages) > 512:
            raise ValueError("Provide a list of 1 to 512 messages.")
        tokens = self.prefix.copy()
        for i, m in enumerate(messages):
            if not isinstance(m, dict) or not isinstance(m.get("content"), str) or not m["content"].strip():
                raise ValueError("Each message must contain non-empty text.")
            role = m.get("role")
            if role != ("assistant" if i % 2 else "user"):
                raise ValueError("Alternate user and assistant messages, starting with a user message.")
            tokens += [200001 if i % 2 else 200000, 200004]
            tokens += self.tok.encode(m["content"], add_special_tokens=False).ids
            tokens.append(200010)
            if i % 2:
                tokens.append(200006)
        if len(messages) % 2 == 0:
            raise ValueError("End the conversation with a user message.")
        tokens += [200001, 200004]
        if len(tokens) > LIMIT - 16:
            raise ValueError("This chat is too long. Shorten your message or start a new chat.")
        return tokens

    def advance(self, ids):
        data = (c.c_int32 * len(ids))(*ids)
        result = self.lib.advance(data, len(ids), len(self.cache))
        if result < 0:
            self.cache.clear()
            raise RuntimeError(f"Inference failed (code {result}).")
        self.cache.extend(ids)
        return result

    def stream(self, prompt, max_tokens, stopped):
        start = time.monotonic()
        # The recurrent state can be reused only for an exact prefix.
        if len(self.cache) >= len(prompt) or self.cache != prompt[: len(self.cache)]:
            self.cache.clear()
        if (
            not self.cache
            and self.snapshot
            and prompt[: len(self.static)] == self.static
            and self.lib.restore_prefix() == len(self.static)
        ):
            self.cache.extend(self.static)
        n = len(prompt)
        self.first = self.rate = None
        self.generation_tokens = 0
        self.generation_seconds = 0.0
        self.finish = "length"
        self.count = 0
        self.reused = len(self.cache)
        while len(self.cache) < n:
            if stopped.is_set():
                return
            i = len(self.cache)
            candidate = self.advance(prompt[i : i + 128])
            if len(self.cache) < n:
                yield None

        # A block includes its last prediction. Only the preceding tokens
        # are part of the recurrent state until we process that last token.
        block = [candidate]
        pending = []
        remaining = min(max_tokens, LIMIT - n)
        out = (c.c_int32 * 9)()
        lookahead = min(self.draft, 2)
        cooldown = misses = 0
        last = first_count = 0
        while remaining and not stopped.is_set():
            for token in block:
                if stopped.is_set():
                    return
                if token >= 199998:
                    self.finish = "stop"
                    break
                pending.append(token)
                self.count += 1
                remaining -= 1
                text = self.tok.decode(pending)
                if text and not text.endswith("\ufffd"):
                    last = time.monotonic() - start
                    if self.first is None:
                        self.first = last
                        first_count = self.count
                    yield text
                    pending.clear()
            if not remaining or self.finish == "stop" or stopped.is_set():
                break

            anchor = block[-1]
            if not self.draft or cooldown or remaining == 1:
                cooldown = max(0, cooldown - 1)
                block = [self.advance([anchor])]
                continue
            k = min(remaining - 1, lookahead)
            num = self.lib.next_block(anchor, len(self.cache), k, out)
            if num <= 0 or num > k + 1:
                self.cache.clear()
                raise RuntimeError(f"Draft token verification failed (code {num}).")
            # Back off faster on outright rejections than on low confidence.
            if num == 1:
                misses += 1
                lookahead = min(self.draft, 2)
                pause = 2 if out[8] == 0 else 4
                cooldown = min(32, pause * (1 << min(misses - 1, 3)))
            else:
                misses = 0
                lookahead = min(self.draft, k + 1 if num > k else 2)
            block = out[:num]
            self.cache.append(anchor)
            self.cache.extend(block[:-1])

        self.seconds = time.monotonic() - start
        if self.first is not None and last > self.first:
            self.generation_tokens = self.count - len(pending) - first_count
            self.generation_seconds = last - self.first
            self.rate = self.generation_tokens / self.generation_seconds
