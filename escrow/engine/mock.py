"""A mock engine and a scripted model, for the controller's unit tests (no weights, no GPU).

The engine keeps the token list as its "KV" and, when the adapter says the base is hybrid, a
small vector updated in place by every token as its "recurrent state", so a RESTORE that forgot
to copy it back would be caught by the state hash. The model is a function of the context: at
each assistant turn it writes the reply ``respond(turn_text, prefix_text)`` chooses (the turn
before the reply, and the whole context up to the reply), one token per step, and then
<|im_end|>.
"""

import hashlib

import numpy as np

P = (1 << 61) - 1


class ScriptModel:
    def __init__(self, adapter, respond):
        self.a = adapter
        self.respond = respond  # (text of the turn before this reply, whole context) -> reply
        self.open = adapter.tok.encode(adapter.assistant_open, plain=False)
        # a template whose assistant turn has no opening (Mistral): the reply starts after any
        # of these tokens
        self.after = {adapter.tok.id(s) for s in getattr(adapter, "assistant_after", ())}

    def _turn_start(self, ctx: list[int]) -> int:
        if not self.open:
            for i in range(len(ctx) - 1, -1, -1):
                if ctx[i] in self.after:
                    return i + 1
            return len(ctx)
        n = len(self.open)
        for i in range(len(ctx) - n, -1, -1):
            if ctx[i:i + n] == self.open:
                return i + n
        return len(ctx)

    def next(self, ctx: list[int]) -> int:
        tok = self.a.tok
        at = self._turn_start(ctx)
        prev = ctx[:at - len(self.open)]
        k = len(prev)
        for i in range(len(prev) - 1, -1, -1):  # the turn before: from its <|im_start|>
            if prev[i] == self.a.im_start:
                k = i
                break
        # the reply is a function of the turn before it and of the context up to this turn
        reply = tok.encode(self.respond(tok.decode(prev[k:]), tok.decode(ctx[:at])),
                           plain=False)
        done = ctx[at:]
        if done == reply[:len(done)] and len(done) < len(reply):
            return reply[len(done)]
        return self.a.im_end


class MockEngine:
    def __init__(self, adapter, model, vocab: int | None = None):
        self.a = adapter
        self.model = model
        self.vocab = vocab or adapter.tok.vocab_size
        self.toks: list[int] = []
        self.hybrid = adapter.checkpoint == "kv+recurrent"
        self.state = np.zeros(8, dtype=np.int64)
        self.appended = 0

    def append(self, ids: list[int]) -> None:
        for t in ids:
            self.toks.append(int(t))
            if self.hybrid:  # updated in place, as a recurrent state is
                self.state = (self.state * 1000003 + (t + 1) * np.arange(1, 9)) % P
        self.appended += len(ids)

    def logits(self):
        lg = np.zeros(self.vocab, dtype=np.float32)
        lg[self.model.next(self.toks)] = 10.0
        return lg

    def length(self) -> int:
        return len(self.toks)

    def tokens(self) -> list[int]:
        return self.toks

    def checkpoint(self):
        return (len(self.toks), self.state.copy() if self.hybrid else None)

    def restore(self, h) -> None:
        n, st = h
        del self.toks[n:]
        if self.hybrid:
            self.state = st.copy()

    def release(self, h) -> None:
        pass

    def state_hash(self) -> str:
        m = hashlib.sha256(np.asarray(self.toks, dtype=np.int64).tobytes())
        if self.hybrid:
            m.update(self.state.tobytes())
        return m.hexdigest()


SENTENCE_END = (".", "!", "?", "\n", "。", "！", "？", ":", ";")


class MockStreamEngine:
    """The streaming engine (escrow.engine.sgl.SGLEngine) on the mock: the same
    calls and the same semantics, for the tests and the checker. ``inner`` plays the server's
    KV and state: it holds the fed tokens (and, for a hybrid base, the state); the rest of
    ``toks`` is pending. ``srv`` plays the server's context as SGLang assembles it (the last
    request's context and every token it sampled, the gate's <|im_end|> too; cut back to an
    offset): each request is planned as SGLEngine plans it (escrow.engine.sgl.plan_request)
    and the context it gives must be ``toks``. A request feeds the pending tokens and decodes;
    the last token sampled is not fed. The gate is the one of escrow.engine.sgl_gate: with the
    flag up, at a safe point (a sentence end, the request's start, or ``wait`` tokens later,
    never inside a call block; at once for level 2, inside a block too when it may be cut)
    the model's choice is kept and the request stops."""
    streaming = True

    def __init__(self, adapter, model, vocab: int | None = None, wait: int = 32):
        self.a = adapter
        self.inner = MockEngine(adapter, model, vocab)
        self.model = model
        self.hybrid = self.inner.hybrid
        self.can_cut = not self.hybrid
        self.toks: list[int] = []
        self.fed = 0
        self.extra = None
        self.offset = None
        self.srv: list[int] = []
        self.choice = None
        self.stopped = False
        self.flag = 0
        self.from_pos = 0
        self.wait = wait
        self.requests = 0

    def append(self, ids) -> None:
        self.toks += [int(t) for t in ids]
        self.choice = None

    def length(self) -> int:
        return len(self.toks)

    def tokens(self) -> list[int]:
        return self.toks

    def set_gate(self, level: int) -> None:
        self.flag = level

    def gate_from(self, pos: int) -> None:
        self.from_pos = pos

    def checkpoint(self):
        return {"n": len(self.toks), "fed": self.fed, "slot": self.inner.checkpoint(),
                "choice": self.choice}

    def pin(self) -> int:
        """SGLEngine.pin on the mock: what the server has fed (the last token sampled has no
        KV yet) becomes the fork point; the context may not be cut below it afterwards."""
        self.pinned, self.pinned_tokens = self.fed, list(self.toks[:self.fed])
        return self.pinned

    def feed(self) -> None:
        """SGLEngine.feed on the mock: one request feeds what is pending; the token it samples
        is dropped (the server's context holds it, the next request cuts it off)."""
        from escrow.engine.sgl import plan_request
        if self.fed == len(self.toks) and self.extra != "same" and self.offset is None:
            return
        off, inp, ext = plan_request(self.toks, self.fed, self.extra, self.offset)
        assert ext > 0, "a request needs at least one token to feed"
        ctx = (self.srv[:off] if off else self.srv) + inp
        assert ctx == self.toks, "the server's context is not the controller's"
        self.requests += 1
        self.inner.append(self.toks[self.fed:])
        self.fed = len(self.toks)
        # the token the request samples (whatever it is: the model is not asked, a scripted
        # one gives each reply once) is in the server's context and never fed
        self.srv = ctx + [self.a.im_end]
        self.extra, self.offset, self.choice, self.stopped = "gate", None, None, False

    def restore(self, h) -> None:
        if (h["cut"] if "cut" in h else h["fed"]) < getattr(self, "pinned", 0):
            raise RuntimeError("cut back below the fork point")
        if "cut" in h:
            n = h["cut"]
            if n < self.fed:
                assert not self.hybrid, "a hybrid state cannot be cut back without a copy"
                self.inner.restore((n, None))
            if n < self.fed or (n == self.fed and self.extra):
                self.offset = n if self.offset is None else min(self.offset, n)
                self.fed, self.extra = n, None
            del self.toks[n:]
            self.choice = None
            return
        if self.fed != h["fed"]:
            self.inner.restore(h["slot"])
            if h["fed"] == 0:  # SGLEngine opens a new session
                self.srv, self.offset = [], None
            else:
                self.offset = h["fed"] if self.offset is None else min(self.offset, h["fed"])
            self.fed, self.extra = h["fed"], None
        del self.toks[h["n"]:]
        self.choice = h["choice"]

    def release(self, h) -> None:
        pass

    def state_hash(self) -> str:
        m = hashlib.sha256(self.inner.state_hash().encode())
        m.update(np.asarray(self.toks[self.fed:], dtype=np.int64).tobytes())
        m.update(str(len(self.toks)).encode())
        return m.hexdigest()

    def _in_call(self, out: list[int]) -> bool:
        for t in reversed(out):
            if t == self.a.call_close:
                return False
            if t == self.a.call_open:
                return True
        return False

    def _sample(self) -> int:
        lg = self.inner.logits().copy()
        lg[self.a.banned] = -np.inf
        return int(np.argmax(lg))

    def generate(self, max_new: int, schema: dict | None = None, preempt: bool = False):
        if max_new <= 0:
            return
        if self.choice is not None:
            # the gate's stop kept the model's choice there; the mock computes it only now,
            # when the main line needs it (the model is a function of the context, and the
            # context is the one at the stop): asking a scripted model early would spend a
            # reply its script gives once
            t = self._sample() if self.choice == "lazy" else self.choice
            self.choice = None
            self.toks.append(t)
            yield t
            max_new -= 1
            if max_new <= 0 or t == self.a.im_end:
                return
        from escrow.engine.sgl import plan_request
        off, inp, ext = plan_request(self.toks, self.fed, self.extra, self.offset)
        assert ext > 0, "a request needs at least one token to feed"
        ctx = (self.srv[:off] if off else self.srv) + inp  # SGLang's context assembly
        assert ctx == self.toks, "the server's context is not the controller's"
        self.srv, self.extra, self.offset = ctx, None, None
        self.requests += 1
        self.inner.append(self.toks[self.fed:])
        self.fed = len(self.toks)
        self.stopped, waited, out = False, 0, []
        for i in range(max_new):
            if out:  # the token sampled last step is fed now
                self.inner.append(out[-1:])
                self.fed += 1
            flag = 0 if self.from_pos and len(self.toks) < self.from_pos else self.flag
            if flag and not (flag == 2 and preempt and self.can_cut) and self._in_call(out):
                pass
            elif flag:
                last = self.a.tok.piece(out[-1]) if out else None
                if flag == 2 or last is None or \
                        last.rstrip(" ").endswith(SENTENCE_END) or waited >= self.wait:
                    self.choice, self.stopped = "lazy", True  # the gate: <|im_end|>, not fed
                    self.srv.append(self.a.im_end)  # the server's context holds it
                    self.extra = "gate"
                    return
                waited += 1
            t = self._sample()
            out.append(t)
            self.toks.append(t)
            self.srv.append(t)  # in the server's context, its KV not yet computed
            self.extra = "same"
            yield t
            if t == self.a.im_end:
                return


class MockPlainServer:
    """A stock engine as the base back end sees it (the transport of escrow.engine.plain): a
    request is a prompt of token ids with a token ban, stop tokens and a budget, and its
    output comes back token by token. Nothing of a request is kept but what a prefix cache
    would hold (``cached``: how much of a prompt an earlier request, with its output, already
    had). The model is the scripted one, asked for a token only when the reader takes its
    chunk; with ``ahead`` the server runs that many tokens ahead of its reader, so a chunk has
    ``ahead + 1`` of them. ``honors_ban`` False: an engine that ignores the ban."""

    def __init__(self, adapter, model, vocab: int | None = None, ahead: int = 0,
                 honors_ban: bool = True):
        self.a, self.model = adapter, model
        self.vocab = vocab or adapter.tok.vocab_size
        self.ahead, self.honors_ban = ahead, honors_ban
        self.bodies: list[dict] = []     # every request as it was sent
        self.cancelled = 0               # requests left before their end
        self._seen: list[list[int]] = []  # the cache: each request's context with its output

    def request(self, prompt, max_new, stop, ban, schema, sampling, logprobs):
        self.bodies.append({"prompt": list(prompt), "max_new": max_new, "stop": list(stop),
                            "ban": list(ban), "schema": schema, "sampling": dict(sampling),
                            "logprobs": logprobs})
        cached = 0
        for s in self._seen:
            k = 0
            while k < min(len(s), len(prompt)) and s[k] == prompt[k]:
                k += 1
            cached = max(cached, k)
        ctx = list(prompt)
        self._seen.append(ctx)
        n, done = 0, False
        try:
            while n < max_new and not done:
                ids = []
                for _ in range(min(self.ahead + 1, max_new - n)):
                    lg = np.zeros(self.vocab, dtype=np.float32)
                    lg[self.model.next(ctx)] = 10.0
                    if self.honors_ban:
                        lg[list(ban)] -= 100.0  # the ban as an engine applies it: a bias
                    t = int(np.argmax(lg))
                    ctx.append(t)
                    ids.append(t)
                    n += 1
                    if t in stop:
                        done = True
                        break
                done = done or n >= max_new  # the request's last chunk
                yield {"ids": ids, "lp": [-0.5] * len(ids) if logprobs else None,
                       "prompt": len(prompt), "cached": cached}
        finally:
            if not done:
                self.cancelled += 1


class MockSlotServer(MockPlainServer):
    """MockPlainServer with llama.cpp's slots (the transport of escrow.engine.plain's
    PinnedPlainEngine): a request on a slot reuses the common prefix of its prompt with what that
    slot holds and nothing else, and leaves the slot holding the prompt and its output; a slot's
    tokens are saved to a name and loaded back into any slot. ``calls``: the slot operations.
    The slot hints of LlamaCppPlain (``note``, ``hint``, ``acquire(want)``) are kept here."""
    can_save = True

    def __init__(self, adapter, model, slots: int = 4, **kw):
        super().__init__(adapter, model, **kw)
        self.slots: list[list[int]] = [[] for _ in range(slots)]
        self.files: dict[str, list[int]] = {}
        self.free = list(range(slots))
        self.calls: list[tuple] = []
        self.hints: dict[int, dict] = {}

    def acquire(self, want=()):
        if not self.free:
            return None

        def rank(i):  # as LlamaCppPlain.acquire
            h = self.hints.get(self.free[i], {})
            return (next((j for j, (key, v) in enumerate(want)
                          if v is not None and h.get(key) == v), len(want)),
                    h.get("file") in self.files, i)
        return self.free.pop(min(range(len(self.free)), key=rank))

    def hint(self, k: int) -> dict:
        return dict(self.hints.get(k, {}))

    def note(self, k: int, **hint) -> None:
        self.hints[k] = dict(hint)

    def release(self, k: int) -> None:
        self.free.append(k)

    def prefill(self, prompt, slot):
        self.slots[slot] = list(prompt)
        self.calls.append(("prefill", slot, len(prompt)))
        return {}

    def save(self, slot, name):
        self.files[name] = list(self.slots[slot])
        self.calls.append(("save", slot, name))
        return {"n_saved": len(self.slots[slot])}

    def restore(self, slot, name):
        self.slots[slot] = list(self.files[name])
        self.calls.append(("restore", slot, name))
        return {"n_restored": len(self.files[name])}

    def forget(self, name):
        self.files.pop(name, None)

    def request(self, prompt, max_new, stop, ban, schema, sampling, logprobs, slot=None):
        if slot is None:
            yield from super().request(prompt, max_new, stop, ban, schema, sampling, logprobs)
            return
        held, k = self.slots[slot], 0
        while k < min(len(held), len(prompt)) and held[k] == prompt[k]:
            k += 1
        self.calls.append(("request", slot, len(prompt)))
        ctx = list(prompt)
        gen = super().request(prompt, max_new, stop, ban, schema, sampling, logprobs)
        try:
            for c in gen:
                ctx += c["ids"]
                yield {**c, "cached": k}
        finally:
            gen.close()
            self.slots[slot] = ctx
