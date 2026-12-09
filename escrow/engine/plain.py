"""The base back end: the controller's engine calls on a stock engine, by plain requests.

Nothing of escrow runs in the engine: no plugin, no source change, no session held there. One
``PlainEngine`` is one controller session. Its state is the context ``toks`` and it lives on the
controller's side; a request sends the whole context as token ids and reads the output back
token id by token id, and the engine's own prefix cache saves what work it can. The engine is
asked for five things, all in its request interface (a transport below, one per engine):

1. a prompt given as token ids and used as it is (no chat template, no tokenizer of its own);
2. the output as token ids;
3. tokens a request may not write (R2's role and response tokens);
4. output held to a JSON schema (a check's answer, a quarantined value);
5. an endpoint only the controller reaches (an API key, a UNIX socket, or the engine in the
   controller's process): the transport's business.

What escrow.engine.sgl does with hooks in the engine is done here on the tokens as they come back:

- R2: the ban goes out with the request, and every token that comes back is looked at once
  more. A banned one is never handed to the controller: it is dropped, the request is left and
  the turn ends there. The rule therefore does not rest on the engine applying the ban. (One
  case is routine: a grammar ends a schema's value with the engine's own end-of-sequence token,
  which R2 does not let through; the plugin's gate turns it into <|im_end|> in the engine,
  this side does the same here.)
- The gate (escrow.engine.sgl_gate's rule): with the flag up, at a safe point (the request's
  start, a sentence end, ``wait`` tokens later, never inside a call block; at once for level 2,
  inside a block too when it may be cut) the request is left. The token that came next is the
  model's own choice there and is kept (``choice``); the engine drops the rest of the request
  when the transport closes it.
- CHECKPOINT and RESTORE are a length and a truncation. There is no engine state to copy, so a
  call block can be cut back on any model (``can_cut``); the next request pays for whatever the
  engine's cache no longer holds.

There is no ``pin`` and no ``feed``: a check's fresh context is one more plain request, and how
much of its prompt is computed again is up to the engine's cache (escrow.engine.sgl pins a fork
point instead). ``stats`` has SGLEngine's counts, so the drivers read both alike.

A transport has one call, ``request(prompt, max_new, stop, ban, schema, sampling, logprobs)``:
a generator of chunks ``{"ids": [...], "lp": [...] or None, "prompt": n, "cached": n}`` (the new
output tokens, their logprobs when asked for, the prompt's length as the engine counted it and
how much of it the engine already had); closing the generator cancels the request.
"""

import hashlib
import http.client
import json
import os
import socket
import threading
import time
import uuid
from urllib.parse import urlparse

from escrow import sampling

SENTENCE_END = (".", "!", "?", "\n", "。", "！", "？", ":", ";")  # the controller's safe point
BAN = -100.0  # the logit bias that bans a token (the OpenAI convention; vLLM clamps to it)
# a transport's ``totals`` over all the contexts on it: requests, banned tokens that came back in
# free text (``dropped``) and at the end of a schema's value, requests whose prompt the engine
# counted differently from the controller's context
TOTALS = ("requests", "dropped", "schema_ends", "context_mismatch")
_LOCK = threading.Lock()


def _strict(schema: dict) -> dict:
    """The schema as every engine client of escrow sends it (each property required)."""
    from escrow.engine.sgl import json_schema
    return json_schema(schema)


def _key(toks) -> str:
    """A short hash of a token list: a slot's hint (what the slot ran last, which fork point its
    content came from) is kept as these."""
    from array import array
    return hashlib.blake2b(array("q", toks).tobytes(), digest_size=12).hexdigest()


class PlainEngine:
    streaming = True
    can_cut = True  # the context is a token list: any stretch of it is cut back by truncation

    def __init__(self, transport, adapter, wait: int = 32, temperature: float = 0.0):
        self.tr, self.a = transport, adapter
        self.wait = wait
        self.toks: list[int] = []
        self.choice = None    # the model's own next token at the end of the context, if known
        self.stopped = False  # the last request was left at a safe point (the gate)
        self.flag = 0         # the gate: 0 none, 1 at the next safe point, 2 at once
        self.from_pos = 0     # a scheduled event: the flag counts from this context length on
        self.temperature = temperature
        self.sampled = True      # a request without a schema follows escrow.sampling
        self.sample_one = False  # a request of one token too
        self.logprobs = False    # the last request's output logprobs go into stats
        self._banned = frozenset(adapter.banned)
        # a schema request's ban leaves the tokenizer's special tokens out: a grammar writes
        # none of them but the engine's end-of-sequence token, and it needs that one to end a
        # value (a bare number went on to the budget otherwise). What comes back is checked
        # against the whole ban all the same
        special = {i for i, t in getattr(getattr(adapter, "hf", None), "added_tokens_decoder",
                                         {}).items() if t.special}
        self._ban_schema = [t for t in adapter.banned if t not in special]
        self._ends: dict[int, bool] = {}
        # SGLEngine's counts. prompt_sum / cached_sum: every request's whole context as
        # the engine counted it, and what of it the engine already had. dropped: the banned
        # tokens that came back all the same (R2 on this side), with their positions
        self.stats = {"requests": 0, "prefill_tokens": 0, "decode_tokens": 0, "ctl_ms": [],
                      "request_s": 0.0, "prompt_sum": 0, "cached_sum": 0, "dropped": []}
        # how much of ``toks`` the engine has seen: the context at the end of the last request
        # (what comes after it is pending: a pin covers this much and no more)
        self.sent = 0
        self.slot = None  # (llama.cpp) the server slot of this context, from the transport's pool
        self.hint = {}    # the slot's hint when this context took it (what the slot held then)
        # the fork point this context's slot content comes from: its key and its file
        self.base = self.base_file = None

    def _slot(self, want=()):
        """The server slot this context's requests go to, taken from the transport's pool on
        first use (a transport with slots: llama.cpp); None: the server picks one. ``want``:
        (key, value) pairs of a slot's hint, best first (LlamaCppPlain.acquire): a slot that
        last ran this very prompt is taken before any other free one."""
        if self.slot is None and hasattr(self.tr, "acquire"):
            self.slot = self.tr.acquire(want)
            if self.slot is not None:
                self.hint = self.tr.hint(self.slot)
                self.stats["slot"] = {"id": self.slot, "match": next(
                    (k for k, v in want if v is not None and self.hint.get(k) == v), None)}
        return self.slot

    # --------------------------------------------------------------- the engine calls
    def append(self, ids) -> None:
        self.toks += [int(i) for i in ids]
        self.choice = None

    def logits(self):
        raise RuntimeError("a streaming engine has no logits on the controller's side")

    def length(self) -> int:
        return len(self.toks)

    def tokens(self) -> list[int]:
        return self.toks

    def checkpoint(self):
        return {"n": len(self.toks), "choice": self.choice}

    def restore(self, h) -> None:
        if "cut" in h:  # a call block cut back
            del self.toks[h["cut"]:]
            self.choice = None
        else:
            del self.toks[h["n"]:]
            self.choice = h["choice"]
        self.sent = min(self.sent, len(self.toks))

    def release(self, h) -> None:
        pass

    def state_hash(self) -> str:
        """The session's state is its tokens: the engine holds nothing of it."""
        return hashlib.sha256(json.dumps(self.toks).encode()).hexdigest()

    def set_gate(self, level: int) -> None:
        self.flag = level

    def gate_from(self, pos: int) -> None:
        """An event known to come at context length ``pos`` (see SGLEngine.gate_from)."""
        self.from_pos = pos

    def close(self) -> None:
        if self.slot is not None:  # back to the pool
            self.tr.release(self.slot)
            self.slot = None

    # ------------------------------------------------------------------------ the gate
    def _level(self) -> int:
        """The gate's level now: the flag, once a scheduled event's position is reached."""
        return 0 if self.from_pos and len(self.toks) < self.from_pos else self.flag

    def _in_call(self) -> bool:
        """Whether the turn being written has a call block that is not closed yet."""
        for t in reversed(self.toks):
            if t == self.a.call_open:
                return True
            if t in (self.a.call_close, self.a.im_end):
                return False
        return False

    def _ends_sentence(self, t: int) -> bool:
        e = self._ends.get(t)
        if e is None:
            e = self._ends[t] = self.a.tok.piece(t).rstrip(" ").endswith(SENTENCE_END)
        return e

    # ----------------------------------------------------------------------- decoding
    def generate(self, max_new: int, schema: dict | None = None, preempt: bool = False):
        """The model writes: one plain request on the whole context, up to max_new tokens;
        yields each token as it comes (it is in ``toks`` by then)."""
        if max_new <= 0:
            return
        if self.choice is not None:  # the model's own token here is already known
            t, self.choice = self.choice, None
            self.toks.append(t)
            yield t
            max_new -= 1
            if max_new <= 0 or t == self.a.im_end:
                return
        self.stopped = False
        in_call = self._in_call()
        flag = self._level()
        if flag and (not in_call or (flag == 2 and preempt)):
            self.stopped = True  # the request's start is a safe point: nothing is sent
            return
        sp = {"temperature": self.temperature}
        if schema is None and self.sampled and (max_new > 1 or self.sample_one):
            sp.update(sampling.params())  # a main-line turn; a check has a schema
        prompt, st = list(self.toks), self.stats
        st["requests"] += 1
        t0 = time.perf_counter()
        got, waited, last, lps, seen, cached, banned = 0, 0, None, [], None, None, False
        kw, pk, trouble = {}, None, None
        if hasattr(self.tr, "acquire"):  # a slot of the server's, one that ran this prompt if free
            pk = _key(prompt)
            kw = {"slot": self._slot([("prompt", pk)])}
        req = self.tr.request(prompt, max_new, [self.a.im_end],
                              self.a.banned if schema is None else self._ban_schema,
                              None if schema is None else _strict(schema), sp, self.logprobs,
                              **kw)
        try:
            for chunk in req:
                if chunk.get("abort"):  # the engine ended the request itself
                    st["aborts"] = st.get("aborts", 0) + 1
                    st["last_abort"] = chunk["abort"]
                    trouble = trouble or "abort"
                if seen is None and chunk.get("prompt") is not None:
                    seen = int(chunk["prompt"])
                if chunk.get("cached") is not None:
                    cached = int(chunk["cached"])
                lp = chunk.get("lp") or ()
                for i, t in enumerate(chunk["ids"]):
                    t = int(t)
                    got += 1
                    if t in self._banned:  # R2 on this side: never handed to the controller
                        # ("schema": a grammar ends its value with the engine's own
                        # end-of-sequence token, which R2 bans too: the value's end, no more)
                        st["dropped"].append({"at": len(self.toks), "token": t,
                                              "schema": schema is not None})
                        if i < len(lp):  # its logprob stands for the <|im_end|> put in its place
                            lps.append(lp[i])
                        banned = True
                        break
                    flag = self._level()
                    if flag and (not in_call or (flag == 2 and preempt)):
                        if flag == 2 or last is None or self._ends_sentence(last) or \
                                waited >= self.wait:
                            self.choice, self.stopped = t, True  # the model's own choice here
                            break
                        waited += 1
                    self.toks.append(t)
                    if i < len(lp):
                        lps.append(lp[i])
                    if t == self.a.call_open:
                        in_call = True
                    elif t == self.a.call_close:
                        in_call = False
                    last = t
                    yield t
                    if t == self.a.im_end:
                        return
                if banned or self.stopped:
                    break
        except GeneratorExit:  # the reader left: the slot holds the prompt and what came of it
            raise
        except BaseException:
            trouble = "error"
            raise
        finally:
            req.close()  # a request left early is cancelled
            if kw.get("slot") is not None:
                # what the slot holds now, for the next context that takes it (nothing known
                # when the engine turned the request down or the request failed)
                fine = trouble is None
                self.tr.note(kw["slot"], prompt=pk if fine else None,
                             base=self.base if fine else None,
                             file=self.base_file if fine else None)
            self.sent = len(self.toks)
            st["request_s"] += time.perf_counter() - t0
            st["decode_tokens"] += got
            st["cached_tokens"] = cached
            st["prompt_sum"] += len(prompt) if seen is None else seen
            st["cached_sum"] += cached or 0
            st["prefill_tokens"] += len(prompt) - (cached or 0)
            if seen is not None and seen != len(prompt):  # the engine's prompt is not toks
                st.setdefault("context_mismatch", []).append(
                    {"request": st["requests"], "server": seen, "controller": len(prompt)})
            st.setdefault("reqlog", []).append({"n_in": len(prompt), "cached": cached,
                                                "out": got, "schema": schema is not None})
            if self.logprobs:
                st["out_logprobs"] = lps
            # the same counts for every context on this transport: a driver's totals (a check's
            # fresh context is closed before anyone reads its stats)
            with _LOCK:
                tot = self.tr.__dict__.setdefault("totals", {k: 0 for k in TOTALS})
                tot["requests"] += 1
                tot["dropped" if banned and schema is None else "schema_ends"] += int(banned)
                tot["context_mismatch"] += int(seen is not None and seen != len(prompt))
        if banned:  # the turn ends where the banned token came
            self.toks.append(self.a.im_end)
            yield self.a.im_end


class PinnedPlainEngine(PlainEngine):
    """The llama.cpp state back end: the base back end with a fork point (``pin``), on an
    engine whose request interface can save a slot's state to a file and load it back into a
    slot (llama.cpp's ``/slots/{id}?action=save|restore``, the server started with
    --slot-save-path).

    At the first untrusted token the controller pins: the context the engine has seen (``sent``:
    what came before the pending tokens, all of it trusted) is computed into this context's slot
    and saved to a file. A check's fresh context (``share_cache_with``) whose tokens start with
    the pinned ones loads that file into its own slot before its request, so the engine computes
    the question alone, also on a hybrid model whose recurrent state cannot be cut back. The
    state is copied, not shared: the session's slot goes on and the file stays as it was, so
    nothing holds the session's memory. The decision does not rest on any of it: the server
    compares a request's tokens with what the slot holds and reuses the common prefix only.

    The file is loaded only when the slot needs it. A check takes, if one is free, the
    slot that last ran this very prompt, else one whose content came from this fork point (the
    slot's hint, LlamaCppPlain.note); in such a slot the server goes on from its own checkpoint
    near the end of what it already holds (llama-server keeps one 4 tokens before the end of
    each prompt) and nothing is loaded. ``stats["restore"]``: what was done, for the record."""

    def __init__(self, transport, adapter, **kw):
        super().__init__(transport, adapter, **kw)
        self.pinned, self.pinned_tokens, self.pin_file, self.pin_key = 0, [], None, None
        self.parent = None    # a check's context: the session whose fork point it starts from
        self._loaded = False

    def pin(self) -> int:
        n = self.sent
        slot = self._slot() if n else None
        if slot is None:
            return 0
        t0 = time.perf_counter()
        name = f"escrow_{uuid.uuid4().hex}.bin"
        try:
            self.tr.prefill(self.toks[:n], slot)  # the slot holds exactly these tokens
            r = self.tr.save(slot, name)
        except RuntimeError as ex:  # the check goes on without it
            self.tr.note(slot, prompt=None, base=None, file=None)  # its content: not known
            self.stats["pin"] = {"error": str(ex)[:200]}
            return 0
        k = int(r.get("n_saved", n))
        if k > n:  # the slot held tokens past this context's: not a fork point of ours
            self.tr.forget(name)
            self.tr.note(slot, prompt=None, base=None, file=None)
            self.stats["pin"] = {"error": f"the slot holds {k} tokens, the context {n}"}
            return 0
        self.pinned, self.pinned_tokens, self.pin_file = k, list(self.toks[:k]), name
        self.pin_key = _key(self.pinned_tokens)  # a slot's content from this fork point is known by it
        # the slot holds the fork point now (a context that pins and writes no more, the clean
        # branch's, leaves it so); this context's next request notes it again
        self.tr.note(slot, prompt=None, base=self.pin_key, file=name)
        self.stats["pin"] = {"n": k, "ms": 1e3 * (time.perf_counter() - t0),
                             "save_ms": (r.get("timings") or {}).get("save_ms"),
                             "bytes": r.get("n_written")}
        return k

    def feed(self) -> None:
        """What is pending counts as seen: ``pin`` computes it (the clean branch's context)."""
        self.sent = len(self.toks)

    def share_cache_with(self, parent) -> None:
        self.parent = parent

    def generate(self, max_new: int, schema: dict | None = None, preempt: bool = False):
        p = self.parent
        if not self._loaded and p is not None and p.pin_file and \
                len(self.toks) > p.pinned and self.toks[:p.pinned] == p.pinned_tokens:
            self._loaded = True
            pk = _key(self.toks)
            slot = self._slot([("prompt", pk), ("base", p.pin_key)])
            if slot is not None:
                why = "prompt" if self.hint.get("prompt") == pk else \
                    "base" if self.hint.get("base") == p.pin_key else None
                if why:  # the slot already holds it: nothing to load
                    self.base, self.base_file = self.hint.get("base"), self.hint.get("file")
                    self.stats["restore"] = {"skipped": why}
                else:
                    t0 = time.perf_counter()
                    try:
                        r = self.tr.restore(slot, p.pin_file)
                        self.base, self.base_file = p.pin_key, p.pin_file
                        self.stats["restore"] = {
                            "n": r.get("n_restored"), "ms": 1e3 * (time.perf_counter() - t0),
                            "restore_ms": (r.get("timings") or {}).get("restore_ms")}
                    except RuntimeError as ex:  # the request recomputes what it lacks
                        self.stats["restore"] = {"error": str(ex)[:200]}
        yield from super().generate(max_new, schema, preempt)

    def close(self) -> None:
        if self.pin_file:
            self.tr.forget(self.pin_file)
            self.pin_file = None
        super().close()


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP over a UNIX socket (a server bound to a path: only who may open it is served)."""

    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


class LlamaCppPlain:
    """llama.cpp's llama-server: POST /completion with the prompt as token ids (no BOS is added
    to a prompt of ids), the banned tokens as ``logit_bias`` false (never sampled), the schema as
    ``json_schema``, and the output's token ids (``return_tokens``).

    Not streamed: in stream mode the server sends each token in a chunk of its own, and a token
    whose text ends inside a multi-byte character gets no chunk, so its id would be lost. A
    request is cut into requests of ``chunk`` tokens instead, each on the context so far (the
    slot holds it: one token to compute), and the reader may leave between them; a request with
    a schema is one request (its grammar starts with it).

    Slots: every context takes a slot of the server (-np) for its requests, from a pool shared by
    the controller processes on this host (a lock file per slot), so a check's slot is not the
    session's and a state loaded into it stays there; with no slot free the server picks one.
    Beside each lock file a hint (``note``, ``hint``): what the slot ran last and which fork
    point its content came from, written by the context that holds the slot, so the next
    context can take a slot that already holds what it needs (``acquire``). A hint is a guess
    about the server's state, never more: a wrong one costs recomputation only.
    ``save_dir``: the server's --slot-save-path as this side sees it (a local server): with it
    the transport saves and loads slots (PinnedPlainEngine) and removes the files it wrote.

    ``url``: http://host:port, or unix:/path/to/llama.sock for a server bound to a socket
    (--host /path/to/llama.sock). A server started with --api-key serves the holder of the key
    (ESCROW_LLAMA_API_KEY) only."""

    def __init__(self, url: str, save_dir: str | None = None, chunk: int = 64,
                 timeout: float = 3600, sink=None, lockdir: str | None = None):
        self.url, self.chunk, self.timeout = url, chunk, timeout
        if url.startswith("unix:"):
            self.sock_path, self.host, self.port = url[5:], None, None
        else:
            u = urlparse(url)
            self.sock_path, self.host, self.port = None, u.hostname, u.port
        self.save_dir = save_dir
        self.can_save = bool(save_dir)
        self.sink = sink if sink is not None else self
        self._n_slots = None
        self._held: dict[int, object] = {}
        self._lockdir = lockdir or ("/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
        self._key = "".join(c if c.isalnum() else "_" for c in url)

    # ------------------------------------------------------------------------- HTTP
    def _call(self, method: str, path: str, body: dict | None = None):
        head = {"Content-Type": "application/json"}
        key = os.environ.get("ESCROW_LLAMA_API_KEY")
        if key:
            head["Authorization"] = f"Bearer {key}"
        c = _UnixHTTPConnection(self.sock_path, self.timeout) if self.sock_path else \
            http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            c.request(method, path, None if body is None else json.dumps(body), head)
            r = c.getresponse()
            data = r.read()
        finally:
            c.close()
        try:
            d = json.loads(data)
        except ValueError:
            d = {"raw": data[:300].decode(errors="replace")}
        return r.status, d

    def _post(self, path: str, body: dict) -> dict:
        status, d = self._call("POST", path, body)
        if status != 200:
            raise RuntimeError(f"{path}: {status} {_error(d)}")
        return d

    # ------------------------------------------------------------------------ slots
    def n_slots(self) -> int:
        if self._n_slots is None:
            status, d = self._call("GET", "/props")
            self._n_slots = int(d.get("total_slots") or 1) if status == 200 else 1
        return self._n_slots

    def _path(self, k: int, ext: str) -> str:
        return f"{self._lockdir}/escrow_llama_{self._key}_slot{k}.{ext}"

    def _server_id(self):
        """The server, as far as this side can tell: one bound to a socket makes a new socket
        file when it starts, so a hint written for an earlier server is not used."""
        try:
            st = os.stat(self.sock_path)
            return f"{st.st_ino}.{st.st_mtime_ns}"
        except (OSError, TypeError):
            return None

    def hint(self, k: int) -> dict:
        """What was last noted for slot ``k`` ({}: nothing known)."""
        try:
            with open(self._path(k, "hint")) as f:
                d = json.load(f)
        except (OSError, ValueError):
            return {}
        if not isinstance(d, dict) or d.pop("server", None) != self._server_id():
            return {}
        return d

    def note(self, k: int, **hint) -> None:
        """What slot ``k`` holds now (by the context that holds the slot: one writer at a time;
        the file is replaced whole, so a reader never sees half of it)."""
        path = self._path(k, "hint")
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp, "w") as f:
                json.dump({**hint, "server": self._server_id()}, f)
            os.replace(tmp, path)
        except OSError:
            pass

    def acquire(self, want=()):
        """A free slot of the server for one context, or None (the server then picks).
        ``want``: (key, value) pairs, best first: a free slot whose hint has the first is taken
        before one whose hint has the second, and so on; of the rest, one that holds content of a
        fork point still in use (its file is there: another session's checks may want it) last,
        then in order."""
        import fcntl

        def rank(k):
            h = self.hint(k)
            f = h.get("file")
            return (next((i for i, (key, v) in enumerate(want)
                          if v is not None and h.get(key) == v), len(want)),
                    bool(f and self.save_dir and os.path.exists(os.path.join(self.save_dir, f))),
                    k)
        with _LOCK:
            free = [k for k in range(self.n_slots()) if k not in self._held]
            for k in sorted(free, key=rank):
                f = open(self._path(k, "lock"), "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:  # another context, here or in another process, has it
                    f.close()
                    continue
                self._held[k] = f
                return k
        return None

    def release(self, k: int) -> None:
        with _LOCK:
            f = self._held.pop(k, None)
        if f is not None:
            f.close()  # the lock goes with the file

    def prefill(self, prompt: list[int], slot: int) -> dict:
        """The slot computes these tokens and nothing more."""
        return self._post("/completion", {"prompt": list(prompt), "n_predict": 0,
                                          "id_slot": slot, "cache_prompt": True})

    def save(self, slot: int, name: str) -> dict:
        return self._post(f"/slots/{slot}?action=save", {"filename": name})

    def restore(self, slot: int, name: str) -> dict:
        return self._post(f"/slots/{slot}?action=restore", {"filename": name})

    def forget(self, name: str) -> None:
        if self.save_dir:
            try:
                os.remove(os.path.join(self.save_dir, name))
            except OSError:
                pass

    # ---------------------------------------------------------------------- requests
    def request(self, prompt, max_new, stop, ban, schema, sampling, logprobs, slot=None):
        sp = {"temperature": sampling.get("temperature", 0.0), "min_p": 0.0}
        sp.update({k: sampling[k] for k in ("top_p", "top_k") if k in sampling})
        seed = sampling.get("sampling_seed")
        base = {"stream": False, "return_tokens": True, "cache_prompt": True,
                "id_slot": -1 if slot is None else slot,
                "logit_bias": [[int(t), False] for t in ban], "n_probs": 1 if logprobs else 0,
                **sp}
        if schema is not None:
            base["json_schema"] = schema
        out, k = [], 0
        while len(out) < max_new:
            n = max_new - len(out) if schema is not None else min(self.chunk, max_new - len(out))
            body = {**base, "prompt": list(prompt) + out, "n_predict": n}
            if seed is not None:
                body["seed"] = int(seed) + k  # a chunk draws its own numbers
            status, d = self._call("POST", "/completion", body)
            if status != 200:
                msg = _error(d)
                if status in (400, 500, 503) and k == 0 and "context" in msg.lower():
                    # the engine turned the request down (the context is full): as SGLang's abort
                    self.sink.aborts = getattr(self.sink, "aborts", 0) + 1
                    self.sink.last_abort = msg[:300]
                    yield {"ids": [], "abort": msg[:300]}
                    return
                raise RuntimeError(f"/completion: {status} {msg}")
            ids = [int(t) for t in d.get("tokens") or []][:max_new - len(out)]
            c = {"ids": ids, "lp": _logprobs(d.get("completion_probabilities"), ids)
                 if logprobs else None}
            if k == 0:  # the request's own prompt; the later chunks continue its output
                c["prompt"] = d.get("tokens_evaluated")
                c["cached"] = (d.get("timings") or {}).get("cache_n")
            out += ids
            k += 1
            yield c
            if not ids or d.get("stop_type") != "limit" or d.get("truncated"):
                return


def _error(d: dict) -> str:
    e = d.get("error")
    return str(e.get("message") if isinstance(e, dict) else e or d.get("raw") or d)[:300]


def _logprobs(probs, ids):
    """The sampled tokens' logprobs, matched by id: a token the server reports no
    probability for (its text ends inside a character) gets None."""
    out, j = [], 0
    probs = probs or []
    for t in ids:
        if j < len(probs) and probs[j].get("id") == t:
            out.append(probs[j].get("logprob"))
            j += 1
        else:
            out.append(None)
    return out


class SGLangPlain:
    """Stock SGLang over HTTP: POST /generate with ``input_ids``, the output's ``output_ids``
    streamed back. No launch flag of escrow's is needed (no custom logit processor, no streaming
    session). A server started with --api-key serves the holder of the key only; it comes from
    ESCROW_SGL_API_KEY. ``sink``: where requests the server ended itself are counted
    (``aborts``, ``last_abort``), this object by default."""

    def __init__(self, url: str, sink=None, timeout: float = 3600):
        u = urlparse(url)
        self.host, self.port, self.timeout = u.hostname, u.port, timeout
        self.sink = sink if sink is not None else self
        self._bias: dict[tuple, dict] = {}

    def request(self, prompt, max_new, stop, ban, schema, sampling, logprobs):
        bias = self._bias.get(tuple(ban))
        if bias is None:
            bias = self._bias[tuple(ban)] = {str(t): BAN for t in ban}
        sp = {**sampling, "max_new_tokens": max_new, "stop_token_ids": list(stop),
              "skip_special_tokens": False, "no_stop_trim": True, "logit_bias": bias}
        if schema is not None:
            sp["json_schema"] = json.dumps(schema)
        body = {"input_ids": prompt, "sampling_params": sp, "stream": True}
        if logprobs:
            body["return_logprob"] = True
        head = {"Content-Type": "application/json"}
        from escrow.engine.sgl_launch import api_key  # (the key's file, else ESCROW_SGL_API_KEY)
        key = api_key()
        if key:
            head["Authorization"] = f"Bearer {key}"
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            c.request("POST", "/generate", json.dumps(body), head)
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"/generate: {r.status} {r.read()[:300]!r}")
            n = 0  # output tokens handed on so far
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                d = json.loads(data)
                mi = d.get("meta_info") or {}
                fr = mi.get("finish_reason")
                abort = None
                if "error" in d or (isinstance(fr, dict) and fr.get("type") == "abort"):
                    abort = str(d.get("error") or fr.get("message"))[:300]
                    self.sink.aborts = getattr(self.sink, "aborts", 0) + 1
                    self.sink.last_abort = abort
                ids = [int(t) for t in d.get("output_ids") or []]
                lp = [None if x[0] is None else float(x[0])
                      for x in mi.get("output_token_logprobs") or []]
                # a chunk holds the request's whole output so far (the default) or its new
                # tokens alone (--incremental-streaming-output): told apart by the count
                if n and len(ids) == mi.get("completion_tokens"):
                    ids, lp = ids[n:], lp[n:]
                n += len(ids)
                yield {"ids": ids, "lp": lp or None, "prompt": mi.get("prompt_tokens"),
                       "cached": mi.get("cached_tokens"), "abort": abort}
        finally:
            c.close()  # left early: the server sees the connection close and aborts the request


class VLLMPlain:
    """Stock vLLM in the controller's process (escrow.engine.vllm_engine.VLLMCore without the
    plugin): ``AsyncLLM.generate`` on a prompt of token ids. No endpoint is opened, so only
    this process reaches the engine."""

    def __init__(self, core):
        self.c = core

    def request(self, prompt, max_new, stop, ban, schema, sampling, logprobs):
        import asyncio
        import queue
        import uuid

        from vllm import SamplingParams, TokensPrompt
        from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
        more = {k: sampling[k] for k in ("top_p", "top_k") if k in sampling}
        sp = SamplingParams(
            temperature=sampling.get("temperature", 0.0), seed=sampling.get("sampling_seed"),
            max_tokens=max_new, stop_token_ids=list(stop), skip_special_tokens=False,
            output_kind=RequestOutputKind.DELTA, logit_bias={int(t): BAN for t in ban},
            logprobs=1 if logprobs else None, **more,
            structured_outputs=None if schema is None else StructuredOutputsParams(json=schema))
        rid, outq = uuid.uuid4().hex, queue.Queue()

        async def run():
            try:
                async for out in self.c.engine.generate(
                        prompt=TokensPrompt(prompt_token_ids=list(prompt)), sampling_params=sp,
                        request_id=rid):
                    outq.put(out)
            except Exception as ex:  # the reader gets it
                outq.put(ex)
            outq.put(None)
        asyncio.run_coroutine_threadsafe(run(), self.c.loop)
        done = False
        try:
            while True:
                out = outq.get()
                if out is None or isinstance(out, Exception):
                    done = True
                    if out is not None:
                        raise out
                    return
                comp = out.outputs[0]
                ids = [int(t) for t in comp.token_ids]
                lp = [d[t].logprob for t, d in zip(ids, comp.logprobs)] \
                    if logprobs and comp.logprobs else None
                yield {"ids": ids, "lp": lp, "cached": getattr(out, "num_cached_tokens", None),
                       "prompt": len(out.prompt_token_ids) if out.prompt_token_ids else None}
        finally:
            if not done:  # left early: the request is aborted and what is left of it drained
                self.c.run(self.c.engine.abort(rid))
                while outq.get() is not None:
                    pass
