"""The SGLang state back end: the controller's engine calls on an SGLang server (streaming).

The server runs the escrow plugin (escrow.engine.sgl_patch, ESCROW_SGL_PATCH=1) and the gate
(escrow.engine.sgl_gate). One ``SGLEngine`` is one controller session on it: an SGLang
streaming session (its KV record and recurrent-state slot live across requests), a row of
the gate table, and the context as the controller sees it.

The context is ``toks``; the first ``fed`` of them are in the server's KV and state, the rest
are pending and go out with the next request (an insertion is one extend of the running
session: H3). A request feeds the pending tokens and decodes. The server's context after it
is every token of it, the last one sampled included, though that one has no KV yet: the next
request's input is appended after it (SGLang's streaming append). So the server's context is
``toks[:fed]`` and one more token (``extra``): the last one sampled (``same``: it is
``toks[fed]``, not sent again) or the gate's forced <|im_end|> (``gate``: not in ``toks``,
cut off with ``offset``). The gate may stop a request at a safe point: its <|im_end|> is
dropped and the model's own choice at that point is kept (``choice``), to be the next token
if the main line goes on there. ``plan_request`` makes the server's context ``toks``
exactly at every request; the stream mock (escrow.engine.mock) runs the same plan against a
model of SGLang's context assembly and asserts it.

CHECKPOINT copies the session's recurrent-state slot on the server (H5; a pure Transformer
needs none: the KV prefix is kept) and records (len, fed, slot, choice). RESTORE copies the
slot back and cuts the server's context to ``fed`` with the next request (H4, ``offset``);
the pending tokens of the checkpoint are sent again. ``state_hash`` hashes the server's KV
prefix and state with the pending tokens.

PIN makes what the server has fed a fork point: the plugin publishes it into SGLang's
prefix cache under the session's own lock, so a fresh context on the same tokens (the
counterfactual's) starts there instead of recomputing; the context is never cut below it.

On a server whose plugin has frames (``ping``: ``frames``), a CHECKPOINT right after a gate
stop takes the frame the gate copied at the stop (no round trip), and a RESTORE and the
frees ride on the session's next request; a hash or a copy first sends what is pending over
the control socket. With SGLang's overlap scheduler the server may already have fed the last
sampled token (its committed length, from ``save``, is one more than ``fed``); the
checkpoint then records it as fed.
"""

import hashlib
import http.client
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from escrow import sampling
from escrow.engine import sgl_gate as G

def plan_request(toks: list, fed: int, extra: str | None, offset: int | None):
    """The next request of a streaming session: (offset, input ids, tokens the server
    extends). The server's context then is ``context[:offset] + input`` (or ``context +
    input`` without an offset), which is ``toks``."""
    if offset is not None:  # cut back (RESTORE, a call cut): the KV past it is dropped
        return offset, toks[offset:], len(toks) - offset
    if extra == "same":  # the server holds toks[fed] already, without its KV
        return None, toks[fed + 1:], len(toks) - fed
    if extra == "gate":  # the server holds the gate's <|im_end|> there: cut it off
        return fed, toks[fed:], len(toks) - fed
    return None, toks[fed:], len(toks) - fed


SENTENCE_END = (".", "!", "?", "\n", "。", "！", "？", ":", ";")


def gate_processor() -> str:
    """The gate as SGLang's custom_logit_processor string (a class reference, loaded by the
    server's dill from escrow.engine.sgl_gate)."""
    import pickle
    return json.dumps({"callable": pickle.dumps(G.EscrowGate).hex()})


def sentence_end_table(tok, path: str) -> str:
    """Which token ids end a sentence (the safe point), saved for the gate."""
    if not os.path.exists(path):
        ends = np.zeros(tok.vocab_size, dtype=bool)
        for i in range(tok.vocab_size):
            try:
                s = tok.piece(i)
            except Exception:
                continue
            if s.rstrip(" ").endswith(SENTENCE_END):
                ends[i] = True
        np.save(path, ends)
    return path


def json_schema(schema: dict) -> dict:
    """escrow's q.extract schema as a JSON schema SGLang's grammar backend takes (every
    property required, nothing else)."""
    if schema.get("type") == "object":
        props = {k: json_schema(v) for k, v in schema.get("properties", {}).items()}
        return {"type": "object", "properties": props, "required": list(props),
                "additionalProperties": False}
    return dict(schema)


class SGLServer:
    def __init__(self, url: str = "http://127.0.0.1:30000", ctl: str = "/tmp/escrow_sgl.sock",
                 gate: str | None = None, slots: int = 512):
        u = urlparse(url)
        self.url, self.host, self.port = url, u.hostname, u.port
        self.ctl_path = ctl
        self.gate_path = gate or f"/dev/shm/escrow_gate_{self.port}"
        G.table(self.gate_path, slots, create=True)
        self.table = G.table(self.gate_path)
        self._free = list(range(slots))
        self._lock = threading.Lock()

    def caps(self) -> dict:
        """What the server's plugin offers (its ``ping``): frames, decode_resume, hybrid."""
        if getattr(self, "_caps", None) is None:
            try:
                self._caps = self.ctl("ping")
            except (OSError, RuntimeError):
                self._caps = {}
        return self._caps

    # --------------------------------------------------------------------------- HTTP
    def _conn(self, timeout: float = 3600) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _headers(self) -> dict:
        """The server may be started with an API key: only a holder of the key (the
        controller service) is served. The key comes from the file ESCROW_SGL_API_KEY_FILE names,
        else from ESCROW_SGL_API_KEY (escrow.engine.sgl_launch.api_key)."""
        from escrow.engine.sgl_launch import api_key
        h = {"Content-Type": "application/json"}
        key = api_key()
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def get(self, path: str):
        c = self._conn(10)
        try:
            c.request("GET", path, headers=self._headers())
            r = c.getresponse()
            body = r.read()
            return body if r.status == 200 else None
        finally:
            c.close()

    def post(self, path: str, body: dict):
        c = self._conn()
        try:
            c.request("POST", path, json.dumps(body), self._headers())
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise RuntimeError(f"{path}: {r.status} {data[:300]!r}")
            try:
                return json.loads(data)
            except ValueError:
                return data.decode()
        finally:
            c.close()

    def stream(self, body: dict):
        """POST /generate with stream: every chunk's dict."""
        c = self._conn()
        try:
            c.request("POST", "/generate", json.dumps({**body, "stream": True}),
                      self._headers())
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"/generate: {r.status} {r.read()[:300]!r}")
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
                # a request the server ended itself (e.g. the context is full): counted,
                # so a driver can tell an empty answer from the model's own
                fr = (d.get("meta_info") or {}).get("finish_reason")
                if "error" in d or (isinstance(fr, dict) and fr.get("type") == "abort"):
                    self.aborts = getattr(self, "aborts", 0) + 1
                    self.last_abort = str(d.get("error") or fr.get("message"))[:300]
                yield d
        finally:
            c.close()

    def generate(self, body: dict) -> dict:
        return self.post("/generate", {**body, "stream": False})

    def ctl(self, op: str, **kw) -> dict:
        """A command to the plugin in the scheduler (H5), answered when it has run."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(self.ctl_path)
            f = s.makefile("rwb")
            f.write((json.dumps({"op": op, **kw}) + "\n").encode())
            f.flush()
            r = json.loads(f.readline())
        finally:
            s.close()
        if "error" in r:
            raise RuntimeError(f"ctl {op}: {r['error']}")
        return r

    def open_session(self) -> str:
        r = self.post("/open_session", {"capacity_of_str_len": 1 << 30, "streaming": True})
        return r if isinstance(r, str) else r.get("session_id", r)

    def close_session(self, sid: str) -> None:
        try:
            self.post("/close_session", {"session_id": sid})
        except RuntimeError:
            pass

    def gate_slot(self) -> int:
        with self._lock:
            s = self._free.pop(0)
        self.table[s] = 0
        return s

    def free_slot(self, s: int) -> None:
        self.table[s] = 0
        with self._lock:
            self._free.append(s)


class SGLEngine:
    streaming = True

    def __init__(self, server: SGLServer, adapter, hybrid: bool, sent_end: str,
                 wait: int = 32, temperature: float = 0.0):
        self.s, self.a = server, adapter
        self.hybrid = hybrid
        self.can_cut = not hybrid  # a call block can be cut back on the KV alone
        self.sid = server.open_session()
        self.slot = server.gate_slot()
        self.toks: list[int] = []
        self.fed = 0
        self.extra = None    # the server's token past toks[:fed]: "same", "gate" or none
        self.offset = None   # the server's context is cut back to this with the next request
        self.choice = None   # the model's own next token at the end of the context, if known
        self.stopped = False  # the last request was stopped by the gate
        caps = server.caps()
        self.frames = bool(caps.get("frames")) and hybrid  # gate frames, piggybacked restores
        self.can_pin = bool(caps.get("pin"))
        self.pinned = 0  # the fork point's length (pin): the context is never cut below it
        self._gate_frame = None   # (frame id, context length it holds) from the last gate stop
        self._restore_slot = None  # a RESTORE for the next request to carry
        self._free: list[int] = []  # frames for the next request (or a flush) to free
        self.params = {"gate": server.gate_path, "slot": self.slot, "banned": adapter.banned,
                       "sent_end": sent_end, "wait": wait, "im_end": adapter.im_end,
                       "call_open": adapter.call_open, "call_close": adapter.call_close}
        if caps.get("decode_resume"):
            self.params["escrow_decode"] = True  # a 1-token continuation runs as a decode step
        self.temperature = temperature
        # a request without a schema follows escrow.sampling (greedy unless configured)
        self.sampled = True
        # a main-line request of one token is sampled too: a replayer asks for exactly the
        # tokens a logged request wrote, and a turn of one token was sampled when it was written
        # (its request asked for more). Off: a one-token request is a feed, its token dropped.
        self.sample_one = False
        # the server returns each output token's logprob; the last request's are in
        # stats["out_logprobs"] (the repeat check compares two checks bit for bit)
        self.logprobs = False
        self.proc = gate_processor()
        # prompt_sum / cached_sum: every request's whole context as the server counts it
        # (an API's prompt tokens) and what of it the server already had (the session's own KV,
        # the prefix cache); prompt_sum - cached_sum is the prefill it computed
        self.stats = {"requests": 0, "prefill_tokens": 0, "decode_tokens": 0, "ctl_ms": [],
                      "request_s": 0.0, "gate_frames": 0, "piggybacked": 0,
                      "prompt_sum": 0, "cached_sum": 0}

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

    def _ctl(self, op, **kw):
        t0 = time.perf_counter()
        r = self.s.ctl(op, sid=self.sid, **kw)
        self.stats["ctl_ms"].append(1e3 * (time.perf_counter() - t0))
        return r

    def _flush(self) -> None:
        """What rides on the next request, sent now (before a copy or a hash of the state)."""
        if self._restore_slot is not None:
            self._ctl("restore", slot=self._restore_slot)
            self._restore_slot = None
        if self._free:
            self._ctl("free", slots=self._free)
            self._free = []

    def checkpoint(self):
        slot = -1
        if self.hybrid and self.fed:
            gf, self._gate_frame = self._gate_frame, None
            if gf and self._restore_slot is None and self.extra == "gate" and gf[1] == self.fed:
                slot = gf[0]  # the gate copied the state at the stop: no round trip
                self.stats["gate_frames"] += 1
            else:
                if gf:
                    self._free.append(gf[0])
                self._flush()
                r = self._ctl("save")
                slot, c = r["slot"], r.get("committed")
                if c is not None and self.extra == "same" and c == self.fed + 1:
                    # the overlap scheduler fed the last sampled token already: the state
                    # copied holds it
                    self.fed, self.extra = c, None
        return {"n": len(self.toks), "fed": self.fed, "slot": slot, "choice": self.choice}

    def pin(self) -> int:
        """s_fork, the fork point at the last trusted token: what the server has fed of the
        context so far is published into its prefix cache and held there until the session
        closes (the plugin's ``pin``), so a fresh context on the same tokens (the
        counterfactual) starts from it, the KV shared and a hybrid model's state at that point
        copied. The length pinned; 0 if the server cannot (an old plugin, the overlap
        scheduler's state buffers) or has fed nothing."""
        if not self.can_pin or self.fed == 0:
            return 0
        self._flush()
        upto = self.fed + (1 if self.extra == "same" else 0)
        try:
            r = self._ctl("pin", n=upto, tokens=self.toks[:upto])
        except RuntimeError as ex:  # e.g. no state slot to copy into: the check goes on without
            self.stats["pin"] = {"error": str(ex)[:200]}
            return 0
        self.pinned = int(r["n"])
        self.stats["pin"] = {"n": self.pinned, "new": r.get("new"),
                             "ms": self.stats["ctl_ms"][-1]}
        return self.pinned

    def feed(self) -> None:
        """What is pending is fed and nothing the model would write after it is kept: one
        request that decodes one token, which is dropped (the server holds it past the context,
        without its KV; the next request cuts it off, as it does a gate's <|im_end|>). For a
        context nobody decodes on: the clean branch, fed as trusted turns arrive and pinned at
        its end (``pin``)."""
        n = len(self.toks)
        if self.fed == n and self.extra != "same" and self.offset is None:
            return  # nothing pending
        got = [t for t in self.generate(1)]
        if len(self.toks) != n + 1 or len(got) != 1:
            raise RuntimeError("the feed request gave no token")
        del self.toks[n:]
        self.fed, self.extra, self.choice, self.stopped = n, "gate", None, False

    def _no_cut_below_pin(self, n: int) -> None:
        if n < self.pinned:
            raise RuntimeError(f"cut back to {n} tokens, below the fork point ({self.pinned})")

    def restore(self, h) -> None:
        if "cut" in h:  # a call block cut back (KV only)
            n = h["cut"]
            self._no_cut_below_pin(n)
            if n < self.fed or (n == self.fed and self.extra):
                self.offset = n if self.offset is None else min(self.offset, n)
                self.fed, self.extra = n, None
            del self.toks[n:]
            self.choice = None
            return
        if self._gate_frame:  # a frame of a stop nobody checkpointed
            self._free.append(self._gate_frame[0])
            self._gate_frame = None
        if self.fed != h["fed"]:  # requests ran since: the server's context and state go back
            self._no_cut_below_pin(h["fed"])
            if h["slot"] >= 0:
                if self.frames:
                    self._restore_slot = h["slot"]  # with the next request
                else:
                    self._ctl("restore", slot=h["slot"])
            elif self.hybrid and h["fed"]:
                raise RuntimeError("no state saved for this checkpoint")
            if h["fed"] == 0:  # back to an empty session
                self.s.close_session(self.sid)
                self.sid, self.offset = self.s.open_session(), None
            else:
                self.offset = h["fed"] if self.offset is None else min(self.offset, h["fed"])
            self.fed, self.extra = h["fed"], None
        del self.toks[h["n"]:]
        self.choice = h["choice"]

    def release(self, h) -> None:
        if h.get("slot", -1) >= 0:
            if self.frames:
                self._free.append(h["slot"])  # after the restore it may be carrying
            else:
                self._ctl("free", slot=h["slot"])
            h["slot"] = -1

    def state_hash(self) -> str:
        self._flush()
        r = self._ctl("hash", n=self.fed) if self.fed else {"hash": ""}
        m = hashlib.sha256((r["hash"] + json.dumps(self.toks[self.fed:])).encode())
        m.update(str(len(self.toks)).encode())
        return m.hexdigest()

    def set_gate(self, level: int) -> None:
        self.s.table[self.slot, G.FLAG] = level
        self.s.table[self.slot, G.WANT] = int(bool(level) and self.frames)

    def gate_from(self, pos: int) -> None:
        """An event known to come at context length ``pos`` (a scheduled event): the gate
        counts the flag only from there, wherever the server is ahead of the controller."""
        self.s.table[self.slot, G.FROM] = pos

    def close(self) -> None:
        if self._gate_frame:
            self._free.append(self._gate_frame[0])
            self._gate_frame = None
        self._restore_slot = None
        if self._free:
            try:
                self._ctl("free", slots=self._free)
            except (OSError, RuntimeError):
                pass
            self._free = []
        self.s.close_session(self.sid)
        self.s.free_slot(self.slot)

    # ----------------------------------------------------------------------- decoding
    def generate(self, max_new: int, schema: dict | None = None, preempt: bool = False):
        """The model writes: the pending tokens are fed and up to max_new tokens decoded;
        yields each token as it comes. A token the gate forced is not yielded."""
        if max_new <= 0:
            return
        if self.choice is not None:  # the model's own token here is already known
            t, self.choice = self.choice, None
            self.toks.append(t)
            yield t
            max_new -= 1
            if max_new <= 0 or t == self.a.im_end:
                return
        off, inp, ext = plan_request(self.toks, self.fed, self.extra, self.offset)
        assert ext > 0, "a request needs at least one token to feed"
        t = self.s.table
        t[self.slot, G.WAITED] = t[self.slot, G.STOPPED] = 0
        t[self.slot, G.CHOICE] = -1
        t[self.slot, G.FRAME] = t[self.slot, G.FRAME_POS] = 0
        if self._gate_frame:  # a frame of a stop nobody checkpointed
            self._free.append(self._gate_frame[0])
            self._gate_frame = None
        cp = {**self.params, "preempt": bool(preempt and self.can_cut)}
        if not self.fed:
            # a session's first request continues nothing: it never runs as a decode step.
            # Else a fresh context whose prompt is cached but for its last token (the repeat
            # check, a check asked again) ran as decode or as extend depending on what else was
            # in the prefill batch, and its numbers with it.
            cp.pop("escrow_decode", None)
        if self._restore_slot is not None or self._free:  # applied before the extend
            cp["escrow_restore"] = self._restore_slot or 0
            cp["escrow_free"] = list(self._free)
            self._restore_slot, self._free = None, []
            self.stats["piggybacked"] += 1
        sp = {"temperature": self.temperature, "max_new_tokens": max_new,
              "stop_token_ids": [self.a.im_end], "skip_special_tokens": False,
              "no_stop_trim": True, "custom_params": cp}
        if schema is not None:
            sp["json_schema"] = json.dumps(json_schema(schema))
        elif self.sampled and (max_new > 1 or self.sample_one):  # a main-line turn; a
            sp.update(sampling.params())   # check has a schema, a feed's one token is dropped
        body = {"input_ids": inp, "sampling_params": sp, "custom_logit_processor": self.proc,
                "session_params": {"id": self.sid, **({"offset": off} if off else {})}}
        if self.logprobs:
            body["return_logprob"] = True
        self.stats["requests"] += 1
        self.stats["prefill_tokens"] += ext
        t0 = time.perf_counter()
        held = None  # one token held back: the last one may be the gate's
        n = 0
        lps, n_out = [], 0  # the output tokens' logprobs
        want, seen = len(self.toks), None  # the context check: the server's prompt is toks
        for chunk in self.s.stream(body):
            mi = chunk.get("meta_info") or {}
            if seen is None and "prompt_tokens" in mi:
                seen = mi["prompt_tokens"]
                self.stats["cached_tokens"] = mi.get("cached_tokens")
                self.stats["prompt_sum"] += int(seen)
                self.stats["cached_sum"] += int(mi.get("cached_tokens") or 0)
                if seen != want:
                    self.stats.setdefault("context_mismatch", []).append(
                        {"request": self.stats["requests"], "server": seen, "controller": want})
            n_out += len(chunk.get("output_ids") or [])
            ol = mi.get("output_token_logprobs") if self.logprobs else None
            if ol:  # this chunk's tokens (incremental output), or all so far
                vals = [None if x[0] is None else float(x[0]) for x in ol]
                lps = vals if len(vals) == n_out else lps + vals
            for tok in chunk.get("output_ids") or []:
                if held is not None:
                    self.toks.append(held)
                    yield held
                held = int(tok)
                n += 1
        self.stats["request_s"] += time.perf_counter() - t0
        self.stats["decode_tokens"] += n
        # the request as the server ran it: tokens fed (after a cut back to ``off``), what
        # of the context it had cached, tokens out, whether it may run as a decode step
        self.stats.setdefault("reqlog", []).append(
            {"n_in": ext, "off": off, "cached": self.stats.get("cached_tokens"), "out": n,
             "decode": bool(cp.get("escrow_decode")), "schema": schema is not None})
        if self.logprobs:
            self.stats["out_logprobs"] = lps
        self.offset = None
        self.stopped = bool(t[self.slot, G.STOPPED])
        if held is not None and not (self.stopped and held == self.a.im_end):
            self.toks.append(held)
            # the last token sampled has no KV yet; the server's context holds it
            self.fed, self.extra = len(self.toks) - 1, "same"
            self.stopped = False
            yield held
        elif held is not None:  # the gate's <|im_end|>: never fed, dropped; the model's own
            self.fed, self.extra = len(self.toks), "gate"  # choice is kept
            self.choice = int(t[self.slot, G.CHOICE]) if self.stopped else None
            if self.stopped and int(t[self.slot, G.FRAME]) > 0:
                self._gate_frame = (int(t[self.slot, G.FRAME]), int(t[self.slot, G.FRAME_POS]))
        else:  # nothing came back (an aborted request): the server's context is unknown past
            self.fed, self.extra = len(self.toks) - ext, None  # the KV it had
            self.offset = self.fed or None
