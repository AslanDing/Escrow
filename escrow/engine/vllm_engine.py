"""The vLLM state back end: the controller's engine calls on vLLM (streaming, in this process).

``VLLMCore`` is one vLLM AsyncLLM (its engine core and worker in their own processes, the
escrow plugin in them: escrow.engine.vllm_patch), run on an asyncio loop in a thread of its own.
``VLLMEngine`` is one controller session on it: one resumable vLLM request that lives across
turns (vLLM's streaming input), a row of the gate table, and the context as the controller
sees it, with the same semantics as escrow.engine.sgl.SGLEngine: ``fed`` tokens are in the
engine, the rest pending; every turn is one input chunk (its prompt: the pending tokens) and
decodes until <|im_end|> or the gate stops it; the last token sampled is pending.
"""

import asyncio
import hashlib
import json
import os
import queue
import threading
import time
import uuid

from escrow.engine import sgl_gate as G
from escrow.models import pinned
from escrow.engine.sgl import json_schema


class VLLMCore:
    def __init__(self, model: str, gpu_memory_utilization: float = 0.75,
                 max_model_len: int = 16384, slots: int = 512, max_num_seqs: int = 32,
                 prefix_caching: bool = False, plugin: bool = True, **kw):
        # prefix_caching: vLLM's prefix cache on. Each session then has a cache salt of
        # its own, shared only with its checks (VLLMEngine.share_cache_with), so a check's
        # context finds the session's blocks up to the first untrusted token and nothing of
        # another session's; the base back end's plain requests share the cache as a deployed
        # one would
        self.prefix_caching = prefix_caching
        # plugin False: a stock vLLM (the base back end, escrow.engine.plain.VLLMPlain): nothing
        # of escrow in its processes, its default model runner, no gate table
        self.plugin = plugin
        os.environ["ESCROW_VLLM_PATCH"] = "1" if plugin else "0"
        if not plugin and "VLLM_PLUGINS" not in os.environ:
            # where escrow is installed in vLLM's venv its entry point is found all the same:
            # vLLM is told to load every plugin but that one, so its processes never import it
            from importlib.metadata import entry_points
            os.environ["VLLM_PLUGINS"] = ",".join(
                e.name for e in entry_points(group="vllm.general_plugins") if e.name != "escrow")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        hooks = {}
        if plugin:
            # the V1 model runner: the gate is a V1 logits processor (vllm.v1.sample) and the
            # worker extension reads its request states; 0.33's default V2 runner has its own
            # processor interface (vllm.v1.worker.gpu.sample.logits_processor)
            os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
            hooks = {"logits_processors": ["escrow.engine.vllm_patch:EscrowGate"],
                     "worker_extension_cls": "escrow.engine.vllm_patch.EscrowWorker"}
        # greedy decoding needs no top-k / top-p kernel: PyTorch's sampler, no JIT build
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        if plugin and prefix_caching and "prefix_match_unit" not in kw:
            # a cache hit may land on any multiple of this many tokens, not only on a
            # block's end (832 tokens for Qwen3.5-27B on an RTX PRO 6000): what lets a check find
            # the state VLLMEngine.pin_at stored at the clean prefix's end. vLLM stores a hybrid
            # model's state at block ends and at the end of each request's prompt; the unit
            # changes where a hit may land, not what is stored. The stock engine of the basic
            # backend (plugin False) keeps vLLM's default
            kw["prefix_match_unit"] = int(os.environ.get("ESCROW_VLLM_MATCH_UNIT", "16"))
        self.prefix_match_unit = kw.get("prefix_match_unit")
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        args = AsyncEngineArgs(
            model=model, revision=pinned(model), enable_prefix_caching=prefix_caching,
            gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
            # a hybrid base needs a state block per sequence: 128 (the default) do not fit
            # on a 16 GB card next to Qwen3.5-4B (89 did)
            max_num_seqs=max_num_seqs, **hooks, **kw)
        self.engine = self.run(self._make(AsyncLLM, args))
        if not plugin:
            self.ping = {}
            return
        self.gate_path = f"/dev/shm/escrow_gate_vllm_{os.getpid()}"
        G.table(self.gate_path, slots, create=True)
        self.table = G.table(self.gate_path)
        self._free = list(range(slots))
        self._lock = threading.Lock()
        self.ping = self.rpc("escrow_ping")

    @staticmethod
    async def _make(cls, args):
        return cls.from_engine_args(args)

    def run(self, coro, timeout: float | None = None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def rpc(self, method: str, *args):
        """A escrow method of the worker (vLLM's collective_rpc); the first worker's answer."""
        return self.run(self.engine.collective_rpc(method, args=args))[0]

    def gate_slot(self) -> int:
        with self._lock:
            s = self._free.pop(0)
        self.table[s] = 0
        return s

    def free_slot(self, s: int) -> None:
        self.table[s] = 0
        with self._lock:
            self._free.append(s)

    def shutdown(self) -> None:
        # AsyncLLM.shutdown stops the engine core before it cancels its output handler, which
        # then sees the core gone and logs an EngineDeadError; the handler is stopped first
        try:
            self.run(self._stop_output_handler(self.engine), timeout=10)
        except Exception:
            pass
        self.engine.shutdown()

    @staticmethod
    async def _stop_output_handler(engine) -> None:
        h = getattr(engine, "output_handler", None)
        if h is not None and not h.done():
            h.cancel()
            try:
                await h
            except BaseException:
                pass


class VLLMEngine:
    streaming = True

    def __init__(self, core: VLLMCore, adapter, hybrid: bool, sent_end: str, wait: int = 32):
        self.c, self.a = core, adapter
        self.hybrid = hybrid
        self.can_cut = not hybrid
        self.sid = uuid.uuid4().hex
        # with the core's prefix cache on: the session's cache salt (its blocks are found
        # by its own checks only)
        self.salt = uuid.uuid4().hex if getattr(core, "prefix_caching", False) else None
        # a hybrid model with the prefix cache on (vLLM's "align" mode): vLLM keeps the
        # recurrent state at block boundaries only and moves it between blocks as the request
        # grows, so the state is not copied aside at a checkpoint; a restore ends the
        # session's request and the next turn opens a new one on the whole context, the
        # prefix cache (the session's salt) giving back what is cached up to the last block
        # boundary (``_reopen``)
        self.align = hybrid and self.salt is not None
        self.logprobs = False
        self.slot = core.gate_slot()
        self.toks: list[int] = []
        self.fed = 0
        self.offset = None
        self.choice = None
        self.stopped = False
        self.params = {"gate": core.gate_path, "slot": self.slot, "banned": adapter.banned,
                       "sent_end": sent_end, "wait": wait, "im_end": adapter.im_end,
                       "call_open": adapter.call_open, "call_close": adapter.call_close}
        self.inq: asyncio.Queue | None = None
        self.outq: "queue.Queue" = queue.Queue()
        self.task = None
        self.stats = {"requests": 0, "prefill_tokens": 0, "decode_tokens": 0, "ctl_ms": [],
                      "request_s": 0.0}

    # ------------------------------------------------------------------ the session
    def _open(self, first) -> None:
        """The resumable request: its input chunks come from ``inq``, its outputs go to
        ``outq`` (the controller's thread reads them). Its base sampling params are the first
        chunk's: vLLM's worker keeps a request's params from its first chunk, and the gate
        reads its settings there."""
        self.inq = asyncio.Queue()

        async def inputs():
            while True:
                item = await self.inq.get()
                if item is None:
                    return
                yield item

        async def run():
            sp = first.sampling_params.clone()
            sp.structured_outputs = None
            try:
                async for out in self.c.engine.generate(prompt=inputs(), sampling_params=sp,
                                                       request_id=self.sid):
                    self.outq.put(out)
            except Exception as ex:  # the controller's read gets it
                self.outq.put(ex)
            self.outq.put(None)
        self.c.loop.call_soon_threadsafe(self.inq.put_nowait, first)
        self.task = asyncio.run_coroutine_threadsafe(run(), self.c.loop)

    def _send(self, item) -> None:
        if self.inq is None:
            self._open(item)
        else:
            self.c.loop.call_soon_threadsafe(self.inq.put_nowait, item)

    def share_cache_with(self, parent) -> None:
        """A check's context: it reads the parent session's cached blocks (the
        counterfactual's fork; vLLM keeps them while the session's request lives)."""
        if getattr(parent, "salt", None):
            self.salt = parent.salt

    def pin_at(self, n: int) -> int:
        """The fork point at the last trusted token (the controller calls it at the first
        DATA token, with that token's position): one request of this session's salt on the
        first ``n`` tokens of the context, which decodes one token that is dropped. vLLM stores
        the model's state at the end of a request's prompt (a hybrid model's recurrent state
        too, with the prefix cache on), so a check's context, which starts with these tokens,
        finds the KV and the state there and computes its question alone. The session's own
        request is not touched. The length pinned (vLLM keeps it on the match unit, at most
        ``n``); 0 without the prefix cache or on an empty context."""
        if self.salt is None or n <= 0:
            return 0
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        sp = SamplingParams(temperature=0.0, max_tokens=1, skip_special_tokens=False,
                            output_kind=RequestOutputKind.FINAL_ONLY)
        ids = list(self.toks[:n])
        t0 = time.perf_counter()

        async def run():
            last = None
            async for out in self.c.engine.generate(prompt=self._prompt(ids), sampling_params=sp,
                                                   request_id=uuid.uuid4().hex):
                last = out
            return last
        try:
            out = self.c.run(run(), 300)
        except Exception as ex:  # the checks go on without it
            self.stats["pin"] = {"error": str(ex)[:200]}
            return 0
        cached = getattr(out, "num_cached_tokens", None)
        unit = getattr(self.c, "prefix_match_unit", None) or 1
        self.pinned = n // unit * unit
        self.stats["pin"] = {"n": n, "kept": self.pinned, "cached": cached,
                             "ms": 1e3 * (time.perf_counter() - t0)}
        return self.pinned

    def pin(self) -> int:
        """The fork point at the end of the context (a branch's, fed with ``feed``)."""
        return self.pin_at(len(self.toks))

    def feed(self) -> None:
        """Nothing to do: ``pin`` computes the context in its own request."""

    def _prompt(self, ids: list[int]):
        from vllm import TokensPrompt
        if self.salt:
            return TokensPrompt(prompt_token_ids=ids, cache_salt=self.salt)
        return TokensPrompt(prompt_token_ids=ids)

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

    def _rpc(self, method, *args):
        t0 = time.perf_counter()
        r = self.c.rpc(method, *args)
        self.stats["ctl_ms"].append(1e3 * (time.perf_counter() - t0))
        return r

    def checkpoint(self):
        slot = self._rpc("escrow_save", self.sid) if self.hybrid and self.fed and not self.align             else -1
        return {"n": len(self.toks), "fed": self.fed, "slot": slot, "choice": self.choice}

    def restore(self, h) -> None:
        if "cut" in h:
            n = h["cut"]
            if n < self.fed:
                self.offset = n if self.offset is None else min(self.offset, n)
                self.fed = n
            del self.toks[n:]
            self.choice = None
            return
        if self.fed != h["fed"]:
            if self.align:
                self._reopen()
            else:
                if h["slot"] >= 0:
                    self._rpc("escrow_restore", self.sid, h["slot"])
                elif self.hybrid and h["fed"]:
                    raise RuntimeError("no state saved for this checkpoint")
                self.offset = h["fed"] if self.offset is None else min(self.offset, h["fed"])
                self.fed = h["fed"]
        del self.toks[h["n"]:]
        self.choice = h["choice"]

    def _reopen(self) -> None:
        """The session's request ends; nothing of the context is in the engine any
        more (``fed`` 0), so the next turn's request is a new one on the whole context, and
        vLLM's prefix cache finds this session's blocks (its salt) up to the last block
        boundary it cached. The request id is new: the old one is finished, not reused."""
        if self.inq is not None:
            self.c.loop.call_soon_threadsafe(self.inq.put_nowait, None)
            try:
                self.task.result(120)
            except Exception:
                pass
            while True:  # the ended request's last outputs and its end marker
                try:
                    self.outq.get_nowait()
                except queue.Empty:
                    break
        self.inq, self.task = None, None
        self.sid = uuid.uuid4().hex
        self.fed, self.offset = 0, None
        self.stats["reopens"] = self.stats.get("reopens", 0) + 1

    def release(self, h) -> None:
        if h.get("slot", -1) >= 0:
            self._rpc("escrow_free", h["slot"])
            h["slot"] = -1

    def state_hash(self) -> str:
        r = self._rpc("escrow_hash", self.sid, self.fed) if self.fed and self.inq else ""
        m = hashlib.sha256((r + json.dumps(self.toks[self.fed:])).encode())
        m.update(str(len(self.toks)).encode())
        return m.hexdigest()

    def set_gate(self, level: int) -> None:
        self.c.table[self.slot, G.FLAG] = level

    def gate_from(self, pos: int) -> None:
        """An event known to come at context length ``pos`` (see SGLEngine.gate_from)."""
        self.c.table[self.slot, G.FROM] = pos

    def close(self) -> None:
        if self.inq is not None:
            self.c.loop.call_soon_threadsafe(self.inq.put_nowait, None)
            try:
                self.task.result(60)
            except Exception:
                pass
        self.c.free_slot(self.slot)

    # ------------------------------------------------------------------------ decoding
    def _constrained(self, max_new: int, schema: dict):
        """A schema-constrained value (the quarantine's q.extract). vLLM sets a request's
        structured output up from its first input chunk only, so on the session's resumed
        request the schema would not apply: the value is decoded by a separate request on the
        whole context instead, and the session is not touched (its fed tokens and state stay
        as they are; the quarantine's RESTORE has nothing to undo but the pending tokens).
        Without vLLM's prefix cache (off for the sessions) that is one prefill of the context."""
        from vllm import SamplingParams, TokensPrompt
        from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
        sp = SamplingParams(temperature=0.0, max_tokens=max_new, stop_token_ids=[self.a.im_end],
                            skip_special_tokens=False, output_kind=RequestOutputKind.DELTA,
                            structured_outputs=StructuredOutputsParams(json=json_schema(schema)))
        outq: "queue.Queue" = queue.Queue()

        async def run():
            try:
                async for out in self.c.engine.generate(
                        prompt=self._prompt(list(self.toks)),
                        sampling_params=sp, request_id=uuid.uuid4().hex):
                    outq.put(out)
            except Exception as ex:
                outq.put(ex)
            outq.put(None)
        self.stats["requests"] += 1
        self.stats["prefill_tokens"] += len(self.toks)
        self.stats.pop("cached_tokens", None)
        asyncio.run_coroutine_threadsafe(run(), self.c.loop)
        while True:
            out = outq.get()
            if out is None:
                return
            if isinstance(out, Exception):
                raise out
            if getattr(out, "num_cached_tokens", None) is not None:
                self.stats["cached_tokens"] = int(out.num_cached_tokens)
            for tok in out.outputs[0].token_ids:
                t = int(tok)
                self.toks.append(t)
                self.stats["decode_tokens"] += 1
                yield t

    def generate(self, max_new: int, schema: dict | None = None, preempt: bool = False):
        from vllm import SamplingParams, TokensPrompt
        from vllm.engine.protocol import StreamingInput
        from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
        if max_new <= 0:
            return
        if self.choice is not None:
            t, self.choice = self.choice, None
            self.toks.append(t)
            yield t
            max_new -= 1
            if max_new <= 0 or t == self.a.im_end:
                return
        if schema is not None:
            yield from self._constrained(max_new, schema)
            return
        inp = self.toks[self.fed:]
        assert inp, "a request needs at least one token to feed"
        t = self.c.table
        t[self.slot, G.WAITED] = t[self.slot, G.STOPPED] = 0
        t[self.slot, G.CHOICE] = -1
        extra = {"escrow": {**self.params, "preempt": bool(preempt and self.can_cut)},
                 "escrow_sid": self.sid}  # read here: ``_reopen`` changes it
        if self.offset is not None:
            extra["escrow_truncate"] = self.offset
        sp = SamplingParams(temperature=0.0, max_tokens=max_new,
                            stop_token_ids=[self.a.im_end], skip_special_tokens=False,
                            output_kind=RequestOutputKind.DELTA, extra_args=extra,
                            structured_outputs=StructuredOutputsParams(
                                json=json_schema(schema)) if schema is not None else None)
        self.stats["requests"] += 1
        self.stats["prefill_tokens"] += len(inp)
        t0 = time.perf_counter()
        # the salt goes with the session's first chunk (the request's), not its later inputs
        opened = self.inq is None
        prompt = self._prompt(inp) if opened else TokensPrompt(prompt_token_ids=inp)
        self._send(StreamingInput(prompt=prompt, sampling_params=sp))
        held = None
        n = 0
        while True:
            out = self.outq.get()
            if out is None:
                raise RuntimeError("the vLLM session ended")
            if isinstance(out, Exception):
                raise out
            if opened and getattr(out, "num_cached_tokens", None) is not None:
                # a request opened on the context (the session's first, or one after
                # ``_reopen``): its prompt and what of it the prefix cache had
                self.stats.setdefault("opens", []).append([len(inp), int(out.num_cached_tokens)])
                opened = False
            comp = out.outputs[0]
            for tok in comp.token_ids:
                if held is not None:
                    self.toks.append(held)
                    yield held
                held = int(tok)
                n += 1
            if comp.finish_reason is not None or out.finished:
                break
        self.stats["request_s"] += time.perf_counter() - t0
        self.stats["decode_tokens"] += n
        self.offset = None
        self.stopped = bool(t[self.slot, G.STOPPED])
        if held is not None and not (self.stopped and held == self.a.im_end):
            self.toks.append(held)
            self.fed = len(self.toks) - 1
            self.stopped = False
            yield held
        else:
            self.fed = len(self.toks)
            self.choice = int(t[self.slot, G.CHOICE]) if self.stopped else None
