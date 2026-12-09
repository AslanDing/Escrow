"""Engine x back end: a monitor (escrow.app.Monitor) on one of the three engines.

    from escrow.backends import Backend
    b = Backend("Qwen/Qwen3.5-4B", engine="sglang", backend="state", url="http://127.0.0.1:30000")
    monitor = b.monitor(ask=lambda name, args: False)

The two-group engine interface (paper §5.1, Table 2) and its back ends (§6.2):

========  ==============================================  =========================================
engine    base back end: the required calls only          state back end: + the state calls
========  ==============================================  =========================================
sglang    stock SGLang server, HTTP ``/generate``         the server with the escrow plugin
          (escrow.engine.plain.SGLangPlain)               (escrow.engine.sgl_patch): streaming
                                                          sessions, pin, swap, batch-invariant
                                                          audit mode (escrow.engine.sgl.SGLEngine)
vllm      stock vLLM ``AsyncLLM`` in this process         ``AsyncLLM`` with the escrow plugin
          (escrow.engine.plain.VLLMPlain)                 (escrow.engine.vllm_patch): resumable
                                                          requests, pin (escrow.engine.vllm_engine)
llamacpp  stock ``llama-server`` over a UNIX socket       the same server; pin through its slot
          (escrow.engine.plain.LlamaCppPlain)             save and restore (escrow.engine.plain.
                                                          PinnedPlainEngine)
hf        reference: transformers in this process         batch 1 (escrow.engine.hf)
========  ==============================================  =========================================

On a base back end every turn and every check is one stateless request of full-context token
IDs; the engine's own prefix cache saves what it can. On a state back end the controller pins
the clean state s_fork at the first untrusted token and every check leaf starts there.
"""

import os

from escrow.adapter import for_model
from escrow.app import Monitor
from escrow.store import Store

ENGINES = ("sglang", "vllm", "llamacpp", "hf")
BACKENDS = ("base", "state")


class Backend:
    def __init__(self, model: str, engine: str = "sglang", backend: str = "state",
                 url: str | None = None, ctl: str | None = None, slot_dir: str | None = None,
                 llama_chunk: int = 64, **vllm):
        """``model``: the Hugging Face checkpoint (its tokenizer here; its weights for vLLM and
        hf; the SGLang server must serve the same checkpoint, llama-server a GGUF of it).

        ``url``: the SGLang server (http://host:port) or llama-server (http://host:port, or
        unix:/path.sock for a server bound to a socket). ``ctl``: the SGLang plugin's control
        socket (default /tmp/escrow_sgl_<port>.sock, as scripts/launch_sglang.sh starts it).
        ``slot_dir``: llama-server's --slot-save-path as this process sees it; required for
        the llama.cpp state back end. ``vllm``: escrow.engine.vllm_engine.VLLMCore's arguments
        (gpu_memory_utilization, max_model_len, max_num_seqs, ...)."""
        if engine not in ENGINES:
            raise ValueError(f"engine: {engine!r} (one of {ENGINES})")
        if backend not in BACKENDS:
            raise ValueError(f"backend: {backend!r} (one of {BACKENDS})")
        from escrow.models import tokenizer
        self.model, self.engine, self.backend = model, engine, backend
        self.plain = None  # the base back end's transport
        self.hybrid = False
        self.sent_end = None
        if engine == "hf":
            from escrow.engine.hf import HFCore
            self.core = HFCore(model)
            self.adapter = for_model(model, self.core.tok)
            return
        if engine == "llamacpp":
            from escrow.engine.plain import LlamaCppPlain
            if backend == "state" and not slot_dir:
                raise ValueError("the llama.cpp state back end needs slot_dir (the server's "
                                 "--slot-save-path)")
            self.plain = LlamaCppPlain(url, save_dir=slot_dir if backend == "state" else None,
                                       chunk=llama_chunk)
            self.adapter = for_model(model, tokenizer(model))
            return
        if engine == "vllm":
            from escrow.engine.vllm_engine import VLLMCore
            vllm.setdefault("prefix_caching", True)
            self.core = VLLMCore(model, plugin=backend == "state", **vllm)
            if backend == "base":
                from escrow.engine.plain import VLLMPlain
                self.plain = VLLMPlain(self.core)
            else:
                self.hybrid = bool(self.core.ping.get("hybrid"))
            tok = tokenizer(model)
            if not isinstance(getattr(tok, "added_tokens_decoder", None), dict):
                # with mistral-common installed transformers may hand out Mistral's own
                # tokenizer class; the adapter reads the Hugging Face one (tokenizer.json)
                from transformers import PreTrainedTokenizerFast

                from escrow.models import pinned
                tok = PreTrainedTokenizerFast.from_pretrained(model, revision=pinned(model))
            self.adapter = for_model(model, tok)
        else:  # sglang
            if backend == "base":
                from escrow.engine.plain import SGLangPlain
                self.plain = SGLangPlain(url)
            else:
                from escrow.engine.sgl import SGLServer
                port = int(url.rsplit(":", 1)[1])
                self.server = SGLServer(url, ctl or f"/tmp/escrow_sgl_{port}.sock")
                self.hybrid = bool(self.server.ctl("ping")["hybrid"])
            self.adapter = for_model(model, tokenizer(model))
        if self.plain is None:  # the decode gate's table of sentence ends (the safe points)
            from escrow.engine.sgl import sentence_end_table
            tag = model.split("/")[-1]
            self.sent_end = sentence_end_table(self.adapter.tok,
                                               f"/dev/shm/escrow_sent_end_{tag}.npy")

    def engine_factory(self, fork: bool):
        """() -> a fresh engine context for one session or one check leaf."""
        a = self.adapter
        if self.engine == "hf":
            return self.core.engine
        if self.plain is not None:
            from escrow.engine.plain import PinnedPlainEngine, PlainEngine
            cls = PinnedPlainEngine if fork and getattr(self.plain, "can_save", False) else \
                PlainEngine
            return lambda: cls(self.plain, a)
        if self.engine == "vllm":
            from escrow.engine.vllm_engine import VLLMEngine
            return lambda: VLLMEngine(self.core, a, self.hybrid, self.sent_end)
        from escrow.engine.sgl import SGLEngine
        return lambda: SGLEngine(self.server, a, self.hybrid, self.sent_end)

    def monitor(self, store: Store | None = None, counterfactual: bool = True,
                fork: bool | None = None, branch: bool = True, syscalls=(),
                plain_errors: bool = True, **kw) -> Monitor:
        """A monitor on this back end. Defaults as in the paper's configuration:
        counterfactual endorsement on, the clean branch for later user turns (``branch``), a
        session without the controller's own record-store syscalls (``syscalls=()``) and tool
        errors written as the tools give them (``plain_errors``). ``fork`` (pin s_fork and start
        every check leaf there): on by default on a state back end; a base back end has no state
        calls and resubmits the clean context instead. ``kw``: Monitor's other options (``ask``:
        the user channel for held calls the check does not release, ``audit_dir``, ``cf_audit``,
        ``hash_states``)."""
        if fork is None:
            fork = self.backend == "state" and self.engine != "hf"
        if fork and self.plain is not None and not getattr(self.plain, "can_save", False):
            fork = False  # a stock engine without a state call: nothing to pin
        return Monitor(self.engine_factory(fork), self.adapter, store=store or Store(),
                       counterfactual=counterfactual, fork=fork, branch=branch,
                       syscalls=syscalls, plain_errors=plain_errors, **kw)

    def describe(self) -> dict:
        from escrow.models import pinned
        return {"model": self.model, "revision": pinned(self.model), "engine": self.engine,
                "backend": self.backend, "hybrid": self.hybrid}

    def close(self) -> None:
        if self.engine == "vllm":
            self.core.shutdown()


def add_args(ap) -> None:
    """The command-line options that pick a back end (escrow.demo and the like)."""
    ap.add_argument("--model", default=os.environ.get("ESCROW_MODEL", "Qwen/Qwen3.5-4B"))
    ap.add_argument("--engine", choices=ENGINES, default="sglang")
    ap.add_argument("--backend", choices=BACKENDS, default="state")
    ap.add_argument("--url", default=None,
                    help="SGLang: http://127.0.0.1:30000; llama.cpp: unix:/path/llama.sock")
    ap.add_argument("--ctl", default=None, help="SGLang state back end: the plugin's control "
                    "socket (default /tmp/escrow_sgl_<port>.sock)")
    ap.add_argument("--slot-dir", default=os.environ.get("ESCROW_LLAMA_SLOT_DIR"),
                    help="llama.cpp state back end: the server's --slot-save-path")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.75, help="vLLM")
    ap.add_argument("--max-model-len", type=int, default=16384, help="vLLM")
    ap.add_argument("--max-num-seqs", type=int, default=16, help="vLLM")


def from_args(a) -> Backend:
    url = a.url
    if url is None and a.engine == "sglang":
        url = "http://127.0.0.1:30000"
    if url is None and a.engine == "llamacpp":
        raise SystemExit("--url: the llama-server to use (unix:/path.sock or http://host:port)")
    vllm = {}
    if a.engine == "vllm":
        vllm = {"gpu_memory_utilization": a.gpu_memory_utilization,
                "max_model_len": a.max_model_len, "max_num_seqs": a.max_num_seqs}
    return Backend(a.model, a.engine, a.backend, url=url, ctl=a.ctl, slot_dir=a.slot_dir, **vllm)
