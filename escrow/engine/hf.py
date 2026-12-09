"""The engine hooks (escrow.engine) on Hugging Face transformers, batch 1, in this process.

``HFCore`` loads a model once; ``HFEngine`` is one session's context on it (its own cache).
The seven hooks are a few tensor operations here:
  H1 / H2  the controller reads ``logits()`` and writes tokens with ``append``;
  H3       ``append`` of many tokens is the insertion into the running request (one prefill);
  H4 / H5  ``checkpoint`` keeps the KV length and, for the hybrid model's Gated DeltaNet layers,
           a copy of the conv and recurrent states; ``restore`` cuts every attention layer's KV
           back to that length and copies the states back. On the pure Transformer (Qwen3) a
           checkpoint is two integers, nothing is copied.
``state_hash`` hashes the KV prefix and the recurrent states (the state-hash check that the
replayer and the tests use).
"""

import hashlib
import time

import torch

from escrow.models import pinned  # noqa: F401  (re-exported for older callers)


def tree_clone(x):
    """A copy of a cache layer's state: a tensor, or the dict / list of tensors some layers
    keep (transformers 5.x keeps Qwen3.5's conv and recurrent states that way)."""
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, dict):
        return {k: tree_clone(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(tree_clone(v) for v in x)
    return x


def tree_tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from tree_tensors(x[k])
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from tree_tensors(v)


class HFCore:
    def __init__(self, model_id: str, device: str = "cuda", dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id = model_id
        self.rev = pinned(model_id)
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=self.rev)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype,
                                                          revision=self.rev).to(self.device)
        self.model.eval()
        self.config = self.model.config

    def engine(self) -> "HFEngine":
        return HFEngine(self)


class HFEngine:
    def __init__(self, core: HFCore):
        from transformers import DynamicCache
        self.core = core
        self.cache = DynamicCache(config=core.config)
        self.toks: list[int] = []
        self._logits = None
        self.stats = {"prefill_tokens": 0, "prefill_s": 0.0, "decode_tokens": 0, "decode_s": 0.0}

    def _sync(self):
        if self.core.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def append(self, ids: list[int]) -> None:
        t0 = time.perf_counter()
        x = torch.tensor([ids], device=self.core.device)
        out = self.core.model(input_ids=x, past_key_values=self.cache, use_cache=True,
                              logits_to_keep=1)
        self._logits = out.logits[0, -1].float()
        self.toks += [int(i) for i in ids]
        self._sync()
        k = "prefill" if len(ids) > 1 else "decode"
        self.stats[k + "_tokens"] += len(ids)
        self.stats[k + "_s"] += time.perf_counter() - t0

    def logits(self):
        return self._logits

    def length(self) -> int:
        return len(self.toks)

    def tokens(self) -> list[int]:
        return self.toks

    def _linear(self):
        return [(i, L) for i, L in enumerate(self.cache.layers) if hasattr(L, "recurrent_states")]

    def _states(self) -> list[tuple[int, list]]:
        """Every linear-attention layer's conv and recurrent state tensors, in a fixed order."""
        return [(i, list(tree_tensors(L.conv_states)) + list(tree_tensors(L.recurrent_states)))
                for i, L in self._linear() if L.recurrent_states is not None]

    batched_ckpt = True  # one multi-tensor copy per checkpoint (False: a clone per tensor)

    @torch.inference_mode()  # the cache tensors are inference tensors: written only inside
    def checkpoint(self):
        """H5: the recurrent states copied out. Batched: all of them into one flat buffer per
        dtype with a single multi-tensor copy (torch._foreach_copy_), instead of a Python loop
        of clones over every layer's tensors."""
        lg = None if self._logits is None else self._logits.clone()
        if not self.batched_ckpt:
            rec = {i: (tree_clone(L.conv_states), tree_clone(L.recurrent_states))
                   for i, L in self._linear() if L.recurrent_states is not None}
            self._sync()
            return {"n": len(self.toks), "logits": lg, "rec": rec}
        layers = self._states()
        srcs = [t for _, ts in layers for t in ts]
        sig = tuple((t.dtype, t.device, tuple(t.shape)) for t in srcs)
        pool = self.__dict__.setdefault("_pool", [])  # released buffers, with their views
        for j, p in enumerate(pool):
            if p["sig"] == sig:
                rec = pool.pop(j)
                break
        else:
            bufs = {}
            for t in srcs:
                k = (t.dtype, t.device)
                bufs[k] = bufs.get(k, 0) + t.numel()
            bufs = {k: torch.empty(n, dtype=k[0], device=k[1]) for k, n in bufs.items()}
            offs = {k: 0 for k in bufs}
            views = []
            for t in srcs:
                k = (t.dtype, t.device)
                views.append(bufs[k][offs[k]:offs[k] + t.numel()].view(t.shape))
                offs[k] += t.numel()
            rec = {"sig": sig, "views": views, "bufs": bufs}
        rec["layers"] = [i for i, _ in layers]
        if srcs:
            torch._foreach_copy_(rec["views"], srcs)
        self._sync()
        return {"n": len(self.toks), "logits": lg, "rec": rec}

    @torch.inference_mode()
    def restore(self, h) -> None:
        n = h["n"]
        for L in self.cache.layers:  # the attention KV is only appended to: cut it back
            if getattr(L, "keys", None) is not None and torch.is_tensor(L.keys):
                L.keys = L.keys[:, :, :n]
                L.values = L.values[:, :, :n]
        rec = h["rec"]
        if "views" in rec:  # the recurrent state is overwritten in place: one copy back
            cur = dict(self._states())
            dsts = [t for i in rec["layers"] for t in cur[i]]
            if dsts:
                torch._foreach_copy_(dsts, rec["views"])
        else:
            for i, (cs, rs) in rec.items():
                L = self.cache.layers[i]
                L.conv_states, L.recurrent_states = tree_clone(cs), tree_clone(rs)
        del self.toks[n:]
        self._logits = None if h["logits"] is None else h["logits"].clone()
        self._sync()

    def release(self, h) -> None:
        rec = h["rec"]
        if "views" in rec and "sig" in rec:  # the buffer goes back to the pool
            self.__dict__.setdefault("_pool", []).append(rec)
            h["rec"] = {}
        else:
            rec.clear()

    def state_hash(self) -> str:
        m = hashlib.sha256()
        n = len(self.toks)
        m.update(str(n).encode())
        for L in self.cache.layers:
            for name in ("keys", "values", "conv_states", "recurrent_states"):
                x = getattr(L, name, None)
                for t in tree_tensors(x):
                    if name in ("keys", "values"):
                        t = t[:, :, :n]
                    m.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return m.hexdigest()

    def kv_bytes(self) -> int:
        n = 0
        for L in self.cache.layers:
            for name in ("keys", "values"):
                t = getattr(L, name, None)
                if torch.is_tensor(t):
                    n += t.numel() * t.element_size()
        return n

    def state_bytes(self) -> int:
        n = 0
        for _, L in self._linear():
            for t in tree_tensors((L.conv_states, L.recurrent_states)):
                n += t.numel() * t.element_size()
        return n
