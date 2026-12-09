"""The vLLM state back end's plugin: the engine hooks on vLLM 0.33, through vLLM's own
extension points (the logits-processor list, the worker extension class) and one hook on the
scheduler. Runs in vLLM's processes; escrow.engine.vllm_engine is the controller's side.

Built on vLLM's resumable (streaming-input) requests: one request stays alive across turns,
its KV blocks and its recurrent-state block with it; a turn that stops waits for the next
input chunk and resumes from its frontier (the last sampled token is dropped, as escrow's
pending token).

H1 / H2  ``EscrowGate``: a vLLM V1 logits processor: R2 (the role tokens masked) and the
         safe-point gate of escrow.engine.sgl_gate (the same shared-memory table): with the
         flag up, at a safe point the model's own choice is kept and <|im_end|> forced, so
         the turn stops there;
H3       insertion into the running request: the next input chunk of the same request (one
         extend);
H4       truncate and continue: a chunk whose sampling params carry ``escrow_truncate`` cuts
         the request's context back to that many tokens first (``_update_request_as_session``,
         wrapped); the KV past it is overwritten as the new tokens are computed (the block
         hashes past the cut are dropped with it);
H5       ``EscrowWorker`` (``worker_extension_cls``): ``escrow_save`` copies the request's
         recurrent-state block of every linear-attention layer (conv and SSM state) aside,
         ``escrow_restore`` copies it back, ``escrow_free`` drops it, ``escrow_hash`` hashes the
         KV prefix and the state (the state-hash check). Called with collective_rpc.
"""

import hashlib
import itertools

import numpy as np
import torch

from escrow.engine import sgl_gate as G

try:  # the gate and the worker extension load in vLLM's processes only
    from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor
except ImportError:  # pragma: no cover
    LogitsProcessor, BatchUpdate = object, None


# ---------------------------------------------------------------------------- H1 / H2
class EscrowGate(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        # batch row -> (params, outputs, prompt)
        self.rows: dict[int, tuple[dict, list[int], list[int]]] = {}
        self.device = device
        self._banned = {}

    @classmethod
    def validate_params(cls, sampling_params):
        return None

    def is_argmax_invariant(self) -> bool:
        return False  # the gate forces <|im_end|>

    def update_state(self, batch_update) -> None:
        if batch_update is None:
            return
        for i in batch_update.removed:
            self.rows.pop(i, None)
        for i, params, prompt, out in batch_update.added:
            p = (params.extra_args or {}).get("escrow") if params is not None else None
            if p:
                self.rows[i] = (p, out, prompt)
            else:
                self.rows.pop(i, None)
        for a, b, kind in batch_update.moved:
            ra, rb = self.rows.pop(a, None), self.rows.pop(b, None)
            if ra is not None:
                self.rows[b] = ra
            if rb is not None and kind.name == "SWAP":
                self.rows[a] = rb

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.rows:
            return logits
        p0 = next(iter(self.rows.values()))[0]
        key = tuple(p0["banned"])
        b = self._banned.get(key)
        if b is None:
            b = self._banned[key] = torch.tensor(key, dtype=torch.long, device=logits.device)
        rows = torch.tensor(sorted(self.rows), dtype=torch.long, device=logits.device)
        logits[rows.unsqueeze(1), b.unsqueeze(0)] = float("-inf")  # R2, the escrow rows
        t = G.table(p0["gate"])
        if not t[[p["slot"] for p, _, _ in self.rows.values()], G.FLAG].any():
            return logits
        for row, (p, out, prompt) in self.rows.items():
            s = p["slot"]
            flag = int(t[s, G.FLAG])
            if flag == 0 or t[s, G.STOPPED]:
                continue
            fr = int(t[s, G.FROM])
            if fr and len(prompt or ()) + len(out) < fr:
                continue  # a scheduled event, not due yet
            in_call = False
            for tok in reversed(out):
                if tok == p["call_close"]:
                    break
                if tok == p["call_open"]:
                    in_call = True
                    break
            if in_call and not (flag == 2 and p.get("preempt")):
                continue
            if flag == 2:
                safe = True
            else:
                ends = G._sent_end.get(p["sent_end"])
                if ends is None:
                    ends = G._sent_end[p["sent_end"]] = torch.from_numpy(
                        np.load(p["sent_end"])).bool()
                last = int(out[-1]) if out else -1
                safe = not out or (0 <= last < len(ends) and bool(ends[last])) or \
                    int(t[s, G.WAITED]) >= p["wait"]
            if not safe:
                t[s, G.WAITED] += 1
                continue
            t[s, G.CHOICE] = int(torch.argmax(logits[row]))
            t[s, G.STOPPED] = 1
            logits[row].fill_(float("-inf"))
            logits[row, p["im_end"]] = 0.0
        return logits


# ------------------------------------------------------------------------------------ H4
def install_scheduler_hook() -> None:
    """Wrap Scheduler._update_request_as_session: a chunk with ``escrow_truncate`` = n cuts the
    request back to n tokens before its tokens are appended."""
    from vllm.v1.core.sched import scheduler as S
    orig = S.Scheduler._update_request_as_session
    if getattr(orig, "_escrow", False):
        return

    def update(self, session, update):
        sp = update.sampling_params
        n = (sp.extra_args or {}).get("escrow_truncate") if sp is not None else None
        if n is not None and n < session.num_tokens:
            kept = session._all_token_ids[:n]
            del session._all_token_ids[n + 1:]  # orig drops the last one: keep n tokens
            session._all_token_ids[n:] = [0]
            session._output_token_ids.clear()
            session.prompt_token_ids[:] = kept
            session.num_prompt_tokens = n
            del session.block_hashes[n // self.hash_block_size:]
            session.num_computed_tokens = min(session.num_computed_tokens, n)
        return orig(self, session, update)
    update._escrow = True
    S.Scheduler._update_request_as_session = update


def register() -> None:
    """The plugin's entry point (vllm.general_plugins: loaded in the engine core and in every
    worker); active with ESCROW_VLLM_PATCH=1."""
    import os
    if os.environ.get("ESCROW_VLLM_PATCH") == "1":
        install_scheduler_hook()


# ------------------------------------------------------------------------------------ H5
class EscrowWorker:
    """Mixed into vLLM's GPU worker (``worker_extension_cls``); its methods are called with
    collective_rpc. A request is found by its ``escrow_sid`` (in its sampling params)."""

    _saved: dict[int, list[torch.Tensor]] = {}
    _ids = itertools.count(1)

    def _escrow_req(self, sid: str):
        mr = self.model_runner
        for req in mr.requests.values():
            sp = req.sampling_params
            if sp is not None and (sp.extra_args or {}).get("escrow_sid") == sid:
                return req
        raise KeyError(f"no running request for escrow session {sid}")

    def _escrow_states(self, req):
        """(state tensor, block) for every state of every linear-attention layer."""
        from vllm.model_executor.layers.mamba.abstract import MambaBase
        mr = self.model_runner
        groups = mr.kv_cache_config.kv_cache_groups
        layer_group = {name: g for g, grp in enumerate(groups) for name in grp.layer_names}
        # with the prefix cache on ("align" mode) the request holds a state block per
        # block of tokens, the running state in the one of its last computed token; without
        # it, one state block, the first
        align = getattr(mr.cache_config, "mamba_cache_mode", "none") == "align"
        out = []
        for name, layer in mr.compilation_config.static_forward_context.items():
            if isinstance(layer, MambaBase) and name in layer_group:
                g = layer_group[name]
                i = (max(req.num_computed_tokens - 1, 0) // groups[g].kv_cache_spec.block_size
                     if align else 0)
                blk = req.block_ids[g][i]
                for t in layer.kv_cache:
                    out.append((t, blk))
        return out

    def escrow_save(self, sid: str) -> int:
        req = self._escrow_req(sid)
        torch.cuda.synchronize()
        states = self._escrow_states(req)
        if not states:
            return -1
        k = next(self._ids)
        self._saved[k] = [t[blk].clone() for t, blk in states]
        return k

    def escrow_restore(self, sid: str, k: int) -> bool:
        if k < 0:
            return True
        req = self._escrow_req(sid)
        torch.cuda.synchronize()
        for (t, blk), saved in zip(self._escrow_states(req), self._saved[k]):
            t[blk].copy_(saved)
        torch.cuda.synchronize()
        return True

    def escrow_free(self, k: int) -> bool:
        self._saved.pop(k, None)
        return True

    def escrow_hash(self, sid: str, n: int) -> str:
        """The KV of the first n positions (every attention layer) and the recurrent state."""
        from vllm.model_executor.layers.mamba.abstract import MambaBase
        req = self._escrow_req(sid)
        mr = self.model_runner
        torch.cuda.synchronize()
        m = hashlib.sha256(str(n).encode())
        groups = mr.kv_cache_config.kv_cache_groups
        layer_group = {name: g for g, grp in enumerate(groups) for name in grp.layer_names}
        for name, layer in mr.compilation_config.static_forward_context.items():
            if isinstance(layer, MambaBase) or name not in layer_group:
                continue
            kv = getattr(layer, "kv_cache", None)
            kv = kv[0] if isinstance(kv, (list, tuple)) else kv
            if not torch.is_tensor(kv) or kv.numel() == 0:
                continue
            g = layer_group[name]
            bs = groups[g].kv_cache_spec.block_size
            blocks = req.block_ids[g]
            pos = torch.arange(n, device=kv.device)
            blk = torch.tensor(blocks, device=kv.device)[pos // bs]
            off = pos % bs
            # (2, blocks, block_size, heads, dim) or (blocks, 2, block_size, heads, dim)
            sel = kv[:, blk, off] if kv.shape[0] == 2 else kv[blk, :, off]
            m.update(sel.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        for t, blk in self._escrow_states(req):
            m.update(t[blk].contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return m.hexdigest()

    def escrow_ping(self) -> dict:
        from vllm.model_executor.layers.mamba.abstract import MambaBase
        mr = self.model_runner
        n = sum(isinstance(x, MambaBase) for x in
                mr.compilation_config.static_forward_context.values())
        return {"ok": True, "hybrid": n > 0, "linear_layers": n}
