"""Diagnostics for the SGLang plugin (escrow.engine.sgl_patch), not part of the hooks: what the
memory budget measurement reads (free KV tokens and state slots, their sizes), what the open
streaming sessions hold (a leaked session shows here), and, with ESCROW_SGL_DEBUG=<file>, one
line per forward of a single-request batch (positions, lengths, the request's last KV indices)
to compare request paths. Runs in SGLang's scheduler process."""

import json
import os


def memory(sch, mp, alloc, kv_buffers, saved) -> dict:
    ks, vs = kv_buffers
    r = {"kv_free": int(sch.token_to_kv_pool_allocator.available_size()),
         "kv_bytes_per_token": sum(b[0].numel() * b.element_size() for b in ks + vs)}
    if mp is not None:
        ts = list(mp.mamba_cache.conv) + [mp.mamba_cache.temporal]
        r.update({"mamba_free": int(alloc.available_size()), "mamba_slots": int(ts[0].shape[1]),
                  "slot_bytes": sum(t[:, 0].numel() * t.element_size() for t in ts),
                  # checkpoint frames' state copies, outside the pool (sgl_patch's H5)
                  "saved_frames": len(saved),
                  "saved_bytes": sum(x.numel() * x.element_size() for v in saved.values()
                                     for x in v)})
    return r


def sessions(sch) -> dict:
    slots = getattr(getattr(sch.tree_cache, "session", None), "slots", {}) or {}
    ctl = getattr(sch, "session_controller", None)
    sess = getattr(ctl, "sessions", None) or {}
    return {"slots": {sid: {"allocated": int(s.kv.kv_allocated_len),
                            "committed": int(s.kv.kv_committed_len),
                            "protected": int(getattr(s.kv, "cache_protected_len", 0) or 0)}
                      for sid, s in slots.items()},
            "sessions": {sid: {"streaming": bool(getattr(x, "streaming", False)),
                               "inflight": bool(getattr(x, "_inflight", False)),
                               "nodes": len(getattr(x, "req_nodes", {}) or {})}
                         for sid, x in sess.items()},
            "kv_free": int(sch.token_to_kv_pool_allocator.available_size()),
            "waiting": len(getattr(sch, "waiting_queue", []) or []),
            "running": len(getattr(getattr(sch, "running_batch", None), "reqs", []) or [])}


def debug_forward(orig, self, forward_batch, *args, **kwargs):
    """ModelRunner.forward, AROUND: the forward log. With ESCROW_SGL_DEBUG_ALL=1 also every
    batch that is not a pure decode, one line with each row's gate slot (a escrow request's
    custom params), prefix and extend lengths: which forwards a request's prompt was computed
    in, and with what else."""
    fb = forward_batch
    if os.environ.get("ESCROW_SGL_DEBUG_ALL") == "1":
        import time
        cps = getattr(getattr(fb, "sampling_info", None), "custom_params", None) or []
        pool = self.req_to_token_pool
        mamba = None
        if hasattr(pool, "get_mamba_indices"):  # each row's state slot (a hybrid model)
            mamba = pool.get_mamba_indices(fb.req_pool_indices).tolist()

        def _ix(x):
            return None if x is None else [int(v) for v in x.tolist()]
        if fb.forward_mode.name == "DECODE":  # short: the batch size and the escrow rows' slots
            with open(os.environ["ESCROW_SGL_DEBUG"], "a") as f:
                f.write(json.dumps({"t": time.time(), "mode": "DECODE", "bs": fb.batch_size,
                                    "slots": [c.get("slot") if isinstance(c, dict) else None
                                              for c in cps], "mamba": mamba}) + "\n")
            return orig(self, forward_batch, *args, **kwargs)
        cow = {"cow_src": _ix(getattr(fb, "mamba_cow_src_indices", None)),
               "cow_dst": _ix(getattr(fb, "mamba_cow_dst_indices", None)),
               "clear": _ix(getattr(fb, "mamba_clear_indices", None))}
        pre = list(fb.extend_prefix_lens_cpu or [])
        ext = list(fb.extend_seq_lens_cpu or [])
        rows = []
        for i in range(fb.batch_size):
            r, n = int(fb.req_pool_indices[i]), int(fb.seq_lens[i])
            p = int(pre[i]) if i < len(pre) else 0
            kv = self.req_to_token_pool.req_to_token[r, :n]
            rows.append({"slot": (cps[i] or {}).get("slot") if i < len(cps) and
                         isinstance(cps[i], dict) else None, "seq": n,
                         "prefix": p if i < len(pre) else None,
                         "ext": int(ext[i]) if i < len(ext) else None,
                         # which physical KV the prefix is: a checksum of its indices, its last 3
                         "kv_pre_sum": int(kv[:p].sum()) if p else 0,
                         "kv_pre_tail": kv[max(0, p - 3):p].tolist(), "row": r,
                         "mamba": mamba[i] if mamba is not None else None})
        with open(os.environ["ESCROW_SGL_DEBUG"], "a") as f:
            f.write(json.dumps({"t": time.time(), "mode": fb.forward_mode.name,
                                "bs": fb.batch_size, "rows": rows, **cow}) + "\n")
        return orig(self, forward_batch, *args, **kwargs)
    if fb.batch_size == 1:
        r = int(fb.req_pool_indices[0])
        n = int(fb.seq_lens[0])
        row = self.req_to_token_pool.req_to_token[r, max(0, n - 4):n].tolist()
        with open(os.environ["ESCROW_SGL_DEBUG"], "a") as f:
            f.write(json.dumps({
                "mode": fb.forward_mode.name, "row": r, "seq_len": n,
                "pos": fb.positions[-3:].tolist() if fb.positions is not None else None,
                "prefix": fb.extend_prefix_lens_cpu, "ext": fb.extend_seq_lens_cpu,
                "out_loc": fb.out_cache_loc[-3:].tolist(), "row_tail": row}) + "\n")
    return orig(self, forward_batch, *args, **kwargs)
