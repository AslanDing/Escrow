"""The SGLang state back end's plugin: the engine hooks H3-H5 (escrow.engine) on SGLang 0.5.23,
loaded through the ``sglang.srt.plugins`` entry point and SGLang's own hook registry (no file
of SGLang is changed). Active only with ESCROW_SGL_PATCH=1, so the same server runs unpatched
for the base back end.

Built on SGLang's streaming sessions, which already keep one session's KV record and
recurrent-state slot from turn to turn:

H3  insertion into a running request: the gate (escrow.engine.sgl_gate, a custom logit
    processor) stops the request at a safe point and the next request of the same session
    carries the inserted tokens; the session's KV and state are reused, the tokens are one
    extend (prefill);
H4  truncate and continue: a streaming-session request may carry ``offset`` (SGLang allows it
    only for non-streaming sessions): the session's context is cut back to ``offset`` tokens,
    the KV past it is freed (never pages shared through the radix tree: a session's turns are
    not published there, only its first prompt), then the new tokens are appended;
H5  state-slot copy: ``save`` copies the session's recurrent-state slot (conv and SSM state of
    every linear-attention layer) into tensors the plugin owns, ``restore`` copies them back
    into the slot, ``free`` drops them; ``hash`` hashes the session's KV prefix and state (the
    state-hash check). Not into a slot of SGLang's own state pool: its idle-time invariant
    check accounts for every slot (free, cached, protected, held by a session) and stops the
    scheduler on one that is none of these ("pool memory leak detected"). They arrive on a
    UNIX socket and run in the scheduler thread at the top of its loop (``ingest_requests``),
    after the device has finished the last batch. ``pin`` makes the session's context so
    far a fork point: published into the prefix cache, held there by the session's lock.

With SGLang's overlap scheduler (its default):
- A request the gate stopped is left out of the next batch, as SGLang leaves out a request
  whose queued result ends it by length (``_reqs_finishing_inflight``). Otherwise the
  overlapped step feeds the gate's <|im_end|> too, and for a hybrid model the recurrent state
  then holds a token the context no longer has.
- ``save`` reports the session's committed length, so the controller knows whether the
  overlapped step already fed the last sampled token (it did, unless the request ended by
  length).
- Frames without a round trip: at a stop the gate copies the request's recurrent state on
  the forward stream (``take_frame``); a RESTORE and the frees ride on the session's next
  request (custom params ``escrow_restore`` / ``escrow_free``), applied when the request is
  matched, before its extend.
- A 1-token continuation of a session (the model's own next token after a RESTORE, a gate
  stop or a request boundary) runs as a decode step, not a 1-token extend
  (``model_forward``): SGLang's extend kernels (attention, and the chunked GDN kernels of a
  hybrid model) are not bit-identical to its decode kernels, so a request boundary alone
  changed the main line.

Swapping idle sessions out (ESCROW_SGL_SWAP=1; recurrent-state swapping). A streaming session holds a row of the
request table and, on a hybrid model, a recurrent-state slot from turn to turn, also while it
waits (for a tool, for its check, for the user). SGLang caps the rows at the state slots / 3,
so 16 waiting sessions on a 40-slot pool hold every row and the checks they wait for never
start (a deadlock). When requests wait for rows or state slots, the least recently used
idle sessions (no request in flight) are swapped out at the top of the scheduler loop: the
session's KV indices are kept (the KV itself stays where it is, under the session's account),
its state is copied to host memory, and its row and state slot are freed. Its next request is
matched on the kept indices; SGLang gives it a row and a state slot like any new request
(admission counts them), writes the indices into the row as a prefix, and the state comes back
into the new slot before the forward (``alloc``), bit for bit. A control command on a swapped
session (pin, save, restore, hash) swaps it in first. Pure Transformers swap rows only.

Fork points out too (ESCROW_SGL_SPILL=1, the default with swapping). Each live session also
holds one state slot in the tree under its lock: its first prompt's state, or after ``pin`` its
fork point's. Swapping frees only the session's own slot, so on a hybrid model the sessions
could not outnumber the slots (64 sessions on 64 slots stopped on SGLang's "Can not alloc
mamba cache"). When the free, evictable and idle sessions' slots are not enough, the least
recently used swapped sessions give up that tree slot as well: the state is copied to host
memory and the session's lock is taken again without the state (its KV prefix stays locked), so
SGLang may evict the state like any cached one. A request whose prefix match would start from
such a fork point (a check's fresh context) gets the state back first, from the host copy if
SGLang evicted it, bit for bit; the session keeps the host copy until it pins further or closes.
And when a checkpoint into the tree (a first prompt's, a pin's) still finds no state slot, the
prompt is not published (the session runs on, its later checks start from what is cached)
instead of the assertion stopping the server; a first turn that cannot have the slot for its
prompt's copy is admitted on its own slot rather than holding the queue. Without fork points
given up (ESCROW_SGL_SPILL=0) at most slots - max running requests are locked in the tree, so the
requests always have their own. A control command on a swapped session (a pin) that finds every
request row or state slot taken waits for one, tried again at each scheduler loop up to
ESCROW_SGL_CTL_WAIT seconds, instead of failing (at 32 sessions most pins failed so).

Dropping sessions when the KV pool is full (ESCROW_SGL_DROP=1; the KV-cache unpinning
fallback). A live session's KV stays where it is while the session waits, its first prompt or fork
point locked in the tree: when the sessions together hold more than the KV pool (32 sessions
of ~17.5k tokens on a pool of 368k), no request can be admitted and the server stops making
progress. With this, when requests wait and no batch has run for ESCROW_SGL_DROP_AFTER seconds,
the least recently used session that runs nothing is dropped: SGLang's own release of a session's
KV (its row, its own KV, its state slot, its tree lock; the swap's kept indices and a given-up
fork point with it), the session itself kept. Its next request is then a new request on the
session's whole context: matched in the tree like any (the dropped fork point or first prompt is
evictable but often still cached), the rest prefilled, the context published as a first prompt
again. A check that would have started at its fork point starts at whatever of its context the
tree still holds (its first prompt, or nothing): the same semantics as a check without a fork
point. A session whose request waits (not running, not a chunk being prefilled) may be dropped
too; the request gives back the record it borrowed and is matched afresh. One session per
ESCROW_SGL_DROP_AFTER seconds, so the scheduler gets a turn in between.
"""

import hashlib
import itertools
import json
import os
import queue
import socket
import threading
import time

CTL = os.environ.get("ESCROW_SGL_CTL", "/tmp/escrow_sgl.sock")
_cmds: "queue.Queue[tuple]" = queue.Queue()
_saved: dict[int, tuple] = {}  # frame id -> (state tensors copied out, CUDA event or None)
_ids = itertools.count(1)
_STATS = {"flips": 0, "flip_skipped": 0, "excluded": 0, "gate_frames": 0, "restores_piggybacked": 0}
_SCH = None     # the scheduler (scheduler_init), for the gate's frames
DECODE_RESUME = os.environ.get("ESCROW_SGL_DECODE_RESUME", "1") == "1"
FRAMES = os.environ.get("ESCROW_SGL_FRAMES", "1") == "1"
SWAP = os.environ.get("ESCROW_SGL_SWAP", "0") == "1"
# swapped-out sessions: id -> {"idx": the KV indices [0, n) (on the device), "n",
# "mamba": the state's host copy (None for a pure Transformer), "frame": a RESTORE to apply
# instead (a frame id), "ms": swap-out time}
_swapped: dict[str, dict] = {}
_last_used: dict[str, float] = {}  # session id -> when its last request was matched
_SWAP = {"out": 0, "in": 0, "in_ctl": 0, "out_ms": 0.0, "in_ms": 0.0, "bytes": 0,
         "max_swapped": 0, "spills": 0, "spill_ms": 0.0, "spill_bytes": 0, "max_spilled": 0,
         "fork_hits": 0, "fork_loads": 0, "load_ms": 0.0, "load_failed": 0,
         "publish_skipped": 0}
SPILL = SWAP and os.environ.get("ESCROW_SGL_SPILL", "1") == "1"
RESERVE = int(os.environ.get("ESCROW_SGL_STATE_RESERVE", "-1"))  # (without SPILL)
# sessions whose tree slot was given up: id -> {"node": the locked node's id, "n": its
# depth (the session's tree-owned prefix), "tokens": that prefix (a tuple), "host": the state's
# host copy}
_forks: dict[str, dict] = {}
_busy: set[str] = set()  # sessions a control command is working on (never swapped out meanwhile)
# sessions dropped when the KV pool is full (module docstring)
DROP = os.environ.get("ESCROW_SGL_DROP", "0") == "1"
DROP_AFTER = float(os.environ.get("ESCROW_SGL_DROP_AFTER", "1.0"))
_DROP = {"drops": 0, "drop_waiting": 0, "drop_tokens": 0, "drop_ms": 0.0, "stalls": 0,
         "drop_none": 0}
_stall = {"since": None, "ct": -1, "last_drop": 0.0}


def _custom(req) -> dict:
    sp = getattr(req, "sampling_params", None)
    cp = getattr(sp, "custom_params", None)
    return cp if isinstance(cp, dict) else {}


def _states(sch) -> list:
    mp, _ = _mamba(sch)
    return (list(mp.mamba_cache.conv) + [mp.mamba_cache.temporal]) if mp is not None else []


def _phys(sch, idx):
    """A request's state slot index in the pool's physical store (identity unless SGLang's
    unified memory pool is on)."""
    pool = sch.req_to_token_pool
    i = idx.view(1)
    return pool.translate_mamba_indices(i) if hasattr(pool, "translate_mamba_indices") else i


def _save(sch, idx) -> int:
    import torch
    i = _phys(sch, idx)
    k = next(_ids)
    tensors = [t.index_select(1, i) for t in _states(sch)]  # (layers, 1, ...) each
    ev = torch.cuda.Event()
    ev.record()
    _saved[k] = (tensors, ev)
    return k


def _restore(sch, idx, k: int) -> None:
    import torch
    tensors, ev = _saved[k]
    cur = torch.cuda.current_stream()
    if ev is not None:
        cur.wait_event(ev)
    i = _phys(sch, idx)
    for t, s in zip(_states(sch), tensors):
        t[:, i] = s
        s.record_stream(cur)  # not reused before this copy has run


def take_frame(req) -> int:
    """The gate, when it stops a request: the request's recurrent state copied into a frame,
    on the current (forward) stream after the forward that wrote it; -1 when there is none."""
    sch = _SCH
    kv = getattr(req, "kv", None)
    idx = getattr(kv, "mamba_pool_idx", None) if kv is not None else None
    if not FRAMES or sch is None or idx is None or not _states(sch):
        return -1
    _STATS["gate_frames"] += 1
    return _save(sch, idx)


# ------------------------------------------------------------------------------------ H4
def create_req(orig, self, req, *args, **kwargs):
    sp = req.session_params
    off = sp.offset if sp is not None else None
    if not (self.streaming and off and self.req_nodes and not self._inflight
            and self.committed_origin_len is not None):
        return orig(self, req, *args, **kwargs)
    # a streaming session cut back to ``off`` tokens: the request is built on the copy path
    # SGLang uses for non-streaming offsets, from the last request's confirmed context
    [(last_rid, last_node)] = list(self.req_nodes.items())
    last = last_node.req
    del last.origin_input_ids[self.committed_origin_len:]
    if last.origin_input_ids_unpadded is not last.origin_input_ids:
        del last.origin_input_ids_unpadded[self.committed_unpadded_len:]
    sp.rid, self.streaming = last_rid, False
    try:
        new_req = orig(self, req, *args, **kwargs)
    finally:
        sp.rid, self.streaming = None, True
    # back to the streaming invariant: one node (the last finished request), one in flight
    node = self.req_nodes.pop(req.rid, None)
    if node is not None and node in last_node.children:
        last_node.children.remove(node)
    if not new_req.finished():
        self._inflight = True
        new_req.escrow_offset = off
    return new_req


def try_match_prefix(orig, self, params):
    req = params.req
    cp = _custom(req)
    if (SWAP or DROP) and req.session is not None and getattr(req.session, "streaming", False):
        sid = req.session.session_id
        _last_used[sid] = time.monotonic()
        sw, slot = _swapped.get(sid), self.slots.get(sid)
        if SWAP and sw is not None and slot is not None and req.to_finish is None:
            return _match_swapped(self, req, slot, sw, params, cp)
    if _forks and getattr(params, "cow_mamba", False) and _SCH is not None:
        # an admission's match in the tree (not a policy's look, not a session's own record):
        # a fork point it would start from comes back first
        s = req.session
        slot = self.slots.get(s.session_id) if s is not None else None
        if slot is None or not slot.kv.holds_kv:
            _load_fork_for(_SCH, params.key)
    if (cp.get("escrow_restore") or cp.get("escrow_free")) and req.session is not None \
            and not getattr(req, "escrow_applied", False):
        # a RESTORE and frees that ride on this request: before its extend reads the slot
        slot = self.slots.get(req.session.session_id)
        k = cp.get("escrow_restore")
        if k and slot is not None and slot.kv.mamba_pool_idx is not None and _SCH is not None:
            _restore(_SCH, slot.kv.mamba_pool_idx, int(k))
            _STATS["restores_piggybacked"] += 1
        for k in cp.get("escrow_free") or []:
            _saved.pop(int(k), None)
        req.escrow_applied = True
    off = getattr(req, "escrow_offset", None)
    if off is not None and req.session is not None:
        slot = self.slots.get(req.session.session_id)
        if slot is not None and slot.kv.holds_kv:
            # positions past ``off`` hold the old context: the match stops there, and the
            # tail is freed by the match itself (_free_tail)
            slot.kv.kv_committed_len = min(slot.kv.kv_committed_len, off)
    return orig(self, params)


# ------------------------------------------------------------ swapping idle sessions
def _swap_out(sch, sid: str, slot) -> None:
    """The session's row and state slot freed: its KV indices kept (on the device: its KV stays
    in the pool, still the session's), its state copied to host memory."""
    t0 = time.perf_counter()
    pool = sch.req_to_token_pool
    kv = slot.kv
    n = int(kv.kv_allocated_len)
    idx = pool.req_to_token[kv.req_pool_idx, :n].clone()
    mamba = None
    mp, alloc = _mamba(sch)
    if mp is not None and kv.mamba_pool_idx is not None:
        mamba = mp.get_cpu_copy(kv.mamba_pool_idx.unsqueeze(0))  # synchronizes
        alloc.free(kv.mamba_pool_idx.unsqueeze(0))
        kv.mamba_pool_idx = None
        _SWAP["bytes"] += sum(x.numel() * x.element_size() for x in _flat(mamba))
    pool.free(slot)  # the row (a session slot has the request's .kv)
    _swapped[sid] = {"idx": idx, "n": n, "mamba": mamba, "frame": None, "pending": None}
    _SWAP["out"] += 1
    _SWAP["out_ms"] += 1e3 * (time.perf_counter() - t0)
    _SWAP["max_swapped"] = max(_SWAP["max_swapped"], len(_swapped))


def _flat(x) -> list:
    if isinstance(x, (list, tuple)):
        return [y for z in x for y in _flat(z)]
    return [x] if hasattr(x, "numel") else []


def _load_state(sch, sw: dict, mid) -> None:
    """A swapped session's state into its new slot: the frame of a RESTORE that rode on its
    request, else the host copy."""
    if sw.get("frame"):
        _restore(sch, mid, int(sw["frame"]))
    elif sw["mamba"] is not None:
        _mamba(sch)[0].load_cpu_copy(sw["mamba"], mid.view(1))


def _match_swapped(cache_session, req, slot, sw: dict, params, cp: dict):
    """StreamingSession.try_match_prefix for a swapped session: the request borrows the
    session's record (no row: admission gives it one, alloc writes the kept indices into it),
    the prefix is the session's committed context, the tail past it is freed (_free_tail)."""
    from sglang.srt.mem_cache.base_prefix_cache import MatchResult
    if not getattr(req, "escrow_applied", False):
        if cp.get("escrow_restore"):
            sw["frame"] = int(cp["escrow_restore"])  # applied when the state comes back
            _STATS["restores_piggybacked"] += 1
        for k in cp.get("escrow_free") or []:
            if int(k) != sw.get("frame"):
                _saved.pop(int(k), None)
        req.escrow_applied = True
    kv = slot.kv
    off = getattr(req, "escrow_offset", None)
    if off is not None:
        kv.kv_committed_len = min(kv.kv_committed_len, off)
    req.kv = kv
    prefix = min(int(kv.kv_committed_len), len(params.key))
    assert prefix >= kv.cache_protected_len, (prefix, kv.cache_protected_len)
    if prefix < sw["n"]:
        _SCH.token_to_kv_pool_allocator.free(sw["idx"][prefix:sw["n"]])
        sw["idx"], sw["n"] = sw["idx"][:prefix].clone(), prefix
    kv.kv_allocated_len = prefix
    kv.kv_committed_len = min(kv.kv_committed_len, prefix)
    kv.clamp_evicted_seqlens(prefix)
    sw["pending"] = req
    return MatchResult(device_prefix_len=prefix, last_device_node=slot.virtual_node,
                       last_host_node=slot.virtual_node, best_match_node=slot.virtual_node,
                       cache_protected_len=kv.cache_protected_len)


def prefix_kv_indices(orig, batch, req):
    """allocation._prefix_kv_indices, AROUND: a swapped session's prefix is its kept indices
    (written into the row SGLang has just given it)."""
    if _swapped and req.session is not None and not req.kv.holds_kv:
        sw = _swapped.get(req.session.session_id)
        if sw is not None and sw["pending"] is req:
            import torch
            assert req.prefix_len <= sw["n"], (req.prefix_len, sw["n"])
            return sw["idx"][:req.prefix_len].to(torch.int64)
    return orig(batch, req)


def _after_alloc(pool, reqs) -> None:
    for req in reqs:
        s = req.session
        sw = _swapped.get(s.session_id) if s is not None else None
        if sw is None or sw["pending"] is not req or not req.kv.holds_kv:
            continue
        if hasattr(pool, "mamba_pool") and (sw["mamba"] is not None or sw.get("frame")):
            if req.kv.mamba_pool_idx is None:
                continue  # the base class's row alloc inside the hybrid one: state next
            t0 = time.perf_counter()
            _load_state(_SCH, sw, req.kv.mamba_pool_idx)
            req.kv.mamba_needs_clear = False  # the state is the session's, not a fresh one
            _SWAP["in_ms"] += 1e3 * (time.perf_counter() - t0)
        del _swapped[s.session_id]
        _SWAP["in"] += 1


def pool_alloc(orig, self, reqs):
    """ReqToTokenPool.alloc / HybridReqToTokenPool.alloc, AROUND: a swapped session's request
    got its row (and state slot): its state goes back in before the forward."""
    out = orig(self, reqs)
    if out is not None and _swapped:
        _after_alloc(self, reqs)
    return out


def release_session(orig, self, session_id):
    """StreamingSession.release_session, AROUND: a swapped session's kept KV is freed (SGLang's
    release frees only a row's)."""
    sw = _swapped.pop(session_id, None)
    _last_used.pop(session_id, None)
    _forks.pop(session_id, None)  # (its lock, without the state, goes with the session)
    if sw is not None:
        slot = self.slots.get(session_id)
        prot = int(slot.kv.cache_protected_len) if slot is not None else 0
        if sw["n"] > prot:
            self.cache.token_to_kv_pool_allocator.free(sw["idx"][prot:sw["n"]])
        if sw.get("frame"):
            _saved.pop(int(sw["frame"]), None)
    return orig(self, session_id)


def session_held_tokens(orig, self):
    """PoolStatsObserver.session_held_tokens, AROUND: a swapped session's KV is still held
    (the idle-time pool check counts it)."""
    n = orig(self)
    if _swapped:
        slots = self.tree_cache.session.slots
        for sid, sw in _swapped.items():
            s = slots.get(sid)
            n += max(0, sw["n"] - (int(s.kv.cache_protected_len) if s is not None else 0))
    return n


def _short(sch, n: int) -> int:
    """How many of n state slots neither the pool's free ones nor the tree's evictable cover."""
    mp, alloc = _mamba(sch)
    if alloc is None:
        return 0
    ev = getattr(sch.tree_cache, "mamba_evictable_size", None)
    return n - alloc.available_size() - (ev() if ev is not None else 0)


def _reclaim_state(sch, n: int, but: str | None = None) -> None:
    """n state slots wanted now (the tree's copy of a prompt's or a fork point's state,
    a request's own): if fewer are free or evictable, idle sessions (not ``but``) are swapped
    out for them; if that is still not enough, swapped sessions give up their tree slot
    too (``_spill``: the state becomes evictable, SGLang's eviction then frees it)."""
    if n <= 0:
        return
    short = _short(sch, n)
    if short <= 0:
        return
    for _, sid, sl in _idle(sch, but)[:short]:
        _swap_out(sch, sid, sl)
    _SWAP["reclaims"] = _SWAP.get("reclaims", 0) + 1
    if SPILL:
        short = _short(sch, n)
        if short > 0:
            for _, sid, sl in _spillable(sch, but)[:short]:
                _spill(sch, sid, sl)


def alloc_mamba_slot(orig, self, req=None):
    """MambaComponent._alloc_mamba_slot, AROUND: a state slot for the tree (a first prompt's
    state, a fork point's); SGLang evicts the tree and fails if that is not enough, so idle
    sessions are swapped out first."""
    if _SCH is not None:
        s = getattr(req, "session", None)
        _reclaim_state(_SCH, 1, but=s.session_id if s is not None else None)
        if _short(_SCH, 1) > 0:
            _swap_debug("no state slot for the tree")
    return orig(self, req)


# ------------------------------------------------------ fork points out to the host
def _mamba_ct():
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    return ComponentType.MAMBA


def _tree_state(sch, node_id):
    """The state slot the tree keeps on a node (None: none, or evicted)."""
    return sch.tree_cache.tree_core.get_component_device_value(node_id, _mamba_ct())


def _holds_tree_state(sch, slot) -> bool:
    """The session's lock holds a tree node's state (not given up, not a stand-in node)."""
    from sglang.srt.session.streaming_session import is_virtual_node
    lock = getattr(slot, "lock", None)
    if lock is None or is_virtual_node(lock.node):
        return False
    if _mamba_ct() in tuple(getattr(lock.receipt, "skipped_lock_components", ()) or ()):
        return False
    return _tree_state(sch, lock.node) is not None


def _spillable(sch, but: str | None = None) -> list:
    """Swapped sessions whose lock holds a tree state, least recently used first."""
    sess = sch.tree_cache.session.slots
    out = []
    for sid in _swapped:
        sl = sess.get(sid)
        f = _forks.get(sid)
        if f is not None and sl is not None and getattr(sl.lock, "node", None) != f["node"]:
            del _forks[sid]  # stale: the session's slot was made again (an aborted turn)
            f = None
        if sid == but or sid in _busy or f is not None or sl is None \
                or not _holds_tree_state(sch, sl):
            continue
        out.append((_last_used.get(sid, 0.0), sid, sl))
    out.sort(key=lambda x: x[0])
    return out


def _spill(sch, sid: str, slot) -> bool:
    """The session's tree state to host memory and its lock taken again without the state: the
    KV prefix stays locked, the state slot becomes evictable. The prefix's tokens are kept so a
    match from it can be recognized (``_load_fork_for``)."""
    t0 = time.perf_counter()
    cache = sch.tree_cache
    sess = sch.session_controller.get(sid)
    n = int(slot.kv.cache_protected_len)
    if sess is None or len(sess.req_nodes) != 1 or n <= 0:
        return False
    [rn] = list(sess.req_nodes.values())
    have = list(rn.req.origin_input_ids) + list(rn.req.output_ids)
    if len(have) < n:
        return False
    node = slot.lock.node
    v = _tree_state(sch, node)
    if v is None:
        return False
    mp, _ = _mamba(sch)
    host = mp.get_cpu_copy(v.view(-1))  # synchronizes
    new = cache.lock(node, skip_lock_components=(_mamba_ct(),))  # before the release: the
    cache.unlock(slot.lock)                                     # prefix never unlocked
    slot.lock = new
    _forks[sid] = {"node": node, "n": n, "tokens": tuple(have[:n]), "host": host}
    _SWAP["spills"] += 1
    _SWAP["spill_bytes"] += sum(x.numel() * x.element_size() for x in _flat(host))
    _SWAP["spill_ms"] += 1e3 * (time.perf_counter() - t0)
    _SWAP["max_spilled"] = max(_SWAP["max_spilled"], len(_forks))
    return True


def _load_fork(sch, f: dict) -> bool:
    """A given-up tree state back on its node (if SGLang evicted it: into a new slot, from the
    host copy, bit for bit). The node stays unlocked: the match that wanted it locks it."""
    node = f["node"]
    try:
        on_device = _tree_state(sch, node) is not None
    except Exception:  # noqa: BLE001  (the node is gone: a stale record, nothing to load)
        for sid in [k for k, v in _forks.items() if v is f]:
            del _forks[sid]
        return False
    if on_device:
        _SWAP["fork_hits"] += 1
        return True
    t0 = time.perf_counter()
    mp, alloc = _mamba(sch)
    mid = alloc.alloc(1)
    if mid is None:
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        sch.tree_cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
        mid = alloc.alloc(1)
    if mid is None:
        _SWAP["load_failed"] += 1
        return False
    mp.load_cpu_copy(f["host"], mid.view(-1))
    sch.tree_cache.tree_core.set_component_device_value(node, _mamba_ct(), mid)
    _SWAP["fork_loads"] += 1
    _SWAP["load_ms"] += 1e3 * (time.perf_counter() - t0)
    return True


def _load_fork_for(sch, key) -> None:
    """A request about to be admitted (its match in the tree): the deepest given-up tree state
    on its prefix comes back."""
    ids, n_key = key.token_ids, len(key)
    best = None
    for f in _forks.values():
        n = f["n"]
        if n > n_key or (best is not None and n <= best["n"]):
            continue
        if ids[n - 1] == f["tokens"][-1] and tuple(ids[:n]) == f["tokens"]:
            best = f
    if best is not None:
        _load_fork(sch, best)


def evict_for_alloc(orig, self, params, *args, **kwargs):
    """UnifiedRadixCache.evict_for_alloc, AROUND: state slots wanted (a request's copy of a
    cached state, a tree checkpoint, a swap-in): idle sessions and fork points are given up
    first, so SGLang's eviction finds them."""
    if _SCH is not None and getattr(params, "mamba_num", 0):
        _reclaim_state(_SCH, int(params.mamba_num))
    return orig(self, params, *args, **kwargs)


def _may_lock_one_more(sch) -> bool:
    """One more state slot may be locked in the tree (a published prompt, a pin). Without fork
    points given up (ESCROW_SGL_SPILL=0) a locked tree state is never reclaimed, so as many slots
    as requests can run stay for their own states (ESCROW_SGL_STATE_RESERVE, default the
    scheduler's max running requests): a request's state is copied from the tree at its match,
    before admission's budget, and SGLang stops on the assertion when no slot is left for it."""
    if SPILL:
        return True
    mp, _ = _mamba(sch)
    pr = getattr(sch.tree_cache, "mamba_protected_size", None)
    if mp is None or pr is None or not hasattr(mp, "size"):
        return True
    reserve = RESERVE if RESERVE >= 0 else int(getattr(sch, "max_running_requests", 0) or 0)
    return pr() + 1 <= int(mp.size) - reserve


def prepare_caching(orig, self, req, insert_params, token_ids_len, is_finished):
    """MambaComponent.prepare_for_caching_req, AROUND: a checkpoint that copies a state into the
    tree (a first prompt's, a pin's) needs a state slot. If none can be had (free, evictable,
    from idle sessions or fork points), nothing is published: SGLang's own path for a request
    with no state to cache (``return 0``), instead of its assertion stopping the server. The
    session runs on; a later check starts from what the tree has."""
    if (is_finished or _SCH is None or self.cache.enable_mamba_extra_buffer
            or self.int8_ckpt_pool is not None):
        return orig(self, req=req, insert_params=insert_params, token_ids_len=token_ids_len,
                    is_finished=is_finished)
    s = getattr(req, "session", None)
    _reclaim_state(_SCH, 1, but=s.session_id if s is not None else None)
    if _short(_SCH, 1) > 0 or not _may_lock_one_more(_SCH):
        if not _SWAP["publish_skipped"]:
            _swap_debug("no state slot for a checkpoint: not published")
        _SWAP["publish_skipped"] += 1
        return 0
    return orig(self, req=req, insert_params=insert_params, token_ids_len=token_ids_len,
                is_finished=is_finished)


def _swap_debug(why: str) -> None:
    """What holds the state slots, to the server's log (a slot shortage the swapping could not
    cover)."""
    import sys
    sch = _SCH
    mp, alloc = _mamba(sch)
    sess = sch.tree_cache.session.slots
    ctl = sch.session_controller
    rows = {sid: {"mamba": sl.kv.holds_mamba, "row": sl.kv.holds_kv,
                  "inflight": bool(getattr(ctl.get(sid), "_inflight", False)),
                  "publishes": bool(getattr(sl, "publishes_prompt", False)),
                  "swapped": sid in _swapped} for sid, sl in sess.items()}
    ev = getattr(sch.tree_cache, "mamba_evictable_size", None)
    pr = getattr(sch.tree_cache, "mamba_protected_size", None)
    print("ESCROW_SWAP_DEBUG", why, json.dumps({
        "free": int(alloc.available_size()), "evictable": ev() if ev else None,
        "protected": pr() if pr else None, "slots": int(mp.size) if hasattr(mp, "size") else None,
        "running": len(getattr(getattr(sch, "running_batch", None), "reqs", []) or []),
        "waiting": len(getattr(sch, "waiting_queue", []) or []),
        "spilled": len(_forks), "spillable": len(_spillable(sch)) if SPILL else None,
        "sessions": rows, "swap": _SWAP}, default=str), file=sys.stderr, flush=True)


def ensure_mamba_capacity(orig, req_to_token_pool, reqs, tree_cache):
    """allocation.ensure_mamba_capacity, AROUND: the state slots a batch's new rows take; what
    the tree cannot give is taken from idle sessions."""
    ok = orig(req_to_token_pool, reqs, tree_cache)
    if not ok and _SCH is not None:
        need = sum(1 for r in reqs if not r.kv.holds_mamba)
        _reclaim_state(_SCH, need)
        ok = orig(req_to_token_pool, reqs, tree_cache)
    return ok


def _publishes(req) -> bool:
    """A streaming session's first turn: at its prefill's end SGLang copies its prompt's state
    into the tree (a second state slot)."""
    s = getattr(req, "session", None)
    if s is None or not getattr(s, "streaming", False) or _SCH is None:
        return False
    sl = _SCH.tree_cache.session.slots.get(s.session_id)
    return sl is None or bool(getattr(sl, "publishes_prompt", False))


def prefill_adder_init(result, self, *args, **kwargs):
    """PrefillAdder.__init__, AFTER: state slots gate admission, with SGLang's own gate (the
    one it uses for its unified pool: a request's slots counted against what is free); free
    here is the pool's free slots, the tree's evictable ones and those of idle sessions (taken
    by swapping them out when the slots are allocated). Without it SGLang admits more requests
    than there are slots for their prompts' copies and stops on an assertion."""
    if _SCH is None or not getattr(self, "is_hybrid_ssm_cache", False) or self._mamba_slot_cost:
        return result
    mp, alloc = _mamba(_SCH)
    if alloc is None:
        return result
    ev = getattr(self.tree_cache, "mamba_evictable_size", None)
    self._mamba_slot_cost = 1  # one token's budget per slot: the gate is rem_mamba_slots
    idle = _idle(_SCH)
    self.rem_mamba_slots = alloc.available_size() + (ev() if ev is not None else 0) + len(idle)
    if SPILL:  # and the tree slots swapped sessions (and the idle ones, once out) hold
        self.rem_mamba_slots += len(_spillable(_SCH)) + sum(
            1 for _, sid, sl in idle if sid not in _forks and _holds_tree_state(_SCH, sl))
    return result


def mamba_gap_budget(orig, self, req, *args, **kwargs):
    """PrefillAdder._mamba_gap_budget_for_req, AROUND: a first turn takes one more slot (its
    prompt's copy in the tree). Only while the budget has it: else the first turn is
    admitted on its own slot and publishes nothing (``prepare_caching``); asking for both made
    it wait at the head of the queue with every request behind it (a check's first turn, one
    slot free, the rest locked in the tree)."""
    n = orig(self, req, *args, **kwargs)
    if self._mamba_slot_cost and _publishes(req) and (
            self.rem_mamba_slots is None
            or self.rem_mamba_slots >= n // self._mamba_slot_cost + 1):
        n += self._mamba_slot_cost
    return n


def _idle(sch, but: str | None = None) -> list:
    """Sessions that hold a row and have no request in flight, least recently used first."""
    sess = sch.tree_cache.session
    ctl = sch.session_controller
    out = []
    for sid, sl in sess.slots.items():
        if sid == but or sid in _swapped or sid in _busy or not sl.kv.holds_kv:
            continue
        se = ctl.get(sid)
        if se is None or getattr(se, "_inflight", False):
            continue
        out.append((_last_used.get(sid, 0.0), sid, sl))
    out.sort(key=lambda x: x[0])
    return out


def _swap_pressure(sch) -> None:
    """Top of the scheduler loop: requests wait that need a row or a state slot, and there are
    fewer free than they need: as many idle sessions are swapped out."""
    wq = getattr(sch, "waiting_queue", None) or []
    if not wq:
        return
    slots = sch.tree_cache.session.slots
    need = 0
    for r in wq:
        s = r.session
        if s is not None and getattr(s, "streaming", False):
            sl = slots.get(s.session_id)
            if sl is not None and sl.kv.holds_kv:
                continue  # it runs on its session's row and state
        need += 1
    deficit = need - sch.req_to_token_pool.available_size()
    mp, alloc = _mamba(sch)
    if alloc is not None:
        have = alloc.available_size()
        ev = getattr(sch.tree_cache, "mamba_evictable_size", None)
        have += ev() if ev is not None else 0
        deficit = max(deficit, need - have)
    if deficit <= 0:
        return
    import torch
    torch.cuda.synchronize()
    for _, sid, sl in _idle(sch)[:deficit]:
        _swap_out(sch, sid, sl)
    if SPILL and alloc is not None:  # the state slots still missing: fork points too,
        # no more than the free rows can admit now
        short = min(_short(sch, need), sch.req_to_token_pool.available_size())
        if short > 0:
            for _, sid, sl in _spillable(sch)[:short]:
                _spill(sch, sid, sl)


# ------------------------------------------- dropping sessions, the KV pool full
def _running_ids(sch) -> set:
    """The requests the scheduler is running: decoding, being prefilled in chunks, in the
    batch on the device."""
    out = set()
    for b in (getattr(sch, "running_batch", None), getattr(sch, "cur_batch", None)):
        for r in (getattr(b, "reqs", None) or []):
            out.add(id(r))
    ch = getattr(sch, "chunked_req", None)
    if ch is not None:
        out.add(id(ch))
    return out


def _droppable(sch) -> list:
    """Sessions holding KV (a row, kept indices when swapped out, a tree lock) that run
    nothing: (last used, id, the session's waiting requests), least recently used first."""
    sess = sch.tree_cache.session.slots
    ctl = sch.session_controller
    run = _running_ids(sch)
    waiting: dict[str, list] = {}
    for r in getattr(sch, "waiting_queue", None) or []:
        s = r.session
        if s is not None and getattr(s, "streaming", False):
            waiting.setdefault(s.session_id, []).append(r)
    out = []
    for sid, sl in sess.items():
        if sid in _busy:
            continue
        if not (sl.kv.holds_kv or sid in _swapped or getattr(sl, "lock", None) is not None):
            continue
        se = ctl.get(sid)
        if se is None:
            continue
        ws = waiting.get(sid, [])
        if getattr(se, "_inflight", False) and not ws:
            continue  # its request runs, or is on its way to the queue
        if any(id(r) in run or getattr(r.kv, "retraction_backup", None) is not None
               for r in ws):
            continue
        out.append((_last_used.get(sid, 0.0), sid, ws))
    out.sort(key=lambda x: x[0])
    return out


def _drop(sch, sid: str, ws: list) -> None:
    """The session's KV released (SGLang's release of a session, the swap's kept indices and a
    given-up fork point with it: ``release_session``); the session is kept. Its waiting
    requests give back the record they borrowed and are matched afresh."""
    t0 = time.perf_counter()
    cache = sch.tree_cache
    sl = cache.session.slots.get(sid)
    if sl is None:
        return
    sw = _swapped.get(sid)
    n = int(sw["n"]) if sw is not None else int(sl.kv.kv_allocated_len)
    for r in ws:
        if r.kv is sl.kv:
            r.detach_kv()
        if sw is not None and sw.get("pending") is r:
            sw["pending"] = None
    cache.session.release_session(sid)  # (through release_session below when swapping)
    _last_used[sid] = time.monotonic()  # (not dropped again before the others)
    _DROP["drops"] += 1
    _DROP["drop_waiting"] += int(bool(ws))
    _DROP["drop_tokens"] += n
    _DROP["drop_ms"] += 1e3 * (time.perf_counter() - t0)


def _drop_pressure(sch) -> None:
    """Top of the scheduler loop: requests wait and no batch has run for DROP_AFTER seconds
    (each request needs KV the sessions hold): the least recently used session that runs
    nothing is dropped, one per DROP_AFTER seconds."""
    now = time.monotonic()
    ct = int(getattr(sch, "forward_ct", 0))
    if not (getattr(sch, "waiting_queue", None) or []) or ct != _stall["ct"]:
        _stall.update(since=now, ct=ct)
        return
    if now - _stall["since"] < DROP_AFTER or now - _stall["last_drop"] < DROP_AFTER:
        return
    if _stall["since"] > _stall["last_drop"]:
        _DROP["stalls"] += 1
    _stall["last_drop"] = now
    cand = _droppable(sch)
    if not cand:
        _DROP["drop_none"] += 1
        return
    import torch
    torch.cuda.synchronize()
    _, sid, ws = cand[0]
    _drop(sch, sid, ws)


def _resident(sch, sid: str) -> None:
    """A control command on a swapped session: it is swapped in now (a row and a state slot,
    another idle session swapped out for them if need be)."""
    sw = _swapped.get(sid)
    if sw is None:
        return
    t0 = time.perf_counter()
    slot = _slot(sch, sid)
    pool = sch.req_to_token_pool
    rows = pool.alloc_rows(1)
    if rows is None:
        for _, other, sl in _idle(sch, but=sid)[:1]:
            _swap_out(sch, other, sl)
        rows = pool.alloc_rows(1)
        if rows is None:  # every row runs a request: the command waits for one
            raise _Wait("no request row to swap the session in")
    row = rows[0]
    pool.req_to_token[row, :sw["n"]] = sw["idx"]
    slot.kv.req_pool_idx = row
    mp, alloc = _mamba(sch)
    if mp is not None and (sw["mamba"] is not None or sw.get("frame")):
        if alloc.available_size() < 1:
            from sglang.srt.mem_cache.base_prefix_cache import EvictParams
            sch.tree_cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
        mid = alloc.alloc(1)
        if mid is None:
            pool.free(slot)  # the row back; the command waits and tries again
            raise _Wait("no state slot to swap the session in")
        slot.kv.mamba_pool_idx = mid[0]
        pool.req_index_to_mamba_index_mapping[row] = mid[0].to(
            pool.req_index_to_mamba_index_mapping.dtype)
        _load_state(sch, sw, mid[0])
    del _swapped[sid]
    _SWAP["in"] += 1
    _SWAP["in_ctl"] += 1
    _SWAP["in_ms"] += 1e3 * (time.perf_counter() - t0)


# ------------------------------------------------------------------------------------ H5
def _slot(sch, sid: str):
    s = sch.tree_cache.session.slots.get(sid)
    if s is None:
        raise KeyError(f"no streaming session slot {sid}")
    return s


def _mamba(sch):
    pool = sch.req_to_token_pool
    return (pool.mamba_pool, pool.mamba_allocator) if hasattr(pool, "mamba_pool") else (None, None)


def _kv_buffers(sch):
    kv = sch.token_to_kv_pool_allocator.get_kvcache()
    for name in ("full_kv_pool", "full_pool"):
        kv = getattr(kv, name, kv)
    return list(getattr(kv, "k_buffer", []) or []), list(getattr(kv, "v_buffer", []) or [])


# ------------------------------------------------------------------- the fork point
def _pin(sch, sid: str, n: int, tokens) -> dict:
    """The fork point at the last trusted token: the session's context up to ``n`` tokens goes
    into SGLang's prefix cache and the session's own tree lock moves onto it, so it stays
    resident while the session lives and a request on the same tokens (the counterfactual's
    fork) starts there. SGLang's checkpoint path does the work, as it does for a streaming
    session's first prompt: the KV pages are shared, not copied, and the tree owns [0, n) from
    here on; a hybrid model's recurrent state at n is copied into a slot of SGLang's state pool
    on the node, and the first prompt's state, no longer locked, becomes evictable. The
    session's context may not be cut back below n afterwards (the client refuses that)."""
    import copy
    from array import array
    cache = sch.tree_cache
    slot = _slot(sch, sid)
    sess = sch.session_controller.get(sid)
    if sess is None or len(sess.req_nodes) != 1 or sess._inflight:
        raise RuntimeError("the session has no finished request to pin")
    if getattr(cache, "enable_mamba_extra_buffer", False):
        raise RuntimeError("pin needs the no_buffer state cache (the overlap scheduler off)")
    [node] = list(sess.req_nodes.values())
    last = node.req
    have = list(last.origin_input_ids) + list(last.output_ids)
    n = min(int(n), int(slot.kv.kv_committed_len), len(have))
    if tokens is not None and [int(t) for t in tokens[:n]] != have[:n]:
        raise RuntimeError("the client's context is not the session's")
    before = int(slot.kv.cache_protected_len)
    if n <= before:
        return {"n": before, "new": 0, "committed": int(slot.kv.kv_committed_len)}
    mp, alloc = _mamba(sch)
    if mp is not None:  # the fork point's state copy needs a slot: none, and the pin fails
        if SWAP:        # cleanly here, not on SGLang's assertion half-way through
            _reclaim_state(sch, 1, but=sid)
        ev = getattr(cache, "mamba_evictable_size", None)
        if alloc.available_size() + (ev() if ev is not None else 0) < 1:
            raise _Wait("no state slot for the fork point")
    # a stand-in for the request SGLang's checkpoint path takes: the session's record, its
    # lock and its tokens, not finished (so a hybrid state is copied, not handed over)
    r = copy.copy(last)
    ids = array(last.origin_input_ids.typecode, have[:n]) \
        if isinstance(last.origin_input_ids, array) else have[:n]
    r.kv, r.finished_reason, r.output_ids = slot.kv, None, []
    r.origin_input_ids = r.origin_input_ids_unpadded = r.full_untruncated_fill_ids = ids
    r.lock, slot.lock = slot.lock, None
    try:
        cache.checkpoint_into_tree(r, up_to=n)
    finally:
        slot.lock, r.lock = r.lock, None
    _STATS["pins"] = _STATS.get("pins", 0) + 1
    now = int(slot.kv.cache_protected_len)
    if now > before:  # the lock is on the new node, with its state: the old one's
        _forks.pop(sid, None)  # host copy is not needed any more
    return {"n": now, "new": now - before, "committed": int(slot.kv.kv_committed_len)}


def run_cmd(sch, cmd: dict) -> dict:
    import torch
    op = cmd["op"]
    mp, alloc = _mamba(sch)
    if op == "ping":  # and the memory budget's numbers (escrow.engine.sgl_diag)
        from escrow.engine import sgl_diag
        return {"ok": True, "hybrid": mp is not None, "frames": FRAMES,
                "decode_resume": DECODE_RESUME, "stats": dict(_STATS),
                "pin": not getattr(sch.tree_cache, "enable_mamba_extra_buffer", False),
                "overlap": not getattr(getattr(sch, "server_args", None),
                                       "disable_overlap_schedule", True),
                "swap": SWAP, "spill": SPILL, "drop": DROP,
                "swap_stats": {**_SWAP, "swapped": len(_swapped), "spilled": len(_forks)},
                "drop_stats": dict(_DROP),
                "tree_core": type(getattr(sch.tree_cache, "tree_core", None)).__name__,
                **sgl_diag.memory(sch, mp, alloc, _kv_buffers(sch), _saved)}
    if op == "sessions":
        from escrow.engine import sgl_diag
        return {**sgl_diag.sessions(sch), "swapped": sorted(_swapped),
                "rows_free": int(sch.req_to_token_pool.available_size()),
                "mamba_free": int(alloc.available_size()) if alloc is not None else None}
    torch.cuda.synchronize()  # the last batch has left the device
    if op == "swap_out":  # (diagnostics) this session out now, if it is idle
        slot = _slot(sch, cmd["sid"])
        if cmd["sid"] not in _swapped and slot.kv.holds_kv:
            _swap_out(sch, cmd["sid"], slot)
        return {"swapped": cmd["sid"] in _swapped}
    if op == "spill":  # (diagnostics) this session out, and its tree state given up
        sid = cmd["sid"]
        slot = _slot(sch, sid)
        if sid not in _swapped and slot.kv.holds_kv:
            _swap_out(sch, sid, slot)
        if sid not in _forks and _holds_tree_state(sch, slot):
            _spill(sch, sid, slot)
        return {"swapped": sid in _swapped, "spilled": sid in _forks}
    if op == "fork":  # (diagnostics) where the session's tree state is
        sid = cmd["sid"]
        slot = _slot(sch, sid)
        from sglang.srt.session.streaming_session import is_virtual_node
        f = _forks.get(sid)
        node = f["node"] if f is not None else getattr(slot.lock, "node", None)
        dev = node is not None and not is_virtual_node(node) and \
            _tree_state(sch, node) is not None
        return {"spilled": f is not None, "n": int(slot.kv.cache_protected_len),
                "on_device": bool(dev), "locked_state": _holds_tree_state(sch, slot)}
    if op == "evict_states":  # (diagnostics) every evictable tree state off the device
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        ev = int(sch.tree_cache.mamba_evictable_size())
        if ev:
            sch.tree_cache.evict(EvictParams(num_tokens=0, mamba_num=ev))
        return {"evictable_before": ev,
                "evictable_after": int(sch.tree_cache.mamba_evictable_size()),
                "free": int(alloc.available_size()) if alloc is not None else None}
    sid = cmd.get("sid")
    if sid is None:
        return _session_cmd(sch, cmd, op, mp)
    _busy.add(sid)  # not swapped out again while the command works on its row and state
    try:
        return _session_cmd(sch, cmd, op, mp)
    finally:
        _busy.discard(sid)


def _session_cmd(sch, cmd: dict, op: str, mp) -> dict:
    import torch
    if "sid" in cmd and op in ("save", "restore", "pin", "hash", "swap_in"):
        _resident(sch, cmd["sid"])
    if op == "swap_in":
        return {"swapped": False}
    if op == "save":
        slot = _slot(sch, cmd["sid"])
        committed = int(slot.kv.kv_committed_len)
        if mp is None or slot.kv.mamba_pool_idx is None:
            return {"slot": -1, "committed": committed}
        return {"slot": _save(sch, slot.kv.mamba_pool_idx), "committed": committed}
    if op == "restore":
        if cmd["slot"] < 0:
            return {"ok": True}
        _restore(sch, _slot(sch, cmd["sid"]).kv.mamba_pool_idx, cmd["slot"])
        torch.cuda.current_stream().synchronize()
        return {"ok": True}
    if op == "free":
        for k in cmd.get("slots", [cmd.get("slot")]):
            _saved.pop(k, None)
        return {"ok": True}
    if op == "pin":
        return _pin(sch, cmd["sid"], cmd["n"], cmd.get("tokens"))
    if op == "hash":
        slot = _slot(sch, cmd["sid"])
        n = int(cmd["n"])
        m = hashlib.sha256(str(n).encode())
        if n:
            idx = sch.req_to_token_pool.req_to_token[slot.kv.req_pool_idx, :n].long()
            ks, vs = _kv_buffers(sch)
            for buf in ks + vs:
                m.update(buf[idx].contiguous().view(torch.uint8).cpu().numpy().tobytes())
        if mp is not None and slot.kv.mamba_pool_idx is not None:
            i = _phys(sch, slot.kv.mamba_pool_idx)
            for t in _states(sch):
                m.update(t[:, i].contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return {"hash": m.hexdigest(), "committed": int(slot.kv.kv_committed_len)}
    raise ValueError(op)


def _serve():
    if os.path.exists(CTL):
        os.remove(CTL)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(CTL)
    # only the server's own user reaches the control socket (the controller service runs
    # as that user; an application running as another user cannot pin, restore or hash)
    os.chmod(CTL, 0o600)
    srv.listen(64)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=_client, args=(conn,), daemon=True).start()


def _client(conn):
    f = conn.makefile("rwb")
    for line in f:
        done, box = threading.Event(), {}
        _cmds.put((json.loads(line), box, done))
        done.wait()
        f.write((json.dumps(box) + "\n").encode())
        f.flush()


class _Wait(RuntimeError):
    """A control command on a swapped session that needs a request row or a state slot
    none is free for: it waits (tried again at the top of each scheduler loop) up to CTL_WAIT
    seconds instead of failing at once. With every row running a request, a pin failed outright
    and the session's checks went without a fork point (118 of 136 at 32 sessions)."""


CTL_WAIT = float(os.environ.get("ESCROW_SGL_CTL_WAIT", "60"))
_held_cmds: list = []  # [cmd, box, done, deadline, first try] of the commands waiting


def _try_cmd(sch, item: list) -> bool:
    """True when the command is answered (its result or an error), False while it waits."""
    cmd, box, done, deadline, t0 = item
    try:
        box.update(run_cmd(sch, cmd))
    except _Wait as ex:
        if time.monotonic() < deadline:
            return False
        box.update({"error": f"{type(ex).__name__}: {ex}"})
        _STATS["ctl_wait_failed"] = _STATS.get("ctl_wait_failed", 0) + 1
    except Exception as ex:  # reported to the controller, the server goes on
        box.update({"error": f"{type(ex).__name__}: {ex}"})
    if time.monotonic() - t0 > 0.05:
        _STATS["ctl_waited"] = _STATS.get("ctl_waited", 0) + 1
        _STATS["ctl_wait_s"] = _STATS.get("ctl_wait_s", 0.0) + time.monotonic() - t0
    done.set()
    return True


def ingest_requests(orig, self, *args, **kwargs):
    if _held_cmds:  # the waiting ones first, in order
        _held_cmds[:] = [it for it in _held_cmds if not _try_cmd(self, it)]
    while not _cmds.empty():
        cmd, box, done = _cmds.get_nowait()
        now = time.monotonic()
        it = [cmd, box, done, now + CTL_WAIT, now]
        if not _try_cmd(self, it):
            _held_cmds.append(it)
    if SWAP:
        try:
            _swap_pressure(self)
        except Exception as ex:  # noqa: BLE001  (logged; the scheduler goes on)
            _SWAP["error"] = f"{type(ex).__name__}: {ex}"[:300]
    if DROP:
        try:
            _drop_pressure(self)
        except Exception as ex:  # noqa: BLE001  (logged; the scheduler goes on)
            _DROP["error"] = f"{type(ex).__name__}: {ex}"[:300]
    return orig(self, *args, **kwargs)


def scheduler_init(result, self, *args, **kwargs):
    global _SCH
    _SCH = self
    threading.Thread(target=_serve, daemon=True).start()


# ------------------------------------------------------------ the overlap scheduler (A)
def _gate_stopped(req) -> bool:
    cp = _custom(req)
    if "gate" not in cp or "slot" not in cp:
        return False
    from escrow.engine import sgl_gate as G
    return bool(G.table(cp["gate"])[int(cp["slot"]), G.STOPPED])


def reqs_finishing_inflight(orig, self, batch):
    """Scheduler._reqs_finishing_inflight, AROUND: the requests the gate stopped in the batch
    still in flight are left out of the next one too (their queued result ends them)."""
    out = orig(self, batch)
    q = getattr(self, "result_queue", None)
    if not q:
        return out
    queued = set(q[0][0].reqs)
    more = [r for r in batch.reqs if r in queued and r not in out and _gate_stopped(r)]
    _STATS["excluded"] += len(more)
    return out + more if more else out


# ------------------------------------------------- 1-token continuations as decode (C)
def _one_token_continuations(fb) -> bool:
    """A prefill batch whose every row is a escrow request (its custom params) extending one
    token on a prefix it already holds. Decided from the forward batch itself: with the
    overlap scheduler the forward does not run inside Scheduler.run_batch's call."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    if not (DECODE_RESUME and fb.forward_mode == ForwardMode.EXTEND and fb.extend_seq_lens_cpu
            and all(int(n) == 1 for n in fb.extend_seq_lens_cpu)):
        return False
    cps = getattr(getattr(fb, "sampling_info", None), "custom_params", None)
    ok = bool(fb.extend_prefix_lens_cpu and cps and len(cps) == len(fb.extend_seq_lens_cpu)
              and all(int(p) > 0 for p in fb.extend_prefix_lens_cpu)
              and all(isinstance(c, dict) and c.get("escrow_decode") for c in cps))
    if not ok:
        _STATS["flip_skipped"] += 1
        _STATS["skip_last"] = {"prefix": list(fb.extend_prefix_lens_cpu or [])[:4],
                               "cps": None if cps is None else [
                                   sorted(c)[:6] if isinstance(c, dict) else c
                                   for c in cps[:2]]}
    return ok






def model_forward(orig, self, forward_batch, *args, **kwargs):
    """ModelRunner.forward, AROUND: a batch of 1-token continuations runs in DECODE mode (the
    decode kernels and, for a hybrid model, the recurrent GDN update instead of the chunked
    one)."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    fb = forward_batch
    if not _one_token_continuations(fb):
        return orig(self, forward_batch, *args, **kwargs)
    self._maybe_execute_deferred_mamba_cow_and_clear(fb)  # (an extend's; none for a session)
    _STATS["flips"] += 1
    fb.forward_mode = ForwardMode.DECODE
    try:
        return orig(self, forward_batch, *args, **kwargs)
    finally:
        fb.forward_mode = ForwardMode.EXTEND


def register():
    """The plugin's entry point (sglang.srt.plugins)."""
    if os.environ.get("ESCROW_SGL_PATCH") != "1":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    for target, hook, kind in [
            ("sglang.srt.session.session_controller.Session.create_req", create_req,
             HookType.AROUND),
            ("sglang.srt.session.streaming_session.StreamingSession.try_match_prefix",
             try_match_prefix, HookType.AROUND),
            ("sglang.srt.managers.scheduler.Scheduler.ingest_requests", ingest_requests,
             HookType.AROUND),
            ("sglang.srt.managers.scheduler.Scheduler._reqs_finishing_inflight",
             reqs_finishing_inflight, HookType.AROUND),
            ("sglang.srt.model_executor.model_runner.ModelRunner.forward", model_forward,
             HookType.AROUND),
            ("sglang.srt.managers.scheduler.Scheduler.__init__", scheduler_init,
             HookType.AFTER)]:
        HookRegistry.register(target, hook, kind)
    if SWAP:  # swapping idle sessions out
        for target, hook in [
                ("sglang.srt.mem_cache.allocation._prefix_kv_indices", prefix_kv_indices),
                ("sglang.srt.mem_cache.memory_pool.ReqToTokenPool.alloc", pool_alloc),
                ("sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.alloc", pool_alloc),
                ("sglang.srt.session.streaming_session.StreamingSession.release_session",
                 release_session),
                ("sglang.srt.managers.scheduler_components.pool_stats_observer."
                 "SchedulerPoolStatsObserver.session_held_tokens", session_held_tokens),
                ("sglang.srt.mem_cache.unified_cache.components.mamba.MambaComponent."
                 "_alloc_mamba_slot", alloc_mamba_slot),
                ("sglang.srt.mem_cache.allocation.ensure_mamba_capacity",
                 ensure_mamba_capacity),
                ("sglang.srt.managers.schedule_policy.PrefillAdder._mamba_gap_budget_for_req",
                 mamba_gap_budget),
                # a state slot wanted anywhere: idle sessions and fork points first; a
                # checkpoint with none left publishes nothing instead of stopping the server
                ("sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.evict_for_alloc",
                 evict_for_alloc),
                ("sglang.srt.mem_cache.unified_cache.components.mamba.MambaComponent."
                 "prepare_for_caching_req", prepare_caching)]:
            HookRegistry.register(target, hook, HookType.AROUND)
        HookRegistry.register("sglang.srt.managers.schedule_policy.PrefillAdder.__init__",
                              prefill_adder_init, HookType.AFTER)
    if os.environ.get("ESCROW_SGL_DEBUG"):  # the forward log (escrow.engine.sgl_diag)
        from escrow.engine.sgl_diag import debug_forward
        HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.forward",
                              debug_forward, HookType.AROUND)
