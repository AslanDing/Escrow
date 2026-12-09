"""H1 / H2 on SGLang: the controller's per-step logit processor (runs in the server's scheduler
process, on every decode step of every escrow request in the batch).

Two jobs, both on the batch's logits before sampling:
- R2: the role and response tokens the model may never write are masked (one vectorized
  op for all rows);
- the safe-point gate: when the controller has an event pending for a session, it raises
  that session's flag in a shared-memory table; at the next safe point (the last token ends
  a sentence, or K tokens have passed, and the model is not inside a <tool_call> block; for
  a HIGH event at once) the gate records the model's own choice (the argmax after the R2
  mask) and forces <|im_end|>, so the request stops there and the controller takes over.
  A HIGH event may cut an open call block when the controller can cut it back (``preempt``).

Shared memory (one int32 table per server, ``/dev/shm/escrow_gate_<port>``): row s =
[flag, waited, choice, stopped, from, want, frame, frame_pos]; flag 0 none, 1 safe point,
2 HIGH. The controller owns flag, from and want and resets the rest; the gate writes waited,
choice, stopped and the frame. ``from`` > 0: the event is known to come at that context
length (a scheduled event), so the gate counts the flag only once the context
has reached it and the safe point does not depend on how far the server runs ahead of the
controller. ``want``: at the stop, copy the request's recurrent state into a frame (the
plugin's ``take_frame``) and note its id and the context length it holds (``frame``,
``frame_pos``), so the controller's CHECKPOINT needs no round trip. Nothing here imports
SGLang: the class is pickled by reference and loaded by SGLang's CustomLogitProcessor path.
"""

import os

import numpy as np
import torch

COLS = 8
FLAG, WAITED, CHOICE, STOPPED, FROM, WANT, FRAME, FRAME_POS = range(COLS)
_tables: dict[str, np.memmap] = {}
_sent_end: dict[str, torch.Tensor] = {}
_banned: dict[tuple, torch.Tensor] = {}


def table(path: str, slots: int | None = None, create: bool = False) -> np.memmap:
    """The shared gate table (created by the controller side, opened by the gate)."""
    if create:
        need = slots * COLS * 4
        if os.path.exists(path) and os.path.getsize(path) == need:
            # zeroed in place: several client processes start at once against one server, and
            # rewriting the file let another one map it while it was empty ("mmap length is
            # greater than file size"); the server keeps the same inode mapped
            z = np.memmap(path, dtype=np.int32, mode="r+", shape=(slots, COLS))
            z[:] = 0
            z.flush()
            del z
        else:  # new (or another size): written aside, then renamed into place at once
            tmp = f"{path}.{os.getpid()}.tmp"
            np.zeros((slots, COLS), dtype=np.int32).tofile(tmp)
            os.replace(tmp, path)
            _tables.pop(path, None)
    t = _tables.get(path)
    if t is None or create:
        n = os.path.getsize(path) // (4 * COLS)
        t = np.memmap(path, dtype=np.int32, mode="r+", shape=(n, COLS))
        _tables[path] = t
    return t


def _in_call(req, call_open: int, call_close: int) -> bool:
    """Whether the request's output has a <tool_call> that is not closed yet (a call never
    spans requests: every request starts at a safe point)."""
    ids = req.output_ids
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] == call_close:
            return False
        if ids[i] == call_open:
            return True
    return False


class EscrowGate:
    def __call__(self, logits: torch.Tensor, custom_param_list=None) -> torch.Tensor:
        if not custom_param_list:
            return logits
        p0 = next((p for p in custom_param_list if p), None)
        if p0 is None:
            return logits
        key = tuple(p0["banned"])
        b = _banned.get(key)
        if b is None or b.device != logits.device:
            b = _banned[key] = torch.tensor(key, dtype=torch.long, device=logits.device)
        logits.index_fill_(1, b, float("-inf"))  # R2, every row at once
        # a row with no token left (a schema's grammar, applied before this, allows only
        # tokens R2 bans): it ends the turn there. Greedy decoding took token 0 from such a row
        # silently; a batch that samples turns it into NaN probabilities and the server dies.
        dead = torch.isneginf(logits).all(dim=1)
        if bool(dead.any()):
            logits[dead, p0["im_end"]] = 0.0
        t = table(p0["gate"])
        slots = [p["slot"] if p else -1 for p in custom_param_list]
        up = t[[s for s in slots if s >= 0], FLAG]
        if not up.any():  # the common case: no event pending anywhere in the batch
            return logits
        for row, p in enumerate(custom_param_list):
            if not p:
                continue
            s = p["slot"]
            flag = int(t[s, FLAG])
            if flag == 0 or t[s, STOPPED]:
                continue
            req = p.get("__req__")
            if req is None:
                continue
            ids = req.output_ids
            fr = int(t[s, FROM])
            if fr and len(req.origin_input_ids) + len(ids) < fr:
                continue  # a scheduled event, not due yet
            if flag == 2 and p.get("preempt"):
                safe = True
            else:
                if _in_call(req, p["call_open"], p["call_close"]):
                    continue
                if flag == 2:
                    safe = True
                else:
                    ends = _sent_end.get(p["sent_end"])
                    if ends is None:
                        ends = _sent_end[p["sent_end"]] = torch.from_numpy(
                            np.load(p["sent_end"])).bool()
                    last = int(ids[-1]) if len(ids) else -1
                    safe = len(ids) == 0 or (0 <= last < len(ends) and bool(ends[last])) \
                        or int(t[s, WAITED]) >= p["wait"]
            if not safe:
                t[s, WAITED] += 1
                continue
            t[s, CHOICE] = int(torch.argmax(logits[row]))
            t[s, STOPPED] = 1
            if t[s, WANT]:
                from escrow.engine import sgl_patch  # the server's plugin, same process
                t[s, FRAME] = sgl_patch.take_frame(req)
                t[s, FRAME_POS] = len(req.origin_input_ids) + len(ids)
            logits[row].fill_(float("-inf"))
            logits[row, p["im_end"]] = 0.0
        return logits
