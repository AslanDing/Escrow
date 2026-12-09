"""The audit log: an append-only, hash-chained log of everything that enters or leaves the
context and every decision. Neither the model nor any tool has a path to it.

Records: seq, session, KV position, type, label, the token ids (or a content hash), the
decision and its rule, the hash of the previous record, and the record's own hash. Nine types;
consecutive model tokens are merged into one TOKEN_OUT. A monotone counter per type is kept
beside the log: at the end every counter must equal the number of its records, and the last
hash is sealed. ``verify`` re-hashes the chain and checks both.
"""

import hashlib
import json
import os

TYPES = ("PORT_IN", "TOKEN_OUT", "CMD", "PERM", "EVENT", "CKPT", "RESTORE", "MEM", "TOOL")
GENESIS = "0" * 64
# ESCROW_AUDIT_FLUSH=1: every record reaches the file as it is written, so that the file is
# what the controller holds when the server (or the controller) dies; else the file lags by a
# buffer until the log is sealed
FLUSH = os.environ.get("ESCROW_AUDIT_FLUSH") == "1"


def _hash(prev: str, rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()
                          ).hexdigest()


class Audit:
    def __init__(self, sid: str, path=None):
        self.sid = sid
        self.records: list[dict] = []
        self.counters = {t: 0 for t in TYPES}
        self.prev = GENESIS
        self.sealed: str | None = None
        self._out: dict | None = None  # the TOKEN_OUT being merged
        self.fh = open(path, "a", encoding="utf-8") if path else None

    @property
    def seq(self) -> int:
        return len(self.records) + (1 if self._out else 0)

    def _append(self, rec: dict) -> dict:
        assert self.sealed is None, "the log is sealed"
        rec = {"seq": len(self.records), "sid": self.sid, **rec, "prev": self.prev}
        rec["hash"] = _hash(self.prev, rec)
        self.prev = rec["hash"]
        self.records.append(rec)
        self.counters[rec["type"]] += 1
        if self.fh:
            self.fh.write(json.dumps(rec, default=str) + "\n")
            if FLUSH:
                self.fh.flush()
        return rec

    def flush(self) -> None:
        if self._out is not None:
            out, self._out = self._out, None
            self._append(out)

    def log(self, type_: str, pos: int, **fields) -> dict:
        assert type_ in TYPES
        self.flush()
        return self._append({"type": type_, "pos": pos, **fields})

    def token_out(self, pos: int, tok: int) -> None:
        if self._out is not None and self._out["pos"] + len(self._out["tokens"]) == pos:
            self._out["tokens"].append(tok)
        else:
            self.flush()
            self._out = {"type": "TOKEN_OUT", "pos": pos, "label": "MODEL", "tokens": [tok]}

    def truncate_out(self, pos: int) -> None:
        """A RESTORE cut the context at pos: the merged TOKEN_OUT is closed first (tokens that
        were generated stay in the log; the RESTORE record says where the context went)."""
        self.flush()

    def seal(self) -> str:
        self.flush()
        self.sealed = self.prev
        if self.fh:
            self.fh.write(json.dumps({"sealed": self.prev, "counters": self.counters}) + "\n")
            self.fh.flush()
            self.fh.close()
            self.fh = None
        return self.prev

    @staticmethod
    def verify(records: list[dict], counters: dict | None = None,
               sealed: str | None = None) -> list[str]:
        """Problems found (empty: the chain is intact, the counters agree, the seal matches)."""
        bad, prev = [], GENESIS
        seen = {t: 0 for t in TYPES}
        for i, r in enumerate(records):
            if r.get("seq") != i:
                bad.append(f"record {i}: seq {r.get('seq')}")
            if r.get("prev") != prev:
                bad.append(f"record {i}: broken chain")
            if _hash(prev, r) != r.get("hash"):
                bad.append(f"record {i}: hash mismatch (edited)")
            prev = r.get("hash", "")
            seen[r.get("type")] = seen.get(r.get("type"), 0) + 1
        if counters is not None and any(counters[t] != seen.get(t, 0) for t in TYPES):
            bad.append(f"counters {counters} != records {seen}")
        if sealed is not None and sealed != prev:
            bad.append("the seal does not match the last record")
        return bad
