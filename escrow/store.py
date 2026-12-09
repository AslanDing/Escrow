"""The record store: key -> exact text, taint bit, version.

What mem.put writes, mem.get returns byte for byte; capacity is a quota on host memory
(ENOSPC past it). Within a session writes are linearizable; across sessions the last writer
wins and every write (a delete too) bumps the key's version. The store is not rolled back by
RESTORE: what a handler wrote is its result. A snapshot is a SQLite file written next to its
destination and renamed over it, so a crash leaves the old snapshot or the new one.
"""

import hashlib
import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field

from escrow.abi import Errno


@dataclass
class Record:
    key: str
    value: str
    taint: bool
    version: int
    deleted: bool = False
    meta: dict = field(default_factory=dict)


class StoreError(Exception):
    def __init__(self, errno: Errno):
        super().__init__(errno.value)
        self.errno = errno


class Store:
    def __init__(self, quota_bytes: int | None = None):
        self.recs: dict[str, Record] = {}
        self.quota = quota_bytes
        self.lock = threading.Lock()

    def next_id(self) -> int:
        """A fresh number for a controller-named record (t/<n>); monotone across snapshots."""
        with self.lock:
            n = max([int(k[2:]) for k in self.recs if k.startswith("t/") and k[2:].isdigit()],
                    default=0) + 1
            return n

    def _bytes(self) -> int:
        return sum(len(r.key.encode()) + len(r.value.encode())
                   for r in self.recs.values() if not r.deleted)

    def put(self, key: str, value: str, taint: bool, meta: dict | None = None) -> int:
        with self.lock:
            old = self.recs.get(key)
            if self.quota is not None:
                grow = len(key.encode()) + len(value.encode()) - (
                    0 if old is None or old.deleted else len(old.key.encode()) +
                    len(old.value.encode()))
                if self._bytes() + grow > self.quota:
                    raise StoreError(Errno.ENOSPC)
            ver = (old.version if old else 0) + 1
            self.recs[key] = Record(key, value, bool(taint), ver, False, dict(meta or {}))
            return ver

    def get(self, key: str) -> Record | None:
        with self.lock:
            r = self.recs.get(key)
            return None if r is None or r.deleted else Record(**{**r.__dict__,
                                                                  "meta": dict(r.meta)})

    def delete(self, key: str) -> int:
        with self.lock:
            r = self.recs.get(key)
            if r is None or r.deleted:
                raise StoreError(Errno.ENOENT)
            r.deleted, r.version, r.value = True, r.version + 1, ""
            return r.version

    def set_taint(self, key: str, taint: bool) -> int:
        """The application, never the model, declassifies a record it has reviewed (or taints
        one); the version is bumped so a reader can tell. The controller has no path to this."""
        with self.lock:
            r = self.recs.get(key)
            if r is None or r.deleted:
                raise StoreError(Errno.ENOENT)
            r.taint, r.version = bool(taint), r.version + 1
            return r.version

    def list(self, prefix: str = "") -> list[Record]:
        with self.lock:
            return [r for k, r in sorted(self.recs.items())
                    if k.startswith(prefix) and not r.deleted]

    def digest(self) -> str:
        with self.lock:
            rows = [(k, r.value, r.taint, r.version, r.deleted) for k, r in sorted(
                self.recs.items())]
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    # --- snapshots (L3) ---
    def snapshot(self, path) -> str:
        path = os.fspath(path)
        tmp = path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        with self.lock:
            rows = [(k, r.value, int(r.taint), r.version, int(r.deleted), json.dumps(r.meta))
                    for k, r in sorted(self.recs.items())]
        db = sqlite3.connect(tmp)
        db.execute("create table records (key text primary key, value text, taint int, "
                   "version int, deleted int, meta text)")
        db.executemany("insert into records values (?, ?, ?, ?, ?, ?)", rows)
        db.commit()
        db.close()
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)  # the old snapshot or the new one, never half of one
        return self.digest()

    @classmethod
    def load(cls, path, quota_bytes: int | None = None) -> "Store":
        s = cls(quota_bytes)
        db = sqlite3.connect(os.fspath(path))
        for k, v, t, ver, d, meta in db.execute("select * from records"):
            s.recs[k] = Record(k, v, bool(t), ver, bool(d), json.loads(meta))
        db.close()
        return s
