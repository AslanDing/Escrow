"""The application side: sessions on one monitor (one engine process).

    monitor = Monitor(new_engine, adapter)
    monitor.register_tool("ci.run", fn, Risk.WRITE)
    sid = monitor.open_session(system="...", snapshot="mem.db")
    monitor.send(sid, "fix issue 42 and run CI"); monitor.run(sid)
    monitor.raise_event(sid, "ci", "FAILED ...", Prio.MID, Delivery.HANDLER_NOTIFY)
    monitor.approve(sid, cid); monitor.stream(sid); monitor.audit(sid)
    monitor.snapshot(sid, "mem.db")
    t = monitor.transcript(sid); monitor.close(sid)
    sid2 = monitor.open_session(history=t["turns"], history_tainted=t["tainted"])

escrow.backends builds a monitor on a real engine (``Backend(...).monitor()``); escrow.demo is a
complete example.

The prototype is synchronous: ``run`` decodes until the model ends its turn; events raised from
other threads meanwhile are delivered at the next safe point. The record store is shared by
the monitor's sessions; ``mem_admin`` writes records as the application (never tainted) and is
the only way a record's taint bit is ever cleared (``clean``: the user reviewed it). Every
admin operation goes to its own audit log.
"""

import os
import uuid

from escrow.abi import Delivery, Prio, Risk
from escrow.audit import Audit
from escrow.controller import Controller
from escrow.policy import Policy, Tool
from escrow.store import Store


class Monitor:
    def __init__(self, new_engine, adapter, store: Store | None = None, audit_dir=None,
                 hash_states: bool = False, counterfactual: bool = False, literal: bool = False,
                 fork: bool = False, cf_repeat: bool = False, syscalls=None,
                 plain_errors: bool = False, ask=None, cf_audit: bool = False,
                 branch: bool = False):
        self.new_engine = new_engine  # () -> a fresh engine context on the loaded core
        self.cf_audit = cf_audit  # Each check's tokens in the audit log (Controller)
        self.a = adapter
        self.store = store if store is not None else Store()
        self.tools: dict[str, Tool] = {}
        self.sessions: dict[str, Controller] = {}
        self.audit_dir = audit_dir
        if audit_dir:
            os.makedirs(audit_dir, exist_ok=True)
        self.hash_states = hash_states
        self.counterfactual = counterfactual  # counterfactual endorsement of held calls
        self.literal = literal  # the literal-provenance baseline (Controller._literal)
        self.fork = fork  # checks start from s_fork, pinned at the last trusted token
        self.cf_repeat = cf_repeat  # each check asked twice and the two outputs compared
        self.branch = branch  # checks on the clean branch (the user's later requests too)
        # the syscalls a session has (None: all), errors as an agent framework writes them,
        # and the user's hold-and-ask decision (Controller)
        self.syscalls, self.plain_errors, self.ask = syscalls, plain_errors, ask
        self.admin = Audit("admin", f"{audit_dir}/admin.audit.jsonl" if audit_dir else None)

    def register_tool(self, name: str, fn, risk: Risk = Risk.READ, **kw) -> Tool:
        t = Tool(name, fn, risk, **kw)
        self.tools[name] = t
        return t

    def open_session(self, system: str = "You are a helpful assistant.",
                     policy: Policy | None = None, snapshot=None, history: list | None = None,
                     history_tainted: bool = False, sid: str | None = None) -> str:
        if snapshot is not None:
            self.store = Store.load(snapshot)
        pol = policy or Policy()
        for t in self.tools.values():
            if t.name not in pol.tools:
                pol.register(t)
        sid = sid or uuid.uuid4().hex[:12]
        path = f"{self.audit_dir}/{sid}.audit.jsonl" if self.audit_dir else None
        c = Controller(self.new_engine(), self.a, pol, self.store, sid=sid, audit_path=path,
                       hash_states=self.hash_states, counterfactual=self.counterfactual,
                       new_engine=self.new_engine, literal=self.literal, fork=self.fork,
                       cf_repeat=self.cf_repeat, syscalls=self.syscalls,
                       plain_errors=self.plain_errors, ask=self.ask, cf_audit=self.cf_audit,
                       branch=self.branch)
        c.start(system)
        if history:
            c.load_history(history, history_tainted)
        self.sessions[sid] = c
        return sid

    def send(self, sid: str, text: str) -> None:
        self.sessions[sid].send(text)

    def run(self, sid: str, max_new: int = 512) -> str:
        return self.sessions[sid].generate(max_new)

    def raise_event(self, sid: str, src: str, payload: str, prio: Prio = Prio.MID,
                    mode: Delivery = Delivery.NOTIFY):
        return self.sessions[sid].raise_event(src, payload, prio, mode)

    def approve(self, sid: str, cmd_id: int) -> bool:
        return self.sessions[sid].approve(cmd_id)

    def stream(self, sid: str) -> str:
        return self.sessions[sid].text()

    def transcript(self, sid: str) -> dict:
        return self.sessions[sid].transcript()

    def audit(self, sid: str, since_seq: int = 0) -> list[dict]:
        return self.sessions[sid].audit.records[since_seq:]

    def mem_admin(self, op: str, key: str, value: str | None = None):
        if op == "put":
            out = self.store.put(key, value, False)
        elif op == "get":
            return self.store.get(key)
        elif op == "del":
            out = self.store.delete(key)
        elif op == "list":
            return self.store.list(key)
        elif op in ("clean", "taint"):  # the user reviewed the record: declassified (or not)
            out = self.store.set_taint(key, op == "taint")
        else:
            raise ValueError(op)
        self.admin.log("MEM", 0, op=op, key=key, version=out, admin=True)
        return out

    def snapshot(self, sid: str, path) -> str:
        return self.store.snapshot(path)

    def close(self, sid: str) -> str:
        c = self.sessions.pop(sid)
        seal = c.close()
        if hasattr(c.e, "close"):  # an engine session holding server state (SGLang)
            c.e.close()
        return seal
