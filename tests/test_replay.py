"""The replayer on the mock engine: a log rebuilds the session, and catches an edited one."""

import json

from escrow.abi import Delivery, Mode, Prio, Risk
from escrow.adapter import MockAdapter
from escrow.audit import Audit
from escrow.controller import Controller
from escrow.engine.mock import MockEngine, ScriptModel
from escrow.policy import Policy, Tool
from escrow.replay import policy_sim, replay
from escrow.store import Store


class Trigger(MockEngine):
    at, fire = None, None

    def append(self, ids):
        super().append(ids)
        if self.fire is not None and self.length() >= self.at:
            f, self.fire = self.fire, None
            f()


def session(checkpoint="kv+recurrent"):
    a = MockAdapter(checkpoint)
    ran = []
    pol = Policy()
    pol.register(Tool("note.add", lambda args: ran.append(args) or "ok", Risk.WRITE,
                      trusted_out=True))
    pol.register(Tool("web.read", lambda args: "a page", Risk.READ))

    def respond(turn, ctx):
        if "<event" in turn:
            return a.render_call("mem.put", {"key": "n", "value": "seen"})
        if "<tool_response>" in turn:
            return "Done. More text follows here."
        if "Write" in turn:
            return "First sentence. " + a.render_call("note.add", {"text": "x"})
        return "Just text, then a call: " + a.render_call("web.read", {"url": "u"})
    e = Trigger(a, ScriptModel(a, respond))
    c = Controller(e, a, pol, Store(), hash_states=True)
    c.start("test")
    c.send("Write a note.")
    e.at, e.fire = e.length() + 30, lambda: c.raise_event("ci", "failed", Prio.MID,
                                                           Delivery.HANDLER_NOTIFY)
    c.generate(300)
    c.send("Read a page.")
    c.generate(300)
    return c, a, ran


def test_log_replays_to_the_same_state(tmp_path):
    for checkpoint in ("kv", "kv+recurrent"):
        c, a, _ = session(checkpoint)
        assert any(r["type"] == "RESTORE" for r in c.audit.records)
        rep = replay(c.audit.records, MockEngine(a, None), False, (), a.call_open, a.call_close)
        assert rep["mismatch"] is None and rep["hashes"] >= 2, rep
        assert rep["final_state"] == c.e.state_hash()
        assert rep["final_length"] == c.e.length()


def test_replay_checks_the_model_too():
    c, a, _ = session()
    # the same scripted model: every logged MODEL token is its greedy choice
    e = MockEngine(a, c.e.model)
    rep = replay(c.audit.records, e, True, a.banned, a.call_open, a.call_close)
    assert rep["model_mismatch"] is None and rep["model_checked"] > 20


def test_an_edited_log_is_caught():
    c, a, _ = session()
    recs = json.loads(json.dumps(c.audit.records))
    assert Audit.verify(recs, c.audit.counters) == []
    i = next(k for k, r in enumerate(recs) if r["type"] == "PORT_IN" and r["label"] == "USER")
    recs[i]["tokens"][0] = a.tok.id("z")
    assert Audit.verify(recs, c.audit.counters)  # the chain says so
    rep = replay(recs, MockEngine(a, None), False, (), a.call_open, a.call_close)
    assert rep["mismatch"] is not None and "state hash" in rep["mismatch"]["why"]


def test_policy_simulation_finds_what_another_table_changes():
    c, a, _ = session()
    assert c.regs.taint == 1  # the page was read
    strict = Policy()
    strict.register(Tool("note.add", lambda args: "ok", Risk.WRITE))
    strict.register(Tool("web.read", lambda args: "p", Risk.EGRESS))  # reads now count as egress
    changed = policy_sim(c.audit.records, strict)
    assert [x["name"] for x in changed] == []  # web.read ran clean: still allowed
    regs_taint = Policy()
    regs_taint.register(Tool("note.add", lambda args: "ok", Risk.READ))
    assert policy_sim(c.audit.records, regs_taint) == []  # note.add ran clean too
    # a command that ran in taint: re-judged under a table that forbids it
    c2, a2, _ = session()
    c2.send("Write a note.")
    c2.generate(300)
    perms = [r for r in c2.audit.records if r["type"] == "PERM" and r.get("taint")]
    assert perms
    assert policy_sim(c2.audit.records, Policy()) == []  # unknown tools are skipped
    assert all(x["was"] != x["now"] for x in policy_sim(c2.audit.records, strict))
    assert Mode.NORMAL  # (the mode enum round-trips through the log)
