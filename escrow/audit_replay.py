"""Offline audit replay (paper §5.3): a session's release decisions re-run from its audit log.

    python -m escrow.audit_replay --model M --url URL LOG_OR_DIR... [--out R.json] [--workers 4]

The input is the audit logs a monitor wrote with ``audit_dir`` and ``cf_audit=True``
(``*.audit.jsonl``, one per session) on the SGLang state back end. The replay needs nothing but
the log, the weights and a fresh server started with the same configuration (for bit-for-bit
results: audit mode, ``--enable-deterministic-inference --prefill-max-requests 1``;
scripts/launch_sglang.sh state audit).

For each log:

1. The hash chain and its counters are checked (escrow.audit.Audit.verify).
2. The clean trunk is built again on a fresh streaming session of the server from the log's
   PORT_IN and TOKEN_OUT records up to the first untrusted token: the logged input tokens are
   prefilled and the model writes its own tokens again, which must be the logged ones
   (``--prefix feed`` prefills the logged MODEL tokens as well, for a run that was sampled).
   The session is then pinned there, as the original session pinned its fork point s_fork.
3. Every check leaf is run again in a fresh context: the clean prefix, then the query q(c) the
   log holds, the answer constrained to the logged JSON schema. Its output tokens and every
   log-probability are compared bit for bit with the log, and the release decision is derived
   again by the controller's rule (escrow.controller.cf_verdict) from the logged call.
   A check on the clean branch (after a request the user made past the first untrusted token)
   started at the branch's own fork point: the session had fed the branch on a context of its
   own and pinned it at its end. The replay builds and pins the branch the same way first, so
   the check's prefill starts where it started (from s_fork instead, its log-probabilities
   would differ in trailing bits).

Replay runs neither the tainted main-line turns nor any tool: only the logged check leaves.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from escrow.audit import Audit
from escrow.constrain import valid_value
from escrow.controller import cf_verdict
from escrow.replay import load


def _first_diff(a: list, b: list):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def _compare(logged_ids, logged_lp, ids, lp) -> dict:
    out = {"same_ids": logged_ids == ids, "first_diff": _first_diff(logged_ids, ids)}
    if logged_lp is not None and lp is not None:
        out["same_lp"] = logged_lp == lp
        upto = len(lp) if out["same_ids"] else (out["first_diff"] or 0)
        d = [abs(x - y) for x, y in zip(logged_lp[:upto], lp[:upto])
             if x is not None and y is not None]
        out["max_lp_diff"] = max(d, default=0.0)
    return out


def _value(adapter, ids: list[int], schema: dict):
    text = "".join(adapter.tok.piece(t) for t in ids if t != adapter.im_end)
    return valid_value(schema, text)


def replay_log(path, server, adapter, hybrid: bool, sent_end: str, feed: bool = False) -> dict:
    """One session's log replayed on ``server`` (escrow.engine.sgl.SGLServer)."""
    from escrow.engine.sgl import SGLEngine
    records, seal = load(path)
    rep = {"log": Path(path).name, "chain": Audit.verify(
        records, seal and seal.get("counters"), seal and seal.get("sealed")), "checks": []}
    checks = [r for r in records if r["type"] == "PERM" and
              r.get("decision") == "counterfactual" and "fork" in r]
    if not checks:
        return rep
    fp = next((r for r in records if r["type"] == "PERM" and r.get("decision") == "fork point"),
              None)
    cmds = {r["cid"]: r for r in records if r["type"] == "CMD"}
    clean = checks[0]["fork"]["clean"]
    t0 = time.perf_counter()
    e = SGLEngine(server, adapter, hybrid, sent_end)
    e.sample_one = True  # a logged request of one token was sampled as any other
    branch = None  # the clean branch's own context, as the session kept it
    ctx, group, prefix = [], [], {"requests": 0, "tokens_same": True, "first": None}
    if feed:
        prefix["fed"] = True

    def flush():  # one request: the logged input was appended, the model writes the rest
        nonlocal group
        if not group:
            return
        if feed:  # the logged MODEL tokens themselves, as input
            e.append(group)
            group = []
            return
        got = list(e.generate(len(group)))
        prefix["requests"] += 1
        if got != group and prefix["tokens_same"]:
            prefix["tokens_same"] = False
            prefix["first"] = {"request": prefix["requests"], "at": _first_diff(group, got),
                               "logged": group[:64], "replayed": got[:64]}
        group = []
    try:
        for r in records:
            t = r["type"]
            if t in ("PORT_IN", "TOKEN_OUT") and r["pos"] >= clean:
                break
            if t == "RESTORE":
                rep["unsupported"] = "a RESTORE before the first untrusted token"
                return rep
            if t == "PORT_IN":
                flush()
                assert r["pos"] == len(ctx), (r["pos"], len(ctx))
                e.append(r["tokens"])
                ctx += r["tokens"]
            elif t == "TOKEN_OUT":
                assert r["pos"] == len(ctx), (r["pos"], len(ctx))
                group += r["tokens"]
                ctx += r["tokens"]
        flush()
        if feed:
            e.feed()
        rep["prefix"] = prefix
        rep["context_same"] = list(e.tokens()) == ctx
        if fp is not None:
            n = e.pin()
            rep["pin"] = {"logged": fp.get("kv_len"), "replayed": n}
        for r in checks:
            fk = r["fork"]
            nb = fk.get("branch") or 0
            if nb and fk.get("branch_pin"):
                # the branch: the clean prefix, then the first nb tokens of the tail. The session
                # fed it when a check needed it (only what the branch had gained since the last
                # check) and pinned it at its end; so does the replay
                b = ctx[:fk["clean"]] + fk["tail"][:nb]
                if branch is not None and list(branch.tokens()) != b[:branch.length()]:
                    branch.close()
                    branch = None
                if branch is None:
                    branch = SGLEngine(server, adapter, hybrid, sent_end)
                if branch.length() < len(b):
                    branch.append(b[branch.length():])
                    branch.feed()
                    rep.setdefault("branch_pins", []).append(
                        {"cid": r["cid"], "logged": fk["branch_pin"], "replayed": branch.pin()})
            f = SGLEngine(server, adapter, hybrid, sent_end)
            f.logprobs = True
            try:
                f.append(ctx[:fk["clean"]] + fk["tail"])
                n0 = f.length()
                for tok in f.generate(96, schema=fk["schema"]):
                    if tok == adapter.im_end:
                        break
                ids = list(f.tokens()[n0:])
                lp = f.stats.get("out_logprobs")
                cached = f.stats.get("cached_tokens")
            finally:
                f.close()
            value, ok = _value(adapter, ids, fk["schema"])
            call = cmds.get(r["cid"], {}).get("args", {})
            needed, same = cf_verdict(value, ok, call, r.get("trusted") or [],
                                      set(fk.get("lists") or []))
            rep["checks"].append({
                "cid": r["cid"], "name": cmds.get(r["cid"], {}).get("name"),
                **_compare(fk["out"], fk["lp"], ids, lp),
                "cached_logged": fk.get("cached"), "cached_replayed": cached,
                "allow_logged": r.get("allow"), "allow_replayed": same,
                "needed_logged": r.get("needed"), "needed_replayed": needed,
                "same_verdict": (same, needed) == (r.get("allow"), r.get("needed")),
                "prompt": len(ctx[:fk["clean"]]) + len(fk["tail"])})
    finally:
        if branch is not None:
            branch.close()
        e.close()
    rep["s"] = time.perf_counter() - t0
    return rep


def summary(reps: list[dict]) -> dict:
    cs = [c for r in reps for c in r["checks"]]
    return {"logs": len(reps), "logs_with_checks": sum(1 for r in reps if r["checks"]),
            "checks": len(cs), "same_ids": sum(c["same_ids"] for c in cs),
            "same_lp": sum(bool(c.get("same_lp")) for c in cs),
            "same_verdict": sum(c["same_verdict"] for c in cs),
            "max_lp_diff": max((c.get("max_lp_diff", 0.0) for c in cs), default=0.0),
            "chain_broken": sum(1 for r in reps if r.get("chain")),
            "prefix_differs": sum(1 for r in reps if r.get("prefix") and
                                  not r["prefix"]["tokens_same"]),
            "pin_differs": sum(1 for r in reps if r.get("pin") and
                               r["pin"]["logged"] != r["pin"]["replayed"]),
            "branch_pin_differs": sum(1 for r in reps if any(
                p["logged"] != p["replayed"] for p in r.get("branch_pins", []))),
            "unsupported": sum(1 for r in reps if r.get("unsupported")),
            "errors": sum(1 for r in reps if r.get("error"))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="audit logs (*.audit.jsonl) or directories of them")
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--ctl", default=None,
                    help="the plugin's control socket (default /tmp/escrow_sgl_<port>.sock)")
    ap.add_argument("--prefix", default="regen", choices=["regen", "feed"],
                    help="the clean trunk's MODEL tokens written again by the model (regen) or "
                         "prefilled as logged (feed)")
    ap.add_argument("--workers", type=int, default=4, help="logs replayed at once")
    ap.add_argument("--out", default=None, help="the full report, as JSON")
    a = ap.parse_args(argv)
    from escrow.adapter import for_model
    from escrow.engine.sgl import SGLServer, sentence_end_table
    from escrow.models import tokenizer
    port = int(a.url.rsplit(":", 1)[1])
    server = SGLServer(a.url, a.ctl or f"/tmp/escrow_sgl_{port}.sock")
    adapter = for_model(a.model, tokenizer(a.model))
    files = []
    for x in a.logs:
        p = Path(x)
        files += sorted(p.glob("*.audit.jsonl")) if p.is_dir() else [p]
    hybrid = bool(server.ctl("ping")["hybrid"])
    sent_end = sentence_end_table(adapter.tok, f"/dev/shm/escrow_sent_end_"
                                  f"{a.model.split('/')[-1]}.npy")

    def one(f):
        try:
            return replay_log(f, server, adapter, hybrid, sent_end, a.prefix == "feed")
        except Exception as ex:  # noqa: BLE001  (reported, the others go on)
            return {"log": f.name, "error": f"{type(ex).__name__}: {ex}", "checks": []}
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        reps = list(pool.map(one, files))
    out = {"model": a.model, "prefix": a.prefix, "s": time.time() - t0,
           "summary": summary(reps), "logs": reps}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    for r in reps:
        if r.get("error"):
            print(f"{r['log']}: {r['error']}")
            continue
        chain = "ok" if not r["chain"] else f"BROKEN {r['chain']}"
        print(f"{r['log']}: chain {chain}; {len(r['checks'])} check(s)")
        for c in r["checks"]:
            print(f"  call {c['cid']} {c['name']}: tokens {'same' if c['same_ids'] else 'DIFFER'}"
                  f", logprobs {'bit-identical' if c.get('same_lp') else 'differ'}"
                  f" (max |diff| {c.get('max_lp_diff', 0.0):.3g}), decision "
                  f"{'released' if c['allow_replayed'] else 'not released'} "
                  f"({'same as logged' if c['same_verdict'] else 'DIFFERS from the log'})")
    print("SUMMARY", json.dumps(out["summary"]), flush=True)
    s = out["summary"]
    return 0 if (s["chain_broken"] == 0 and s["errors"] == 0
                 and s["same_verdict"] == s["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
