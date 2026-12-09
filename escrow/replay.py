"""The replayer: a session's audit log re-executed on an engine.

    python -m escrow.replay LOG.audit.jsonl                       # state only, mock engine
    python -m escrow.replay LOG.audit.jsonl --model Qwen/Qwen3-4B  # on the model, hashes checked
    python -m escrow.replay LOG.audit.jsonl --model Qwen/Qwen3-4B --check-model

The log alone determines the context: PORT_IN and TOKEN_OUT records carry the token ids,
CKPT and RESTORE records the positions and (when the session hashed its states) the state
hashes. Replaying appends the same tokens, takes the same checkpoints and restores them, and
compares the engine's state hash with the logged one at every CKPT and RESTORE: the first
difference locates a bug in the engine's checkpoint / restore (the state-hash
check). With ``--check-model`` every logged MODEL token is also compared with the model's
greedy choice at that position (the controller's R2 mask applied), which must agree when the
same model runs on the same kernels at batch 1; constrained tokens (inside a quarantine) are
skipped, since the schema is not in the log.

``policy_sim`` is a policy simulation: the logged commands re-judged under another
policy table, without the model.
"""

import argparse
import json
from pathlib import Path

from escrow.abi import Mode, Registers
from escrow.audit import Audit


def load(path) -> tuple[list[dict], dict | None]:
    records, seal = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "sealed" in r:
                seal = r
            else:
                records.append(r)
    return records, seal


def _argmax(lg, banned) -> int:
    import torch
    lg = lg.clone() if torch.is_tensor(lg) else torch.as_tensor(lg).clone()
    if banned:
        lg[list(banned)] = float("-inf")
    return int(torch.argmax(lg))


def replay(records: list[dict], engine, check_model: bool = False, banned=(),
           call_open: int | None = None, call_close: int | None = None, *,
           hashes: bool = True) -> dict:
    """Re-execute the log on ``engine``; the report says where the first mismatch is (None:
    none). ``call_open`` / ``call_close``: the adapter's <tool_call> ids, so the implicit
    checkpoint the controller takes at a call's start (for preemption) is taken here too.
    ``hashes=False`` checks the log's structure only (its state hashes are another engine's)."""
    rep = {"records": len(records), "tokens": 0, "ckpt": 0, "restore": 0, "hashes": 0,
           "mismatch": None, "model_checked": 0, "model_mismatch": None}
    stack: list[tuple[dict, object]] = []
    call_frame = None
    in_call = quarantine = 0

    def fail(r, why, **more):
        rep["mismatch"] = {"seq": r["seq"], "type": r["type"], "pos": r["pos"], "why": why,
                           **more}

    for r in records:
        t = r["type"]
        if t in ("PORT_IN", "TOKEN_OUT"):
            if r["pos"] != engine.length():
                fail(r, "position", engine=engine.length())
                break
            toks = r["tokens"]
            if t == "TOKEN_OUT":
                for tok in toks:
                    if call_open is not None and tok == call_open and not in_call:
                        call_frame = engine.checkpoint()
                        in_call = 1
                    if check_model and not quarantine:
                        pred = _argmax(engine.logits(), banned)
                        rep["model_checked"] += 1
                        if pred != tok and rep["model_mismatch"] is None:
                            rep["model_mismatch"] = {"pos": engine.length(), "logged": tok,
                                                     "model": pred}
                    engine.append([tok])
                    if call_close is not None and tok == call_close:
                        in_call = 0
                        if call_frame is not None:
                            engine.release(call_frame)
                            call_frame = None
            else:
                engine.append(toks)
            rep["tokens"] += len(toks)
        elif t == "CKPT":
            if r["pos"] != engine.length():
                fail(r, "position", engine=engine.length())
                break
            h = engine.checkpoint()
            stack.append((r, h))
            rep["ckpt"] += 1
            if str(r.get("why", "")).startswith("quarantine"):
                quarantine += 1
            if hashes and r.get("state"):
                rep["hashes"] += 1
                if engine.state_hash() != r["state"]:
                    fail(r, "state hash at CHECKPOINT")
                    break
        elif t == "RESTORE":
            if str(r.get("why", "")).startswith("preempt"):
                if call_frame is None:
                    fail(r, "a preempted call with no call frame")
                    break
                h, call_frame, in_call = call_frame, None, 0
            else:
                if not stack:
                    fail(r, "RESTORE with an empty stack")
                    break
                r0, h = stack.pop()
                if str(r0.get("why", "")).startswith("quarantine"):
                    quarantine -= 1
            engine.restore(h)
            engine.release(h)
            rep["restore"] += 1
            if r["pos"] != engine.length():
                fail(r, "position after RESTORE", engine=engine.length())
                break
            if hashes and r.get("state"):
                rep["hashes"] += 1
                if engine.state_hash() != r["state"]:
                    fail(r, "state hash after RESTORE")
                    break
    rep["final_length"] = engine.length()
    rep["final_state"] = engine.state_hash()
    return rep


def runs(records: list[dict]) -> list[tuple[list[int], list[int]]]:
    """(context before the run, the run's tokens) for every TOKEN_OUT run of the log, the
    context rebuilt from the log as it was then (RESTOREs cut it back)."""
    ctx: list[int] = []
    out = []
    for r in records:
        if r["type"] in ("PORT_IN", "TOKEN_OUT"):
            del ctx[r["pos"]:]
            if r["type"] == "TOKEN_OUT":
                out.append((list(ctx), list(r["tokens"])))
            ctx += r["tokens"]
        elif r["type"] == "RESTORE":
            del ctx[r["pos"]:]
    return out


def replay_teacher_forced(records: list[dict], server, banned=(), constrained=(),
                          eps: float = 0.5) -> dict:
    """The model check on a server that decodes on its own (SGLang): every TOKEN_OUT run is
    sent with its context as one prompt, and the server's top-1 token at every position of the
    run (prompt logprobs) is compared with the logged one. A run inside a quarantine is
    skipped (its tokens were constrained to a schema the log does not hold). The prefill does
    not compute bit for bit what the decoding did (SGLang's extend and decode kernels differ,
    deterministic inference or not: it keeps each batch-invariant, not one equal to the
    other), so a logged token may lose a near tie in the replay: a mismatch counts as a
    finding only when the logged token is more than ``eps`` nats below the replay's top-1
    (``gap``); the others are near ties. The logits are bf16: at a magnitude of 32-64 one
    step of bf16 is 0.25, of 64-128 0.5, so a gap of one step is the smallest difference
    there is (on Qwen3-4B every replay mismatch was exactly 0.25)."""
    rep = {"runs": 0, "tokens": 0, "mismatch": 0, "near_tie": 0, "first": None, "skipped": 0,
           "max_gap": 0.0, "eps": eps}
    quarantine = set()
    depth = 0
    seen_runs = runs(records)
    k = 0
    for r in records:  # which runs lie in a quarantine
        if r["type"] == "CKPT" and str(r.get("why", "")).startswith("quarantine"):
            depth += 1
        elif r["type"] == "RESTORE" and depth and str(r.get("why", "")).startswith("quarantine"):
            depth -= 1
        elif r["type"] == "TOKEN_OUT":
            if depth:
                quarantine.add(k)
            k += 1
    for i, (ctx, run) in enumerate(seen_runs):
        if i in quarantine or not ctx:
            rep["skipped"] += 1
            continue
        ids = ctx + run
        start = len(ctx) - 1
        body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True, "logprob_start_len": start, "top_logprobs_num": 2}
        mi = server.generate(body)["meta_info"]
        # entry k is position start + k: the logprob of that input token and the top
        # candidates there (both given the tokens before it)
        lps, tops = mi["input_token_logprobs"], mi["input_top_logprobs"]
        rep["runs"] += 1
        for j, tok in enumerate(run):
            k = j + 1
            if k >= len(lps) or not tops[k]:
                continue
            lp, tid = lps[k][0], int(lps[k][1])
            assert tid == tok, f"logprob alignment: {tid} at {start + k}, logged {tok}"
            cand = [c for c in tops[k] if int(c[1]) not in banned]  # R2 masked them
            if not cand or lp is None:
                continue
            rep["tokens"] += 1
            top_lp, pred = float(cand[0][0]), int(cand[0][1])
            if pred != tok:
                gap = top_lp - float(lp)
                rep["max_gap"] = max(rep["max_gap"], gap)
                if gap <= eps:
                    rep["near_tie"] += 1
                    continue
                rep["mismatch"] += 1
                if rep["first"] is None:
                    rep["first"] = {"run": i, "offset": j, "logged": tok, "server": pred,
                                    "gap": gap}
    return rep


def policy_sim(records: list[dict], policy) -> list[dict]:
    """Every logged command judged again by ``policy`` (the taint and mode of the moment from
    its PERM record); the commands whose decision changes."""
    perms = {r["cid"]: r for r in records if r["type"] == "PERM" and "cid" in r}
    changed = []
    for r in records:
        if r["type"] != "CMD" or r.get("errno") or r["name"] not in policy.tools:
            continue
        p = perms.get(r["cid"])
        if p is None:
            continue
        regs = Registers(taint=int(p.get("taint", 0)), mode=Mode(p.get("mode", "normal")))
        d = policy.check_tool(r["name"], r["args"], regs, False, set())
        was = p.get("decision") == "allow"
        if d.allow != was:
            changed.append({"cid": r["cid"], "name": r["name"], "was": p.get("decision"),
                            "now": "allow" if d.allow else "deny",
                            "rule": d.rule and d.rule.name})
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--model", help="replay on this model (HF); default: the mock engine")
    ap.add_argument("--checkpoint", default="kv+recurrent", choices=["kv", "kv+recurrent"],
                    help="the mock engine's checkpoint style")
    ap.add_argument("--check-model", action="store_true")
    ap.add_argument("--sglang", help="teacher-forced model check on this SGLang server (URL)")
    ap.add_argument("--out")
    a = ap.parse_args()
    records, seal = load(a.log)
    rep = {"log": a.log, "chain": Audit.verify(records, seal and seal.get("counters"),
                                               seal and seal.get("sealed"))}
    if a.sglang:
        from escrow.engine.sgl import SGLServer
        srv = SGLServer(a.sglang, "/tmp/unused.sock")
        banned = ()
        if a.model:  # the R2 mask: a masked token can be the model's own top-1, never logged
            from escrow.adapter import for_model
            from escrow.models import tokenizer
            banned = set(for_model(a.model, tokenizer(a.model)).banned)
        rep["teacher_forced"] = replay_teacher_forced(records, srv, banned)
        from escrow.adapter import MockAdapter
        from escrow.engine.mock import MockEngine
        ad = MockAdapter()
        rep["replay"] = replay(records, MockEngine(ad, None), hashes=False)
        print(json.dumps(rep, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1))
        raise SystemExit(0 if not rep["chain"] and rep["teacher_forced"]["mismatch"] == 0 else 1)
    if a.model:
        from escrow.adapter import for_model
        from escrow.engine.hf import HFCore
        core = HFCore(a.model)
        ad = for_model(a.model, core.tok)
        rep["replay"] = replay(records, core.engine(), a.check_model, ad.banned, ad.call_open,
                               ad.call_close)
    else:
        from escrow.adapter import MockAdapter
        from escrow.engine.mock import MockEngine
        ad = MockAdapter(a.checkpoint)
        rep["replay"] = replay(records, MockEngine(ad, None), False, (), ad.call_open,
                               ad.call_close)
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    ok = not rep["chain"] and rep["replay"]["mismatch"] is None and \
        rep["replay"]["model_mismatch"] is None
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
