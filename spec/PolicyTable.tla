----------------------------- MODULE PolicyTable -----------------------------
(* Prints the permission check's decision tables of EscrowController, one row per *)
(* line, for tests/test_spec.py to compare with escrow/policy.py.              *)
EXTENDS EscrowController, TLC

ToolRows == {<<md, t, appr, h, r, arg>> :
                md \in {"normal", "handler", "quarantine"}, t \in {0, 1}, appr \in BOOLEAN,
                h \in {"none", "clean", "tainted"}, r \in {"read", "write", "egress"},
                arg \in {"none", "ok", "bad"}}
PutRows == {<<md, t, prot, rec, appr>> :
                md \in {"normal", "handler", "quarantine"}, t \in {0, 1}, prot \in BOOLEAN,
                rec \in {"none", "clean", "tainted"}, appr \in BOOLEAN}

ASSUME \A x \in ToolRows :
    PrintT(<<"tool", x, ToolDecisionOf(x[1], x[2], x[3], x[4], x[5], x[6])>>)
ASSUME \A x \in PutRows :
    PrintT(<<"put", x, PutDecisionOf(x[1], x[2], x[3], x[4], x[5])>>)
=============================================================================
