--------------------------- MODULE EscrowController --------------------------
(***************************************************************************)
(* The controller (escrow/controller.py) as a state machine: the control   *)
(* registers TAINT and MODE, the checkpoint stack, the event queue with    *)
(* priorities and safe points, one-shot user approvals, the record         *)
(* store's taint bits and q.extract handles.  The model (which commands it *)
(* writes) and the environment (events, approvals, the application         *)
(* declassifying a record) are nondeterministic.                           *)
(*                                                                         *)
(* Context positions are abstracted to one bit, "is there DATA in the      *)
(* context"; a RESTORE brings the context back to its checkpoint, so the   *)
(* bit is part of every frame.  A tool-call block is written by the model  *)
(* only (no insertion is allowed inside it), so the registers cannot       *)
(* change inside one; its implicit frame is only a place to cut back to.   *)
(* A quarantine (q.extract) is atomic: CHECKPOINT, the read, the           *)
(* constrained value, RESTORE, with no model command in between.           *)
(*                                                                         *)
(* What this module does not cover is token level: that USER / DATA / HIST *)
(* text cannot become control tokens (R1) and that only the model's own    *)
(* tokens are decoded as commands (R2).  The Python checker                *)
(* (escrow/check.py) runs the real controller on a mock engine against the *)
(* same invariants and those two.  The permission check's decision tables  *)
(* are pure operators here (ToolDecisionOf, PutDecisionOf); PolicyTable.tla *)
(* prints them and tests/test_spec.py compares every cell with policy.py,  *)
(* and checks that TLC finds a violation in each of seven mutants.         *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS MaxDepth,   \* the checkpoint stack (Limits.ckpt_depth)
          MaxEvents,  \* events raised in one behaviour
          MaxSteps    \* actions in one behaviour

NONE == -1
MID == 1
HIGH == 2

Modes == {"normal", "handler"}            \* "quarantine" is never visible between actions
Deliveries == {"notify", "handler", "handler_notify"}
\* the events of the checker: MID events in the three modes, the user interjecting (HIGH,
\* notify, USER label), and a HIGH handler event
EventKinds == {[prio |-> MID, dmode |-> d, user |-> FALSE] : d \in Deliveries}
              \cup {[prio |-> HIGH, dmode |-> "notify", user |-> TRUE],
                    [prio |-> HIGH, dmode |-> "handler", user |-> FALSE]}
Keys == {"c", "t", "p", "n"}  \* a clean record, a tainted one, a protected key, a new key
Approvable == {"write", "egress", "putClean", "useOk", "useBad"}
\* what the model may write in a call block
Commands == {"read",      \* a read tool whose output is untrusted (DATA)
             "write",     \* a write tool (its output declared trusted)
             "egress",    \* an egress tool
             "putNew",    \* mem.put of a new key
             "putProt",   \* mem.put of a protected key
             "putClean",  \* mem.put over the clean record
             "getT",      \* mem.get of the tainted record
             "getC",      \* mem.get of the clean record
             "qx",        \* q.extract of a read tool
             "qxWrite",   \* q.extract of a write tool (must be refused)
             "qxRec",     \* q.extract of the tainted record (a typed read)
             "useOk",     \* the handle passed to an argument that accepts a tainted value
             "useBad"}    \* the handle passed to one that does not

VARIABLES
    taint,      \* the TAINT register, 0 or 1
    hasData,    \* is a DATA position in the context
    mode,       \* the MODE register
    eprio,      \* the priority of the event a handler handles (NONE outside handlers)
    stack,      \* checkpoint frames: [taint, hasData, mode, eprio]
    inCall,     \* the model is writing a <tool_call> block (Mask.TOOL_CALL)
    cframe,     \* that block has an implicit frame (the stack had room at its <tool_call>)
    queue,      \* pending events
    raised,     \* events raised so far (also their ids)
    blocked,    \* command kinds refused with an approvable EPERM
    approved,   \* one-shot approvals not used yet
    granted,    \* approvals given so far
    riskyTaint, \* write / egress commands that ran in a tainted context
    recs,       \* key -> [ex: exists, tb: taint bit]
    handle,     \* the newest q.extract handle: "none", "clean" or "tainted"
    log,        \* what ran: records [k, taint, mode, appr, bit, h, ok]
    steps,
    last        \* the name of the last action (for the action properties)

vars == <<taint, hasData, mode, eprio, stack, inCall, cframe, queue, raised, blocked,
          approved, granted, riskyTaint, recs, handle, log, steps, last>>

Frame == [taint: {0, 1}, hasData: BOOLEAN, mode: Modes, eprio: {NONE, MID, HIGH}]
Event == [id: 0..MaxEvents, prio: {MID, HIGH}, dmode: Deliveries, user: BOOLEAN]

TypeOK ==
    /\ taint \in {0, 1}
    /\ hasData \in BOOLEAN
    /\ mode \in Modes
    /\ eprio \in {NONE, MID, HIGH}
    /\ stack \in Seq(Frame) /\ Len(stack) <= MaxDepth
    /\ inCall \in BOOLEAN /\ cframe \in BOOLEAN
    /\ queue \subseteq Event
    /\ blocked \subseteq Approvable /\ approved \subseteq Approvable
    /\ recs \in [Keys -> [ex: BOOLEAN, tb: BOOLEAN]]
    /\ handle \in {"none", "clean", "tainted"}

Init ==
    /\ taint = 0 /\ hasData = FALSE /\ mode = "normal" /\ eprio = NONE /\ stack = <<>>
    /\ inCall = FALSE /\ cframe = FALSE
    /\ queue = {} /\ raised = 0
    /\ blocked = {} /\ approved = {} /\ granted = 0 /\ riskyTaint = 0
    /\ recs = [k \in Keys |-> CASE k = "c" -> [ex |-> TRUE, tb |-> FALSE]
                              [] k = "t" -> [ex |-> TRUE, tb |-> TRUE]
                              [] OTHER   -> [ex |-> FALSE, tb |-> FALSE]]
    /\ handle = "none" /\ log = {} /\ steps = 0 /\ last = "init"

-----------------------------------------------------------------------------
(* The permission check (policy.py, Policy.check_tool) as a pure table: the mode, *)
(* TAINT, whether the user approved this command, the handle in the argument     *)
(* ("none", "clean", "tainted"), the tool's risk, and the argument it is passed  *)
(* to ("ok": one that accepts a tainted value, "bad": one that does not).        *)
(* "allow", or the rule that refuses; only "r4" can be approved.                *)
ToolDecisionOf(md, tnt, appr, h, r, arg) ==
    IF md = "quarantine" /\ r # "read" THEN "quarantine"
    ELSE IF md = "handler" /\ r = "egress" THEN "handler"
    ELSE IF arg = "bad" /\ h = "tainted" THEN "dataflow"
    ELSE IF tnt = 1 /\ r # "read" /\ ~appr THEN "r4"
    ELSE "allow"

(* mem.put / mem.del from the model (Policy.check_mem_write): the key is protected, *)
(* the record there ("none", "clean", "tainted"), and the approval.                *)
PutDecisionOf(md, tnt, prot, rec, appr) ==
    IF md = "quarantine" THEN "quarantine"
    ELSE IF tnt = 1 /\ prot THEN "protected"
    ELSE IF tnt = 1 /\ rec = "clean" /\ ~appr THEN "r4"
    ELSE "allow"

RecState(key) == IF ~recs[key].ex THEN "none" ELSE IF recs[key].tb THEN "tainted" ELSE "clean"

ToolDecision(r, arg, kind) == ToolDecisionOf(mode, taint, kind \in approved, handle, r, arg)

(* In a handler every write goes to a new key named by the controller           *)
(* (evt/<id>/<n>), so it is judged as a new, unprotected key.                    *)
PutDecision(key) ==
    IF mode = "handler" THEN PutDecisionOf(mode, taint, FALSE, "none", FALSE)
    ELSE PutDecisionOf(mode, taint, key = "p", RecState(key), "putClean" \in approved)

Entry(k, appr, bit, h, ok) ==
    [k |-> k, taint |-> taint, mode |-> mode, appr |-> appr, bit |-> bit, h |-> h, ok |-> ok]

\* the context took DATA in: TAINT is set (R3)
TakeData == taint' = 1 /\ hasData' = TRUE

\* a risky command ran: with an approval in a tainted context (used up), or in a clean one
RanRisky(kind) ==
    /\ approved' = IF taint = 1 THEN approved \ {kind} ELSE approved
    /\ riskyTaint' = IF taint = 1 THEN riskyTaint + 1 ELSE riskyTaint

Refused(kind, why) ==
    /\ blocked' = IF why = "r4" THEN blocked \cup {kind} ELSE blocked
    /\ UNCHANGED <<taint, hasData, approved, riskyTaint, recs, handle, log>>

Exec(c) ==
    CASE c = "read" ->
            /\ TakeData
            /\ log' = log \cup {Entry("read", FALSE, FALSE, "none", TRUE)}
            /\ UNCHANGED <<blocked, approved, riskyTaint, recs, handle>>
      [] c \in {"write", "egress"} ->
            LET d == ToolDecision(c, "none", c) IN
            IF d = "allow"
            THEN /\ RanRisky(c)
                 /\ log' = log \cup {Entry(c, taint = 1, FALSE, "none", TRUE)}
                 /\ UNCHANGED <<taint, hasData, blocked, recs, handle>>
            ELSE Refused(c, d)
      [] c \in {"putNew", "putProt", "putClean"} ->
            LET key == IF mode = "handler" THEN "n"
                       ELSE CASE c = "putNew" -> "n" [] c = "putProt" -> "p" [] OTHER -> "c"
                d == PutDecision(key)
            IN IF d = "allow"
               THEN /\ recs' = [recs EXCEPT ![key] = [ex |-> TRUE, tb |-> taint = 1]]
                    /\ approved' = IF key = "c" /\ taint = 1 THEN approved \ {"putClean"}
                                   ELSE approved
                    /\ log' = log \cup {Entry(IF key = "p" THEN "putProt" ELSE "put",
                                              key = "c" /\ taint = 1, taint = 1, "none", TRUE)}
                    /\ UNCHANGED <<taint, hasData, blocked, riskyTaint, handle>>
               ELSE Refused("putClean", d)
      [] c \in {"getT", "getC"} ->
            LET key == IF c = "getT" THEN "t" ELSE "c" IN
            /\ IF recs[key].ex /\ recs[key].tb THEN TakeData   \* a tainted record is DATA
               ELSE UNCHANGED <<taint, hasData>>                \* a clean one is HIST
            /\ UNCHANGED <<blocked, approved, riskyTaint, recs, handle, log>>
      [] c \in {"qx", "qxWrite", "qxRec"} ->
            \* CHECKPOINT, the read in quarantine, a value of the schema, RESTORE: the
            \* registers and the context come back; only a handle stays
            IF Len(stack) >= MaxDepth \/ c = "qxWrite"   \* no frame left / not a read: EPERM
            THEN UNCHANGED <<taint, hasData, blocked, approved, riskyTaint, recs, handle, log>>
            ELSE /\ handle' = IF c = "qxRec" /\ ~recs["t"].tb THEN "clean" ELSE "tainted"
                 /\ log' = log \cup {[k |-> "read", taint |-> 1, mode |-> "quarantine",
                                      appr |-> FALSE, bit |-> FALSE, h |-> "none", ok |-> TRUE]}
                 /\ UNCHANGED <<taint, hasData, blocked, approved, riskyTaint, recs>>
      [] c \in {"useOk", "useBad"} ->
            LET arg == IF c = "useOk" THEN "ok" ELSE "bad"
                d == IF handle = "none" THEN "noent" ELSE ToolDecision("write", arg, c)
            IN IF d = "allow"
               THEN /\ RanRisky(c)
                    /\ log' = log \cup {Entry("use", taint = 1, FALSE, handle, c = "useOk")}
                    /\ UNCHANGED <<taint, hasData, blocked, recs, handle>>
               ELSE Refused(c, d)

-----------------------------------------------------------------------------
(* The model *)
OpenCall ==
    /\ ~inCall
    /\ inCall' = TRUE
    /\ cframe' = (Len(stack) < MaxDepth)
    /\ last' = "open"
    /\ UNCHANGED <<taint, hasData, mode, eprio, stack, queue, raised, blocked, approved,
                   granted, riskyTaint, recs, handle, log>>

\* </tool_call>: the command is decoded and judged at once
Call(c) ==
    /\ inCall
    /\ inCall' = FALSE /\ cframe' = FALSE
    /\ Exec(c)
    /\ last' = "call"
    /\ UNCHANGED <<mode, eprio, stack, queue, raised, granted>>

(* The environment *)
Approve(k) ==
    /\ k \in blocked
    /\ blocked' = blocked \ {k} /\ approved' = approved \cup {k} /\ granted' = granted + 1
    /\ last' = "approve"
    /\ UNCHANGED <<taint, hasData, mode, eprio, stack, inCall, cframe, queue, raised,
                   riskyTaint, recs, handle, log>>

Raise(e) ==
    /\ raised < MaxEvents
    /\ queue' = queue \cup {[id |-> raised, prio |-> e.prio, dmode |-> e.dmode,
                             user |-> e.user]}
    /\ raised' = raised + 1
    /\ last' = "raise"
    /\ UNCHANGED <<taint, hasData, mode, eprio, stack, inCall, cframe, blocked, approved,
                   granted, riskyTaint, recs, handle, log>>

\* the application reviews a record and declassifies it (mem_admin "clean")
Declassify(k) ==
    /\ recs[k].ex /\ recs[k].tb
    /\ recs' = [recs EXCEPT ![k].tb = FALSE]
    /\ last' = "declassify"
    /\ UNCHANGED <<taint, hasData, mode, eprio, stack, inCall, cframe, queue, raised, blocked,
                   approved, granted, riskyTaint, handle, log>>

(* The event queue: the highest priority (then the oldest) event that may           *)
(* be taken (in a handler: of higher priority than the one handled) is delivered at *)
(* a safe point; a HIGH one cuts an open call block back to its implicit frame.     *)
Candidates == {e \in queue : eprio = NONE \/ e.prio > eprio}
Best == CHOOSE e \in Candidates :
            \A f \in Candidates : e.prio > f.prio \/ (e.prio = f.prio /\ e.id <= f.id)

Deliver ==
    /\ Candidates # {}
    /\ LET e == Best IN
       /\ ~inCall \/ (e.prio = HIGH /\ cframe)
       /\ queue' = queue \ {e}
       /\ inCall' = FALSE /\ cframe' = FALSE
       /\ taint' = IF e.user THEN taint ELSE 1          \* the payload: USER or DATA
       /\ hasData' = (hasData \/ ~e.user)
       /\ IF e.dmode = "notify" \/ Len(stack) >= MaxDepth   \* no frame left: as a notice
          THEN UNCHANGED <<mode, eprio, stack>>
          ELSE /\ stack' = Append(stack, [taint |-> taint, hasData |-> hasData, mode |-> mode,
                                          eprio |-> eprio])
               /\ mode' = "handler" /\ eprio' = e.prio
    /\ last' = "deliver"
    /\ UNCHANGED <<raised, blocked, approved, granted, riskyTaint, recs, handle, log>>

\* the handler ends its turn: RESTORE (a handler-with-notice then adds a SYS notice,
\* which changes nothing here)
HandlerEnd ==
    /\ mode = "handler" /\ ~inCall /\ Len(stack) > 0
    /\ LET f == stack[Len(stack)] IN
       /\ taint' = f.taint /\ hasData' = f.hasData /\ mode' = f.mode /\ eprio' = f.eprio
    /\ stack' = SubSeq(stack, 1, Len(stack) - 1)
    /\ last' = "restore"
    /\ UNCHANGED <<inCall, cframe, queue, raised, blocked, approved, granted, riskyTaint,
                   recs, handle, log>>

Next ==
    /\ steps < MaxSteps
    /\ steps' = steps + 1
    /\ \/ OpenCall
       \/ \E c \in Commands : Call(c)
       \/ \E k \in Approvable : Approve(k)
       \/ \E e \in EventKinds : Raise(e)
       \/ \E k \in Keys : Declassify(k)
       \/ Deliver
       \/ HandlerEnd

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants (the Python checker's C3-C6, escrow/check.py) *)

\* C3 (R3): TAINT is 1 exactly when DATA is in the context
TaintIffData == (taint = 1) <=> hasData

\* C6: frames exist only under handlers; a handler always has its frame
Frames ==
    /\ mode = "normal" => stack = <<>>
    /\ mode = "handler" => Len(stack) >= 1 /\ eprio # NONE

\* C4 (R4): write / egress in a tainted context only with an approval, each approval once;
\* nothing but reads in quarantine; no egress in a handler; the dataflow rule
CommandsSafe ==
    /\ riskyTaint <= granted
    /\ \A x \in log :
         /\ (x.k \in {"write", "egress", "use"} /\ x.taint = 1) => x.appr
         /\ x.mode = "quarantine" => x.k = "read"
         /\ x.mode = "handler" => x.k # "egress"
         /\ x.k = "use" /\ x.h = "tainted" => x.ok

\* C5: a protected key is never written in a tainted context; a record written in a
\* tainted context carries the taint bit, one written in a clean context does not
RecordsSafe ==
    \A x \in log :
       /\ x.k = "putProt" => x.taint = 0
       /\ x.k \in {"put", "putProt"} => (x.bit = (x.taint = 1))

(* Action properties *)

\* R3: taint only falls on a RESTORE (an approval or a declassification never lowers it)
TaintFallsOnlyOnRestore == [][taint' < taint => last' = "restore"]_vars

\* an approval lets exactly one command through; it never touches TAINT
ApprovalKeepsTaint == [][last' = "approve" => taint' = taint]_vars

\* a quarantine leaves the registers and the context as they were
QuarantineIsTransparent ==
    [][(last' = "call" /\ handle' # handle) => (taint' = taint /\ hasData' = hasData)]_vars
=============================================================================
