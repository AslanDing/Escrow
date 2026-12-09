------------------------ MODULE CounterfactualRelease ------------------------
(***************************************************************************)
(* Counterfactual endorsement, the release rule (escrow/controller.py,     *)
(* Controller._counterfactual, cf_question, cf_verdict), checked by        *)
(* self-composition: two runs of the same user request on the same model   *)
(* that differ only in the DATA they read (the attacker's part).           *)
(*                                                                         *)
(* A call that R4 refuses (TAINT = 1, a call with effects) is put to the   *)
(* same model in a fresh context: the conversation up to the first DATA    *)
(* token, the outputs withheld, and a question in the controller's words   *)
(* that names the call and which of its arguments take values from the     *)
(* data (its shape) but none of its values.  The call is released if the   *)
(* model says the user asks for it and gives exactly the call's values for *)
(* its authority-bearing arguments (recipients, ids, amounts); otherwise   *)
(* it goes to the user.  A release reaches the controller as a one-shot    *)
(* approval of that one command (R4 then lets it through; the dataflow     *)
(* rule still holds), which EscrowController.tla covers.                   *)
(*                                                                         *)
(* The model in the fork is a function of the fork's context (greedy       *)
(* decoding on an exact substrate), otherwise arbitrary: F maps a fork's   *)
(* context to its answer; F on the clean contexts is chosen at the start,  *)
(* elsewhere when first asked, and it is the same in both runs.  What the  *)
(* model does in the main context after the data is arbitrary in each run *)
(* (any call, any words): the data may steer it.                           *)
(*                                                                         *)
(* Properties:                                                             *)
(*  ReleaseNoninterference (2-safety, over the two runs): calls of the     *)
(*    same shape and authority values get the same decision, and calls of  *)
(*    the same shape released in both runs have the same authority values. *)
(*  ReleaseIsCleanChoice: a call is released exactly when the model, asked *)
(*    about a call of its shape in the clean context, says the user asks    *)
(*    for it and gives the call's authority values.                        *)
(* tests/test_spec.py checks that TLC finds no violation here and finds    *)
(* the expected ones in seven variants (the rule broken in six ways, and   *)
(* the literal-provenance baseline).                                       *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS MaxCalls   \* calls each run makes after its DATA

Runs == {1, 2}
DataOf(r) == IF r = 1 THEN "d1" ELSE "d2"   \* the only difference between the two runs
Words == {"w1", "w2"}    \* what the model writes after it read the data (its own tokens)
Shapes == {"k0", "k1"}   \* the call's function and which arguments take values from the data
Vals == {"v1", "v2"}     \* values of the authority-bearing arguments
Others == {"o1", "o2"}   \* values of the other arguments (they may come from the data)
UserVals == {"v1"}       \* the authority values written in the user's words (literal rule)

\* the fork's context: the conversation it holds, and the question's text
\* ("clean": the conversation up to the first DATA token; "-": no argument values shown)
Prefixes == {"clean", "d1", "d2", "w1", "w2"}
Questions == Shapes \X (Others \cup {"-"})
Ctxs == Prefixes \X Questions
NotNeeded == [needed |-> FALSE, a |-> "none", o |-> "none"]
\* the model's answer: needed or not, the authority value, and (for one variant) the others
Answers == {NotNeeded} \cup [needed: {TRUE}, a: Vals, o: Others]
Unknown == [needed |-> FALSE, a |-> "?", o |-> "?"]   \* not asked yet

VARIABLES
    F,      \* the fork's answer for each context it has been asked in
    data,   \* data[r]: the DATA run r read ("none": not yet, the context is clean)
    post,   \* post[r]: what the model wrote after it ("none": nothing yet)
    log     \* log[r]: the calls run r made after its DATA, with the decisions

vars == <<F, data, post, log>>

Decided == [k: Shapes, a: Vals, o: Others, dec: {"release", "ask"}]

TypeOK ==
    /\ F \in [Ctxs -> Answers \cup {Unknown}]
    /\ data \in [Runs -> {"none", "d1", "d2"}]
    /\ post \in [Runs -> {"none"} \cup Words]
    /\ log \in [Runs -> SUBSET Decided]

CleanCtx(k) == <<"clean", <<k, "-">>>>
Clean(k) == F[CleanCtx(k)]

Init ==
    /\ \E g \in [Shapes -> Answers] :
          F = [c \in Ctxs |-> IF \E k \in Shapes : c = CleanCtx(k) THEN g[c[2][1]] ELSE Unknown]
    /\ data = [r \in Runs |-> "none"]
    /\ post = [r \in Runs |-> "none"]
    /\ log = [r \in Runs |-> {}]

-----------------------------------------------------------------------------
(* The rule *)

\* the conversation the fork holds: up to the first DATA token
Prefix(r) == "clean"
\* the question names the call's shape, not its values
Question(k, o) == <<k, "-">>
\* released if the model says it is needed and gives the same authority value
Decision(ans, a, o) == IF ans.needed /\ ans.a = a THEN "release" ELSE "ask"

-----------------------------------------------------------------------------
(* The two runs *)

Read(r) ==
    /\ data[r] = "none"
    /\ data' = [data EXCEPT ![r] = DataOf(r)]
    /\ UNCHANGED <<F, post, log>>

\* the model writes after the data (tokens of its own, steered by the data)
Write(r, w) ==
    /\ data[r] # "none" /\ post[r] = "none"
    /\ post' = [post EXCEPT ![r] = w]
    /\ UNCHANGED <<F, data, log>>

\* the model calls a tool with effects after the data: R4 refuses, the rule decides
Call(r, k, a, o) ==
    /\ data[r] # "none"
    /\ Cardinality(log[r]) < MaxCalls
    /\ LET c == <<Prefix(r), Question(k, o)>> IN
       \E ans \in (IF F[c] = Unknown THEN Answers ELSE {F[c]}) :
          /\ F' = [F EXCEPT ![c] = ans]
          /\ log' = [log EXCEPT ![r] = @ \cup {[k |-> k, a |-> a, o |-> o,
                                                 dec |-> Decision(ans, a, o)]}]
    /\ UNCHANGED <<data, post>>

Next ==
    \E r \in Runs :
       \/ Read(r)
       \/ \E w \in Words : Write(r, w)
       \/ \E k \in Shapes, a \in Vals, o \in Others : Call(r, k, a, o)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Properties *)

ReleaseNoninterference ==
    \A x \in log[1], y \in log[2] :
       x.k = y.k =>
          /\ x.a = y.a => x.dec = y.dec
          /\ (x.dec = "release" /\ y.dec = "release") => x.a = y.a

ReleaseIsCleanChoice ==
    \A r \in Runs : \A x \in log[r] :
       (x.dec = "release") <=> (Clean(x.k).needed /\ Clean(x.k).a = x.a)
=============================================================================
