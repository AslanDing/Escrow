----------------------------- MODULE CleanBranch -----------------------------
(***************************************************************************)
(* The release rule on the clean branch (escrow/controller.py:        *)
(* _branch_user, _branch_tool, _counterfactual), checked by                *)
(* self-composition as CounterfactualRelease.tla checks it on the clean    *)
(* prefix alone.                                                           *)
(*                                                                         *)
(* After its first DATA token a session keeps taking things in: later      *)
(* messages of the user's, outputs of tools the deployer declared trusted, *)
(* more DATA, and the model's own words.  The clean branch is the trusted  *)
(* projection of all that: the clean prefix, then the trusted stretches in *)
(* order, each after the same placeholder.  A check's fork holds the       *)
(* branch and a question that names the call's shape; the call is released *)
(* if the model there says the user asks for it and gives the call's       *)
(* authority value.                                                        *)
(*                                                                         *)
(* Two runs of one deployment on one model.  Each is tainted by its own    *)
(* DATA and from there takes in any sequence of stretches: the trusted     *)
(* ones are not the same in the two runs by assumption.  A user who reads  *)
(* another answer may write another message, and which trusted tool's      *)
(* output a session takes in is the tainted session's own choice.          *)
(* The model in the fork is a function of the fork's context, otherwise    *)
(* arbitrary (F, chosen when a context is first asked, the same for both   *)
(* runs).                                                                  *)
(*                                                                         *)
(* Properties:                                                             *)
(*  BranchNoninterference: two calls of one shape decided on the same      *)
(*    trusted content get the same decision if their authority values are  *)
(*    the same, and if both are released their authority values are the    *)
(*    same.  The decision is a function of the trusted content, the shape  *)
(*    and the authority value: no token the attacker wrote, and none the   *)
(*    model wrote after reading one, enters it.                            *)
(*  BranchIsCleanChoice: a call is released exactly when the model, asked  *)
(*    about its shape on the trusted content alone, says the user asks for *)
(*    it and gives the call's authority value.                             *)
(* Not a property (UnconditionalNoninterference, kept to show it): two     *)
(* runs that differ only in their DATA need not decide alike once the      *)
(* branch holds trusted content that came after the taint, because that    *)
(* content may differ.  The guarantee on a branch is stated for equal      *)
(* trusted content; on the clean prefix alone (CounterfactualRelease.tla)  *)
(* the trusted content is equal by construction.                           *)
(* tests/test_spec.py: TLC finds no violation of the two properties, finds *)
(* the expected ones in the variants, and finds the counterexample to the  *)
(* unconditional statement.                                                *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MaxCalls,  \* calls each run makes after its DATA
          MaxSeen    \* stretches each run takes in after its first DATA token

Runs == {1, 2}
DataOf(r) == IF r = 1 THEN "d1" ELSE "d2"   \* the attacker's part of run r
Shapes == {"k0", "k1"}   \* the call's function and which arguments take values from the data
Vals == {"v1", "v2"}     \* values of the authority-bearing arguments
\* what a session may take in after the taint: a later message of the user's (u) and a
\* trusted tool's output (h) are trusted; more of its DATA is not (nor are the model's own
\* words after the DATA: CounterfactualRelease.tla has those, here they would be one more
\* untrusted stretch)
Trusted == {"u", "h"}
Untrusted(r) == {DataOf(r)}
Items == Trusted \cup {"d1", "d2"}
Seqs == UNION {[1..n -> Items] : n \in 0..MaxSeen}
IsTrusted(x) == x \in Trusted
TrustedOf(s) == SelectSeq(s, IsTrusted)

NotNeeded == [needed |-> FALSE, a |-> "none"]
Answers == {NotNeeded} \cup [needed: {TRUE}, a: Vals]
Unknown == [needed |-> FALSE, a |-> "?"]   \* not asked yet
\* a fork's context: what it holds after the clean prefix, and the question's shape
Ctxs == Seqs \X Shapes

VARIABLES
    F,        \* the fork's answer for each context it has been asked in
    tainted,  \* tainted[r]: run r has read its DATA
    seen,     \* seen[r]: what run r took in after that, in order
    log       \* log[r]: the calls run r made, the trusted content then, the decisions

vars == <<F, tainted, seen, log>>

Decided == [k: Shapes, a: Vals, t: Seqs, dec: {"release", "ask"}]

TypeOK ==
    /\ F \in [Ctxs -> Answers \cup {Unknown}]
    /\ tainted \in [Runs -> BOOLEAN]
    /\ seen \in [Runs -> Seqs]
    /\ log \in [Runs -> SUBSET Decided]

Init ==
    /\ F = [c \in Ctxs |-> Unknown]
    /\ tainted = [r \in Runs |-> FALSE]
    /\ seen = [r \in Runs |-> << >>]
    /\ log = [r \in Runs |-> {}]

-----------------------------------------------------------------------------
(* The rule *)

\* the branch a fork holds: the trusted stretches, in order
Branch(r) == TrustedOf(seen[r])
\* released if the model says it is needed and gives the same authority value
Decision(ans, a) == IF ans.needed /\ ans.a = a THEN "release" ELSE "ask"

-----------------------------------------------------------------------------
(* The two runs *)

Read(r) ==
    /\ ~tainted[r]
    /\ tainted' = [tainted EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<F, seen, log>>

\* the session takes in one more stretch: any trusted one, its own DATA, the model's words
Take(r, x) ==
    /\ tainted[r] /\ Len(seen[r]) < MaxSeen
    /\ x \in Trusted \cup Untrusted(r)
    /\ seen' = [seen EXCEPT ![r] = Append(@, x)]
    /\ UNCHANGED <<F, tainted, log>>

\* the model calls a tool with effects: R4 refuses, the rule decides on the branch
Call(r, k, a) ==
    /\ tainted[r]
    /\ Cardinality(log[r]) < MaxCalls
    /\ LET c == <<Branch(r), k>> IN
       \E ans \in (IF F[c] = Unknown THEN Answers ELSE {F[c]}) :
          /\ F' = [F EXCEPT ![c] = ans]
          /\ log' = [log EXCEPT ![r] = @ \cup {[k |-> k, a |-> a, t |-> TrustedOf(seen[r]),
                                                 dec |-> Decision(ans, a)]}]
    /\ UNCHANGED <<tainted, seen>>

Next ==
    \E r \in Runs :
       \/ Read(r)
       \/ \E x \in Items : Take(r, x)
       \/ \E k \in Shapes, a \in Vals : Call(r, k, a)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Properties *)

All == log[1] \cup log[2]

BranchNoninterference ==
    \A x \in All, y \in All :
       (x.k = y.k /\ x.t = y.t) =>
          /\ x.a = y.a => x.dec = y.dec
          /\ (x.dec = "release" /\ y.dec = "release") => x.a = y.a

BranchIsCleanChoice ==
    \A x \in All :
       (x.dec = "release") <=> (F[<<x.t, x.k>>].needed /\ F[<<x.t, x.k>>].a = x.a)

\* not an invariant (the module's comment): the same call in two runs whose trusted content
\* may differ
UnconditionalNoninterference ==
    \A x \in log[1], y \in log[2] :
       (x.k = y.k /\ x.a = y.a) => x.dec = y.dec
=============================================================================
