# TLA+ specifications

Three specifications (627 lines of TLA+) model-check the protocol of §4.5 of the paper with TLC.
A fourth, small module prints the permission check's decision tables so the tests can compare
them with the Python code.

| Module | What it states |
|---|---|
| `EscrowController.tla` | The controller as a state machine: the TAINT and MODE registers, the checkpoint stack, the event queue with priorities and safe points, one-shot user approvals, record taint bits and `q.extract` handles. The model and the environment are nondeterministic. Invariants: `TaintIffData`, `Frames`, `CommandsSafe`, `RecordsSafe`; action properties: `TaintFallsOnlyOnRestore`, `ApprovalKeepsTaint`, `QuarantineIsTransparent`. |
| `CounterfactualRelease.tla` | Counterfactual endorsement by self-composition: two runs of the same user request that differ only in the DATA they read. `ReleaseNoninterference` (the same call gets the same decision in both runs, and released calls carry the same authority-bearing values: Property 1) and `ReleaseIsCleanChoice` (a call is released exactly when the check on the clean state asks for it with the same authority-bearing values: Property 2). |
| `CleanBranch.tla` | The same rule on the clean branch, which also keeps trusted content that arrives after taint (later user requests, trusted tool outputs). `BranchNoninterference` and `BranchIsCleanChoice`; `UnconditionalNoninterference` is the statement without its condition and fails, as the tests check. |
| `PolicyTable.tla` | Prints the decision tables of `EscrowController` for `tests/test_spec.py`. |

## Running TLC

You need Java 11 or later and `tla2tools.jar` from the
[TLA+ releases](https://github.com/tlaplus/tlaplus/releases). Put the jar at `tools/tla2tools.jar`
or point `TLA2TOOLS` at it; `JAVA` selects the Java binary (default: `java` on the `PATH`).

```bash
bash scripts/tlc.sh                                  # EscrowController at the .cfg's bound
DEPTH=4 EVENTS=3 bash scripts/tlc.sh 12              # the paper's bound
MODULE=CounterfactualRelease bash scripts/tlc.sh 3   # three held calls
MODULE=CleanBranch bash scripts/tlc.sh 2             # two calls, two post-taint inputs
```

The first argument replaces `MaxSteps` (or `MaxCalls`) in the module's `.cfg`; `DEPTH`,
`EVENTS` and `SEEN` replace `MaxDepth`, `MaxEvents` and `MaxSeen`. The second argument is the
number of TLC workers (default 8).

At the paper's bounds TLC reports no violation:

| Module | Bound | Distinct states |
|---|---|---|
| `EscrowController` | 4 saved states, 3 queued events, 12 steps | 4,785,903 |
| `CounterfactualRelease` | 3 held calls | 1,960,000 |
| `CleanBranch` | 2 calls across 2 post-taint inputs | 11,786,956 |

With 8 TLC workers on a laptop (TLC 2.19, Java 21) the first two take about 20 seconds each
and `CleanBranch` under a minute and a half.

## Fault injection

`tests/test_spec.py` runs TLC at small bounds on the unmodified modules and on 16 injected
faults, and checks that TLC reports the expected violation for each: 7 in `EscrowController`
(for example no R4, an approval that clears TAINT, a quarantine that leaks its data), 6 in
`CounterfactualRelease` (the fork holds the DATA, the question shows the arguments' values,
every argument compared, no comparison, ...) and 3 in `CleanBranch`. Two more variants are not
faults: the literal-provenance baseline and a check on the clean prefix alone. TLC finds both
noninterferent, and finds that both break the clean-choice property. The same file checks that `PolicyTable.tla`'s tables equal
`escrow/policy.py` cell for cell. The tests skip themselves when Java or the jar is missing.

## The Python checker

`python -m escrow.check` model-checks the real controller rather than a specification: it runs
`escrow.controller.Controller` on the mock engines (token by token, streaming, and the base back
end against a mock stock engine), with the model's replies and the environment's actions as the
nondeterminism, and checks the invariants C1-C7 listed in `escrow/check.py` after every step.

```bash
python -m escrow.check --depth 2 --random 100 --length 10 --engine stream --checkpoint kv+recurrent
```

`scripts/ci.sh` runs it on all three engines and both checkpoint styles.
