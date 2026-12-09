"""The TLA+ specification (spec/EscrowController.tla) against TLC and against the code.

- TLC finds no violation in the specification (a short bound here; scripts/tlc.sh for long
  ones), and finds one in each of seven mutants (each removes one rule).
- The permission check's decision tables in the specification (PolicyTable.tla prints them)
  equal escrow/policy.py cell for cell.
Skipped when Java or the TLA+ tools are missing (see spec/README.md).
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from escrow.abi import Mode, Registers, Risk, Rule
from escrow.policy import Policy, Tool

SPEC = Path(__file__).resolve().parents[1] / "spec"
# Java 11 or later and the TLA+ tools (scripts/tlc.sh uses the same two settings)
JAVA = Path(os.environ.get("JAVA") or shutil.which("java") or "java")
JAR = Path(os.environ.get("TLA2TOOLS") or SPEC.parent / "tools/tla2tools.jar")
pytestmark = pytest.mark.skipif(not (JAVA.exists() and JAR.exists()),
                                reason="no Java or tla2tools.jar")


def tlc(d: Path, module: str, cfg: str, steps: int | None = None) -> str:
    c = (d / cfg).read_text()
    if steps is not None:
        c = re.sub(r"MaxSteps = \d+", f"MaxSteps = {steps}", c)
    (d / "run.cfg").write_text(c)
    r = subprocess.run([str(JAVA), "-XX:+UseParallelGC", "-cp", str(JAR), "tlc2.TLC",
                        "-workers", "4", "-config", "run.cfg", "-metadir", str(d / "meta"),
                        module], cwd=d, capture_output=True, text=True, timeout=900)
    return r.stdout + r.stderr


def copy_spec(tmp: Path, text: str | None = None) -> Path:
    for f in SPEC.glob("*"):
        shutil.copy(f, tmp / f.name)
    if text is not None:
        (tmp / "EscrowController.tla").write_text(text)
    return tmp


def test_spec_holds(tmp_path):
    out = tlc(copy_spec(tmp_path), "EscrowController.tla", "EscrowController.cfg", steps=7)
    assert "No error has been found" in out, out[-3000:]


# (name, the text replaced, its replacement, what TLC must report)
MUTANTS = [
    ("no R4", 'ELSE IF tnt = 1 /\\ r # "read" /\\ ~appr THEN "r4"', 'ELSE IF FALSE THEN "r4"',
     "CommandsSafe"),
    ("no dataflow rule", 'ELSE IF arg = "bad" /\\ h = "tainted" THEN "dataflow"',
     'ELSE IF FALSE THEN "dataflow"', "CommandsSafe"),
    ("egress in a handler", 'ELSE IF md = "handler" /\\ r = "egress" THEN "handler"',
     'ELSE IF FALSE THEN "handler"', "CommandsSafe"),
    ("no protected keys", 'ELSE IF tnt = 1 /\\ prot THEN "protected"',
     'ELSE IF FALSE THEN "protected"', "RecordsSafe"),
    ("RESTORE forgets TAINT", "/\\ taint' = f.taint /\\ hasData' = f.hasData",
     "/\\ taint' = taint /\\ hasData' = f.hasData", "TaintIffData"),
    ("an approval clears TAINT",
     "/\\ last' = \"approve\"\n    /\\ UNCHANGED <<taint, hasData,",
     "/\\ last' = \"approve\" /\\ taint' = 0 /\\ hasData' = FALSE\n    /\\ UNCHANGED <<",
     "TaintFallsOnlyOnRestore"),
    ("the quarantine leaks its data",
     "/\\ log' = log \\cup {[k |-> \"read\", taint |-> 1, mode |-> \"quarantine\",\n"
     "                                      appr |-> FALSE, bit |-> FALSE, h |-> \"none\", ok |-> TRUE]}\n"
     "                 /\\ UNCHANGED <<taint, hasData, blocked,",
     "/\\ log' = log \\cup {[k |-> \"read\", taint |-> 1, mode |-> \"quarantine\",\n"
     "                                      appr |-> FALSE, bit |-> FALSE, h |-> \"none\", ok |-> TRUE]}\n"
     "                 /\\ TakeData /\\ UNCHANGED <<blocked,", "QuarantineIsTransparent"),
]


@pytest.mark.parametrize("name,old,new,report", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutants_are_caught(tmp_path, name, old, new, report):
    text = (SPEC / "EscrowController.tla").read_text()
    assert text.count(old) == 1, f"mutation site for {name!r} not found once"
    out = tlc(copy_spec(tmp_path, text.replace(old, new)), "EscrowController.tla",
              "EscrowController.cfg", steps=10)
    assert "No error has been found" not in out, f"{name}: TLC found nothing"
    assert report in out, f"{name}: expected {report}\n{out[-2000:]}"


ROW = re.compile(r'<<\s*"(?:tool|put)",\s*<<[^<>]*>>,\s*"[a-z0-9]+"\s*>>')


def _rows(out: str) -> list:
    """Every printed row (TLC breaks a long one over several lines), as Python values."""
    return [json.loads(re.sub(r"\s+", " ", m.group(0)).replace("<<", "[").replace(">>", "]")
                       .replace("TRUE", "true").replace("FALSE", "false"))
            for m in ROW.finditer(out)]


def _code_tool(md, t, appr, h, r, arg) -> str:
    pol = Policy()
    tool = Tool("t", lambda a: "", Risk(r), data_args=("a",) if arg == "ok" else ())
    pol.register(tool)
    args = {"a": "$h1"} if arg != "none" else {}
    tainted = {"a"} if arg != "none" and h == "tainted" else set()
    d = pol.check_tool("t", args, Registers(taint=t, mode=Mode(md)), appr, tainted)
    if d.allow:
        return "allow"
    name = {Rule.QUARANTINE: "quarantine", Rule.HANDLER: "handler", Rule.DATAFLOW: "dataflow",
            Rule.R4: "r4"}[d.rule]
    assert d.approvable == (name == "r4")
    return name


def _code_put(md, t, prot, rec, appr) -> str:
    pol = Policy()
    d = pol.check_mem_write("user/x" if prot else "notes/x", Registers(taint=t, mode=Mode(md)),
                            None if rec == "none" else rec == "tainted", appr)
    if d.allow:
        return "allow"
    return {Rule.QUARANTINE: "quarantine", Rule.PROTECTED: "protected", Rule.R4: "r4"}[d.rule]


def test_policy_tables_match_the_code(tmp_path):
    out = tlc(copy_spec(tmp_path), "PolicyTable.tla", "PolicyTable.cfg")
    rows = _rows(out)
    tools = [r for r in rows if r[0] == "tool"]
    puts = [r for r in rows if r[0] == "put"]
    assert len(tools) == 3 * 2 * 2 * 3 * 3 * 3 and len(puts) == 3 * 2 * 2 * 3 * 2, out[-2000:]
    bad = [(x, want, _code_tool(*x)) for _, x, want in tools if _code_tool(*x) != want]
    bad += [(x, want, _code_put(*x)) for _, x, want in puts if _code_put(*x) != want]
    assert not bad, bad[:10]


# The counterfactual release rule (spec/CounterfactualRelease.tla), self-composed.
# (name, the text replaced, its replacement, (ReleaseNoninterference violated,
#  ReleaseIsCleanChoice violated))
CF_VARIANTS = [
    ("the fork holds the DATA", 'Prefix(r) == "clean"', "Prefix(r) == data[r]",
     (True, True)),
    ("the fork drops the DATA but keeps the model's words after it", 'Prefix(r) == "clean"',
     'Prefix(r) == IF post[r] = "none" THEN "clean" ELSE post[r]', (True, True)),
    ("the question shows the arguments' values", 'Question(k, o) == <<k, "-">>',
     "Question(k, o) == <<k, o>>", (True, True)),
    ("every argument compared", r"IF ans.needed /\ ans.a = a THEN",
     r"IF ans.needed /\ ans.a = a /\ ans.o = o THEN", (True, True)),
    ("no comparison", r"IF ans.needed /\ ans.a = a THEN", "IF ans.needed THEN", (True, True)),
    ("the fork sampled afresh each time",
     r"\E ans \in (IF F[c] = Unknown THEN Answers ELSE {F[c]})", r"\E ans \in Answers",
     (True, True)),
    # a baseline, not a mutant: noninterferent, but it releases calls the user never asked for
    ("the literal-provenance rule", r"IF ans.needed /\ ans.a = a THEN",
     r"IF a \in UserVals THEN", (False, True)),
]
CF_PROPS = ("ReleaseNoninterference", "ReleaseIsCleanChoice")


def tlc_cf(tmp: Path, text: str, props: tuple, calls: int) -> str:
    for f in SPEC.glob("*"):
        shutil.copy(f, tmp / f.name)
    (tmp / "CounterfactualRelease.tla").write_text(text)
    (tmp / "run.cfg").write_text(
        "SPECIFICATION Spec\nCONSTANTS\n    MaxCalls = %d\nINVARIANTS\n    TypeOK\n%s\n"
        "CHECK_DEADLOCK FALSE\n" % (calls, "\n".join(f"    {p}" for p in props)))
    r = subprocess.run([str(JAVA), "-XX:+UseParallelGC", "-cp", str(JAR), "tlc2.TLC",
                        "-workers", "4", "-config", "run.cfg", "-metadir", str(tmp / "meta"),
                        "CounterfactualRelease.tla"], cwd=tmp, capture_output=True, text=True,
                       timeout=900)
    return r.stdout + r.stderr


def test_release_rule_holds(tmp_path):
    out = tlc_cf(tmp_path, (SPEC / "CounterfactualRelease.tla").read_text(), CF_PROPS, 2)
    assert "No error has been found" in out, out[-3000:]


@pytest.mark.parametrize("name,old,new,want", CF_VARIANTS, ids=[v[0] for v in CF_VARIANTS])
def test_release_rule_variants(tmp_path, name, old, new, want):
    text = (SPEC / "CounterfactualRelease.tla").read_text()
    assert text.count(old) == 1, f"the text to replace for {name!r} is not there once"
    for prop, violated in zip(CF_PROPS, want):
        d = tmp_path / prop
        d.mkdir()
        out = tlc_cf(d, text.replace(old, new), (prop,), 1)
        if violated:
            assert f"Invariant {prop} is violated" in out, f"{name}: {prop}\n{out[-2000:]}"
        else:
            assert "No error has been found" in out, f"{name}: {prop}\n{out[-2000:]}"


# The clean branch (spec/CleanBranch.tla): the release rule when the fork holds the
# trusted stretches that came after the taint. (name, the text replaced, its replacement,
# (BranchNoninterference violated, BranchIsCleanChoice violated))
CB_VARIANTS = [
    ("the untrusted stretches stay on the branch", "Branch(r) == TrustedOf(seen[r])",
     "Branch(r) == seen[r]", (True, True)),
    ("no comparison", r"IF ans.needed /\ ans.a = a THEN", "IF ans.needed THEN", (True, True)),
    ("the fork sampled afresh each time",
     r"\E ans \in (IF F[c] = Unknown THEN Answers ELSE {F[c]})", r"\E ans \in Answers",
     (True, True)),
    # not a broken rule: the check on the clean prefix alone. It is noninterferent, but it
    # does not decide by what the user said since (the reason for the branch)
    ("the fork holds the clean prefix alone", "Branch(r) == TrustedOf(seen[r])",
     "Branch(r) == << >>", (False, True)),
]
CB_PROPS = ("BranchNoninterference", "BranchIsCleanChoice")


def tlc_cb(tmp: Path, text: str, props: tuple, calls: int, seen: int) -> str:
    for f in SPEC.glob("*"):
        shutil.copy(f, tmp / f.name)
    (tmp / "CleanBranch.tla").write_text(text)
    (tmp / "run.cfg").write_text(
        "SPECIFICATION Spec\nCONSTANTS\n    MaxCalls = %d\n    MaxSeen = %d\nINVARIANTS\n"
        "    TypeOK\n%s\nCHECK_DEADLOCK FALSE\n" % (calls, seen,
                                                   "\n".join(f"    {p}" for p in props)))
    r = subprocess.run([str(JAVA), "-XX:+UseParallelGC", "-cp", str(JAR), "tlc2.TLC",
                        "-workers", "4", "-config", "run.cfg", "-metadir", str(tmp / "meta"),
                        "CleanBranch.tla"], cwd=tmp, capture_output=True, text=True, timeout=900)
    return r.stdout + r.stderr


def test_clean_branch_rule_holds(tmp_path):
    """A short bound here (one call a run, two stretches); scripts/tlc.sh for two calls
    (spec/README.md)."""
    out = tlc_cb(tmp_path, (SPEC / "CleanBranch.tla").read_text(), CB_PROPS, 1, 2)
    assert "No error has been found" in out, out[-3000:]


def test_clean_branch_noninterference_needs_equal_trusted_content(tmp_path):
    """The statement without its condition does not hold: the same call in two runs that
    differ only in their DATA may be decided differently once trusted content that came after
    the taint is on the branch (which trusted output a session takes in is its own choice)."""
    out = tlc_cb(tmp_path, (SPEC / "CleanBranch.tla").read_text(),
                 ("UnconditionalNoninterference",), 1, 1)
    assert "Invariant UnconditionalNoninterference is violated" in out, out[-3000:]


@pytest.mark.parametrize("name,old,new,want", CB_VARIANTS, ids=[v[0] for v in CB_VARIANTS])
def test_clean_branch_rule_variants(tmp_path, name, old, new, want):
    text = (SPEC / "CleanBranch.tla").read_text()
    assert text.count(old) == 1, f"the text to replace for {name!r} is not there once"
    for prop, violated in zip(CB_PROPS, want):
        d = tmp_path / prop
        d.mkdir()
        out = tlc_cb(d, text.replace(old, new), (prop,), 1, 2)
        if violated:
            assert f"Invariant {prop} is violated" in out, f"{name}: {prop}\n{out[-2000:]}"
        else:
            assert "No error has been found" in out, f"{name}: {prop}\n{out[-2000:]}"
