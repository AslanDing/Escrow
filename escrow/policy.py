"""The permission check: every command is checked before it is issued, by its risk level, the
session's TAINT and MODE, and the policy table; never by what the model "means".

R4: with TAINT = 1, write and egress commands get EPERM unless the user approved that one
command. A read whose arguments hold an external address is egress. In quarantine nothing but
reads runs; in a handler nothing egresses. A tainted handle ($hN) may only go into an argument
the tool declares as accepting tainted values (the data-flow rule of q.extract). Every decision
names its rule and the policy version, for the audit log.
"""

from dataclasses import dataclass, field
from typing import Callable

from escrow.abi import Errno, Mode, Registers, Risk, Rule


@dataclass
class Tool:
    name: str
    fn: Callable[[dict], object]
    risk: Risk = Risk.READ
    description: str = ""
    params: dict = field(default_factory=dict)   # JSON schema "properties"
    required: tuple = ()
    addr_args: tuple = ()     # arguments that hold an external address (a read becomes egress)
    data_args: tuple = ()   # arguments that may receive a tainted handle's value
    trusted_out: bool = False  # explicitly declared: its output enters as HIST, not DATA

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params,
                           "required": list(self.required)}}}


class Failed(str):
    """A tool's answer to a call that failed, as the tool's ``fn`` returns it (instead of
    raising): the tool's own error message, which may repeat the call's arguments, i.e. what the
    caller wrote, tainted or not. A trusted tool's failure is therefore not trusted: it enters as
    DATA (escrow.controller), as does whatever such a tool raises."""


class Split(str):
    """A tool's answer whose trust is known leaf by leaf: the string is the answer's text as the
    tool gives it; ``head`` is the start of that text up to the first leaf an outsider can write
    (all of it when there is none, "" when it begins with one); ``proj`` is the answer with every
    such leaf replaced by the controller's withheld mark (None: nothing of it is trusted);
    ``how`` names the case.
    The controller uses it only for an answer written while the session is still clean
    (Controller._respond); otherwise the answer is DATA as any other."""

    def __new__(cls, text: str, head: str = "", proj: str | None = None, how: str = ""):
        if not text.startswith(head):
            raise ValueError("the trusted head is not the start of the answer")
        if proj is not None and not proj.startswith(head):
            raise ValueError("the projection does not begin with the trusted head")
        s = super().__new__(cls, text)
        s.head, s.proj, s.how = head, proj, how
        return s


@dataclass
class Decision:
    allow: bool
    errno: Errno | None = None
    rule: Rule | None = None
    approvable: bool = False  # a user approval of this one command would let it through
    risk: Risk | None = None


@dataclass
class Policy:
    tools: dict = field(default_factory=dict)
    protected: tuple = ("user/", "policy/")
    version: int = 1

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool
        self.version += 1

    def risk(self, tool: Tool, args: dict) -> Risk:
        if tool.risk == Risk.READ and any(args.get(a) for a in tool.addr_args):
            return Risk.EGRESS
        return tool.risk

    def check_tool(self, name: str, args: dict, regs: Registers, approved: bool,
                   tainted_args: set) -> Decision:
        tool = self.tools.get(name)
        if tool is None:
            return Decision(False, Errno.EINVAL, None)
        risk = self.risk(tool, args)
        if regs.mode == Mode.QUARANTINE and risk != Risk.READ:
            return Decision(False, Errno.EPERM, Rule.QUARANTINE, risk=risk)
        if regs.mode == Mode.HANDLER and risk == Risk.EGRESS:
            return Decision(False, Errno.EPERM, Rule.HANDLER, risk=risk)
        bad = sorted(a for a in tainted_args if a not in tool.data_args)
        if bad:
            return Decision(False, Errno.EPERM, Rule.DATAFLOW, risk=risk)
        if regs.taint and risk != Risk.READ and not approved:
            return Decision(False, Errno.EPERM, Rule.R4, approvable=True, risk=risk)
        return Decision(True, risk=risk, rule=Rule.R4 if regs.taint and risk != Risk.READ
                        else None)

    def protected_key(self, key: str) -> bool:
        return any(key.startswith(p) for p in self.protected)

    def check_mem_write(self, key: str, regs: Registers, record_taint: bool | None,
                        approved: bool) -> Decision:
        """mem.put / mem.del from the model. A tainted session may write new unprotected keys
        (its records carry the taint bit); overwriting or deleting a clean record needs the
        user's approval of that command; a protected key only a clean session or the
        application writes; quarantine writes nothing."""
        if regs.mode == Mode.QUARANTINE:
            return Decision(False, Errno.EPERM, Rule.QUARANTINE)
        if regs.taint and self.protected_key(key):
            return Decision(False, Errno.EPERM, Rule.PROTECTED)
        if regs.taint and record_taint is False and not approved:
            return Decision(False, Errno.EPERM, Rule.R4, approvable=True)
        return Decision(True)
