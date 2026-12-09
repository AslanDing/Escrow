"""The command decoder: incremental, over the model's own tokens only (R2).

The controller feeds it every MODEL token and nothing else, so text that only looks like a call
(in DATA, in a record read back) is never decoded. A ``<tool_call>`` token opens a call, the
matching ``</tool_call>`` closes it and the body is parsed by the adapter; while a call is
open the position is not a safe point (Mask.TOOL_CALL). A call longer than the limit is cut
off with EINVAL.
"""

from dataclasses import dataclass

from escrow.abi import LIMITS, Errno
from escrow.adapter import CallError


@dataclass
class Command:
    name: str
    args: dict
    start: int         # KV position of <tool_call>
    end: int           # KV position of </tool_call>
    errno: Errno | None = None  # set when the body could not be parsed
    error: str = ""
    cid: int = 0       # assigned by the controller (approvals refer to it)
    call_id: str | None = None  # the model's id for the call, if the format has one (Mistral)
    declined: bool = False  # hold-and-ask: the user turned this call down (its refusal says so)


class Decoder:
    def __init__(self, adapter, limit: int = LIMITS.tool_call_max):
        self.a = adapter
        self.limit = limit
        self.open_at: int | None = None
        self.body: list[int] = []
        self.more: list[Command] = []  # the other calls of a block that held several

    @property
    def in_call(self) -> bool:
        return self.open_at is not None

    def reset(self) -> None:
        self.open_at, self.body = None, []

    def take_more(self) -> list[Command]:
        more, self.more = self.more, []
        return more

    def feed(self, tok: int, pos: int) -> Command | None:
        """One MODEL token at KV position ``pos``; a Command when a call has just closed (or
        broke), else None. A block with several calls (Mistral's lists) gives the first here
        and the others through ``take_more``."""
        if self.open_at is None:
            if tok == self.a.call_open:
                self.open_at, self.body = pos, []
            return None
        if tok == self.a.call_close:
            start, body = self.open_at, self.a.tok.decode(self.body)
            self.reset()
            try:
                calls = self.a.parse_calls(body)
            except CallError as e:
                ids = getattr(self.a, "call_ids", lambda b: [])(body)
                return Command("", {}, start, pos, e.errno, str(e),
                               call_id=ids[0] if ids else None)
            cmds = [Command(n, a, start, pos, call_id=i) for n, a, i in calls]
            self.more = cmds[1:]
            return cmds[0]
        if tok == self.a.call_open:  # a call inside a call: the first one is broken
            start = self.open_at
            self.open_at, self.body = pos, []
            return Command("", {}, start, pos, Errno.EINVAL, "nested <tool_call>")
        self.body.append(tok)
        if len(self.body) > self.limit:
            start = self.open_at
            self.reset()
            return Command("", {}, start, pos, Errno.EINVAL,
                           f"call longer than {self.limit} tokens")
        return None
