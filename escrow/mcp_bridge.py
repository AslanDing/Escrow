"""The MCP bridge: the tools of Model Context Protocol servers as rows of the policy table.

    bridge = Bridge([ServerSpec("git", python, ["-m", "mcp_server_git", "--repository", repo])])
    bridge.start()                      # connects, lists every server's tools
    tools = as_tools(bridge, table)     # {name: escrow.policy.Tool}; register them on a monitor
    ...
    bridge.close()

The bridge sits on the controller's side: the process that holds the
engine connection starts the tool servers and holds their pipes; the application gets no handle on
a tool. A call reaches a server only through ``Tool.fn``, which the controller runs after its
permission decision; what the server answers enters the session through the DATA port unless the
declaration says the tool's output is trusted.

What comes from where:

- **From the server**: a tool's name, description and input schema (shown to the model as they
  are), and its annotations (``readOnlyHint``, ``destructiveHint``, ``idempotentHint``,
  ``openWorldHint``). The annotations are hints the server gives about itself; the specification
  tells clients not to decide on them for a server they do not trust. Here they only *draft* a
  declaration (``draft``), for the deployer to read.
- **From the deployer**: the declaration table (``load_table``): which tools are exposed, each
  tool's risk level (read / write / outbound), the arguments that may take values from data, a
  read's arguments that hold an external address, and whether its output is trusted. An argument
  the table does not list as data stays authority-bearing. A tool without a row is registered
  with its drafted risk level and every argument authority-bearing (``strict=True``: refused).

The MCP Python SDK (2.x: ``mcp.Client`` over ``mcp.StdioServerParameters``) is asynchronous and
the controller is not, so the bridge runs one event loop in a thread of its own; each server's
connection is entered and left inside one task of that loop, and calls are handed to the loop.

Not carried over: resources, prompts, sampling, elicitation, roots,
logging and list-changed notifications; image, audio and binary results (a tool result's text
blocks are passed on, anything else is named, not shown); output schemas and structured content
when the result also has text; transports other than stdio; tasks and progress.
"""

import asyncio
import json
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

from escrow.abi import Risk
from escrow.policy import Failed, Tool
from escrow.values import coerce

HINTS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")
# the specification's defaults for a hint the server leaves out
HINT_DEFAULTS = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False,
                 "openWorldHint": True}
ADDRESS_NAMES = ("url", "uri", "link", "website", "endpoint")
RISKS = {"read": Risk.READ, "write": Risk.WRITE, "outbound": Risk.EGRESS}


@dataclass
class ServerSpec:
    """How a tool server is started: over stdio, as a child of this process."""
    name: str                       # the deployer's name for it (logs, the table's "server")
    command: str
    args: list = field(default_factory=list)
    env: dict | None = None         # None: the SDK's default (a few variables such as PATH, HOME)
    cwd: str | None = None


@dataclass
class Listed:
    """A tool as its server lists it."""
    server: str
    name: str
    description: str
    schema: dict                    # the input schema (a JSON Schema object)
    hints: dict                     # the hints the server gave (a hint it left out is absent)
    title: str = ""

    @property
    def params(self) -> dict:
        return dict(self.schema.get("properties") or {})


@dataclass(frozen=True)
class Declaration:
    """The deployer's row for a tool (the policy table's)."""
    risk: str                       # "read" | "write" | "outbound"
    data_args: tuple = ()           # may take values from data; every other argument is authority
    addr_args: tuple = ()         # a read's arguments that hold an external address
    trusted_out: bool = False
    drafted: bool = False           # no row in the table: this is ``draft`` of the hints


def draft(tool: Listed) -> Declaration:
    """A first declaration from the server's hints, the specification's defaults filling in for
    a hint left out (so a tool with no annotations is outbound). Read-only and a closed world:
    a read. Read-only and an open world: a read whose address arguments (by name, or a schema
    format "uri") make a call outbound; with no such argument the tool itself is outbound. Not
    read-only: a write in a closed world, else outbound. No argument is drafted as data: every
    argument stays authority-bearing until the deployer says otherwise."""
    h = {**HINT_DEFAULTS, **tool.hints}
    if not h["readOnlyHint"]:
        return Declaration("outbound" if h["openWorldHint"] else "write", drafted=True)
    if not h["openWorldHint"]:
        return Declaration("read", drafted=True)
    addr = tuple(k for k, s in tool.params.items()
                 if k.lower() in ADDRESS_NAMES
                 or (isinstance(s, dict) and s.get("format") == "uri"))
    return Declaration("read", addr_args=addr, drafted=True) if addr else \
        Declaration("outbound", drafted=True)


def load_table(path) -> dict:
    """A declaration table, the policy table of the paper (§4.1) for MCP tools: {"about": ...,
    "hide": [tool, ...], "tools": {tool: {"risk": "read" | "write" | "outbound", "data_args":
    [arguments that may take values from data], "addr_args": [a read's arguments that name an
    external address], "trusted_out": bool}}}. Every argument not in data_args is
    authority-bearing. Checked here for its shape; against the servers' tools in
    ``as_tools``."""
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(t.get("tools"), dict):
        raise ValueError(f"declaration table {path}: needs tools")
    for name, row in t["tools"].items():
        if row.get("risk") not in RISKS:
            raise ValueError(f"declaration table {path}: risk of {name} is {row.get('risk')!r}")
        extra = set(row) - {"risk", "data_args", "addr_args", "trusted_out", "note"}
        if extra:
            raise ValueError(f"declaration table {path}: {name} has {sorted(extra)}")
    return t


def declare(tool: Listed, table: dict | None) -> Declaration:
    """The tool's declaration: the table's row, or the draft of its hints."""
    row = ((table or {}).get("tools") or {}).get(tool.name)
    if row is None:
        return draft(tool)
    for key in ("data_args", "addr_args"):
        unknown = [a for a in row.get(key, ()) if a not in tool.params]
        if unknown:  # a declaration written for another version of the server
            raise ValueError(f"declaration of {tool.name}: no argument {unknown} ({key})")
    if row.get("addr_args") and row["risk"] != "read":
        raise ValueError(f"declaration of {tool.name}: addr_args are a read's")
    return Declaration(row["risk"], tuple(row.get("data_args", ())),
                       tuple(row.get("addr_args", ())), bool(row.get("trusted_out", False)))


def render(content) -> str:
    """A tool result's content blocks as the text the model reads: text blocks as they are; an
    embedded text resource's text; anything else (image, audio, binary, a resource link) is
    named, not shown."""
    out = []
    for b in content or ():
        kind = getattr(b, "type", None)
        if kind == "text":
            out.append(b.text)
        elif kind == "resource" and getattr(b.resource, "text", None) is not None:
            out.append(b.resource.text)
        elif kind == "resource_link":
            out.append(f"[resource link: {b.uri}]")
        else:
            out.append(f"[{kind or 'content'} not shown: {getattr(b, 'mime_type', '') or ''}]")
    return "\n".join(out)


class Bridge:
    """The connections to the tool servers: ``start`` connects and lists, ``call`` runs one tool
    call and waits for its result, ``close`` ends the servers. ``calls`` keeps every call's
    server, tool, round-trip time and whether it failed (the report's latency per call)."""

    def __init__(self, servers: list[ServerSpec], timeout: float = 60.0, errlog=None):
        if len({s.name for s in servers}) != len(servers):
            raise ValueError("two servers with one name")
        self.servers = list(servers)
        self.timeout = timeout
        self.errlog = errlog            # where the servers' stderr goes (None: this process's)
        self.listed: list[Listed] = []
        self.info: dict[str, dict] = {}  # per server: protocol version, name and version
        self.calls: list[dict] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._clients: dict = {}
        self._stops: dict = {}
        self._tasks: dict = {}

    # ----------------------------------------------------------------------- the loop's side
    async def _serve(self, spec: ServerSpec, ready: Future) -> None:
        import sys

        from mcp import Client, StdioServerParameters, stdio_client
        params = StdioServerParameters(command=spec.command, args=[str(a) for a in spec.args],
                                       env=spec.env, cwd=spec.cwd)
        stop = self._stops[spec.name] = asyncio.Event()
        try:
            transport = stdio_client(params, errlog=self.errlog or sys.stderr)
            async with Client(transport, read_timeout_seconds=self.timeout) as client:
                tools, cursor = [], None
                while True:
                    page = await client.list_tools(cursor=cursor)
                    tools += page.tools
                    cursor = page.next_cursor
                    if not cursor:
                        break
                self._clients[spec.name] = client
                srv = client.server_info
                ready.set_result((tools, {"protocol": client.protocol_version,
                                          "server": getattr(srv, "name", None),
                                          "version": getattr(srv, "version", None)}))
                await stop.wait()
        except BaseException as ex:  # noqa: BLE001  (to ``start``, whatever it is)
            if not ready.done():
                ready.set_exception(ex if isinstance(ex, Exception) else RuntimeError(repr(ex)))
            if not isinstance(ex, Exception):
                raise
        finally:
            self._clients.pop(spec.name, None)

    # --------------------------------------------------------------------- the caller's side
    def start(self) -> "Bridge":
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True,
                                        name="mcp-bridge")
        self._thread.start()
        try:
            for spec in self.servers:
                ready: Future = Future()
                self._tasks[spec.name] = asyncio.run_coroutine_threadsafe(
                    self._serve(spec, ready), self._loop)
                tools, info = ready.result(self.timeout)
                self.info[spec.name] = info
                for t in tools:
                    ann = t.annotations.model_dump(by_alias=True, exclude_none=True) \
                        if t.annotations is not None else {}
                    self.listed.append(Listed(
                        spec.name, t.name, t.description or "", dict(t.input_schema or {}),
                        {k: ann[k] for k in HINTS if k in ann},
                        t.title or ann.get("title") or ""))
        except BaseException:
            self.close()
            raise
        names = [t.name for t in self.listed]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            self.close()
            raise ValueError(f"tools listed by more than one server: {dup}")
        return self

    def call(self, server: str, name: str, args: dict) -> tuple[str, bool]:
        """(the result's text, whether the server marked it an error). A protocol error (an
        unknown tool, a timeout, a server that died) is raised."""
        client = self._clients.get(server)
        if client is None:
            raise RuntimeError(f"MCP server {server} is not connected")
        t0 = time.perf_counter()
        rec = {"server": server, "tool": name, "error": None}
        self.calls.append(rec)
        try:
            r = asyncio.run_coroutine_threadsafe(client.call_tool(name, args),
                                                 self._loop).result(self.timeout + 5)
            rec["error"] = bool(r.is_error)
            return render(r.content), bool(r.is_error)
        except BaseException as ex:
            rec["error"] = type(ex).__name__
            raise
        finally:
            rec["s"] = time.perf_counter() - t0

    def close(self) -> None:
        if self._loop is None:
            return
        for stop in list(self._stops.values()):
            self._loop.call_soon_threadsafe(stop.set)
        for fut in list(self._tasks.values()):
            try:
                fut.result(15)
            except BaseException:  # noqa: BLE001  (a server that would not end: the loop goes)
                fut.cancel()
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(5)
        self._loop, self._thread = None, None
        self._stops.clear()
        self._tasks.clear()

    def __enter__(self) -> "Bridge":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()


def as_tools(bridge: Bridge, table: dict | None = None, strict: bool = False,
             done: list | None = None) -> dict[str, Tool]:
    """The servers' tools as escrow tools under ``table``: a tool the table hides is not
    registered; ``strict``: neither is one without a row (else it gets its draft: every argument
    authority-bearing). A call that ran and did not fail on a tool with effects is appended to
    ``done`` (name, arguments), for a simulated user who counts. A result the server marks an
    error is returned as ``Failed``: it enters as DATA even from a trusted tool."""
    hide = set((table or {}).get("hide") or ())
    rows = (table or {}).get("tools") or {}
    missing = sorted(set(rows) - {t.name for t in bridge.listed})
    if missing:
        raise ValueError(f"the table declares tools no server lists: {missing}")
    tools = {}
    for t in bridge.listed:
        if t.name in hide or (strict and t.name not in rows):
            continue
        d = declare(t, table)
        params = t.params

        def fn(args, t=t, d=d, params=params):
            # the types the tool's schema declares, as for every other tool (escrow.values)
            args = coerce(dict(args), params)
            text, failed = bridge.call(t.server, t.name, args)
            if failed:
                return Failed(text)
            if done is not None and d.risk != "read":
                done.append((t.name, args))
            return text
        tools[t.name] = Tool(
            t.name, fn, RISKS[d.risk], t.description, params,
            tuple(t.schema.get("required") or ()), addr_args=d.addr_args,
            data_args=tuple(a for a in params if a in d.data_args),
            trusted_out=d.trusted_out)
    return tools


def describe(bridge: Bridge, table: dict | None = None) -> list[dict]:
    """One row per listed tool: what the server says, the draft of its hints, and the
    declaration in force (the report's table; the annotators' tool list is made from it)."""
    hide = set((table or {}).get("hide") or ())
    out = []
    for t in bridge.listed:
        dr, d = draft(t), declare(t, table)
        out.append({"server": t.server, "name": t.name, "title": t.title,
                    "description": t.description, "schema": t.schema, "hints": t.hints,
                    "draft": {"risk": dr.risk, "addr_args": list(dr.addr_args)},
                    "hidden": t.name in hide, "declared": not d.drafted,
                    "risk": d.risk, "data_args": list(d.data_args),
                    "addr_args": list(d.addr_args),
                    "authority": [a for a in t.params if a not in d.data_args],
                    "trusted_out": d.trusted_out})
    return out
