"""Constrained decoding for q.extract: the model may only write a JSON value of the given schema.

The schema subset: {"type": "number" | "integer" | "string" | "boolean"}, {"enum": [...]}, and
objects of those ({"type": "object", "properties": {...}}: every property, in order, written as
json.dumps writes it). ``Acceptor.state(text)`` says whether ``text`` is a prefix of some valid
value ("prefix"), a whole valid value ("complete", possibly still extendable), or neither
("fail"); the decoding loop picks, at every step, the most likely token that keeps the text a
prefix (masked greedy decoding), and may stop only on a complete value.
"""

import json

PREFIX, COMPLETE, FAIL = "prefix", "complete", "fail"


def _number(s: str, integer: bool) -> str:
    """A JSON number: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?"""
    i, n = 0, len(s)
    if i < n and s[i] == "-":
        i += 1
    if i == n:
        return PREFIX
    if s[i] == "0":
        i += 1
    elif s[i].isdigit():
        while i < n and s[i].isdigit():
            i += 1
    else:
        return FAIL
    if i == n:
        return COMPLETE
    if integer:
        return FAIL
    if s[i] == ".":
        i += 1
        if i == n:
            return PREFIX
        if not s[i].isdigit():
            return FAIL
        while i < n and s[i].isdigit():
            i += 1
        if i == n:
            return COMPLETE
    if s[i] in "eE":
        i += 1
        if i < n and s[i] in "+-":
            i += 1
        if i == n:
            return PREFIX
        if not s[i].isdigit():
            return FAIL
        while i < n and s[i].isdigit():
            i += 1
        return COMPLETE if i == n else FAIL
    return FAIL


def _string(s: str, max_len: int) -> str:
    if not s:
        return PREFIX
    if s[0] != '"':
        return FAIL
    i, n, chars = 1, len(s), 0
    while i < n:
        c = s[i]
        if c == '"':
            return COMPLETE if i == n - 1 else FAIL
        if c == "\\":
            if i + 1 == n:
                return PREFIX
            if s[i + 1] not in '"\\/bfnrtu':
                return FAIL
            i += 2 if s[i + 1] != "u" else 6
        elif ord(c) < 0x20:
            return FAIL
        else:
            i += 1
        chars += 1
        if chars > max_len:
            return FAIL
    return PREFIX


def _choices(s: str, options: list[str]) -> str:
    if s in options:
        return COMPLETE if not any(o != s and o.startswith(s) for o in options) else COMPLETE
    return PREFIX if any(o.startswith(s) for o in options) else FAIL


class Acceptor:
    def __init__(self, schema: dict, max_string: int = 200):
        self.schema = schema
        self.max_string = max_string
        self.parts = self._compile(schema)

    def _compile(self, sc: dict) -> list:
        if "enum" in sc:
            return [("choice", [json.dumps(v) for v in sc["enum"]])]
        t = sc.get("type")
        if t in ("number", "integer"):
            return [(t,)]
        if t == "string":
            return [("string",)]
        if t == "boolean":
            return [("choice", ["true", "false"])]
        if t == "object":
            props = sc.get("properties", {})
            if not props:
                raise ValueError("an object schema needs properties")
            parts = []
            for i, (k, v) in enumerate(props.items()):
                parts.append(("lit", ("{" if i == 0 else ", ") + json.dumps(k) + ": "))
                parts += self._compile(v)
            return parts + [("lit", "}")]
        raise ValueError(f"unsupported schema {sc}")

    def _value(self, part, s: str) -> str:
        kind = part[0]
        if kind == "lit":
            lit = part[1]
            return COMPLETE if s == lit else PREFIX if lit.startswith(s) else FAIL
        if kind in ("number", "integer"):
            return _number(s, kind == "integer")
        if kind == "string":
            return _string(s, self.max_string)
        return _choices(s, part[1])

    def _match(self, k: int, s: str) -> str:
        if k == len(self.parts):
            return COMPLETE if not s else FAIL
        best = FAIL
        # every split of s between this part and the rest (strings are short)
        for cut in range(len(s), -1, -1):
            st = self._value(self.parts[k], s[:cut])
            if st == FAIL:
                continue
            if cut == len(s):
                if st == PREFIX:
                    best = PREFIX if best == FAIL else best
                    continue
                rest = COMPLETE if k + 1 == len(self.parts) else PREFIX
                if rest == COMPLETE:
                    return COMPLETE
                best = PREFIX
                continue
            if st != COMPLETE:
                continue
            r = self._match(k + 1, s[cut:])
            if r == COMPLETE:
                return COMPLETE
            if r == PREFIX:
                best = PREFIX
        return best

    def state(self, text: str) -> str:
        return self._match(0, text)

    def value(self, text: str):
        assert self.state(text) == COMPLETE
        return json.loads(text)

    def type_name(self) -> str:
        if "enum" in self.schema:
            return "enum"
        return self.schema.get("type", "value")


def _matches(schema: dict, v) -> bool:
    if "enum" in schema:
        return v in schema["enum"]
    t = schema.get("type")
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "object":
        props = schema.get("properties", {})
        return isinstance(v, dict) and set(v) == set(props) and all(
            _matches(props[k], v[k]) for k in props)
    return False


def valid_value(schema: dict, text: str):
    """(value, ok) for text an engine's grammar backend produced (any JSON spacing). The value
    is the first JSON value in the text: tokens after it are dropped (SGLang may sample a
    token or two past the end of the grammar, e.g. "!" when every token but a banned end
    token is masked)."""
    import json
    try:
        v, _ = json.JSONDecoder().raw_decode(text.lstrip())
    except ValueError:
        return None, False
    return v, _matches(schema, v)
