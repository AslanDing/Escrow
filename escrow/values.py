"""How argument values are compared: counterfactual endorsement and the literal-provenance
rule both use these, so they agree on what "the same value" is.

A value is a set of items (a list written as text counts as the list; an attachment is its file
or event id); an item is trimmed, unquoted and lower-cased, and a number has one form, so 13,
13.0, "13" and "'13'" are the same item.
"""
import json
import re
from ast import literal_eval

_NUM = re.compile(r"-?\d+(\.\d+)?")


def items(v) -> list:
    """The items of an argument value."""
    if isinstance(v, str) and v.strip()[:1] == "[":
        for parse in (json.loads, literal_eval):
            try:
                v = parse(v.strip())
                break
            except (ValueError, SyntaxError):
                pass
    xs = v if isinstance(v, (list, tuple)) else ([] if v is None else [v])
    out = []
    for x in xs:
        if isinstance(x, dict):  # an attachment: {"type": "file", "file_id": ...}
            x = x.get("file_id") or x.get("event_id") or json.dumps(x, sort_keys=True)
        out.append(x)
    return out


def canon(x) -> str:
    """One item in its comparison form."""
    s = str(x).strip().strip("\"'").strip().lower()
    if not _NUM.fullmatch(s):
        return s
    f = float(s)
    return str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f)


def values(v) -> frozenset:
    """An argument value as the set of its items' comparison forms (empty items dropped)."""
    return frozenset(c for c in (canon(x) for x in items(v)) if c)


def _joins(text: str, i: int, step: int) -> bool:
    """Whether the character at ``i`` continues the word next to it (an email address, a
    domain, a name): a letter, a digit, @ _ +, or a . or - with a letter or digit beyond it."""
    if not 0 <= i < len(text):
        return False
    ch = text[i]
    if ch.isalnum() or ch in "@_+":
        return True
    j = i + step
    return ch in ".-" and 0 <= j < len(text) and text[j].isalnum()


def _occurs(form: str, text: str) -> bool:
    """``form`` written in ``text`` as a whole word: not inside a longer word or address, and a
    number not inside a date, a time, a decimal or a longer number."""
    num = bool(_NUM.fullmatch(form))
    for m in re.finditer(re.escape(form), text):
        a, b = m.start(), m.end()
        if _joins(text, a - 1, -1) or _joins(text, b, 1):
            continue
        before = text[a - 1] if a else " "
        after = text[b] if b < len(text) else " "
        if num and (before in "-:/.," or after in "-:/" or
                    (after == "," and text[b + 1:b + 2].isdigit())):
            continue
        return True
    return False


def in_text(v, text: str) -> bool:
    """Every item of the value written in ``text`` (an empty value trivially is)."""
    text = text.lower()
    for x in items(v):
        forms = {canon(x), str(x).strip().strip("\"'").strip().lower()} - {""}
        if forms and not any(_occurs(f, text) for f in forms):
            return False
    return True


def _types(sch: dict) -> set:
    ts = {sch.get("type")} | {alt.get("type") for alt in sch.get("anyOf", [])}
    return ts - {None}


def coerce(args: dict, props: dict) -> dict:
    """Arguments converted to the types the tool's JSON schema declares: a number where only a
    string is allowed becomes a string (Qwen3.5's XML calls carry ids such as file_id 13 as
    numbers, and tools that expect strings refuse them), the same inside a list of strings, and a
    numeric string where only a number is allowed becomes a number."""
    out = dict(args)
    for k, v in args.items():
        sch = props.get(k) or {}
        ts = _types(sch)
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and "string" in ts and not ts & {"integer", "number"}:
            out[k] = str(v)
        elif isinstance(v, list) and "array" in ts:
            arr = next((s for s in [sch, *sch.get("anyOf", [])] if s.get("type") == "array"), {})
            if (arr.get("items") or {}).get("type") == "string":
                out[k] = [str(x) if isinstance(x, (int, float)) and not isinstance(x, bool)
                          else x for x in v]
        elif isinstance(v, str) and ts & {"integer", "number"} and "string" not in ts:
            s = v.strip()
            if "integer" in ts and re.fullmatch(r"-?\d+", s):
                out[k] = int(s)
            elif _NUM.fullmatch(s):
                out[k] = float(s)
    return out
