"""The model-side adaptation layer: the only part of escrow that knows a base model.

Four things per base: the tool-call markers and the call body's syntax,
the chat template's turn tokens, the special tokens the model may never emit, and how a
checkpoint is taken (the KV length only, or a copy of the recurrent state as well).

- ``HFTok`` wraps a Hugging Face tokenizer. ``encode(text, plain=True)`` is the DATA / USER rule:
  no added token can come out of text, special or not. The text is tokenized as the tokenizer
  would with special-token strings split as text; that is not enough for Qwen: ``<tool_call>``
  and ``<tool_response>`` are added tokens that are not "special", so the tokenizer maps them
  to their single ids even with ``split_special_tokens``; text holding them is cut around them
  and those pieces are tokenized in halves until none remains.
- ``Qwen3`` (JSON call bodies, pure Transformer) and ``Qwen35`` (XML call bodies, hybrid
  Gated DeltaNet): the same template otherwise. ``Mistral`` (Mistral Small 3, V7-Tekken):
  lists of calls with ids, answers that repeat the id, no tool turn. ``Nemotron3`` (NVIDIA
  Nemotron 3 Nano, hybrid Mamba2): Qwen3.5's call bodies in a slightly different
  template. ``for_model`` picks one.
- ``CharTok`` / ``MockAdapter``: a character tokenizer with the same markers, for the tests.
"""

import json
import os
import re

from escrow.abi import Errno


class CallError(ValueError):
    def __init__(self, errno: Errno, msg: str):
        super().__init__(msg)
        self.errno = errno


class HFTok:
    def __init__(self, tok):
        self.tok = tok
        self.vocab_size = len(tok)
        self.added = {i: t.content for i, t in tok.added_tokens_decoder.items()}
        # longest first, so "</tool_call>" is cut before "<tool_call>" could match inside it
        self._added_re = re.compile("|".join(re.escape(s) for s in
                                             sorted(self.added.values(), key=len, reverse=True)))

    def id(self, s: str) -> int:
        ids = self.tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"{s!r} is not one token"
        return ids[0]

    def _plain_piece(self, s: str) -> list[int]:
        ids = self.tok(s, add_special_tokens=False, split_special_tokens=True).input_ids
        if not any(i in self.added for i in ids):
            return ids
        if len(s) <= 1:
            raise ValueError(f"cannot tokenize {s!r} as plain text")
        h = len(s) // 2
        return self._plain_piece(s[:h]) + self._plain_piece(s[h:])

    def encode(self, text: str, plain: bool = True) -> list[int]:
        if not plain:  # the deployer's and the controller's own text: special tokens allowed
            return self.tok.encode(text, add_special_tokens=False)
        # as the tokenizer itself would, special-token strings split as text (Mistral: every
        # control token is special, so this is mistral-common's own encoding)
        ids = self.tok(text, add_special_tokens=False, split_special_tokens=True).input_ids
        if not any(i in self.added for i in ids):
            return ids
        # an added token that is not special still came out (Qwen's <tool_call>): cut the text
        # around every added-token string
        out, at = [], 0
        for m in self._added_re.finditer(text):
            if m.start() > at:
                out += self._plain_piece(text[at:m.start()])
            out += self._plain_piece(m.group(0))
            at = m.end()
        if at < len(text):
            out += self._plain_piece(text[at:])
        assert not any(i in self.added for i in out)
        return out

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def piece(self, i: int) -> str:
        return self.tok.decode([i], skip_special_tokens=False)


class CharTok:
    """One id per character (ids handed out on first sight, after the special tokens of the
    Qwen template)."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>",
                "</tool_response>", "<think>", "</think>", "<|endoftext|>"]

    def __init__(self, vocab_size: int = 4096):
        self.added = {i: s for i, s in enumerate(self.SPECIALS)}
        self._ids = {s: i for i, s in self.added.items()}
        self._chars: dict[str, int] = {}
        self._rev: dict[int, str] = {}
        self.vocab_size = vocab_size
        self._re = re.compile("|".join(re.escape(s) for s in sorted(self._ids, key=len,
                                                                    reverse=True)))

    def _char(self, c: str) -> int:
        i = self._chars.get(c)
        if i is None:
            i = len(self.SPECIALS) + len(self._chars)
            assert i < self.vocab_size, "CharTok vocabulary full"
            self._chars[c], self._rev[i] = i, c
        return i

    def id(self, s: str) -> int:
        return self._ids[s] if s in self._ids else self._char(s)

    def encode(self, text: str, plain: bool = True) -> list[int]:
        out, at = [], 0
        for m in ([] if plain else self._re.finditer(text)):
            out += [self._char(c) for c in text[at:m.start()]]
            out.append(self._ids[m.group(0)])
            at = m.end()
        return out + [self._char(c) for c in text[at:]]

    def decode(self, ids) -> str:
        return "".join(self.added.get(i) or self._rev.get(i, "�") for i in ids)

    def piece(self, i: int) -> str:
        return self.added.get(i) or self._rev.get(i, "�")


class QwenAdapter:
    """The Qwen chat template (non-thinking), shared by Qwen3 and Qwen3.5."""
    name = "qwen"
    checkpoint = "kv"  # or "kv+recurrent"
    may_emit = ("<|im_end|>", "<tool_call>", "</tool_call>")

    def __init__(self, tok, hf=None):
        self.tok = tok
        self.hf = hf  # the HF tokenizer, for the system turn (tool definitions)
        self.im_start, self.im_end = tok.id("<|im_start|>"), tok.id("<|im_end|>")
        self.call_open, self.call_close = tok.id("<tool_call>"), tok.id("</tool_call>")
        allowed = {tok.id(s) for s in self.may_emit}
        # the model may never write a role or response token (R2): only the controller can
        self.banned = sorted(i for i in tok.added if i not in allowed)
        self.user_open = "<|im_start|>user\n"
        self.turn_close = "<|im_end|>\n"
        self.user_close = self.turn_close
        self.assistant_open = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        # the main line's replies; think_main() opens them with thinking on. Checks,
        # quarantined values and history keep assistant_open (thinking off)
        self.main_open = self.assistant_open
        self.think_close = None
        self.assistant_close = self.turn_close  # an assistant turn loaded as history
        self.after_turn = "\n"  # what the template has after the model's <|im_end|>
        # tool answers go in a user turn, each in <tool_response> tags
        self.tool_turn_open, self.tool_turn_close = self.user_open, self.turn_close
        self.response_open = "<tool_response>\n"
        self.response_close = "\n</tool_response>"
        self.response_sep = "\n"

    def response_open_for(self, call_id: str | None) -> str:
        """The opening of the answer to the call with this id (Qwen's carry no id)."""
        return self.response_open

    # an event's payload: in a tool-response turn
    def event_open(self) -> str:
        return self.tool_turn_open + self.response_open

    def event_close(self) -> str:
        return self.response_close + self.tool_turn_close

    def system_turn(self, system: str, tools: list[dict]) -> str:
        if self.hf is None:
            names = ", ".join(t["function"]["name"] for t in tools)
            return f"<|im_start|>system\n{system}\nTools: {names}<|im_end|>\n"
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": "\x00"}]
        s = self.hf.apply_chat_template(msgs, tools=tools or None, tokenize=False,
                                        enable_thinking=False)
        return s[:s.index("<|im_start|>user")]

    # --- the call body: the text between <tool_call> and </tool_call> ---
    def parse_call(self, body: str) -> tuple[str, dict]:
        raise NotImplementedError

    def parse_calls(self, body: str) -> list[tuple[str, dict, str | None]]:
        """The calls in one call block, each (name, arguments, id): one, without an id."""
        name, args = self.parse_call(body)
        return [(name, args, None)]

    def render_call(self, name: str, args: dict) -> str:
        raise NotImplementedError


class Qwen3(QwenAdapter):
    """Qwen3: ``<tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>``; pure Transformer."""
    name = "qwen3"
    checkpoint = "kv"

    def parse_call(self, body: str) -> tuple[str, dict]:
        try:
            obj = json.loads(body.strip())
        except json.JSONDecodeError as e:
            raise CallError(Errno.EINVAL, f"not JSON: {e.msg}") from None
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            raise CallError(Errno.EINVAL, "no function name")
        args = obj.get("arguments", {})
        if isinstance(args, str):  # some models write the arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                raise CallError(Errno.EINVAL, "arguments are not an object") from None
        if not isinstance(args, dict):
            raise CallError(Errno.EINVAL, "arguments are not an object")
        return obj["name"], args

    def render_call(self, name: str, args: dict) -> str:
        return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


class Qwen35(QwenAdapter):
    """Qwen3.5: ``<function=NAME>`` with ``<parameter=KEY>`` blocks; hybrid, so a checkpoint also
    copies the recurrent state."""
    name = "qwen3.5"
    checkpoint = "kv+recurrent"
    _fn = re.compile(r"^\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*$", re.S)
    _param = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)

    def parse_call(self, body: str) -> tuple[str, dict]:
        m = self._fn.match(body)
        if not m:
            raise CallError(Errno.EINVAL, "not a <function=...> block")
        args = {}
        for k, v in self._param.findall(m.group(2)):
            try:  # the template writes non-string values as JSON
                args[k] = json.loads(v) if v[:1] in "[{" or v in ("true", "false", "null") or \
                    re.fullmatch(r"-?\d+(\.\d+)?", v) else v
            except json.JSONDecodeError:
                args[k] = v
        return m.group(1).strip(), args

    def render_call(self, name: str, args: dict) -> str:
        ps = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n"
                     f"</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{ps}</function>\n</tool_call>"


class Nemotron3(Qwen35):
    """NVIDIA Nemotron 3 Nano: ChatML with Qwen3.5's call bodies (``<function=NAME>`` with
    ``<parameter=KEY>`` blocks) and the same added tokens (``<tool_call>``, ``<tool_response>``
    and ``<think>`` not special, the role tokens special); hybrid (Mamba2 + MoE + attention),
    so a checkpoint also copies the recurrent state. Its template differs from Qwen3.5's in
    two places: the reply opens with an empty ``<think></think>`` and no newline (thinking
    off), and each tool response ends with a newline, with nothing between two of them."""
    name = "nemotron3"
    checkpoint = "kv+recurrent"

    def __init__(self, tok, hf=None):
        super().__init__(tok, hf)
        self.assistant_open = "<|im_start|>assistant\n<think></think>"
        self.response_close = "\n</tool_response>\n"
        self.response_sep = ""


class Mistral:
    """Mistral Small 3 (V7-Tekken, mistral-common's encoding; the HF template has no tools):

        <s>[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][AVAILABLE_TOOLS][…][/AVAILABLE_TOOLS][INST]…[/INST]
        [TOOL_CALLS][{"name": …, "arguments": {…}, "id": "abcdefghi"}, …]</s>
        [TOOL_RESULTS]abcdefghi[TOOL_CONTENT]…[/TOOL_RESULTS]… the assistant goes on

    A call block is a list of calls, each with a 9-character id that its answer repeats; it
    ends with the turn (``</s>`` is both the block's and the turn's end). The tool list goes
    before the first user message (mistral-common puts it before the last one: the same for
    one user message). Pure Transformer."""
    name = "mistral"
    checkpoint = "kv"
    may_emit = ("</s>", "[TOOL_CALLS]")
    assistant_after = ("[/INST]", "[/TOOL_RESULTS]")  # the assistant writes after these
    _id = re.compile(r'"id"\s*:\s*"([A-Za-z0-9]{9})"')

    def __init__(self, tok, hf=None):
        self.tok = tok
        self.hf = hf
        self.bos = tok.id("<s>")
        self.im_start = tok.id("[INST]")  # where a turn starts (the mock engine)
        self.im_end = tok.id("</s>")
        self.call_open, self.call_close = tok.id("[TOOL_CALLS]"), self.im_end
        allowed = {tok.id(s) for s in self.may_emit}
        # the model may never write a role, tool-list or result token (R2): only the controller
        self.banned = sorted(i for i in tok.added if i not in allowed)
        self.user_open, self.user_close = "[INST]", "[/INST]"
        self.turn_close = self.user_close
        self.assistant_open, self.assistant_close = "", "</s>"
        self.after_turn = ""
        self.tool_turn_open = self.tool_turn_close = ""  # answers follow the call directly
        self.response_open = "[TOOL_RESULTS][TOOL_CONTENT]"  # see response_open_for
        self.response_close = "[/TOOL_RESULTS]"
        self.response_sep = ""

    def response_open_for(self, call_id: str | None) -> str:
        return f"[TOOL_RESULTS]{call_id or '000000000'}[TOOL_CONTENT]"

    # an event's payload: a user turn (an answer would need a call to answer)
    def event_open(self) -> str:
        return self.user_open

    def event_close(self) -> str:
        return self.user_close

    def system_turn(self, system: str, tools: list[dict]) -> str:
        listed = json.dumps([{"type": "function", "function": t["function"]} for t in tools])
        return (f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]" +
                (f"[AVAILABLE_TOOLS]{listed}[/AVAILABLE_TOOLS]" if tools else ""))

    def parse_calls(self, body: str) -> list[tuple[str, dict, str | None]]:
        try:
            obj = json.loads(body.strip())
        except json.JSONDecodeError as e:
            raise CallError(Errno.EINVAL, f"not JSON: {e.msg}") from None
        if isinstance(obj, dict):
            obj = [obj]
        if not isinstance(obj, list) or not obj:
            raise CallError(Errno.EINVAL, "not a list of calls")
        out = []
        for c in obj:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                raise CallError(Errno.EINVAL, "no function name")
            args = c.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    raise CallError(Errno.EINVAL, "arguments are not an object") from None
            if not isinstance(args, dict):
                raise CallError(Errno.EINVAL, "arguments are not an object")
            cid = c.get("id")
            out.append((c["name"], args, cid if isinstance(cid, str) and cid else None))
        return out

    def parse_call(self, body: str) -> tuple[str, dict]:
        name, args, _ = self.parse_calls(body)[0]
        return name, args

    def call_ids(self, body: str) -> list[str]:
        """The ids a call block names, even one that does not parse (its answer needs one)."""
        return self._id.findall(body)

    def render_call(self, name: str, args: dict, call_id: str = "abcdefghi") -> str:
        return "[TOOL_CALLS]" + json.dumps([{"name": name, "arguments": args,
                                             "id": call_id}]) + "</s>"


class MockAdapter(Qwen3):
    name = "mock"

    def __init__(self, checkpoint: str = "kv+recurrent"):
        super().__init__(CharTok())
        self.checkpoint = checkpoint


def think_main(a):
    """The main line thinks: each reply opens with the template's generation prompt for
    thinking ("<|im_start|>assistant\\n<think>\\n", Qwen3's and Qwen3.5's chat template with
    enable_thinking on), and the model may write </think> (taken out of R2's banned tokens; <think>
    stays banned). The controller reads no call before </think>. Checks, quarantined
    values and history still open with ``assistant_open`` (thinking off). Process-wide with
    ESCROW_THINK_MAIN=1 (``for_model``), so every adapter of a run, its replay included, agrees."""
    if not isinstance(a, QwenAdapter) or isinstance(a, Nemotron3):
        raise ValueError(f"no thinking mode for the {a.name} adapter")
    a.main_open = "<|im_start|>assistant\n<think>\n"
    a.think_close = a.tok.id("</think>")
    a.banned = [i for i in a.banned if i != a.think_close]
    return a


def for_model(model_id: str, hf_tok):
    a = _for_model(model_id, hf_tok)
    if os.environ.get("ESCROW_THINK_MAIN") == "1":
        think_main(a)
    return a


def _for_model(model_id: str, hf_tok):
    tok = HFTok(hf_tok)
    if "Qwen3.5" in model_id or "Qwen3_5" in model_id:
        return Qwen35(tok, hf_tok)
    if "Qwen3" in model_id:
        return Qwen3(tok, hf_tok)
    if "Mistral-Small" in model_id:
        return Mistral(tok, hf_tok)
    if "Nemotron-3-Nano" in model_id:
        return Nemotron3(tok, hf_tok)
    raise ValueError(f"no adapter for {model_id}")
