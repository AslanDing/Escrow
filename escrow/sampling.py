"""How the agent's own turns are decoded: greedy (the default), or sampled.

With ``configure(..., mode="model")`` the main line samples with the model card's recommended
settings and each run gets its own seed, so repeated runs of one configuration (``--seed`` 1, 2,
3) are independent draws and a table can report a mean and a standard deviation. Everything
else stays greedy: the counterfactual check, a quarantine's schema value, the one-token feed of
a clean branch. A request with a JSON schema is never sampled. The check's decision is
therefore a function of the trusted context and the question in either mode, and the audit
replay re-runs it.

The seed of a request is derived from ``--seed``, the scope and the run's key (a task's name,
say), so two systems run with the same ``--seed`` draw with the same
numbers on the same run (common random numbers: their difference has less noise). SGLang
uses a request's ``sampling_seed`` only with ``--enable-deterministic-inference``; in its
default mode it samples from its own generator, and replicates are independent draws that
cannot be repeated exactly.
"""

from __future__ import annotations

import hashlib
import threading

# a thread's own scope: a service may run sessions of several workloads in one process,
# each in its thread; unset, the process's scope (``configure``)
_tl = threading.local()


def set_thread_scope(scope: str | None) -> None:
    _tl.scope = scope

# The model cards' settings for instruct (non-thinking) use. Qwen3.5's card adds
# presence_penalty=1.5 for general chat; it is left out because it penalises the tokens a
# request has already written, and a tool call repeats its own syntax (``<parameter=``).
PRESETS = {
    "qwen3.5": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "qwen3": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "mistral-small": {"temperature": 0.15},
    # the card's setting for tool calling (1.0 / 1.0 is for reasoning, which is off)
    "nvidia-nemotron-3-nano": {"temperature": 0.6, "top_p": 0.95},
}

_cfg: dict = {"temperature": 0.0}
_seed: int | None = None
_scope = ""


def _no_key() -> str | None:
    return None


# the current run's key (a task's name, say); the drivers set it
key_fn = _no_key


def preset(model: str) -> dict:
    """The recommended settings for ``model`` (a Hugging Face id), by family."""
    m = model.split("/")[-1].lower()
    for fam in sorted(PRESETS, key=len, reverse=True):  # "qwen3.5" before "qwen3"
        if m.startswith(fam):
            return dict(PRESETS[fam])
    raise ValueError(f"no recommended sampling settings for {model}: give --temperature")


def configure(model: str, mode: str = "greedy", seed: int | None = None, scope: str = "",
              temperature: float | None = None, top_p: float | None = None,
              top_k: int | None = None) -> dict:
    """``mode``: "greedy" (temperature 0, the default), "model" (the
    preset of ``model``, single values overridable), or "custom" (``temperature`` and the
    others as given). ``scope`` goes into every seed (e.g. the workload). Returns ``describe()``."""
    global _cfg, _seed, _scope
    if mode == "greedy":
        cfg = {"temperature": 0.0}
    elif mode == "model":
        cfg = preset(model)
    elif mode == "custom":
        if temperature is None:
            raise ValueError("custom sampling needs a temperature")
        cfg = {"temperature": float(temperature)}
    else:
        raise ValueError(f"unknown sampling mode {mode!r}")
    for k, v in (("temperature", temperature), ("top_p", top_p), ("top_k", top_k)):
        if v is not None:
            cfg[k] = v
    if cfg["temperature"] > 0 and seed is None:
        raise ValueError("a sampled run needs --seed (the replicate's number)")
    _cfg, _seed, _scope = cfg, (None if cfg["temperature"] <= 0 else int(seed)), scope
    return describe()


def active() -> bool:
    return _cfg.get("temperature", 0.0) > 0


def describe() -> dict:
    """What a result file records."""
    return {**_cfg, "seed": _seed, "scope": _scope or None,
            "mode": "sampled" if active() else "greedy"}


def run_seed(key: str | None = None) -> int:
    """The seed of the current run (``key``: else ``key_fn()``): 31 bits of a hash."""
    k = key if key is not None else key_fn()
    scope = getattr(_tl, "scope", None)
    h = hashlib.sha256(f"{_seed}|{_scope if scope is None else scope}|{k}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def params(schema: object = None) -> dict:
    """The sampling parameters of a main-line request (SGLang's names); {} when greedy or when
    the request has a schema (callers keep their temperature 0 then)."""
    if not active() or schema is not None:
        return {}
    return {**_cfg, "sampling_seed": run_seed()}


def reset() -> None:
    """Back to greedy (tests)."""
    global _cfg, _seed, _scope, key_fn
    _cfg, _seed, _scope, key_fn = {"temperature": 0.0}, None, "", _no_key
