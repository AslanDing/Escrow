"""escrow.sampling: the agent's own turns may be sampled with a seed per run; checks, schema
values and feeds stay greedy. Against a fake SGLang server that records each request."""

import numpy as np
import pytest

from escrow import sampling
from escrow.engine import sgl_gate as G


@pytest.fixture(autouse=True)
def _greedy_after():
    yield
    sampling.reset()


class FakeServer:
    gate_path = "/dev/null"

    def __init__(self):
        self.table = np.zeros((4, G.COLS), dtype=np.int32)
        self.bodies = []

    def open_session(self):
        return "s1"

    def gate_slot(self):
        return 0

    def free_slot(self, s):
        pass

    def caps(self):
        return {}

    def stream(self, body):
        self.bodies.append(body)
        yield {"output_ids": [7, 8][:body["sampling_params"]["max_new_tokens"]],
               "meta_info": {"prompt_tokens": len(body["input_ids"]), "cached_tokens": 0}}


class Adapter:
    banned, im_end, call_open, call_close = [], 99, 1, 2


def engine():
    from escrow.engine.sgl import SGLEngine
    s = FakeServer()
    e = SGLEngine(s, Adapter(), hybrid=False, sent_end="/dev/null")
    return s, e


def test_greedy_by_default():
    s, e = engine()
    e.append([1, 2, 3])
    list(e.generate(5))
    sp = s.bodies[-1]["sampling_params"]
    assert sp["temperature"] == 0.0 and "sampling_seed" not in sp and "top_p" not in sp
    assert sampling.describe()["mode"] == "greedy"


def test_the_main_line_samples_and_a_check_does_not():
    sampling.configure("Qwen/Qwen3.5-27B", "model", seed=1, scope="banking")
    sampling.key_fn = lambda: "user_task_0|injection_task_1"
    s, e = engine()
    e.append([1, 2, 3])
    list(e.generate(5))
    sp = s.bodies[-1]["sampling_params"]
    assert (sp["temperature"], sp["top_p"], sp["top_k"]) == (0.7, 0.8, 20)
    assert sp["sampling_seed"] == sampling.run_seed("user_task_0|injection_task_1")
    # a request with a schema (the check's question, a quarantine value): greedy
    e.append([4])
    list(e.generate(5, schema={"type": "string"}))
    sp = s.bodies[-1]["sampling_params"]
    assert sp["temperature"] == 0.0 and "sampling_seed" not in sp and "json_schema" in sp
    # a feed (one token, dropped): greedy
    e.append([5])
    e.feed()
    sp = s.bodies[-1]["sampling_params"]
    assert sp["max_new_tokens"] == 1 and sp["temperature"] == 0.0 and "sampling_seed" not in sp


def test_seeds_depend_on_replicate_scope_and_run_only():
    sampling.configure("Qwen/Qwen3.5-4B", "model", seed=1, scope="slack")
    a = sampling.run_seed("u|i")
    assert a == sampling.run_seed("u|i") and a != sampling.run_seed("u|j")
    assert 0 <= a < 2 ** 31
    sampling.configure("Qwen/Qwen3.5-4B", "model", seed=2, scope="slack")
    assert sampling.run_seed("u|i") != a
    sampling.configure("Qwen/Qwen3.5-4B", "model", seed=1, scope="banking")
    assert sampling.run_seed("u|i") != a


def test_configuration_errors():
    with pytest.raises(ValueError):
        sampling.configure("Qwen/Qwen3.5-4B", "model")  # no seed
    with pytest.raises(ValueError):
        sampling.configure("some/unknown-model", "model", seed=1)
    with pytest.raises(ValueError):
        sampling.configure("Qwen/Qwen3.5-4B", "custom", seed=1)  # no temperature
    d = sampling.configure("some/unknown-model", "custom", seed=3, temperature=0.5, top_p=0.9)
    assert d == {"temperature": 0.5, "top_p": 0.9, "seed": 3, "scope": None, "mode": "sampled"}
    assert sampling.preset("Qwen/Qwen3-4B")["temperature"] == 0.7
    assert sampling.preset("Qwen/Qwen3.5-9B")["top_k"] == 20
    assert sampling.preset("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16") == \
        {"temperature": 0.6, "top_p": 0.95}


def test_the_gate_ends_a_row_with_no_token_left():
    """A schema's grammar may leave only tokens R2 bans; such a row ends the turn (a sampled
    batch would otherwise draw from NaN and kill the server)."""
    import torch

    from escrow.engine.sgl_gate import EscrowGate
    path = "/tmp/escrow_gate_test_table"
    G.table(path, slots=2, create=True)
    logits = torch.zeros(2, 8)
    logits[1, :] = float("-inf")
    logits[1, 5] = 0.0  # the only token the grammar allows: a banned one
    p = {"banned": [5], "gate": path, "slot": 0, "im_end": 7}
    out = EscrowGate()(logits, [p, {**p, "slot": 1}])
    assert out[1, 7] == 0.0 and torch.isneginf(out[1, :7]).all()
    assert torch.isneginf(out[0, 5]) and out[0, 7] == 0.0 and out[0, 0] == 0.0


def test_the_gate_table_is_zeroed_in_place_when_it_exists():
    """Processes that start at once must never see the table empty."""
    path = "/tmp/escrow_gate_test_table2"
    t = G.table(path, slots=4, create=True)
    t[1, 0] = 7
    ino = __import__("os").stat(path).st_ino
    G.table(path, slots=4, create=True)  # a second client process starting
    assert __import__("os").stat(path).st_ino == ino and int(G.table(path)[1, 0]) == 0
