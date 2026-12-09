"""Escrow: a serving-layer reference monitor that authorizes an LLM agent's tool calls on clean
model state.

The parts, with the paper's sections:

- ``abi``, ``adapter``: the typed input ports and the model-side adaptation layer (§4.1).
- ``controller``, ``policy``, ``decoder``: complete mediation, rules R1-R4 (§4.2); the clean
  state tree and counterfactual endorsement (§4.3, §4.4).
- ``engine``: the two-group engine interface and the back ends on SGLang, vLLM and llama.cpp
  (§5.1, §5.2, §6.2); ``backends`` puts a monitor on one of them.
- ``audit``, ``audit_replay``, ``replay``: the hash-chained audit log and its replay (§5.3).
- ``check`` (and spec/ at the repository's top): model checking (§4.5).
- ``app``: the session API (``Monitor``); ``mcp_bridge``: MCP tool servers as rows of the
  policy table (§6.1).
- ``demo``: the walk-through of §4.4 on a real model and engine.
"""

__version__ = "0.1.0"
