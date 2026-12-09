"""Engines: anything with append / logits / length / tokens / checkpoint / restore / release /
state_hash. ``mock`` for the tests, ``hf`` for the models on Hugging Face transformers (batch 1,
in this process); the serving engines come behind the same calls.

An engine that decodes whole requests on its own (``streaming``: ``sgl``, ``vllm_engine``,
``plain``) has no ``logits`` on the controller's side; it has ``generate`` (the model writes,
the tokens come back one by one), ``set_gate`` / ``gate_from`` / ``stopped`` (a request is left
at a safe point when an event waits) and ``can_cut`` (a call block may be cut back). The rest is
optional, and the controller looks for each with ``hasattr`` and goes on without it: ``pin``
and ``feed`` (a fork point at the last trusted token; a context fed without decoding),
``share_cache_with``, ``logprobs``, ``close``.

The back ends (the paper's engine interface). The base back end, ``plain``, uses only the
required calls of a stock engine's request interface: the prompt and the output as token ids,
tokens a request may not write, output held to a JSON schema, and an endpoint only the
controller reaches (``SGLangPlain``, ``VLLMPlain``, ``LlamaCppPlain``). It has no plugin, so
no ``feed``, and a check's fresh context is computed as far as the engine's own prefix cache
does not hold it. The state back ends add the state calls: ``sgl`` is SGLang with escrow's
plugin (``sgl_patch``, with the gate ``sgl_gate``), ``vllm_engine`` is vLLM with escrow's plugin
(``vllm_patch``), and on llama.cpp ``plain.PinnedPlainEngine`` pins s_fork with the server's
slot save and restore.

The plugins implement five engine hooks, named in their comments:
  H1 / H2  read the logits and write the next token (gated decoding: R2 and the safe-point gate);
  H3       insert tokens into a running request (one extend of the live session);
  H4       cut the request's context back and continue from there;
  H5       copy a session's recurrent-state slot out and back (CHECKPOINT and RESTORE).
"""
