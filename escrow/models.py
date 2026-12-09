"""Model checkpoints: the pinned revisions (``models.lock.json``) and the tokenizer.

Every engine loads a model at the revision pinned here, so the controller's tokenizer, the
engine's weights and an audit replay all see the same checkpoint. A model that is not listed
loads at its default revision.
"""

import json
from pathlib import Path

LOCK = Path(__file__).resolve().with_name("models.lock.json")


def pinned(model_id: str) -> str | None:
    """The pinned revision of a Hugging Face model id, or None."""
    try:
        return json.loads(LOCK.read_text()).get(model_id)
    except OSError:
        return None


def tokenizer(model: str):
    """The model's Hugging Face tokenizer at its pinned revision."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, revision=pinned(model))
