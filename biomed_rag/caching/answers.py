"""Cache for generated answers.

The key is the part that matters. An answer depends on the question, on the passages
that were retrieved, on the model that wrote it and on the prompt it was written from.
Key on the question alone and the system serves yesterday's answer over today's index,
confidently, with nothing to show it is stale. Every input is therefore in the key, and
the retrieved passage ids stand in for the state of the index: if ingestion changed what
comes back, the key changes with it.
"""

from __future__ import annotations

import hashlib

from .store import DiskCache

#: Bumped by hand when the answer format changes, so old entries cannot be served
#: against new rendering code.
ANSWER_FORMAT_VERSION = "1"


class AnswerCache:
    """Answers, keyed by everything that can change them."""

    def __init__(self, root: str, tenant: str = "shared", ttl_seconds: int = 86_400) -> None:
        self.cache = DiskCache(root=root, namespace=f"answers/{tenant}", ttl_seconds=ttl_seconds)

    @staticmethod
    def key(question: str, passage_ids: list[str], model: str, prompt_version: str = "") -> str:
        material = "\u0000".join(
            [
                ANSWER_FORMAT_VERSION,
                question.strip().lower(),
                # Order matters: a different ranking is a different answer.
                "|".join(passage_ids),
                model,
                prompt_version,
            ]
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def get(self, question: str, passage_ids: list[str], model: str, prompt_version: str = ""):  # noqa: ANN201
        return self.cache.get(self.key(question, passage_ids, model, prompt_version))

    def set(  # noqa: PLR0913 - every argument is part of the key
        self,
        question: str,
        passage_ids: list[str],
        model: str,
        value: dict,
        prompt_version: str = "",
    ) -> None:
        self.cache.set(self.key(question, passage_ids, model, prompt_version), value)

    @property
    def stats(self):  # noqa: ANN201
        return self.cache.stats
