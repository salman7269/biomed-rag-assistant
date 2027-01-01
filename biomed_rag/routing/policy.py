"""What kind of question this is, and which tier should answer it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..records import Hit

#: Questions that ask the documents to be weighed against each other, rather than read
#: out. These are where a stronger model earns its cost.
SYNTHESIS = re.compile(
    r"\b(compare|versus|vs|trade[- ]?off|contradict|disagree|conflict|"
    r"why|how does|implic|overall|consensus|weigh|evidence for|evidence against)\b",
    re.IGNORECASE,
)

#: Questions answerable by reading one passage back.
LOOKUP = re.compile(
    r"^\s*(what is|what are|who|when|where|define|list|name the|how many|how much)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Route:
    """The decision, and why it was made. The reason is returned to the caller."""

    tier: str
    answerer: str
    reason: str


@dataclass
class RoutingPolicy:
    """Which answerer serves each tier, cheapest first when falling back."""

    tiers: dict[str, str] = field(
        default_factory=lambda: {
            "offline": "extractive",
            "standard": "openai",
            "deep": "openai",
        }
    )
    #: Tried in order when the chosen tier fails. Extractive is last because it always
    #: works: it quotes retrieved sentences and needs no provider at all.
    fallback_order: list[str] = field(default_factory=lambda: ["standard", "offline"])
    #: Above this many retrieved passages, a question is treated as synthesis whatever
    #: its wording, because reconciling many sources is the work a strong model does.
    deep_passage_threshold: int = 6


def classify(question: str, hits: list[Hit], policy: RoutingPolicy | None = None) -> Route:
    """Pick a tier from the question and what retrieval actually returned.

    Retrieval is consulted as well as the wording, because the same sentence can be a
    lookup over one document and a synthesis over nine.
    """
    policy = policy or RoutingPolicy()
    passages = len(hits)
    documents = len({h.pmid for h in hits})

    if SYNTHESIS.search(question):
        return Route("deep", policy.tiers["deep"], "the question asks for sources to be weighed")
    if documents >= policy.deep_passage_threshold:
        return Route(
            "deep",
            policy.tiers["deep"],
            f"the answer spans {documents} documents, which needs reconciling",
        )
    if LOOKUP.match(question) and passages <= 3:
        return Route("standard", policy.tiers["standard"], "a direct lookup over few passages")
    return Route("standard", policy.tiers["standard"], "a standard question")
