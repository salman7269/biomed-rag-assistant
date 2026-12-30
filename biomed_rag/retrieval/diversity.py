"""Keep one document from crowding out the rest of the result list.

Passage-level ranking has a failure mode that only shows up on questions needing more than
one paper: the best-matching document supplies several adjacent, overlapping passages, they
take every slot, and the other relevant papers never reach the reader even though they
ranked respectably. Capping passages per document fixes it, at the cost of some passages
that scored higher in isolation.
"""

from __future__ import annotations

from ..records import Hit


def diversify(hits: list[Hit], k: int, max_per_document: int = 2) -> list[Hit]:
    """Take the top ``k`` hits, allowing at most ``max_per_document`` from any one paper.

    Order is otherwise preserved. If capping leaves fewer than ``k`` hits, the best of the
    held-back passages are appended, so diversification never returns less than it was given.
    """
    if max_per_document < 1:
        raise ValueError("max_per_document must be at least 1.")

    kept: list[Hit] = []
    overflow: list[Hit] = []
    seen: dict[str, int] = {}

    for hit in hits:
        count = seen.get(hit.pmid, 0)
        if count < max_per_document:
            kept.append(hit)
            seen[hit.pmid] = count + 1
        else:
            overflow.append(hit)
        if len(kept) >= k:
            return kept[:k]

    return (kept + overflow)[:k]
