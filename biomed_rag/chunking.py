"""Turn documents into retrievable passages.

Abstracts are short, so passages are sentence windows rather than fixed token spans. Each
window carries its document title, because a sentence like "Recurrence occurred in 71
percent of ctDNA-positive patients" is close to meaningless once separated from the paper
it came from, and the title is what makes it retrievable by topic.
"""

from __future__ import annotations

from .records import Document, Passage, section_of, sentences, strip_section_label


def chunk_document(document: Document, window: int = 2, stride: int = 1) -> list[Passage]:
    """Sentence windows over one abstract, with the title kept as context.

    ``window`` sentences per passage, advancing ``stride`` sentences at a time, so
    consecutive passages overlap and a finding is never split away from its context.
    """
    if window < 1 or stride < 1:
        raise ValueError("window and stride must both be at least 1.")

    raw = sentences(document.abstract)
    if not raw:
        return []

    passages: list[Passage] = []
    position = 0
    for start in range(0, len(raw), stride):
        chunk = raw[start : start + window]
        if not chunk:
            break
        # A trailing window shorter than the stride repeats text already covered.
        if start > 0 and len(chunk) < window and start + len(chunk) <= start + stride:
            if passages and chunk[-1] in passages[-1].text:
                break
        body = " ".join(strip_section_label(s) for s in chunk)
        passages.append(
            Passage(
                passage_id=f"{document.pmid}:{position}",
                pmid=document.pmid,
                title=document.title,
                text=body,
                mesh=list(document.mesh),
                section=section_of(chunk[0]),
                position=position,
            )
        )
        position += 1
        if start + window >= len(raw):
            break
    return passages


def chunk_corpus(documents: list[Document], window: int = 2, stride: int = 1) -> list[Passage]:
    out: list[Passage] = []
    for document in documents:
        out.extend(chunk_document(document, window, stride))
    return out
