"""Record types shared across retrieval, generation and evaluation."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_SECTION_LABEL = re.compile(
    r"^(background|methods?|objectives?|purpose|results?|conclusions?|findings?)\s*[:.]\s*",
    re.IGNORECASE,
)


class CorpusError(RuntimeError):
    """Raised when a corpus or index is asked for something it cannot provide."""


class Document(BaseModel):
    """One publication in the corpus."""

    pmid: str
    title: str
    journal: str = ""
    year: int | None = None
    mesh: list[str] = Field(default_factory=list)
    abstract: str = ""

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"

    @property
    def citation(self) -> str:
        year = self.year or "n.d."
        return f"{self.title}. {self.journal} ({year}). PMID {self.pmid}"


class Passage(BaseModel):
    """A retrievable unit of text, with enough provenance to cite it."""

    passage_id: str
    pmid: str
    title: str
    text: str
    mesh: list[str] = Field(default_factory=list)
    section: str = ""
    position: int = 0

    def indexed(self, include_mesh: bool = True) -> str:
        """What retrievers index: body plus the title and topic terms that give it context.

        Kept separate from ``text`` on purpose. Title and MeSH terms make a passage findable
        by topic, but they are not something the paper stated, so they must never end up
        quoted back as part of an answer.
        """
        topics = f" {' '.join(self.mesh)}" if include_mesh and self.mesh else ""
        return f"{self.title}{topics} {self.text}"

    @property
    def citation(self) -> str:
        return f"PMID {self.pmid}"

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


class Hit(BaseModel):
    """One retrieved passage with the score that put it there."""

    passage: Passage
    score: float
    retriever: str = ""

    @property
    def pmid(self) -> str:
        return self.passage.pmid


def sentences(text: str) -> list[str]:
    """Split text into sentences, collapsing whitespace first."""
    flat = " ".join(text.split())
    return [s.strip() for s in _SENTENCE_END.split(flat) if s.strip()]


def section_of(sentence: str) -> str:
    """The IMRaD-style label a sentence carries, if any ('results', 'methods', ...)."""
    match = _SECTION_LABEL.match(sentence)
    return match.group(1).lower().rstrip("s") if match else ""


def strip_section_label(sentence: str) -> str:
    return _SECTION_LABEL.sub("", sentence).strip()
