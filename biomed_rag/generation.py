"""Answer composition.

Two answerers share one contract: every sentence that states a finding carries the PMID it
came from, and nothing is said that the retrieved passages do not support.

``ExtractiveAnswerer`` reaches that by construction, because it only ever reuses retrieved
sentences. It is the offline default and the baseline the generative path is measured
against. ``LLMAnswerer`` asks a real model for the same thing and is then checked by
``evaluation.score_answer``, because asking is not the same as getting.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .records import Hit, sentences
from .text import tokenise

SYSTEM_PROMPT = (
    "You answer biomedical questions using only the numbered passages supplied. "
    "Every sentence that states a finding must end with the PMID it came from, written as "
    "[PMID 12345678]. If the passages do not answer the question, say so plainly instead of "
    "filling the gap. Never state a figure that does not appear in a passage. Three to six "
    "sentences, prose, no bullet points."
)


class Answer(BaseModel):
    question: str
    text: str
    hits: list[Hit] = Field(default_factory=list)
    answerer: str = ""

    @property
    def sources(self) -> list[str]:
        seen: list[str] = []
        for hit in self.hits:
            if hit.pmid not in seen:
                seen.append(hit.pmid)
        return seen


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] PMID {h.pmid} - {h.passage.title}\n{h.passage.text}"
        for i, h in enumerate(hits, start=1)
    )


class ExtractiveAnswerer:
    """Builds the answer from retrieved sentences, so it cannot state anything unsupported."""

    name = "extractive"

    #: Findings answer the question; background and method sentences describe the study.
    SECTION_WEIGHTS = {
        "conclusion": 1.35,
        "result": 1.25,
        "finding": 1.25,
        "background": 0.8,
        "method": 0.6,
        "objective": 0.8,
        "purpose": 0.8,
    }

    def __init__(
        self, max_sentences: int = 4, min_overlap: float = 0.12, max_per_source: int = 2
    ) -> None:
        self.max_sentences = max_sentences
        # A sentence sharing almost nothing with the question is padding, not an answer.
        self.min_overlap = min_overlap
        # Keeps a single paper from filling the whole answer to a multi-paper question.
        self.max_per_source = max_per_source

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(
                question=question,
                text="No passage in the index addresses this question.",
                hits=[],
                answerer=self.name,
            )

        wanted = set(tokenise(question))
        scored: list[tuple[float, int, str, str]] = []
        for rank, hit in enumerate(hits):
            # What a paper found is the answer; how it was run is not. Section metadata
            # from chunking is what keeps "We followed 1180 adults" out of the answer.
            section_weight = self.SECTION_WEIGHTS.get(hit.passage.section, 1.0)
            for sentence in sentences(hit.passage.text):
                tokens = set(tokenise(sentence))
                if not tokens:
                    continue
                overlap = len(wanted & tokens) / max(len(wanted), 1)
                if overlap < self.min_overlap:
                    continue
                # Rank breaks ties, so a sentence from a better passage wins.
                scored.append((overlap * section_weight, -rank, sentence, hit.pmid))

        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)

        chosen: list[str] = []
        used: set[str] = set()
        per_source: dict[str, int] = {}
        for _, _, sentence, pmid in scored:
            if sentence in used or per_source.get(pmid, 0) >= self.max_per_source:
                continue
            used.add(sentence)
            per_source[pmid] = per_source.get(pmid, 0) + 1
            chosen.append(f"{sentence.rstrip('.')} [PMID {pmid}].")
            if len(chosen) >= self.max_sentences:
                break

        if not chosen:
            return Answer(
                question=question,
                text=(
                    "The retrieved passages do not address this question closely enough to "
                    "answer it. Rephrasing the question, or widening the index, may help."
                ),
                hits=hits,
                answerer=self.name,
            )
        return Answer(question=question, text=" ".join(chosen), hits=hits, answerer=self.name)


class LLMAnswerer:
    """Asks a real provider for a grounded answer. Needs a key and network access."""

    name = "llm"

    def __init__(self, provider: str, model: str, api_key: str = "", base_url: str = "") -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

    def _complete(self, prompt: str) -> str:
        if self.provider == "anthropic":
            try:
                from anthropic import Anthropic
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    'The anthropic package is required. Install it with: pip install ".[anthropic]"'
                ) from exc
            client = Anthropic(api_key=self.api_key or None)
            message = client.messages.create(
                model=self.model,
                max_tokens=600,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(getattr(b, "text", "") for b in message.content).strip()

        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                'The openai package is required. Install it with: pip install ".[openai]"'
            ) from exc
        kwargs: dict[str, Any] = {"api_key": self.api_key or None}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        client = OpenAI(**kwargs)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(
                question=question,
                text="No passage in the index addresses this question.",
                hits=[],
                answerer=self.name,
            )
        prompt = f"Passages:\n\n{format_context(hits)}\n\nQuestion: {question}"
        return Answer(question=question, text=self._complete(prompt), hits=hits, answerer=self.name)
