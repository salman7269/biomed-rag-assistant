"""What the demo UI shows: one question run through the pipeline before and after the change.

"Before" is the hybrid retriever with the three index decisions turned off, the same
configuration as the "none of the three" row of the ablation. "After" is the full pipeline.
Both use the same answerer, corpus and k, so any difference on screen comes from the index.
"""

from __future__ import annotations

from functools import cached_property

from pydantic import BaseModel

from ..assistant import build_answerer, build_retrievers
from ..benchmark import Ablation, run_ablation
from ..chunking import chunk_corpus
from ..config import Settings
from ..corpus import sample_documents
from ..evalset import EvalQuestion, eval_questions
from ..evaluation import ndcg_at_k, ranked_pmids, recall_at_k, score_answer
from ..records import Document

PROBLEM_STATEMENT = (
    "Research and clinical teams ask questions in their own words. A plain keyword search "
    "misses papers that describe the same finding in different terms, and one long paper "
    "can fill every result slot. This assistant retrieves the right evidence, answers with "
    "a citation on every sentence, and measures its own accuracy on a labelled question set."
)

#: Overrides that turn the full pipeline into the "before" baseline.
BEFORE_OVERRIDES = {"index_mesh": False, "use_stemming": False, "max_per_document": 99}

#: Questions picked to show the difference, plus one where both versions already succeed.
EXAMPLE_QUESTIONS = [
    "Does clearing plaques from the brain actually help people think better?",
    "Which biomarkers predict who will benefit from cancer immunotherapy?",
    "What can hospitals do about antibiotic resistance?",
    "How is pharmacogenomic testing actually used in practice?",
    "Does HLA-B*57:01 screening prevent abacavir hypersensitivity?",
]

CHANGES = [
    {
        "title": "Index the topic terms, not just the text",
        "detail": "MeSH topic terms bridge the words people ask with and the words papers use.",
        "variant": "no MeSH terms",
    },
    {
        "title": "Treat singular and plural as one word",
        "detail": "A query for plaque now matches an abstract about plaques.",
        "variant": "no stemming",
    },
    {
        "title": "Cap passages per paper",
        "detail": "One paper can no longer take every slot, so other relevant papers surface.",
        "variant": "no diversification",
    },
]


class PassageView(BaseModel):
    pmid: str
    title: str
    section: str
    text: str
    score: float
    relevant: bool | None = None


class SideView(BaseModel):
    label: str
    description: str
    answer: str
    sources: list[str]
    passages: list[PassageView]
    groundedness: float
    citation_rate: float
    recall: float | None = None
    ndcg: float | None = None


class Comparison(BaseModel):
    question: str
    k: int
    labelled: bool
    kind: str | None = None
    relevant: list[str] = []
    before: SideView
    after: SideView


class DemoService:
    """Builds both pipelines once at start-up, then answers requests from memory."""

    def __init__(self, settings: Settings | None = None, documents: list[Document] | None = None):
        self.after_settings = settings or Settings()
        self.before_settings = self.after_settings.model_copy(update=BEFORE_OVERRIDES)
        self.documents = documents if documents is not None else sample_documents()
        self.questions: dict[str, EvalQuestion] = {
            q.question.strip().lower(): q for q in eval_questions()
        }
        self._before = self._pipeline(self.before_settings)
        self._after = self._pipeline(self.after_settings)
        self.answerer = build_answerer(self.after_settings)

    def _pipeline(self, settings: Settings):  # noqa: ANN202 - a retriever object
        passages = chunk_corpus(self.documents, settings.chunk_window, settings.chunk_stride)
        return build_retrievers(passages, settings)[settings.retriever]

    @property
    def mode(self) -> dict[str, str]:
        s = self.after_settings
        offline = s.answerer == "extractive" and s.embeddings == "lsa"
        return {
            "answerer": s.answerer,
            "embeddings": s.embeddings,
            "retriever": s.retriever,
            "label": "Offline mode, no API key" if offline else "Connected to a model provider",
        }

    @cached_property
    def ablation(self) -> Ablation:
        return run_ablation(
            self.after_settings.retriever, settings=self.after_settings, documents=self.documents
        )

    def overview(self) -> dict:
        rows = {r.variant: r for r in self.ablation.rows}
        full = rows["full"]
        before = rows["none of the three"]
        changes = []
        for change in CHANGES:
            off = rows[change["variant"]]
            changes.append(
                {
                    "title": change["title"],
                    "detail": change["detail"],
                    "recall_gain": round(full.recall - off.recall, 3),
                    "multi_gain": round(full.multi_recall - off.multi_recall, 3),
                }
            )
        return {
            "problem": PROBLEM_STATEMENT,
            "corpus": {
                "documents": len(self.documents),
                "questions": len(self.questions),
                "note": (
                    "The corpus is written for this demo: PMIDs are in a range PubMed does not "
                    "issue and every finding is invented."
                ),
            },
            "examples": EXAMPLE_QUESTIONS,
            "changes": changes,
            "headline": {
                "k": self.ablation.k,
                "before": before.model_dump(),
                "after": full.model_dump(),
            },
            "ablation": [r.model_dump() for r in self.ablation.rows],
            "mode": self.mode,
        }

    def _side(self, label, description, retriever, settings, question, k, relevant):  # noqa: ANN001
        hits = retriever.search(question, k, settings.max_per_document)
        answer = self.answerer.answer(question, hits)
        score = score_answer(answer, settings.groundedness_threshold)
        ranked = ranked_pmids(hits)
        rel = set(relevant)
        return SideView(
            label=label,
            description=description,
            answer=answer.text,
            sources=answer.sources,
            passages=[
                PassageView(
                    pmid=h.pmid,
                    title=h.passage.title,
                    section=h.passage.section,
                    text=h.passage.text,
                    score=round(h.score, 4),
                    relevant=(h.pmid in rel) if rel else None,
                )
                for h in hits
            ],
            groundedness=score.groundedness,
            citation_rate=score.citation_rate,
            recall=round(recall_at_k(ranked, rel, k), 3) if rel else None,
            ndcg=round(ndcg_at_k(ranked, rel, k), 3) if rel else None,
        )

    def compare(self, question: str, k: int = 5) -> Comparison:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")
        if not 1 <= k <= 10:
            raise ValueError("k must be between 1 and 10.")
        labelled = self.questions.get(question.lower())
        relevant = labelled.relevant if labelled else []
        return Comparison(
            question=question,
            k=k,
            labelled=labelled is not None,
            kind=labelled.kind if labelled else None,
            relevant=relevant,
            before=self._side(
                "Before",
                "Plain keyword-and-embedding search over raw text",
                self._before,
                self.before_settings,
                question,
                k,
                relevant,
            ),
            after=self._side(
                "After",
                "Topic terms indexed, plurals normalised, passages capped per paper",
                self._after,
                self.after_settings,
                question,
                k,
                relevant,
            ),
        )
