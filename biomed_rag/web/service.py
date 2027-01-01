"""What the demo UI shows: one question run through the pipeline before and after the change.

"Before" is the hybrid retriever with the three index decisions turned off, the same
configuration as the "none of the three" row of the ablation. "After" is the full pipeline.
Both use the same answerer, corpus and k, so any difference on screen comes from the index.
"""

from __future__ import annotations

from functools import cached_property

from pydantic import BaseModel

from ..assistant import (
    build_answerer,
    build_retrievers,
    open_store,
    retrievers_over_store,
    with_reranker,
)
from ..benchmark import Ablation, run_ablation
from ..chunking import chunk_corpus
from ..config import Settings
from ..corpus import sample_documents
from ..evalset import EvalQuestion, eval_questions
from ..evaluation import (
    evaluate_retriever,
    ndcg_at_k,
    ranked_pmids,
    recall_at_k,
    score_answer,
)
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


class Answer(BaseModel):
    """One answer from the full pipeline, without the side-by-side comparison."""

    question: str
    k: int
    labelled: bool
    kind: str | None = None
    relevant: list[str] = []
    answer: SideView


class DemoService:
    """Builds both pipelines once at start-up, then answers requests from memory."""

    def __init__(
        self,
        settings: Settings | None = None,
        documents: list[Document] | None = None,
        reranker=None,  # noqa: ANN001 - any object with score(query, passages)
    ):
        self.after_settings = settings or Settings()
        self.before_settings = self.after_settings.model_copy(update=BEFORE_OVERRIDES)
        # A persisted store holds its own passages, so no document list is needed.
        self.on_store = documents is None and self.after_settings.corpus == "chroma"
        self.documents = (
            [] if self.on_store else (documents if documents is not None else sample_documents())
        )
        # The labelled set describes the bundled corpus. On a real corpus those labels
        # match nothing, so relevance is simply not scored rather than scored wrongly.
        self.questions: dict[str, EvalQuestion] = (
            {} if self.on_store else {q.question.strip().lower(): q for q in eval_questions()}
        )
        # The measurement panels always score the labelled set, whatever the chat answers
        # from, so the labelled questions stay available even when self.questions is empty.
        self._labelled = list(eval_questions())
        self._store = open_store(self.after_settings) if self.on_store else None
        self._before = self._pipeline(self.before_settings)
        # Reranking is part of "after" only: the baseline stays the plain first stage.
        first_stage = self._pipeline(self.after_settings)
        self._after = with_reranker(first_stage, self.after_settings, reranker)
        self.reranked = self._after is not first_stage
        self.answerer = build_answerer(self.after_settings)

    def _pipeline(self, settings: Settings):  # noqa: ANN202 - a retriever object
        if self._store is not None:
            return retrievers_over_store(self._store, settings)[settings.retriever]
        passages = chunk_corpus(self.documents, settings.chunk_window, settings.chunk_stride)
        return build_retrievers(passages, settings)[settings.retriever]

    @property
    def mode(self) -> dict[str, str]:
        s = self.after_settings
        local = s.answerer == "extractive" and s.embeddings == "lsa"
        if local and self.reranked:
            label = "Local reranker, no API key"
        elif local:
            label = "Offline mode, no API key"
        else:
            label = "Connected to a model provider"
        return {
            "answerer": s.answerer,
            "embeddings": s.embeddings,
            "retriever": s.retriever,
            "reranker": s.reranker if self.reranked else "none",
            "label": label,
        }

    @cached_property
    def measurement_documents(self) -> list[Document]:
        """What the measurement panels score against.

        The labelled questions name papers in the bundled corpus, so the ablation and the
        headline always measure that corpus, even while the chat answers from an ingested
        store. Measuring the store instead would score real papers against an answer key
        written for different ones and report a near-zero recall.
        """
        return self.documents or sample_documents()

    @cached_property
    def ablation(self) -> Ablation:
        return run_ablation(
            self.after_settings.retriever,
            settings=self.after_settings,
            documents=self.measurement_documents,
        )

    @cached_property
    def _measured_retriever(self):  # noqa: ANN202 - a retriever object
        """The configured pipeline, built over whatever the measurement scores."""
        if not self.on_store:
            return self._after
        passages = chunk_corpus(
            self.measurement_documents,
            self.after_settings.chunk_window,
            self.after_settings.chunk_stride,
        )
        first = build_retrievers(passages, self.after_settings)[self.after_settings.retriever]
        return with_reranker(first, self.after_settings, None)

    @cached_property
    def after_score(self):  # noqa: ANN201 - a RetrievalScore
        return evaluate_retriever(
            self._measured_retriever,
            self._labelled,
            self.ablation.k,
            self.after_settings.max_per_document,
        )

    def overview(self) -> dict:
        rows = {r.variant: r for r in self.ablation.rows}
        full = rows["full"]
        before = rows["none of the three"]
        after = self.after_score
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
        if self.reranked:
            changes.append(
                {
                    "title": "Rerank the top candidates with a cross-encoder",
                    "detail": "A model reads the question and each candidate together and reorders them.",
                    "recall_gain": round(after.recall - full.recall, 3),
                    "multi_gain": round(after.by_kind.get("multi", 0.0) - full.multi_recall, 3),
                }
            )
        after_row = {
            "recall": after.recall,
            "ndcg": after.ndcg,
            "mrr": after.mrr,
            "multi_recall": after.by_kind.get("multi", 0.0),
        }
        return {
            "problem": PROBLEM_STATEMENT,
            "corpus": self._corpus_panel(),
            # Curated for the bundled corpus. An ingested store holds papers they do not
            # touch, so offering them would invite a click that retrieves nothing useful.
            "examples": [] if self.on_store else EXAMPLE_QUESTIONS,
            "changes": changes,
            "headline": {
                "k": self.ablation.k,
                # How many questions the measurement scored. Separate from the corpus
                # panel's count: the chat may answer from a store with no labels at all,
                # while the measurement still scores the full labelled set.
                "questions": len(self._labelled),
                "before": before.model_dump(),
                "after": after_row,
            },
            "ablation": [r.model_dump() for r in self.ablation.rows],
            "mode": self.mode,
        }

    def _corpus_panel(self) -> dict:
        """Say what the answers are drawn from, and never claim the wrong one.

        The bundled note states that every finding is invented. Showing that over real
        PubMed records would be worse than showing nothing, so a store reports itself.
        """
        if self.on_store:
            return {
                "documents": len({p.pmid for p in self._store.passages}),
                "passages": len(self._store),
                "questions": 0,
                "note": (
                    "Real records fetched from PubMed with biomed-rag ingest. Relevance is "
                    "not scored here: the labelled questions name papers in the bundled "
                    "corpus, so the measurement below describes that corpus, not this one."
                ),
            }
        return {
            "documents": len(self.documents),
            "questions": len(self.questions),
            "note": (
                "The corpus is written for this demo: PMIDs are in a range PubMed does not "
                "issue and every finding is invented."
            ),
        }

    @property
    def _after_description(self) -> str:
        return "Topic terms indexed, plurals normalised, passages capped per paper" + (
            ", top candidates reranked" if self.reranked else ""
        )

    def _resolve(self, question: str, k: int):  # noqa: ANN202
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")
        if not 1 <= k <= 10:
            raise ValueError("k must be between 1 and 10.")
        labelled = self.questions.get(question.lower())
        return question, labelled, (labelled.relevant if labelled else [])

    def ask(self, question: str, k: int = 5) -> Answer:
        """Answer with the full pipeline only. This is what the demo UI calls."""
        question, labelled, relevant = self._resolve(question, k)
        return Answer(
            question=question,
            k=k,
            labelled=labelled is not None,
            kind=labelled.kind if labelled else None,
            relevant=relevant,
            answer=self._side(
                "Answer",
                self._after_description,
                self._after,
                self.after_settings,
                question,
                k,
                relevant,
            ),
        )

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
                self._after_description,
                self._after,
                self.after_settings,
                question,
                k,
                relevant,
            ),
        )
