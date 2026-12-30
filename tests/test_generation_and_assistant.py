"""Answer composition, grounding checks and the assembled assistant."""

import pytest

from biomed_rag.assistant import Assistant, build_answerer
from biomed_rag.config import Settings
from biomed_rag.evaluation import score_answer
from biomed_rag.generation import Answer, ExtractiveAnswerer, format_context
from biomed_rag.records import Hit, Passage


def make_hit(pmid: str, text: str, section: str = "result") -> Hit:
    return Hit(
        passage=Passage(
            passage_id=f"{pmid}:0", pmid=pmid, title="A title", text=text, section=section
        ),
        score=1.0,
    )


def test_extractive_answer_cites_every_sentence():
    hits = [
        make_hit("95000241", "Participants regained 64 percent of lost weight within one year.")
    ]
    answer = ExtractiveAnswerer().answer("Do people regain weight?", hits)
    assert "[PMID 95000241]" in answer.text
    assert answer.sources == ["95000241"]


def test_extractive_answer_is_grounded_by_construction():
    hits = [make_hit("1", "Time in range rose from 52 percent to 68 percent with monitoring.")]
    answer = ExtractiveAnswerer().answer("Did time in range rise?", hits)
    score = score_answer(answer)
    assert score.groundedness == 1.0
    assert score.citation_rate == 1.0
    assert score.ungrounded_sentences == []


def test_extractive_answer_prefers_findings_over_methods():
    hits = [
        make_hit("1", "We randomised 610 participants with moderate disease.", section="method"),
        make_hit(
            "1", "Plaque removal did not slow decline in moderate disease.", section="conclusion"
        ),
    ]
    answer = ExtractiveAnswerer(max_sentences=1).answer("Does plaque removal slow decline?", hits)
    assert "did not slow decline" in answer.text
    assert "randomised" not in answer.text


def test_extractive_answer_limits_how_much_one_paper_contributes():
    hits = [
        make_hit(
            "1",
            "Resistance rose sharply. Resistance was driven by clonal spread. Resistance mattered.",
        ),
        make_hit("2", "Stewardship rounds reduced resistance by a quarter."),
    ]
    answer = ExtractiveAnswerer(max_sentences=4, max_per_source=2).answer("resistance", hits)
    assert answer.text.count("[PMID 1]") <= 2


def test_extractive_answer_declines_when_nothing_matches():
    hits = [make_hit("1", "Wastewater viral load preceded admissions by six days.")]
    answer = ExtractiveAnswerer().answer("What is the capital of France?", hits)
    assert "do not address" in answer.text
    assert "[PMID" not in answer.text


def test_answer_with_no_hits_says_so():
    answer = ExtractiveAnswerer().answer("anything", [])
    assert "No passage" in answer.text
    assert answer.sources == []


def test_score_answer_flags_an_unsupported_sentence():
    hits = [make_hit("1", "Time in range rose from 52 percent to 68 percent.")]
    invented = Answer(
        question="q",
        text="Time in range rose from 52 percent to 68 percent [PMID 1]. Mortality fell by half.",
        hits=hits,
    )
    score = score_answer(invented)
    assert score.sentences == 2
    assert score.grounded == 1
    assert score.citation_rate == 0.5
    assert "Mortality fell by half." in score.ungrounded_sentences


def test_format_context_numbers_passages_for_the_prompt():
    context = format_context([make_hit("1", "alpha"), make_hit("2", "beta")])
    assert context.startswith("[1] PMID 1")
    assert "[2] PMID 2" in context


def test_build_answerer_selects_the_configured_backend():
    from biomed_rag.generation import LLMAnswerer

    assert isinstance(build_answerer(Settings(answerer="extractive")), ExtractiveAnswerer)
    assert isinstance(build_answerer(Settings(answerer="openai")), LLMAnswerer)
    assert build_answerer(Settings(answerer="anthropic")).provider == "anthropic"


def test_azure_answerer_requires_a_base_url():
    with pytest.raises(ValueError, match="AZURE_BASE_URL"):
        build_answerer(Settings(answerer="azure"))


def test_assistant_answers_end_to_end(assistant):
    result = assistant.ask("Does HLA-B*57:01 screening prevent abacavir hypersensitivity?")
    assert "95000213" in result.answer.sources
    assert result.score.groundedness == 1.0
    assert result.answer.hits


def test_assistant_distinguishes_two_papers_on_the_same_topic(assistant):
    moderate = assistant.ask("Does removing amyloid plaques help in moderate Alzheimer disease?")
    assert moderate.answer.sources[0] == "95000225"


def test_assistant_rejects_an_empty_question(assistant):
    with pytest.raises(ValueError):
        assistant.ask("   ")


def test_assistant_honours_the_configured_retriever():
    for name in ("bm25", "dense", "hybrid"):
        assistant = Assistant(Settings(retriever=name))
        assert assistant.retriever is assistant.retrievers[name]


def test_assistant_refuses_an_empty_corpus():
    from biomed_rag.records import CorpusError

    with pytest.raises(CorpusError):
        Assistant(Settings(), documents=[])
