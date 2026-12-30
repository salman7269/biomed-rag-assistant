"""Tokenisation and passage construction."""

import pytest

from biomed_rag.chunking import chunk_corpus, chunk_document
from biomed_rag.records import Document, section_of, sentences
from biomed_rag.text import Analyzer, stem, tokenise


@pytest.mark.parametrize(
    ("plural", "singular"),
    [
        ("plaques", "plaque"),
        ("scores", "score"),
        ("isolates", "isolate"),
        ("doses", "dose"),
        ("studies", "study"),
        ("classes", "class"),
        ("genes", "gene"),
        ("diseases", "disease"),
    ],
)
def test_plural_and_singular_share_a_stem(plural, singular):
    # An earlier stemmer sent "plaques" to "plaqu" and left "plaque" alone, so a query
    # using the plural could never match an abstract using the singular.
    assert stem(plural) == stem(singular)


@pytest.mark.parametrize("word", ["reduced", "reducing", "reduces", "reduce"])
def test_verb_inflections_share_a_stem(word):
    assert stem(word) == stem("reduce")


@pytest.mark.parametrize("word", ["class", "analysis", "virus", "bias"])
def test_singular_words_ending_in_s_are_left_alone(word):
    assert stem(word) == word


def test_tokenise_drops_stopwords_and_short_tokens():
    tokens = tokenise("The study of a new gene in the cohort")
    assert "the" not in tokens and "of" not in tokens
    assert stem("gene") in tokens


def test_analyzer_variants_are_named_and_change_output():
    assert Analyzer().name == "default"
    assert Analyzer(apply_stem=False).name == "no-stemming"
    assert Analyzer(apply_stem=False)("plaques") == ["plaques"]
    assert Analyzer()("plaques") == [stem("plaque")]


def test_sentences_and_section_labels():
    assert len(sentences("One thing. Two things. Three.")) == 3
    assert section_of("Results: it worked.") == "result"
    assert section_of("Conclusions: it worked.") == "conclusion"
    assert section_of("It simply worked.") == ""


def make_document(abstract: str) -> Document:
    return Document(pmid="95000001", title="A title", mesh=["topic"], abstract=abstract)


def test_chunking_produces_overlapping_windows():
    doc = make_document("Background: one. Methods: two. Results: three. Conclusions: four.")
    chunks = chunk_document(doc, window=2, stride=1)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert all(c.pmid == "95000001" for c in chunks)
    # Consecutive windows overlap, so a finding is never cut off from its context.
    assert "two" in chunks[0].text and "two" in chunks[1].text


def test_chunking_keeps_section_and_topic_terms():
    doc = make_document("Background: one. Results: pressure fell by 9 mmHg.")
    chunks = chunk_document(doc, window=1, stride=1)
    assert chunks[1].section == "result"
    assert chunks[1].mesh == ["topic"]
    # Section labels are stripped from the quotable text but kept as metadata.
    assert chunks[1].text.startswith("pressure fell")


def test_indexed_text_includes_topics_but_quotable_text_does_not():
    doc = make_document("Results: pressure fell.")
    passage = chunk_document(doc, window=1)[0]
    assert "topic" in passage.indexed(include_mesh=True)
    assert "topic" not in passage.indexed(include_mesh=False)
    assert "topic" not in passage.text


def test_chunking_rejects_impossible_windows():
    doc = make_document("Results: one.")
    with pytest.raises(ValueError):
        chunk_document(doc, window=0)


def test_chunking_handles_an_empty_abstract():
    assert chunk_document(make_document("")) == []


def test_every_document_yields_at_least_one_passage(documents):
    chunks = chunk_corpus(documents)
    assert {c.pmid for c in chunks} == {d.pmid for d in documents}
