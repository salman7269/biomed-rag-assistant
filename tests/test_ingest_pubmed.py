"""Parsing and fetching real PubMed records.

The network is never touched here: every response is a recorded one, shaped like what
E-utilities actually returns, including the cases that break naive parsers.
"""

import urllib.error

import pytest

from biomed_rag.ingest import PubMedClient, PubMedError, parse_articles

EFETCH = b"""<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">38112233</PMID>
      <Article>
        <Journal>
          <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
          <Title>Journal of Clinical Oncology</Title>
        </Journal>
        <ArticleTitle>Tumour mutational burden and response to <i>anti-PD-1</i> therapy</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Response varies between patients.</AbstractText>
          <AbstractText Label="RESULTS">Objective response was 48 percent.</AbstractText>
        </Abstract>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName UI="D008545">Melanoma</DescriptorName></MeshHeading>
        <MeshHeading><DescriptorName UI="D007167">Immunotherapy</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">38112234</PMID>
      <Article>
        <Journal>
          <JournalIssue><PubDate><MedlineDate>2023 Nov-Dec</MedlineDate></PubDate></JournalIssue>
          <Title>Sample Reports</Title>
        </Journal>
        <ArticleTitle>An unstructured abstract</ArticleTitle>
        <Abstract><AbstractText>One paragraph, no labels.</AbstractText></Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">38112235</PMID>
      <Article>
        <Journal><Title>Sample Letters</Title></Journal>
        <ArticleTitle>A letter with no abstract</ArticleTitle>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

ESEARCH = b"""<?xml version="1.0" ?>
<eSearchResult><Count>2</Count><RetMax>2</RetMax>
<IdList><Id>38112233</Id><Id>38112234</Id></IdList>
</eSearchResult>
"""


def test_parses_a_structured_abstract_with_its_labels():
    documents = parse_articles(EFETCH)
    first = next(d for d in documents if d.pmid == "38112233")
    assert first.abstract.startswith("Background: Response varies")
    assert "Results: Objective response was 48 percent." in first.abstract
    assert first.journal == "Journal of Clinical Oncology"
    assert first.year == 2024
    assert first.mesh == ["Melanoma", "Immunotherapy"]


def test_markup_inside_a_title_is_kept_as_text():
    """Titles carry italics and sub/superscripts; dropping their text loses words."""
    first = next(d for d in parse_articles(EFETCH) if d.pmid == "38112233")
    assert first.title == "Tumour mutational burden and response to anti-PD-1 therapy"


def test_a_medline_date_still_yields_a_year():
    second = next(d for d in parse_articles(EFETCH) if d.pmid == "38112234")
    assert second.year == 2023
    assert second.abstract == "One paragraph, no labels."


def test_records_without_an_abstract_are_dropped():
    """A title alone cannot support a cited answer, so it must not enter the index."""
    assert [d.pmid for d in parse_articles(EFETCH)] == ["38112233", "38112234"]


def test_unparseable_xml_is_reported_clearly():
    with pytest.raises(PubMedError, match="could not be parsed"):
        parse_articles(b"<PubmedArticleSet><broken>")


class _Recorder:
    """Stands in for the network, recording the URLs asked for."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def __call__(self, endpoint, params):
        self.urls.append((endpoint, params))
        if not self.responses:
            raise AssertionError("more requests than recorded responses")
        return self.responses.pop(0)


@pytest.fixture
def client(monkeypatch):
    made = PubMedClient(timeout=1, max_retries=2)
    monkeypatch.setattr(PubMedClient, "min_interval", 0.0, raising=False)
    return made


def test_collect_searches_then_fetches(client, monkeypatch):
    recorder = _Recorder([ESEARCH, EFETCH])
    monkeypatch.setattr(PubMedClient, "_get", recorder)

    documents = client.collect("checkpoint blockade", limit=2)
    assert [d.pmid for d in documents] == ["38112233", "38112234"]

    (first_endpoint, first_params), (second_endpoint, second_params) = recorder.urls
    assert first_endpoint == "esearch.fcgi"
    assert first_params["term"] == "checkpoint blockade"
    assert second_endpoint == "efetch.fcgi"
    assert second_params["id"] == "38112233,38112234"


def test_an_api_key_raises_the_rate_limit():
    assert PubMedClient().min_interval > PubMedClient(api_key="k").min_interval


def test_a_bad_query_is_not_retried(client, monkeypatch):
    """A 400 means the query is wrong; retrying it only wastes NCBI's quota."""
    attempts = []

    def always_400(*args, **kwargs):
        attempts.append(1)
        raise urllib.error.HTTPError(url="u", code=400, msg="Bad Request", hdrs=None, fp=None)

    monkeypatch.setattr("urllib.request.urlopen", always_400)
    with pytest.raises(PubMedError, match="HTTP 400"):
        client.search("anything", limit=1)
    assert len(attempts) == 1


def test_a_rate_limit_is_retried(client, monkeypatch):
    """429 is NCBI asking us to slow down, not to stop."""
    attempts = []

    def always_429(*args, **kwargs):
        attempts.append(1)
        raise urllib.error.HTTPError(url="u", code=429, msg="Too Many", hdrs=None, fp=None)

    monkeypatch.setattr("urllib.request.urlopen", always_429)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    with pytest.raises(PubMedError, match="did not respond"):
        client.search("anything", limit=1)
    assert len(attempts) == client.max_retries


def test_empty_query_is_rejected(client):
    with pytest.raises(ValueError, match="empty"):
        client.search("   ")
