"""Fetch real records from PubMed through NCBI's E-utilities.

Two calls: ``esearch`` turns a query into PMIDs, ``efetch`` turns PMIDs into records. Both
are free and need no key; a key only raises the rate limit, from three requests a second
to ten. The limit is respected here rather than left to chance, because NCBI blocks
clients that ignore it.

Abstract text is fetched at request time and is not redistributed with this repository.
Publishers hold copyright on abstracts, so the right place for them is the operator's own
store, built from the official API under NCBI's terms.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from ..records import Document

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

#: NCBI asks every client to identify itself, and throttles those that do not.
USER_AGENT = "biomed-rag-assistant (https://github.com/salman7269/biomed-rag-assistant)"

#: A single efetch request should stay well inside NCBI's limits.
FETCH_BATCH = 200

#: Refuse a response larger than this, so a malformed or hostile reply cannot
#: exhaust memory before it is parsed.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


class PubMedError(RuntimeError):
    """Raised when PubMed cannot be reached, or answers with something unusable."""


@dataclass
class PubMedClient:
    """A thin, rate-limited client for the two endpoints this project needs."""

    api_key: str = ""
    timeout: float = 30.0
    max_retries: int = 3
    _last_call: float = field(default=0.0, init=False, repr=False)

    @property
    def min_interval(self) -> float:
        """NCBI allows 3 requests a second without a key, 10 with one."""
        return 1 / 9 if self.api_key else 1 / 2.8

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _get(self, endpoint: str, params: dict[str, str]) -> bytes:
        if self.api_key:
            params = {**params, "api_key": self.api_key}
        url = f"{EUTILS}/{endpoint}?{urllib.parse.urlencode(params)}"
        last: Exception | None = None

        for attempt in range(self.max_retries):
            self._throttle()
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                    body = response.read(MAX_RESPONSE_BYTES + 1)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise PubMedError(f"{endpoint} returned more than {MAX_RESPONSE_BYTES} bytes.")
                return body
            except urllib.error.HTTPError as exc:
                last = exc
                # 429 and 5xx are worth retrying; a 400 means the query itself is wrong.
                if exc.code not in (429, 500, 502, 503, 504):
                    raise PubMedError(f"PubMed {endpoint} failed: HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
            time.sleep(2**attempt)

        raise PubMedError(
            f"PubMed {endpoint} did not respond after {self.max_retries} attempts: {last}"
        )

    def search(self, query: str, limit: int = 500) -> list[str]:
        """PMIDs for a PubMed query, newest first."""
        if not query.strip():
            raise ValueError("The search query is empty.")
        if limit < 1:
            raise ValueError("limit must be at least 1.")

        pmids: list[str] = []
        page = min(limit, FETCH_BATCH)
        while len(pmids) < limit:
            body = self._get(
                "esearch.fcgi",
                {
                    "db": "pubmed",
                    "term": query,
                    "retstart": str(len(pmids)),
                    "retmax": str(min(page, limit - len(pmids))),
                    "retmode": "xml",
                    "sort": "date",
                },
            )
            root = _parse(body, "esearch")
            found = [e.text.strip() for e in root.iter("Id") if e.text]
            if not found:
                break
            pmids.extend(found)
            total = root.findtext("Count")
            if total is not None and len(pmids) >= int(total):
                break
        return pmids[:limit]

    def fetch(self, pmids: list[str]) -> list[Document]:
        """Full records for a list of PMIDs, skipping any without an abstract."""
        documents: list[Document] = []
        for start in range(0, len(pmids), FETCH_BATCH):
            batch = pmids[start : start + FETCH_BATCH]
            body = self._get(
                "efetch.fcgi",
                {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
            )
            documents.extend(parse_articles(body))
        return documents

    def collect(self, query: str, limit: int = 500) -> list[Document]:
        """Search then fetch, which is what every caller actually wants."""
        return self.fetch(self.search(query, limit=limit))


def _parse(body: bytes, what: str) -> ET.Element:
    try:
        return ET.fromstring(body)  # noqa: S314 - NCBI XML, size-capped above
    except ET.ParseError as exc:
        raise PubMedError(f"PubMed {what} returned XML that could not be parsed: {exc}") from exc


def _abstract_of(article: ET.Element) -> str:
    """Join a structured abstract into one body, keeping its section labels.

    PubMed splits many abstracts into Background / Methods / Results / Conclusions. The
    labels are worth keeping: the chunker uses them to tell a finding from a method.
    """
    parts: list[str] = []
    for node in article.iter("AbstractText"):
        text = "".join(node.itertext()).strip()
        if not text:
            continue
        label = (node.get("Label") or "").strip()
        parts.append(f"{label.title()}: {text}" if label else text)
    return " ".join(parts)


def _year_of(article: ET.Element) -> int | None:
    for path in ("Journal/JournalIssue/PubDate/Year", "Journal/JournalIssue/PubDate/MedlineDate"):
        value = article.findtext(f".//Article/{path}")
        if value:
            digits = "".join(c for c in value[:4] if c.isdigit())
            if len(digits) == 4:
                return int(digits)
    return None


def parse_articles(body: bytes) -> list[Document]:
    """Turn one efetch response into documents, dropping records with no abstract.

    A record without an abstract has nothing retrievable in it: the title alone cannot
    support a cited answer, and indexing it would add a result that can never be quoted.
    """
    root = _parse(body, "efetch")
    documents: list[Document] = []

    for article in root.iter("PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID")
        # itertext, not .text: titles carry inline markup such as <i> and <sup>, and
        # .text would stop at the first tag and silently truncate the title.
        title_node = article.find(".//Article/ArticleTitle")
        title = "".join(title_node.itertext()).strip() if title_node is not None else ""
        abstract = _abstract_of(article)
        if not pmid or not title or not abstract:
            continue

        documents.append(
            Document(
                pmid=pmid.strip(),
                title=title,
                journal=(article.findtext(".//Article/Journal/Title") or "").strip(),
                year=_year_of(article),
                mesh=[
                    name.text.strip()
                    for name in article.iter("DescriptorName")
                    if name.text and name.text.strip()
                ],
                abstract=abstract,
            )
        )
    return documents
