# Biomedical RAG assistant

A retrieval-augmented assistant for biomedical literature that answers with inline citations, and a measurement harness that says how good the retrieval actually is. It ships with a labelled question set, so a change to the index can be judged by its effect rather than by how it looks on a handful of queries.

It runs with no API key, no model download and no network.

> **About this repository.** I built a RAG assistant over PubMed and proprietary life-science databases in a production engagement. That code and its data belong to the client and are not here. This is an independent implementation written from scratch to show the design, over a small corpus written for this repository.

## Run the local demo

One command starts the backend and the web UI together, on bundled sample data, with no API key and no network:

```bash
docker compose up --build        # then open http://localhost:8000
```

No Docker? `scripts/run_demo.sh` (macOS, Linux) or `scripts\run_demo.ps1` (Windows) creates a virtual environment and starts the same app. `biomed-rag serve` does it from an existing install.

The answer text is extractive by default: sentences are quoted from the retrieved passages, so nothing can be stated that the sources do not say. To have a model write the prose instead, copy `.env.example` to `.env` and set `ANSWERER` to `openai`, `anthropic` or `azure` with the matching key. Retrieval, citations and every measured number are unchanged by that switch; only the wording of the answer is.

Ask a question and the answer comes back the way a search assistant presents one: the sources first, numbered, then prose with a numbered citation on every sentence that states a finding. The numbers map to the source cards, so any claim can be traced in one glance. Grounded, cited and nDCG are shown beside the answer, and for a labelled question it also reports how many of the papers a reviewer marked relevant were actually retrieved.

The measured before and after of the three index decisions stays on the page below the answer, because that is the part that says whether the retrieval is any good.

![Overview: the problem, the measured improvement and what changed](docs/images/demo-overview.png)

![An answer with numbered sources, inline citations and the quality it was scored at](docs/images/demo-answer.png)

A five-minute walkthrough for a screen share is in [docs/DEMO.md](docs/DEMO.md). To refresh the screenshots and the walkthrough GIF, run `python scripts/capture_screenshots.py` while the demo is up.

## The part that matters: measurement

Most RAG demos show one good answer. The problem is that retrieval quality is invisible until it fails, so this repository treats the evaluation harness as the deliverable and the chatbot as what sits on top of it.

26 labelled questions, scored at k=5 against the bundled corpus of 31 documents:

```
retriever   recall    prec     MRR    nDCG  discrimin    lexical      multi  paraphras
--------------------------------------------------------------------------------------
bm25         0.955   0.223   0.926   0.912      1.000      1.000      0.708      1.000
dense        0.955   0.223   0.926   0.912      1.000      1.000      0.708      1.000
hybrid       0.955   0.223   0.926   0.912      1.000      1.000      0.708      1.000
```

The questions are deliberately of four kinds, because an average over one kind hides everything:

| Kind | What it tests | Example |
|---|---|---|
| `lexical` | the question names a term the source uses | "Does HLA-B\*57:01 screening prevent abacavir hypersensitivity?" |
| `paraphrase` | the question avoids the source's vocabulary | "If someone stops the weight loss injections, do they put the weight back on?" |
| `discriminating` | a near neighbour on the same topic must be rejected | "Does removing amyloid plaques help people with **moderate**, not early, Alzheimer disease?" |
| `multi` | several papers are needed | "What can hospitals do about antibiotic resistance?" |

**The three retrievers score identically, and that is the finding, not a bug.** On a corpus this size, with topic terms indexed, BM25 is as good as the embedding index and hybrid fusion adds nothing over either. BM25 is a strong baseline and often is not beaten; reporting a win here would mean fabricating one. Two caveats worth stating: the offline embedder is latent semantic analysis, which is far weaker than a trained sentence encoder, and 31 documents is not a scale at which fusion usually pays. Both are a config change away (`EMBEDDINGS=sentence-transformers`), and the harness is here so you can check rather than assume.

## What each index decision is worth

Turning one decision off at a time, same questions, same k:

```
variant                  recall     nDCG      MRR    multi   note
-------------------------------------------------------------------------------------
full                      0.955    0.912    0.926    0.708   every index feature on
no MeSH terms             0.910    0.861    0.897    0.417   index title and body only
no stemming               0.904    0.870    0.897    0.625   exact token match only
no diversification        0.917    0.895    0.917    0.708   one paper may take every slot
none of the three         0.872    0.803    0.814    0.417   plain BM25 over raw text
```

Each row is a decision that came out of a measured failure during development:

1. **Index the topic terms, not just the text.** Questions ask about "immunotherapy" and "biomarkers"; abstracts say "anti-PD-1 monotherapy" and "tumour mutational burden". MeSH terms are the controlled vocabulary that bridges the two, and indexing them is what rescues the multi-document questions (0.417 → 0.708). Title and MeSH are indexed but never quotable, so a topic tag can make a passage findable without ever appearing in an answer as though the paper had said it.
2. **Normalise singular and plural to one key.** The first stemmer sent "plaques" to `plaqu` and left "plaque" alone, so a query using one form could not match an abstract using the other, and it stripped the s from "class" and "bias" as well. Fixing it was worth 0.051 recall. Endings that mark singulars and acronyms (`-ss`, `-us`, `-is`, `-as`, so `virus`, `analysis`, `GWAS`) are guarded.
3. **Cap passages per document.** Adjacent sentence windows from the best-matching paper filled every slot, so the other relevant papers never reached the reader despite ranking respectably. This only shows up on multi-document questions, which is why the metrics are broken down by kind.

## Second stage: reranking

The first stage scores the question and each passage separately, so a paraphrased question can bring the right paper back but rank it low. A cross-encoder reads the question and each candidate together and reorders the top 20 before the per-paper cap is applied. Reranking the fused top candidates was the largest single gain in [Conversational memory retrieval under a token budget](https://arxiv.org/abs/2612.40094) (arXiv 2612.40094); this repository tests the same idea on its own labelled set rather than borrowing the paper's numbers.

It is optional, because it needs PyTorch and a one-time model download (about 90 MB):

```bash
pip install -e ".[web,rerank]"
RERANKER=cross-encoder biomed-rag benchmark -k 5    # adds a hybrid+rerank row
docker compose up --build demo-rerank               # the demo with reranking switched on
```

Measured with `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 20 hybrid candidates, same 26 questions, k=5:

```
retriever          recall    MRR     nDCG
hybrid              0.955   0.926   0.912
hybrid + rerank     0.955   0.962   0.932
```

Recall does not move, because the first stage already finds the right papers for all but one multi-paper question. What reranking changes is the order: the relevant paper comes up earlier (MRR +0.036, nDCG +0.020). On the paraphrased plaques question the only relevant paper moves from fourth to second, and the quoted answer switches from an unrelated weight-loss sentence to the two Alzheimer papers. That reordering is visible in the answer's source cards, which follow rank order. The full report, regenerated by CI on every pull request, is in [docs/benchmarks/reranker.md](docs/benchmarks/reranker.md).

![The same question with reranking switched on](docs/images/demo-answer-reranked.png)

## Answers are grounded, and the grounding is checked

The default answerer is extractive: it reuses retrieved sentences and attaches the PMID each came from, so it cannot state anything the sources do not. It prefers result and conclusion sentences over method sentences, using the section label kept during chunking, and caps how much any one paper contributes so a multi-paper question gets a multi-paper answer.

```
$ biomed-rag ask "Does removing amyloid plaques help people with moderate Alzheimer disease?"

Plaque removal did not slow decline in moderate disease, so the benefit seen in early
disease does not extend to this stage [PMID 95000225]. ...

Sources:
  PMID 95000225 - https://pubmed.ncbi.nlm.nih.gov/95000225/
  PMID 95000221 - https://pubmed.ncbi.nlm.nih.gov/95000221/

Grounded 4/4 sentences, 4 cited.
```

That is the right paper: the corpus holds two anti-amyloid studies and the other one is about early disease.

Set `ANSWERER=openai|anthropic|azure` and a real model writes the answer instead. The same grounding check then runs over what it produced, reporting the share of sentences carrying a citation and the share supported by a retrieved passage, and naming any sentence that is not. The check is lexical: it catches an answer that wandered away from its sources, and it will not catch one that reuses a source's words while reversing the meaning.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R{Retriever}
    R -->|BM25| L[(Lexical index)]
    R -->|cosine| D[(Embedding index<br/>in memory or Chroma)]
    L --> F[Reciprocal rank fusion]
    D --> F
    F --> V[Per-document diversification]
    V --> A[Answerer]
    A --> O[Answer with inline PMIDs]
    O --> G[Groundedness and citation check]
    P[PubMed E-utilities] -.ingest.-> D
    E[Labelled question set] -.measures.-> R
```

```
biomed_rag/
  web/             FastAPI backend and the single-page UI, served from one process
  corpus.py        31 sample documents, including near neighbours on the same topic
  ingest/
    pubmed.py      NCBI E-utilities client: search, fetch, parse, rate limit, retry
  stores/
    chroma.py      persistent vector store, with the encoder's fitted state beside it
  tenancy/         per-tenant authentication and index isolation
  caching/         embedding and answer caches, with their invalidation rules
  routing/         per-question model selection, with fallback
  mcp/             the index exposed as MCP tools
  chunking.py      abstracts to overlapping sentence windows, keeping section and topics
  text.py          tokenisation and stemming, as a policy object the ablation can vary
  embeddings.py    LSA (offline), OpenAI, sentence-transformers
  retrieval/
    lexical.py     BM25, implemented directly
    dense.py       cosine over the embedding matrix
    hybrid.py      reciprocal rank fusion
    diversity.py   per-document capping
    rerank.py      optional cross-encoder second stage
  generation.py    extractive and LLM answerers, both citing PMIDs
  evaluation.py    recall@k, P@k, MRR, nDCG, groundedness, citation rate
  evalset.py       26 labelled questions across four kinds
  benchmark.py     retriever comparison and the ablation
tests/             204 tests, no network and no keys needed
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

biomed-rag ask "What can hospitals do about antibiotic resistance?" --show-passages
biomed-rag benchmark -k 5
biomed-rag ablate -k 5
```

## Using real models

```bash
EMBEDDINGS=sentence-transformers     # or openai
ANSWERER=openai                      # or anthropic, azure
OPENAI_API_KEY=...
```

For Azure AI Foundry set `ANSWERER=azure`, `AZURE_API_KEY` and `AZURE_BASE_URL` to your v1-compatible endpoint, and `LLM_MODEL` to the deployment name. Install the extra you need: `pip install ".[openai]"`, `".[anthropic]"` or `".[local]"`.

To index your own literature, replace `corpus.py` with your documents and `evalset.py` with questions labelled against them. The numbers above describe this corpus and nothing else; a harness is only worth having if the labels are yours.

## Running against real literature

The bundled corpus exists so the labelled benchmark above has an answer key. To point the
same pipeline at real papers, index them into a persistent Chroma store:

```bash
pip install -e ".[chroma]"
biomed-rag ingest --query "amyloid beta AND cognitive decline" --limit 200
biomed-rag ingest --query "checkpoint inhibitor AND biomarker" --limit 200
```

Records come from NCBI E-utilities, which is free and needs no key; set `PUBMED_API_KEY`
to raise the rate limit from 3 requests a second to 10. Records without an abstract are
dropped, since there is nothing to retrieve from a title alone. Re-running is safe: a
passage already in the store is skipped rather than duplicated, so ingestion is resumable
and incremental.

Then set `CORPUS=chroma` in `.env`. Both `biomed-rag serve` and `biomed-rag ask` answer
from the store; retrieval, the per-paper cap, reranking and the groundedness check all
behave as documented, and only the source of the passages changes.

`benchmark` and `ablate` are the exception: they keep measuring against the bundled
corpus and say so, because the labelled questions name papers in it. Scoring real papers
against that answer key would report a recall near zero and read as a broken retriever.

Two things about this path are worth stating plainly.

**Relevance stops being measured.** The labelled set describes the bundled corpus, so
against a real index it matches nothing. On `CORPUS=chroma` the API returns `null` for
recall and nDCG rather than a number. Scoring real papers against those labels would
report a recall of zero and read as a broken retriever instead of a missing answer key.
Groundedness and citation rate still apply, because they are computed against whatever
was actually retrieved. Measured retrieval quality on real data needs a labelled
biomedical IR set; that is not in this repo yet.

**The encoder's fitted state is persisted beside the vectors.** `lsa` fits its vocabulary
and latent basis on the corpus it indexes. Reopening the store with a freshly fitted
encoder would land on a different basis, and stored vectors and query vectors would no
longer be comparable — every search would return near-noise, with nothing in the logs to
say so. The fitted state is therefore written next to the collection and restored on open,
and a regression test asserts that a reopened store returns results identical to the
process that wrote it. Hosted encoders such as `EMBEDDINGS=openai` are stateless and are
unaffected either way.

## Running it for more than one customer

Four pieces turn the single-user demo into something a deployment can stand behind. Each
is off by default, so the local demo stays a one-command affair.

### Tenant isolation

```bash
biomed-rag tenant add --id acme --name "Acme Health"   # prints the key once
MULTI_TENANT=true biomed-rag serve
```

Every request then needs `Authorization: Bearer <key>`, and each tenant reads its own
store collection. The isolation is structural rather than a filter on a shared index: a
filter is one forgotten argument away from leaking, and a leak looks like a perfectly
normal answer, so nobody notices. The collection name is derived from the authenticated
tenant and never read from the request, so a caller cannot name the index they want.

API keys are stored as SHA-256 digests. A registry file containing a plaintext key is
rejected rather than hashed on load, because accepting it would make plaintext normal.
A request with no credential resolves to no tenant at all: there is deliberately no
default tenant to fall back to.

### Caching

Three things are worth caching and they expire for different reasons, so they are
separate caches rather than one:

| Cache | Key | Expires |
|---|---|---|
| Embeddings | text, model, width | never; the same text under the same model is the same vector |
| Answers | question, retrieved passage ids, model, prompt version | on TTL, and whenever retrieval changes |

The answer key is the part worth reading twice. Keying on the question alone is the
common bug: ingest new documents and the system keeps serving the previous answer,
confidently, with nothing to show it is stale. The retrieved passage ids stand in for the
state of the index, so if ingestion changed what comes back, the key changes with it.
Caches are scoped per tenant for the same reason the indexes are.

### Model routing

A deployment that sends every question to its strongest model pays for capability it
rarely needs; one that sends everything to its cheapest produces poor synthesis exactly
where it matters. The router picks a tier per question, from the wording and from what
retrieval actually returned, because the same sentence is a lookup over one document and
a synthesis over nine.

When a provider fails, the next tier answers, and the last one is extractive, which
quotes retrieved sentences and cannot fail for want of a provider. The caller is always
told which tier served the answer, so a degraded answer is never passed off as the one
that was requested.

### MCP server

```bash
biomed-rag serve-mcp
```

Exposes `search_literature` and `answer_question` over the Model Context Protocol on
stdio, so any MCP-aware assistant can use the index without bespoke integration code.
The protocol is implemented directly, so this adds no dependency. Both tools return
source identifiers with every passage, so the calling assistant cites what it was given
rather than paraphrasing an unattributed blob.

## Tests

```bash
pip install -e ".[dev,web]"
pytest
```

103 tests, no network and no API keys. They cover the stemmer against the singular/plural pairs that broke it, BM25 term-frequency saturation, reciprocal rank fusion arithmetic against hand-computed values, diversification, every metric against worked examples, the grounding check against a deliberately invented sentence, and the ablation, which asserts that each index feature still beats its own removal.

## Notes on running this for real

- **The corpus is written for this repository.** The PMIDs are in a reserved range PubMed does not issue and every finding is invented, so nothing here can be mistaken for a real result. Several documents are deliberate near neighbours of each other, which is what the `discriminating` questions test.
- **The offline embedder is a floor, not a ceiling.** Latent semantic analysis fitted on 31 documents generalises far less than a trained encoder. Treat the dense and hybrid rows as a lower bound.
- **An exact scan is the right index at this size.** FAISS or a vector database earns its recall trade-off on a large collection, not on a few hundred passages.

## License

Copyright (c) 2026 Salman Shaikh. All rights reserved. The code is shared so it can be read and evaluated; any other use needs written permission. See [LICENSE](LICENSE).
