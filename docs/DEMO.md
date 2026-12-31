# Demo script: biomedical RAG assistant

A five-minute walkthrough for a screen share. Everything runs locally on mock data, with no API key and no internet.

## Before the call

1. Start the demo: `docker compose up --build` (or `scripts/run_demo.sh`, `scripts\run_demo.ps1` on Windows).
2. Open http://localhost:8000 and check the badge in the top right says **Offline mode, no API key**.
3. Close other tabs and notifications. Zoom the browser to 110% so text reads well over a share.

## The story in one line

> Plain search misses the right paper when people ask in their own words. Three measured index changes fix that, and the harness proves it.

## Walkthrough

| Step | What to do | What to say | What to point at |
|---|---|---|---|
| 1 | Show the top of the page | "Research teams ask in plain language. Plain keyword search misses papers that use different terms, and one paper can fill every result." | The problem panel |
| 2 | Stay on the tiles | "We measure this on 26 labelled questions, so a change is judged by numbers, not by one good-looking answer." | Recall 87% to 96%, multi-paper recall 42% to 71% |
| 3 | Scroll to *What changed* | "Three decisions, each measured on its own: index topic terms, treat plurals as one word, cap passages per paper." | The measured gain under each change |
| 4 | Click the example *Does clearing plaques from the brain actually help people think better?* | "This question avoids the paper's vocabulary on purpose." | Before: found 0% of the right papers. After: found 100% |
| 5 | Scroll through both passage lists | "Green is a paper a reviewer marked relevant. Before, none came back. After, the right Alzheimer paper is in the list." | Green and red markers |
| 6 | Click *Does HLA-B\*57:01 screening prevent abacavir hypersensitivity?* | "When the question uses the paper's own terms, both versions get it. I don't claim a win where there isn't one." | Both at 100% |
| 7 | Open *How it was measured* | "Each row turns one decision off and re-scores the same questions. This is how I'd evaluate your data before going live." | The ablation table |

## Likely questions

- **Is this real data?** No. The 31 documents are written for the demo; PMIDs sit in a range PubMed does not issue and every finding is invented. The pipeline and the evaluation method are the real work.
- **Can it use a real model?** Yes. Copy `.env.example` to `.env`, set `ANSWERER` and a key, and restart. Answers are then written by the model and still checked for citations and grounding.
- **Will it scale to our documents?** The harness is the point: label 30 to 50 of your questions and the same tables tell you what works on your corpus before anything goes to production.
- **Why do the offline answers read like quotes?** The offline answerer only reuses retrieved sentences, so it cannot invent anything. It shows what was found; a model writes the summary.

## Known limit worth saying out loud

In the offline demo the relevant paper on the plaques question comes back last of five, so the quoted answer opens with weaker passages. Start the demo with reranking instead (`docker compose up --build demo-rerank`, needs internet once for a 90 MB model) and the same question puts the relevant paper second and answers from the Alzheimer papers. Say plainly that reranking improves the order, not the recall: on this small set the first stage already finds nearly everything.
