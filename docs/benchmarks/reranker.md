# Reranker benchmark

Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking the top 20 hybrid candidates, scored on the 26 labelled questions at k=5.
Generated 2026-12-31 by `scripts/rerank_report.py` (Python 3.12.16).

| Retriever | Recall | Precision | MRR | nDCG | discriminating | lexical | multi | paraphrase |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.955 | 0.223 | 0.926 | 0.912 | 1.000 | 1.000 | 0.708 | 1.000 |
| hybrid + rerank | 0.955 | 0.223 | 0.962 | 0.932 | 1.000 | 1.000 | 0.708 | 1.000 |

## Rank of the first relevant paper on the demo's example questions

| Question | Hybrid | Hybrid + rerank |
|---|---|---|
| Does clearing plaques from the brain actually help people think better? | 4 | 2 |
| Which biomarkers predict who will benefit from cancer immunotherapy? | 1 | 1 |
| What can hospitals do about antibiotic resistance? | 1 | 1 |
| How is pharmacogenomic testing actually used in practice? | 1 | 1 |
| Does HLA-B*57:01 screening prevent abacavir hypersensitivity? | 1 | 1 |
