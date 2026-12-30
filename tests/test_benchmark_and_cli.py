"""The benchmark, the ablation and the command line."""

import pytest

from biomed_rag.__main__ import main
from biomed_rag.benchmark import ABLATIONS, run_ablation, run_benchmark
from biomed_rag.config import Settings
from biomed_rag.evalset import eval_questions


def test_every_gold_label_exists_in_the_corpus(documents, questions):
    known = {d.pmid for d in documents}
    missing = [p for q in questions for p in q.relevant if p not in known]
    assert missing == []


def test_the_question_set_covers_every_kind(questions):
    kinds = {q.kind for q in questions}
    assert kinds == {"lexical", "paraphrase", "multi", "discriminating"}
    assert len(questions) >= 20


def test_benchmark_scores_all_three_retrievers():
    benchmark = run_benchmark(k=5)
    assert [s.retriever for s in benchmark.scores] == ["bm25", "dense", "hybrid"]
    assert all(0.0 <= s.recall <= 1.0 for s in benchmark.scores)
    table = benchmark.table()
    assert "recall" in table and "hybrid" in table


def test_recall_does_not_fall_as_k_grows():
    # Recall is monotonic in k by definition; a drop would mean the cutoff is misapplied.
    small = run_benchmark(k=3).scores[2].recall
    large = run_benchmark(k=10).scores[2].recall
    assert large >= small


def test_ablation_reports_one_row_per_variant():
    ablation = run_ablation("hybrid", k=5)
    assert [r.variant for r in ablation.rows] == [name for name, _, _ in ABLATIONS]
    assert ablation.rows[0].variant == "full"


def test_each_index_decision_earns_its_place():
    """Every feature in the ablation must measurably beat its own removal."""
    rows = {r.variant: r for r in run_ablation("hybrid", k=5).rows}
    full = rows["full"]
    assert full.recall > rows["no MeSH terms"].recall
    assert full.recall > rows["no stemming"].recall
    assert full.recall > rows["no diversification"].recall
    assert full.recall > rows["none of the three"].recall
    # Indexing topic terms is what rescues the multi-document questions.
    assert full.multi_recall > rows["no MeSH terms"].multi_recall


def test_benchmark_accepts_a_custom_question_set():
    benchmark = run_benchmark(questions=eval_questions()[:3], k=3)
    assert all(s.questions == 3 for s in benchmark.scores)


def test_cli_ask_prints_an_answer_with_sources(capsys):
    assert main(["ask", "Does HLA-B*57:01 screening prevent abacavir hypersensitivity?"]) == 0
    out = capsys.readouterr().out
    assert "95000213" in out
    assert "Sources:" in out and "Grounded" in out


def test_cli_ask_can_show_the_retrieved_passages(capsys):
    assert main(["ask", "carbapenem resistance", "--show-passages", "-k", "3"]) == 0
    assert "Retrieved:" in capsys.readouterr().out


def test_cli_benchmark_and_ablate_print_tables(capsys):
    assert main(["benchmark", "-k", "3"]) == 0
    assert "retriever" in capsys.readouterr().out
    assert main(["ablate", "-k", "3"]) == 0
    assert "Ablation" in capsys.readouterr().out


def test_cli_requires_a_command():
    with pytest.raises(SystemExit):
        main([])


def test_settings_defaults_need_no_keys():
    settings = Settings()
    assert settings.answerer == "extractive"
    assert settings.embeddings == "lsa"
    assert settings.openai_api_key == ""
