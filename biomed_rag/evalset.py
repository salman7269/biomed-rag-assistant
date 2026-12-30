"""A small labelled question set, for measuring retrieval rather than eyeballing it.

Each question carries the PMIDs a domain reader would accept as relevant. The set is
deliberately mixed:

* ``lexical`` questions name an identifier or term that appears verbatim in the source
  (HLA-B*57:01, CYP2C9). A keyword index should do well and an embedding index may drift.
* ``paraphrase`` questions describe the finding in words the abstract never uses
  ("injections", "brain scans"). A keyword index has little to match on.
* ``multi`` questions have no single right answer and need several documents.
* ``discriminating`` questions have a near neighbour in the corpus on the same topic;
  getting the topic right is not enough, the retriever has to pick the right paper.

Written against the bundled corpus. Replace it with your own labelled set before trusting
any of these numbers for your data.
"""

from __future__ import annotations

from pydantic import BaseModel


class EvalQuestion(BaseModel):
    question: str
    relevant: list[str]
    kind: str  # lexical | paraphrase | multi


EVAL_QUESTIONS: list[EvalQuestion] = [
    # -- questions that name the term the source uses -----------------------
    EvalQuestion(
        question="Does HLA-B*57:01 screening prevent abacavir hypersensitivity?",
        relevant=["95000213"],
        kind="lexical",
    ),
    EvalQuestion(
        question="How does CYP2C9 and VKORC1 genotype affect warfarin dosing?",
        relevant=["95000212"],
        kind="lexical",
    ),
    EvalQuestion(
        question="What is the relationship between tumour mutational burden and PD-1 blockade response?",
        relevant=["95000201"],
        kind="lexical",
    ),
    EvalQuestion(
        question="How does CYP2D6 genotype change endoxifen concentrations on tamoxifen?",
        relevant=["95000211"],
        kind="lexical",
    ),
    EvalQuestion(
        question="What causes cytokine release syndrome severity in CAR T-cell therapy?",
        relevant=["95000204"],
        kind="lexical",
    ),
    EvalQuestion(
        question="How well does circulating tumour DNA detect minimal residual disease?",
        relevant=["95000203"],
        kind="lexical",
    ),
    # -- questions phrased the way a clinician would ask them ---------------
    EvalQuestion(
        question="If someone stops the weight loss injections, do they put the weight back on?",
        relevant=["95000241"],
        kind="paraphrase",
    ),
    EvalQuestion(
        question="Can a blood test decide who needs a brain scan for memory problems?",
        relevant=["95000222"],
        kind="paraphrase",
    ),
    EvalQuestion(
        question="Do genetic risk prediction tools work as well for everyone?",
        relevant=["95000252"],
        kind="paraphrase",
    ),
    EvalQuestion(
        question="Does clearing plaques from the brain actually help people think better?",
        relevant=["95000221"],
        kind="paraphrase",
    ),
    EvalQuestion(
        question="Can sewage testing warn us about outbreaks before patients arrive?",
        relevant=["95000234"],
        kind="paraphrase",
    ),
    EvalQuestion(
        question="Does poor sleep damage the brain over time?",
        relevant=["95000223"],
        kind="paraphrase",
    ),
    EvalQuestion(
        question="Is fatty liver bad for the heart?",
        relevant=["95000243"],
        kind="paraphrase",
    ),
    # -- questions that need more than one paper ----------------------------
    EvalQuestion(
        question="What can hospitals do about antibiotic resistance?",
        relevant=["95000231", "95000232", "95000233"],
        kind="multi",
    ),
    EvalQuestion(
        question="How much does the choice of bioinformatics tool change the result?",
        relevant=["95000251", "95000254"],
        kind="multi",
    ),
    EvalQuestion(
        question="Which biomarkers predict who will benefit from cancer immunotherapy?",
        relevant=["95000201", "95000202"],
        kind="multi",
    ),
    EvalQuestion(
        question="How is pharmacogenomic testing actually used in practice?",
        relevant=["95000214", "95000213", "95000212"],
        kind="multi",
    ),
    EvalQuestion(
        question="What improves glucose control in diabetes?",
        relevant=["95000242"],
        kind="paraphrase",
    ),
    # -- questions that must pick between two papers on the same topic ------
    # Each of these has a near neighbour in the corpus that shares the topic and much of
    # the vocabulary. Topic matching alone lands on the wrong paper.
    EvalQuestion(
        question="Does removing amyloid plaques help people with moderate, not early, Alzheimer disease?",
        relevant=["95000225"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="Do GLP-1 drugs reduce heart attacks and strokes?",
        relevant=["95000244"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="Can repeat blood tests show whether lung cancer treatment is working before a scan does?",
        relevant=["95000205"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="Which shrinkage method builds the most accurate polygenic score?",
        relevant=["95000255"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="Is a five day antibiotic course enough for uncomplicated pneumonia?",
        relevant=["95000235"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="What predicts neurotoxicity rather than cytokine release after CAR T-cell infusion?",
        relevant=["95000206"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="Does glucose monitoring help people with type 2 diabetes who are not on insulin?",
        relevant=["95000245"],
        kind="discriminating",
    ),
    EvalQuestion(
        question="How does bleeding risk compare between direct oral anticoagulants and warfarin?",
        relevant=["95000215"],
        kind="discriminating",
    ),
]


def eval_questions() -> list[EvalQuestion]:
    return [q.model_copy(deep=True) for q in EVAL_QUESTIONS]
