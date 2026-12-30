"""Sample biomedical corpus, so retrieval, generation and evaluation run with no network.

These records are written for this repository. They are not copies of real abstracts: the
PMIDs are in a reserved 95000000+ range that PubMed does not issue, and every finding is
invented. Topics deliberately overlap in vocabulary so that retrieval has to discriminate
rather than keyword-match. Point the pipeline at a real index for real records.
"""

from __future__ import annotations

from .records import Document

DOCUMENTS: list[Document] = [
    # ---------------------------------------------------------------- oncology
    Document(
        pmid="95000201",
        title="PD-1 checkpoint blockade and tumour mutational burden in advanced melanoma",
        journal="Sample Journal of Clinical Oncology",
        year=2024,
        mesh=["melanoma", "immunotherapy", "PD-1", "biomarkers"],
        abstract=(
            "Background: Response to PD-1 checkpoint blockade varies widely between patients with "
            "advanced melanoma. Methods: We profiled tumour mutational burden in 640 patients "
            "receiving anti-PD-1 monotherapy and related it to objective response. Results: Objective "
            "response was 48 percent in the highest mutational burden tertile and 19 percent in the "
            "lowest. Burden remained predictive after adjustment for prior therapy and disease stage. "
            "Conclusions: Tumour mutational burden predicted response to PD-1 blockade, but the "
            "overlap between tertiles was wide enough that it should not be used as a sole "
            "eligibility criterion."
        ),
    ),
    Document(
        pmid="95000202",
        title="Hyperprogression after checkpoint inhibitor therapy in solid tumours",
        journal="Sample Oncology Reports",
        year=2023,
        mesh=["immunotherapy", "adverse effects", "solid tumours"],
        abstract=(
            "Objective: To estimate how often accelerated tumour growth follows checkpoint inhibitor "
            "therapy. Methods: Growth kinetics before and during treatment were compared in 1120 "
            "patients with solid tumours across four centres. Results: Accelerated growth meeting the "
            "prespecified definition occurred in 9 percent of patients and was more frequent in those "
            "over 65 years of age. Overall survival in that group was 4.1 months compared with 11.8 "
            "months in the remainder. Conclusions: Hyperprogression was uncommon but carried a poor "
            "prognosis, and age was the only consistent clinical correlate."
        ),
    ),
    Document(
        pmid="95000203",
        title="Circulating tumour DNA for minimal residual disease after colorectal resection",
        journal="Sample Journal of Molecular Diagnostics",
        year=2025,
        mesh=["colorectal neoplasms", "liquid biopsy", "ctDNA", "recurrence"],
        abstract=(
            "Background: Detecting minimal residual disease after curative resection could guide "
            "adjuvant therapy. Methods: Plasma circulating tumour DNA was measured four weeks after "
            "surgery in 410 patients with stage II colorectal cancer and followed for three years. "
            "Results: Recurrence occurred in 71 percent of ctDNA-positive patients and in 11 percent "
            "of ctDNA-negative patients. Sensitivity for recurrence within one year was 0.82. "
            "Conclusions: Post-operative ctDNA identified patients at high risk of recurrence, "
            "although a negative result did not exclude later relapse."
        ),
    ),
    Document(
        pmid="95000204",
        title="CAR T-cell therapy and cytokine release syndrome severity",
        journal="Sample Journal of Cellular Therapy",
        year=2024,
        mesh=["CAR-T", "lymphoma", "cytokine release syndrome"],
        abstract=(
            "Purpose: Cytokine release syndrome limits the tolerability of CAR T-cell therapy. "
            "Methods: We reviewed 380 infusions for relapsed B-cell lymphoma and graded cytokine "
            "release syndrome prospectively. Results: Grade 3 or higher syndrome occurred in 14 "
            "percent of infusions and correlated with pre-infusion tumour volume rather than with "
            "cell dose. Early tocilizumab did not reduce complete response rates. Conclusions: "
            "Severity tracked disease bulk, so pre-infusion cytoreduction rather than dose reduction "
            "is the more promising mitigation."
        ),
    ),
    # --------------------------------------------------------- pharmacogenomics
    Document(
        pmid="95000211",
        title="CYP2D6 genotype and tamoxifen metabolism in breast cancer",
        journal="Sample Journal of Pharmacogenomics",
        year=2023,
        mesh=["pharmacogenomics", "CYP2D6", "tamoxifen", "breast neoplasms"],
        abstract=(
            "Background: Tamoxifen requires CYP2D6 for conversion to its active metabolite. Methods: "
            "We genotyped CYP2D6 in 980 women receiving adjuvant tamoxifen and measured steady-state "
            "endoxifen. Results: Poor metabolisers had endoxifen concentrations 54 percent lower than "
            "extensive metabolisers. Recurrence at five years was 22 percent in poor metabolisers and "
            "15 percent in extensive metabolisers. Conclusions: CYP2D6 genotype explained much of the "
            "variation in endoxifen exposure, supporting genotype-guided dosing in this setting."
        ),
    ),
    Document(
        pmid="95000212",
        title="Genotype-guided warfarin dosing and time in therapeutic range",
        journal="Sample Journal of Pharmacogenomics",
        year=2024,
        mesh=["pharmacogenomics", "warfarin", "anticoagulation", "VKORC1"],
        abstract=(
            "Objective: To test whether CYP2C9 and VKORC1 genotype improves warfarin dosing. Methods: "
            "A randomised trial assigned 1460 patients starting warfarin to genotype-guided or "
            "clinical dosing. Results: Time in therapeutic range over the first month was 61 percent "
            "with genotype guidance and 52 percent with clinical dosing. Major bleeding did not differ "
            "between arms. Conclusions: Genotype guidance improved anticoagulation control early in "
            "treatment, but the trial was not powered to detect a difference in bleeding."
        ),
    ),
    Document(
        pmid="95000213",
        title="HLA-B*57:01 screening and abacavir hypersensitivity",
        journal="Sample Journal of Clinical Pharmacology",
        year=2022,
        mesh=["pharmacogenomics", "HLA", "abacavir", "hypersensitivity"],
        abstract=(
            "Background: Abacavir hypersensitivity is strongly associated with HLA-B*57:01. Methods: "
            "We audited outcomes before and after routine screening was introduced across 18 clinics "
            "covering 7400 patients. Results: Clinically suspected hypersensitivity fell from 6.2 "
            "percent to 0.4 percent after screening was introduced. No immunologically confirmed case "
            "occurred in a screened negative patient. Conclusions: Routine HLA-B*57:01 screening "
            "effectively eliminated confirmed abacavir hypersensitivity in this cohort."
        ),
    ),
    Document(
        pmid="95000214",
        title="Pharmacogenomic panel implementation in primary care prescribing",
        journal="Sample Journal of Health Informatics",
        year=2025,
        mesh=["pharmacogenomics", "primary care", "clinical decision support"],
        abstract=(
            "Purpose: Pre-emptive pharmacogenomic panels are rarely used in primary care. Methods: We "
            "deployed a 12-gene panel with prescribing alerts in 34 practices and recorded alert "
            "outcomes over two years. Results: An actionable gene-drug interaction was flagged for 28 "
            "percent of patients, and prescribers changed therapy in response to 41 percent of alerts. "
            "Alert fatigue was the most cited reason for overriding. Conclusions: Actionable "
            "interactions were common, but uptake depended more on alert design than on panel "
            "coverage."
        ),
    ),
    # ----------------------------------------------------------------- neurology
    Document(
        pmid="95000221",
        title="Amyloid-beta clearance and cognitive decline in early Alzheimer disease",
        journal="Sample Journal of Neurology",
        year=2024,
        mesh=["Alzheimer disease", "amyloid", "cognition", "monoclonal antibodies"],
        abstract=(
            "Background: Anti-amyloid antibodies reduce plaque burden, but the clinical meaning of "
            "that reduction is debated. Methods: We followed 820 participants with early Alzheimer "
            "disease for 18 months with PET imaging and cognitive testing. Results: Amyloid burden "
            "fell by 58 centiloids on treatment, and the difference in cognitive decline between arms "
            "was 0.42 points on an 18-point scale. Amyloid-related imaging abnormalities occurred in "
            "17 percent of treated participants. Conclusions: Plaque reduction was substantial while "
            "the cognitive difference was small, and the balance against imaging abnormalities remains "
            "uncertain."
        ),
    ),
    Document(
        pmid="95000222",
        title="Plasma phosphorylated tau as a triage test for memory clinics",
        journal="Sample Journal of Neurology",
        year=2025,
        mesh=["Alzheimer disease", "biomarkers", "tau", "diagnosis"],
        abstract=(
            "Objective: To evaluate plasma phosphorylated tau 217 as a triage test before specialist "
            "referral. Methods: Plasma was collected from 1310 patients attending memory clinics and "
            "compared against amyloid PET as reference. Results: The assay achieved an area under the "
            "curve of 0.94, and a two-threshold strategy left 22 percent of patients in an "
            "intermediate zone requiring confirmatory testing. Performance was lower in patients with "
            "chronic kidney disease. Conclusions: Plasma phosphorylated tau 217 performed well as a "
            "triage test, provided renal function is taken into account."
        ),
    ),
    Document(
        pmid="95000223",
        title="Sleep fragmentation and tau accumulation in cognitively normal adults",
        journal="Sample Journal of Sleep Research",
        year=2023,
        mesh=["sleep", "tau", "cognition", "ageing"],
        abstract=(
            "Background: Disrupted sleep has been proposed as a modifiable risk factor for dementia. "
            "Methods: We followed 540 cognitively normal adults for five years with actigraphy and "
            "serial tau PET. Results: Each additional awakening per hour was associated with a 0.09 "
            "standardised unit increase in entorhinal tau signal. The association weakened after "
            "adjustment for apnoea severity. Conclusions: Sleep fragmentation was associated with tau "
            "accumulation, but confounding by sleep apnoea could not be excluded in this "
            "observational design."
        ),
    ),
    Document(
        pmid="95000224",
        title="Deep brain stimulation targeting in treatment-resistant depression",
        journal="Sample Journal of Neuromodulation",
        year=2024,
        mesh=["depression", "deep brain stimulation", "connectomics"],
        abstract=(
            "Purpose: Response to deep brain stimulation for depression has been inconsistent across "
            "trials. Methods: We used tractography to define individual targets in 96 patients with "
            "treatment-resistant depression. Results: Response at 12 months was 62 percent with "
            "connectome-guided targeting and 34 percent with anatomical targeting in the matched "
            "comparison cohort. Stimulation parameters did not differ between groups. Conclusions: "
            "Individualised connectome-guided targeting was associated with higher response, which "
            "may explain variability in earlier trials."
        ),
    ),
    # ------------------------------------------------------- infectious disease
    Document(
        pmid="95000231",
        title="Carbapenem resistance in hospital-acquired Klebsiella infections",
        journal="Sample Journal of Infectious Diseases",
        year=2024,
        mesh=["antimicrobial resistance", "Klebsiella", "hospital infection"],
        abstract=(
            "Background: Carbapenem-resistant Enterobacterales are an increasing cause of "
            "hospital-acquired infection. Methods: We sequenced 1840 Klebsiella pneumoniae isolates "
            "from 22 hospitals over three years. Results: Carbapenem resistance rose from 8 percent to "
            "17 percent over the period, and a single sequence type accounted for 44 percent of "
            "resistant isolates. Mortality at 30 days was 31 percent with resistant infection and 14 "
            "percent with susceptible infection. Conclusions: Resistance increased and was driven "
            "largely by clonal spread rather than independent acquisition, which favours infection "
            "control over stewardship alone."
        ),
    ),
    Document(
        pmid="95000232",
        title="Antimicrobial stewardship rounds and broad-spectrum prescribing",
        journal="Sample Journal of Hospital Medicine",
        year=2023,
        mesh=["antimicrobial stewardship", "prescribing", "quality improvement"],
        abstract=(
            "Objective: To measure the effect of daily stewardship rounds on antibiotic use. Methods: "
            "A stepped-wedge design introduced pharmacist-led rounds across 11 wards. Results: "
            "Broad-spectrum antibiotic days of therapy fell by 23 percent, and length of stay was "
            "unchanged. Clostridioides difficile incidence fell from 4.8 to 3.1 per 10000 patient "
            "days. Conclusions: Stewardship rounds reduced broad-spectrum use and C. difficile "
            "incidence without lengthening admissions."
        ),
    ),
    Document(
        pmid="95000233",
        title="Rapid molecular diagnostics and time to effective antibiotic therapy",
        journal="Sample Journal of Clinical Microbiology",
        year=2025,
        mesh=["diagnostics", "bacteraemia", "antimicrobial resistance"],
        abstract=(
            "Background: Delays in effective therapy worsen outcomes in bloodstream infection. "
            "Methods: We compared rapid molecular panels against conventional culture in 2240 "
            "episodes of bacteraemia. Results: Median time to effective therapy fell from 28 hours to "
            "11 hours with rapid panels. Mortality at 30 days was 12 percent with rapid testing and 15 "
            "percent with conventional culture, a difference that was not statistically significant. "
            "Conclusions: Rapid panels shortened time to effective therapy, but this cohort was "
            "underpowered for mortality."
        ),
    ),
    Document(
        pmid="95000234",
        title="Wastewater surveillance as an early warning signal for respiratory outbreaks",
        journal="Sample Journal of Public Health",
        year=2024,
        mesh=["surveillance", "epidemiology", "respiratory infection"],
        abstract=(
            "Purpose: Wastewater sampling may detect community transmission before clinical reporting. "
            "Methods: Viral load in wastewater was compared against hospital admissions across 31 "
            "catchments for two seasons. Results: Wastewater signal rose a median of 6 days before "
            "admissions, and the lead time was shorter in catchments with fewer than 50000 residents. "
            "Conclusions: Wastewater surveillance provided a usable early warning signal, with less "
            "reliable lead time in small catchments."
        ),
    ),
    # ------------------------------------------------------------------ metabolic
    Document(
        pmid="95000241",
        title="GLP-1 receptor agonists and weight loss maintenance after discontinuation",
        journal="Sample Journal of Metabolic Medicine",
        year=2024,
        mesh=["obesity", "GLP-1", "weight loss"],
        abstract=(
            "Background: Weight regain after stopping GLP-1 receptor agonists is poorly quantified. "
            "Methods: We followed 1180 adults for 12 months after planned discontinuation. Results: "
            "Participants regained 64 percent of lost weight within one year, and regain was slower in "
            "those who continued structured dietary support. Conclusions: Most weight loss was "
            "regained after discontinuation, so these agents are better framed as long-term therapy "
            "than as a finite course."
        ),
    ),
    Document(
        pmid="95000242",
        title="Continuous glucose monitoring and glycaemic variability in type 1 diabetes",
        journal="Sample Journal of Diabetes Technology",
        year=2025,
        mesh=["diabetes", "continuous glucose monitoring", "glycaemic control"],
        abstract=(
            "Objective: To quantify the effect of continuous glucose monitoring on glycaemic "
            "variability. Methods: 760 adults with type 1 diabetes were randomised to continuous "
            "monitoring or capillary testing for six months. Results: Time in range rose from 52 "
            "percent to 68 percent with continuous monitoring, and severe hypoglycaemia fell by half. "
            "HbA1c difference between arms was 0.4 percentage points. Conclusions: Continuous "
            "monitoring improved time in range and reduced severe hypoglycaemia, with a smaller effect "
            "on HbA1c than on variability."
        ),
    ),
    Document(
        pmid="95000243",
        title="Metabolic dysfunction-associated steatotic liver disease and cardiovascular risk",
        journal="Sample Journal of Hepatology",
        year=2023,
        mesh=["liver disease", "cardiovascular risk", "metabolic syndrome"],
        abstract=(
            "Background: Steatotic liver disease is common and its cardiovascular implications are "
            "contested. Methods: We followed 14200 adults with imaging-defined steatosis for a median "
            "of 8 years. Results: Major cardiovascular events occurred at 11.2 per 1000 person-years "
            "with steatosis and 7.4 per 1000 person-years without, after adjustment for metabolic "
            "syndrome components. Fibrosis stage rather than steatosis grade drove the association. "
            "Conclusions: Steatotic liver disease was associated with cardiovascular events, with "
            "fibrosis as the main driver."
        ),
    ),
    # ------------------------------------------------------------------- genomics
    Document(
        pmid="95000251",
        title="Variant calling concordance across short-read and long-read platforms",
        journal="Sample Journal of Genomics Methods",
        year=2024,
        mesh=["genomics", "sequencing", "variant calling", "bioinformatics"],
        abstract=(
            "Background: Clinical laboratories are adopting long-read sequencing alongside short-read "
            "platforms. Methods: We sequenced 120 reference samples on both platforms and compared "
            "variant calls. Results: Concordance for single nucleotide variants was 99.4 percent, but "
            "fell to 81 percent for insertions and deletions longer than 50 base pairs. Long-read data "
            "resolved 340 structural variants missed by short reads. Conclusions: Platforms agreed "
            "closely for small variants and diverged for structural variation, so platform choice "
            "should follow the variant class of interest."
        ),
    ),
    Document(
        pmid="95000252",
        title="Polygenic risk scores and portability across ancestry groups",
        journal="Sample Journal of Human Genetics",
        year=2025,
        mesh=["genomics", "polygenic risk", "health equity", "GWAS"],
        abstract=(
            "Objective: Polygenic risk scores are derived mostly from European-ancestry cohorts. "
            "Methods: We evaluated 14 published scores across four ancestry groups totalling 92000 "
            "participants. Results: Predictive accuracy in African-ancestry participants was 42 "
            "percent of that observed in European-ancestry participants, and the gap narrowed but did "
            "not close with ancestry-matched tuning. Conclusions: Scores transferred poorly across "
            "ancestry groups, and tuning alone did not close the gap, so diverse discovery cohorts "
            "remain necessary."
        ),
    ),
    Document(
        pmid="95000253",
        title="Automated curation of variant pathogenicity evidence",
        journal="Sample Journal of Molecular Diagnostics",
        year=2024,
        mesh=["variant interpretation", "curation", "bioinformatics", "automation"],
        abstract=(
            "Purpose: Manual variant curation is a bottleneck in diagnostic laboratories. Methods: An "
            "automated evidence-gathering pipeline was compared against expert curation for 2100 "
            "variants. Results: The pipeline reproduced the expert classification for 88 percent of "
            "variants and reduced curation time per variant from 34 minutes to 9 minutes. "
            "Disagreements concentrated in variants with conflicting population frequency evidence. "
            "Conclusions: Automation substantially reduced curation effort, with residual "
            "disagreement concentrated in a definable subset that still needs expert review."
        ),
    ),
    Document(
        pmid="95000254",
        title="Reproducibility of RNA sequencing differential expression pipelines",
        journal="Sample Journal of Genomics Methods",
        year=2023,
        mesh=["RNA sequencing", "reproducibility", "bioinformatics", "differential expression"],
        abstract=(
            "Background: Differential expression results can depend on pipeline choice. Methods: Six "
            "widely used pipelines were applied to the same 48 RNA sequencing datasets. Results: Only "
            "61 percent of differentially expressed genes were shared by all six pipelines, and "
            "agreement was lowest for genes with low expression counts. Conclusions: Pipeline choice "
            "materially affected which genes were called differentially expressed, which argues for "
            "reporting pipeline and version alongside results."
        ),
    ),
    # ------------------------------------------- near neighbours, same topic
    # These compete with the documents above: same field and much of the same
    # vocabulary, different question and different answer. A retriever that only
    # matches the topic will pick the wrong one.
    Document(
        pmid="95000225",
        title="Anti-amyloid therapy in moderate Alzheimer disease",
        journal="Sample Journal of Neurology",
        year=2025,
        mesh=["Alzheimer disease", "amyloid", "monoclonal antibodies", "disease stage"],
        abstract=(
            "Background: Anti-amyloid antibodies are approved for early disease, and their value at "
            "a later stage is unclear. Methods: We randomised 610 participants with moderate "
            "Alzheimer disease to antibody or placebo for 18 months. Results: Amyloid burden fell by "
            "51 centiloids, and the difference in cognitive decline between arms was 0.04 points on "
            "an 18-point scale, which did not reach significance. Brain volume loss was greater in "
            "the treated arm. Conclusions: Plaque removal did not slow decline in moderate disease, "
            "so the benefit seen in early disease does not extend to this stage."
        ),
    ),
    Document(
        pmid="95000244",
        title="GLP-1 receptor agonists and major cardiovascular events",
        journal="Sample Journal of Cardiology",
        year=2025,
        mesh=["GLP-1", "cardiovascular outcomes", "obesity"],
        abstract=(
            "Objective: To assess cardiovascular outcomes with GLP-1 receptor agonists in adults with "
            "obesity and established cardiovascular disease. Methods: 8400 participants were "
            "randomised and followed for a median of 3.4 years. Results: Major adverse cardiovascular "
            "events occurred in 6.1 percent of the treatment arm and 8.3 percent of the placebo arm. "
            "The benefit appeared before most of the weight difference had accrued. Conclusions: "
            "Treatment reduced cardiovascular events, and the early separation of the curves suggests "
            "a mechanism beyond weight loss alone."
        ),
    ),
    Document(
        pmid="95000205",
        title="Serial circulating tumour DNA for treatment response in advanced lung cancer",
        journal="Sample Journal of Thoracic Oncology",
        year=2025,
        mesh=["lung neoplasms", "ctDNA", "treatment monitoring", "liquid biopsy"],
        abstract=(
            "Background: Imaging response assessment lags behind biological response. Methods: "
            "Circulating tumour DNA was measured at baseline and at six weeks in 520 patients "
            "starting systemic therapy for advanced lung cancer. Results: A fall of more than 50 "
            "percent in variant allele frequency at six weeks preceded radiological response by a "
            "median of 9 weeks and predicted progression-free survival. Patients without a molecular "
            "fall had a median progression-free survival of 3.2 months. Conclusions: Serial ctDNA "
            "gave an earlier read on treatment response than imaging in advanced lung cancer."
        ),
    ),
    Document(
        pmid="95000255",
        title="Shrinkage methods for constructing polygenic scores",
        journal="Sample Journal of Statistical Genetics",
        year=2024,
        mesh=["polygenic risk", "statistical methods", "GWAS", "shrinkage"],
        abstract=(
            "Purpose: Polygenic score construction depends on how effect sizes are shrunk. Methods: "
            "We compared five shrinkage approaches across eight traits using the same discovery "
            "summary statistics. Results: Continuous shrinkage priors gave the highest predictive "
            "accuracy for seven of eight traits, outperforming pruning and thresholding by a median "
            "of 11 percent in variance explained. Differences narrowed as discovery sample size grew. "
            "Conclusions: The choice of shrinkage method mattered most when discovery samples were "
            "small, and converged as sample size increased."
        ),
    ),
    Document(
        pmid="95000215",
        title="Direct oral anticoagulants compared with warfarin in atrial fibrillation",
        journal="Sample Journal of Cardiology",
        year=2023,
        mesh=["anticoagulation", "atrial fibrillation", "bleeding"],
        abstract=(
            "Background: Direct oral anticoagulants have largely replaced warfarin, and real-world "
            "comparisons remain useful. Methods: We matched 24000 patients starting a direct oral "
            "anticoagulant with 24000 starting warfarin for atrial fibrillation. Results: Stroke "
            "rates were similar between groups, while major bleeding was 24 percent lower with direct "
            "oral anticoagulants. Gastrointestinal bleeding was slightly higher with one agent. "
            "Conclusions: Direct oral anticoagulants matched warfarin for stroke prevention with less "
            "major bleeding overall, with agent-level differences in gastrointestinal risk."
        ),
    ),
    Document(
        pmid="95000206",
        title="Neurotoxicity after CAR T-cell therapy and its predictors",
        journal="Sample Journal of Cellular Therapy",
        year=2025,
        mesh=["CAR-T", "neurotoxicity", "ICANS", "lymphoma"],
        abstract=(
            "Purpose: Immune effector cell-associated neurotoxicity is distinct from cytokine release "
            "syndrome and less well characterised. Methods: We assessed 420 patients after CAR T-cell "
            "infusion using standardised neurotoxicity grading. Results: Any-grade neurotoxicity "
            "occurred in 32 percent and grade 3 or higher in 11 percent, and peak ferritin was the "
            "strongest laboratory predictor. Onset was a median of 5 days after infusion, later than "
            "cytokine release syndrome. Conclusions: Neurotoxicity followed a different time course "
            "and had different predictors from cytokine release syndrome, so the two need separate "
            "monitoring pathways."
        ),
    ),
    Document(
        pmid="95000235",
        title="Short compared with long antibiotic courses for uncomplicated pneumonia",
        journal="Sample Journal of Infectious Diseases",
        year=2024,
        mesh=["antibiotic duration", "pneumonia", "antimicrobial stewardship"],
        abstract=(
            "Objective: To test whether a shorter antibiotic course is adequate for uncomplicated "
            "community-acquired pneumonia. Methods: 1640 adults were randomised to five or ten days "
            "of therapy after clinical stability. Results: Clinical cure at 30 days was 91 percent "
            "with five days and 92 percent with ten days, meeting the non-inferiority margin. Adverse "
            "events were less frequent in the short-course arm. Conclusions: Five days was "
            "non-inferior to ten for uncomplicated pneumonia and caused fewer adverse events."
        ),
    ),
    Document(
        pmid="95000245",
        title="Continuous glucose monitoring in type 2 diabetes managed without insulin",
        journal="Sample Journal of Diabetes Technology",
        year=2025,
        mesh=["diabetes", "continuous glucose monitoring", "type 2 diabetes"],
        abstract=(
            "Background: Continuous glucose monitoring is established in type 1 diabetes and less "
            "studied in type 2 diabetes without insulin. Methods: 900 adults with type 2 diabetes on "
            "oral agents alone were randomised to intermittent continuous monitoring or usual care "
            "for six months. Results: HbA1c fell by 0.6 percentage points with monitoring and 0.3 "
            "points with usual care. Benefit was concentrated in participants with a baseline HbA1c "
            "above 8.5 percent. Conclusions: Monitoring improved HbA1c modestly in non-insulin "
            "treated type 2 diabetes, mainly in those starting from poorer control."
        ),
    ),
]


def sample_documents() -> list[Document]:
    """A fresh copy of the corpus, so callers cannot mutate module state."""
    return [d.model_copy(deep=True) for d in DOCUMENTS]
