
# Cross-Dataset Research: FR/NFR Requirements Classification

## 1. Research Overview

This research investigates the cross-source generalization of a frozen DistilBERT model for classifying software requirements into Functional Requirements (FR) and Non-Functional Requirements (NFR).

The work extends earlier requirements-classification experiments on the D2 dataset by evaluating the model on a screened D1 population, examining possible cross-source contamination, and investigating semantic ambiguity in the original requirement labels.

The research also examines whether requirements containing mixed functional and non-functional obligations complicate binary classification and performance evaluation.

**Research status:** Exploratory phase completed through Script 60. Final archival closure is assigned to Script 61.

**Next phase:** `research_improvement/`

---

## 2. Dataset

The research uses a unified multi-source software requirements dataset.

### Original dataset

| Property | Value |
|---|---:|
| Total requirements | 8,854 |
| Total sources | 5 |
| Total projects | 164 |
| D1 requirements | 979 |
| D2 requirements | 4,993 |
| D3 requirements | 1,292 |
| D4 requirements | 1,520 |
| D5 requirements | 70 |

The original dataset contains requirement identifiers, project information, source identifiers, requirement text, and original class labels.

Dataset location:

`A Unified Multi-Source Dataset of Software Require/`

The original dataset was not modified during the cross-dataset research.

---

## 3. Previous Research: D2 Model Development

Before beginning this cross-dataset investigation, the research established a binary FR/NFR classification pipeline using D2.

### Previous work

- Explored and audited the multi-source requirements dataset.
- Investigated duplicate requirements and conflicting labels.
- Analyzed source provenance and class distributions.
- Prepared a frozen binary FR/NFR dataset split.
- Developed a DistilBERT classification model.
- Established a reproducible model evaluation baseline.

### Frozen D2 split

| Split | Requirements |
|---|---:|
| Training | 3,378 |
| Validation | 728 |
| Test | 727 |
| Total | 4,833 |

The model used the following configuration:

| Component | Configuration |
|---|---|
| Architecture | DistilBERT |
| Base model | `distilbert/distilbert-base-uncased` |
| Classification | Binary FR/NFR |
| Label mapping | FR = 0, NFR = 1 |
| Maximum sequence length | 96 |
| Seed | 42 |

### Historical D2 performance

| Metric | Result |
|---|---:|
| Accuracy | 89.27% |
| Macro-F1 | 88.04% |

Frozen checkpoint:

`final_model/model/distilbert_seed42/`

Frozen split:

`dataset_exploration/outputs/validated/54_d2_v11_frozen_split_manifest.csv`

These results provide the historical baseline for the cross-source analysis.

**Limitation:** Although the checkpoint artifacts were frozen and verified using checksums, the exact historical checkpoint-training execution identity has not been independently established.

---

## 4. New Research: D1 Cross-Dataset Investigation

The new research was performed in:

`cross_dataset_research/`

The objective was to determine how the existing D2-trained classifier behaves on requirements from a different dataset source and whether semantic overlap or label ambiguity could affect the interpretation of its results.

### Stage A: Data provenance and contamination screening

The research investigated D1 and D2 relationships before running external classifier inference.

Completed activities included:

- D1 source provenance and label analysis.
- Candidate filtering and screening.
- Exact and normalized requirement overlap checks.
- Retrieval-based semantic similarity inspection.
- Review of potential D1-D2 requirement equivalence.
- Preparation of versioned evaluation populations.

A residual sample of 60 D1 requirements was examined against five retrieved D2 neighbors per requirement.

**Semantic review coverage:** 300 D1-D2 candidate pairs.

| Provisional relationship | Pairs |
|---|---:|
| Same requirement | 4 |
| Materially related | 74 |
| Distinct | 130 |
| Unrelated | 92 |
| Total | 300 |

The four provisionally equivalent pairs involved two distinct D1 requirements:

- `RQP0080402`
- `RQP0100496`

These were identified through AI-assisted semantic assessment. Their equivalence was not independently confirmed by human reviewers.

The screening did not establish complete semantic independence between D1 and D2.

### Stage B: Frozen evaluation population

Two versioned D1 evaluation populations were prepared.

| Population | FR | NFR | Total |
|---|---:|---:|---:|
| Original screened P3 | 148 | 220 | 368 |
| Sensitivity P3 | 148 | 218 | 366 |

The sensitivity population excludes the two D1 candidates identified as provisionally equivalent to D2 requirements.

The original 368-record population was preserved.

### Stage C: Technical readiness and authorization

Scripts 47-49 performed the technical readiness checks and recorded explicit authorization for exploratory inference.

Verified settings included:

- Frozen DistilBERT checkpoint and label mapping.
- Original D1 requirement texts.
- Tokenizer compatibility.
- Maximum sequence length of 96.
- Model and population SHA-256 checksums.
- No requirement text truncation in the screened population.

Only a limited exploratory evaluation was authorized. Independent external-test approval was not granted.

---

## 5. Frozen Cross-Dataset Model Evaluation

Script 50 performed one frozen inference pass over all 368 screened D1 requirements.

The sensitivity analysis was calculated by filtering the same predictions, without running the model a second time.

### Performance results

| Metric | D2 historical | D1 original | D1 sensitivity |
|---|---:|---:|---:|
| Accuracy | 89.27% | 82.61% | 82.51% |
| Macro-F1 | 88.04% | 82.33% | 82.26% |

The descriptive D1 versus historical D2 differences were:

- Accuracy: approximately -6.66 percentage points.
- Macro-F1: approximately -5.71 percentage points.

These differences indicate lower observed performance against the original D1 labels. They do not independently establish the cause of the performance gap.

### Original D1 confusion matrix

| Actual / Predicted | FR | NFR |
|---|---:|---:|
| FR | 129 | 19 |
| NFR | 45 | 175 |

Results:

- Correct predictions: 304/368.
- Apparent errors: 64.
- FR recall: 87.16%.
- NFR recall: 79.55%.
- NFR predicted as FR: 45 cases.

The primary disagreement pattern was NFR requirements classified as FR.

### Contamination sensitivity

Both provisionally overlapping D1 requirements were predicted correctly.

Removing them produced:

- Original population: 304/368 correct.
- Sensitivity population: 302/366 correct.
- Remaining apparent errors: 64.

The sensitivity exclusion slightly reduced accuracy and macro-F1.

This result applies only to the two identified candidates and does not prove that other semantic overlaps are absent.

---

## 6. Classification Error Analysis

Script 51 investigated the 64 apparent classifier errors.

| Error direction | Count | Error rate within original class |
|---|---:|---:|
| FR predicted as NFR | 19 | 12.84% |
| NFR predicted as FR | 45 | 20.45% |

Of the 64 apparent errors, 48 had predicted-class softmax confidence of at least 90%.

Among the 45 NFR-to-FR disagreements, 39 had confidence of at least 90%.

These results motivated a closer examination of the original requirement labels. High softmax confidence does not establish that a prediction is correct.

---

## 7. AI-Assisted Semantic Label Audit

Scripts 52-58 investigated possible semantic ambiguity using GPT-6.

This was an AI-generated semantic assessment, not independent human labeling or verified ground truth.

### Initial error review

All 64 model-label disagreements were examined.

| Provisional assessment | Requirements |
|---|---:|
| Model label more defensible | 21 |
| Original label more defensible | 18 |
| Both labels defensible | 25 |

### Expanded assessment

To investigate cases where the model agreed with the original label, an additional stratified random sample of 80 requirements was selected from the 304 model-label agreements.

The resulting semantic audit included:

- All 64 model-label disagreements.
- 34 of 129 FR agreements.
- 46 of 175 NFR agreements.
- Total: 144 assessed requirements.

A four-category semantic taxonomy was used:

- **FR:** Functional behavior, operation, service, or capability.
- **NFR:** Quality attribute, quality constraint, implementation constraint, or system restriction.
- **MIXED:** Contains substantive functional and non-functional obligations.
- **UNCERTAIN:** Insufficient information to assign a reliable category.

### Observed AI classifications

| AI classification | Count | Percentage |
|---|---:|---:|
| FR | 63 | 43.75% |
| NFR | 42 | 29.17% |
| MIXED | 39 | 27.08% |
| UNCERTAIN | 0 | 0.00% |

The sample was not a simple random sample of all 368 records. Its observed percentages are therefore not population prevalence estimates.

### Sampling-weighted estimates

The analysis accounted for unequal sampling probabilities.

| Measure | Weighted estimate | Approximate 95% interval |
|---|---:|---:|
| AI-assessed FR | 42.94% | 38.80%-47.08% |
| AI-assessed NFR | 33.51% | 27.75%-39.27% |
| AI-assessed MIXED | 23.54% | 17.33%-29.76% |
| AI binary disagreement with original label | 9.08% | 6.13%-12.03% |
| AI binary agreement with original label | 67.38% | 60.92%-73.83% |

These intervals reflect sampling uncertainty conditional on the recorded AI judgments.

They do not include uncertainty caused by AI assessment errors or disagreement over the labeling codebook.

The estimated 9.08% binary disagreement is not a verified dataset label-error rate.

### Internal AI consistency audit

Scripts 52 and 55 were compared for the 64 shared disagreement records.

| Outcome | Count |
|---|---:|
| Same binary preference | 37 |
| Category difference | 2 |
| Not directly comparable | 25 |
| Strict binary preference reversal | 0 |

These results describe internal consistency between two assessment schemes from the same AI assessor. They are not independent inter-rater reliability measurements.

---

## 8. Research Questions

Script 60 froze the post-analysis exploratory research design.

**RQ1:** How does the frozen DistilBERT classifier perform on screened D1 requirements compared with its historical D2 evaluation?

**RQ2:** What is the sampling-weighted distribution of provisional AI semantic labels in the screened D1 population?

**RQ3:** What exploratory association exists between AI-assessed semantic categories and model-original label disagreement?

RQ1 and RQ2 have descriptive exploratory results.

RQ3 remains proposed for follow-up analysis.

The study was not prospectively preregistered, as the D1 evaluation outcomes were already known when the research questions were formally frozen.

---

## 9. Main Findings

1. **Cross-source performance:** The frozen classifier achieved 82.61% accuracy and 82.33% macro-F1 on the screened D1 population, below its historical D2 evaluation results.

2. **Classification asymmetry:** NFR-to-FR disagreements accounted for 45 of the 64 apparent classification errors.

3. **Overlap sensitivity:** Removing two provisionally equivalent D1 candidates produced minimal changes in reported performance.

4. **Semantic ambiguity:** The sampling-weighted AI assessment estimated that approximately 23.54% of the screened population would receive a MIXED designation under the adopted codebook.

5. **Potential labeling inconsistencies:** The AI binary classification differed from the original label for an estimated 9.08% of the screened population. This does not establish actual labeling errors.

6. **Evaluation reliability:** Semantic overlap, taxonomy differences, and incomplete ground-truth verification remain important threats to the interpretation of cross-source performance.

Together, these findings motivate additional controlled experiments. They do not establish that semantic ambiguity caused the historical D2-to-D1 performance difference.

---

## 10. Research Workflow and Key Artifacts

The research followed a sequential, versioned workflow.

| Scripts | Main activity |
|---|---|
| 01-31 | Initial cross-source exploration, provenance and candidate screening |
| 32-36 | Frozen D1 protocol and technical governance |
| 37-45 | Residual semantic-neighbor review and consolidation |
| 46 | Original and sensitivity population governance |
| 47 | Technical evaluation readiness audit |
| 48-49 | Evaluation protocol freeze and exploratory authorization |
| 50 | Frozen DistilBERT D1 evaluation |
| 51 | Classification error diagnostics |
| 52 | Qualitative AI review of apparent errors |
| 53-54 | Blinded review preparation and agreement sampling |
| 55 | AI semantic assessment of 144 requirements |
| 56 | Sampling-weighted semantic audit |
| 57 | Internal AI consistency audit |
| 58 | Sampling-uncertainty estimation |
| 59 | Research evidence synthesis |
| 60 | Research-question and design freeze |
| 61 | Final research closure and artifact inventory |

### Important research files

```text
cross_dataset_research/
├── README.md
├── configs/
│   ├── 48_d1_evaluation_protocol_v1.json
│   ├── 49_d1_exploratory_authorization_v1.json
│   └── 60_d1_research_design_v1.json
├── scripts/
│   ├── 50_d1_frozen_exploratory_evaluation.py
│   ├── 55_d1_ai_semantic_assessment.py
│   ├── 58_d1_sampling_uncertainty.py
│   ├── 59_d1_research_evidence_synthesis.py
│   ├── 60_d1_research_design_freeze.py
│   └── 61_d1_research_phase_closure.py
└── outputs/
    ├── tables/
    │   ├── 50_d1_p3_368_predictions.csv
    │   ├── 50_d1_p3_366_sensitivity_predictions.csv
    │   ├── 55_d1_ai_semantic_assessments.csv
    │   ├── 56_d1_semantic_audit_joined.csv
    │   └── 58_d1_semantic_sampling_intervals.csv
    └── reports/
        ├── 50_d1_frozen_exploratory_evaluation.json
        ├── 58_d1_sampling_uncertainty.json
        ├── 59_d1_research_evidence_synthesis.json
        └── 60_d1_research_design_v1.txt
```

Other intermediate artifacts and audit reports remain in their respective folders.

---

## 11. Reproducibility and Research Integrity

The research used:

- Python and PyTorch.
- Hugging Face Transformers.
- Scikit-learn for classification metrics.
- Pandas and NumPy for data processing.
- SHA-256 artifact checksums.
- Frozen candidate populations.
- Fixed random seeds where applicable.
- Versioned evaluation and authorization records.

The D1 exploratory inference was performed once using the frozen DistilBERT checkpoint, with a batch size of 16 and maximum sequence length of 96.

The 366-record sensitivity evaluation reused the same classifier predictions.

No model training was performed during the D1 evaluation and semantic audit stages.

The original dataset labels, frozen model artifacts, and original evaluation populations were preserved.

### Important limitations

- Complete semantic independence between D1 and D2 is not established.
- The historical checkpoint training execution identity is not independently verified.
- D1 original labels lack independent ground-truth validation.
- Semantic assessments were produced by a single AI model.
- Sampling intervals do not measure AI-assessment uncertainty.
- Mixed requirements lie outside the frozen binary classification taxonomy.
- The historical D2 comparison is descriptive rather than causal.
- The screened D1 population is not an independently approved external test.
- No corrected model accuracy or macro-F1 was established.

These limitations must be retained in subsequent reports and publications.

---

## 12. Research Closure and Next Phase

The cross-dataset exploratory research has been documented through Script 60, with Script 61 designated for the final integrity and closure checkpoint.

The next phase will be developed separately in:

`~/THESIS_DATASET_2/research_improvement/`

### Planned next-phase work

1. Verify training-data and checkpoint provenance.
2. Establish additional classical and transformer baselines.
3. Develop controlled experiments addressing cross-source generalization.
4. Investigate ambiguity-aware requirements classification.
5. Evaluate on independently screened sources and projects.
6. Perform repeated-seed comparisons and ablation studies.
7. Strengthen the statistical evaluation and reproducibility package.
8. Prepare a research manuscript with claims supported by independent evidence.

The next phase will use the existing results as historical reference without changing or overwriting the frozen exploratory experiments.

---

## 13. Final Status

**Phase:** D1 Cross-Dataset Exploratory Research

**Completed analyses:** Scripts 01-60

**Final closure checkpoint:** Script 61

**Frozen D1 accuracy:** 82.61%

**Frozen D1 macro-F1:** 82.33%

**AI-assessed MIXED prevalence:** 23.54%, sampling-weighted estimate

**Independent external-test validation:** Not established

**Next workspace:** `research_improvement/`

This repository preserves the exploratory evidence, methodological decisions, limitations, and reproducibility records for the next stage of the research.
