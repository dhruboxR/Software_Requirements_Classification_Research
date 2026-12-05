
# Software Requirements Classification Research

**Functional Requirements (FR) and Non-Functional Requirements (NFR) classification using classical machine learning, deep learning, and cross-dataset evaluation.**

This repository documents a multi-stage research workflow investigating automated software requirements classification.

The research began with dataset exploration, source and label verification, duplicate-aware preparation, classical machine learning, neural network experiments, and transformer-based classification. A frozen DistilBERT model was selected and evaluated on the D2 dataset.

The research was subsequently extended to investigate **cross-source generalization, potential dataset contamination, semantic label ambiguity, and evaluation reliability** using requirements from D1.

The next phase will focus on controlled experimental improvements, independent replication, and stronger evidence for publication.

## Research at a Glance

| Item | Description |
|---|---|
| Research domain | Software Requirements Engineering |
| Classification task | Functional Requirements (FR) vs Non-Functional Requirements (NFR) |
| Original dataset | 8,854 requirements from five sources (D1–D5) |
| Selected training source | D2, originally 4,993 requirements |
| Final D2 research dataset | 4,833 requirements |
| Frozen D2 split | 3,378 train / 728 validation / 727 test |
| Models investigated | Classical ML, TextCNN, BiLSTM, DistilBERT, BERT, RoBERTa |
| Selected model | DistilBERT, seed 42 |
| D2 held-out accuracy | **89.27%** |
| D2 held-out macro-F1 | **88.04%** |
| D1 exploratory accuracy | **82.61%** |
| D1 exploratory macro-F1 | **82.33%** |
| D1 screened evaluation population | 368 requirements |
| AI semantic audit | 144 requirements |
| AI-assessed MIXED estimate | **23.54%**, sampling-weighted |
| AI binary-label disagreement estimate | **9.08%**, sampling-weighted |
| Research status | Original modeling and D1 exploratory investigation completed |
| Next phase | `research_improvement/` |

---

## 1. Dataset and Research Preparation

The research uses *A Unified Multi-Source Dataset of Software Requirements*, containing 8,854 records collected from five constituent sources.

### Dataset distribution

| Source | Requirements |
|---|---:|
| D1 | 979 |
| D2 | 4,993 |
| D3 | 1,292 |
| D4 | 1,520 |
| D5 | 70 |
| **Total** | **8,854** |

The original dataset contains requirement identifiers, project metadata, dataset source information, requirement text, and class labels.

The combined dataset was examined for:

- Missing values and malformed records.
- Label distributions and taxonomy consistency.
- Exact and normalized duplicate requirements.
- Conflicting labels for similar or identical texts.
- Project and source provenance.
- Potential overlap between sources.
- Suitability for binary FR/NFR classification.

The entire combined dataset was **not** used directly to train and test the final classifier.

Following the preparation and quality-review process, D2 was selected for the initial modeling research.

Detailed documentation: [Dataset Exploration](dataset_exploration/README.md).

---

## 2. Original Research: D2 Classification

### Frozen D2 v1.1 dataset

The final D2 dataset contained 4,833 requirements after filtering and quality review.

| Partition | FR | NFR | Total |
|---|---:|---:|---:|
| Training | 2,224 | 1,154 | 3,378 |
| Validation | 489 | 239 | 728 |
| Held-out test | 488 | 239 | 727 |
| **Total** | **3,201** | **1,632** | **4,833** |

The frozen split separated recorded similarity groups to reduce related-text leakage between partitions.

However, complete independence at the original-project level has not been established.

The held-out D2 test set was reserved for evaluation of the selected frozen model rather than checkpoint selection or post-test threshold tuning.

### Classical machine learning experiments

The first modeling stage investigated TF-IDF representations and several classical machine learning methods, including:

- Logistic Regression.
- Linear Support Vector Machines.
- RBF Support Vector Machines.
- Additional conventional classification methods.

Experiments examined feature representations, grouped cross-validation, model performance, and threshold behavior.

Detailed documentation: [Classical Machine Learning](research_modeling/README.md).

### Deep learning experiments

The subsequent stage investigated neural and transformer-based models:

- TextCNN.
- BiLSTM.
- DistilBERT.
- BERT-base.
- RoBERTa-base.

Transformer comparisons included three random seeds.

#### Transformer validation comparison

| Model | Mean NFR F1 (3 seeds) | Standard deviation |
|---|---:|---:|
| **DistilBERT** | **0.8634** | **0.0036** |
| BERT-base | 0.8590 | 0.0096 |
| RoBERTa-base | 0.8557 | 0.0050 |

These results were measured on the validation data.

DistilBERT achieved the highest mean NFR F1 among these experiments, although the small differences do not establish statistically significant superiority.

The original DistilBERT seed-42 checkpoint was selected and frozen before final test evaluation.

Detailed documentation: [Deep Learning Research](deep_learning_research/README.md).

---

## 3. Final Frozen DistilBERT Evaluation

### Model configuration

| Component | Configuration |
|---|---|
| Architecture | DistilBERT |
| Base checkpoint | `distilbert/distilbert-base-uncased` |
| Classification | Binary FR/NFR |
| Label mapping | FR = 0, NFR = 1 |
| Maximum sequence length | 96 |
| Random seed | 42 |
| NFR decision threshold | 0.50 |
| Test population | 727 D2 requirements |

### Final D2 held-out test results

| Metric | Result |
|---|---:|
| **Accuracy** | **89.27%** |
| Balanced accuracy | 88.70% |
| **Macro-F1** | **88.04%** |
| Weighted F1 | 89.36% |
| NFR precision | 81.57% |
| NFR recall | 87.03% |
| NFR F1 | 84.21% |
| Average precision | 88.06% |
| ROC AUC | 93.87% |

#### D2 confusion matrix

| Actual / Predicted | FR | NFR |
|---|---:|---:|
| FR | 441 | 47 |
| NFR | 31 | 208 |

**Correct predictions: 649 of 727 requirements.**

### Evaluation figures

The figures below were generated from the saved final test predictions.

| Confusion matrix | Per-class precision, recall and F1 |
|---|---|
| ![Final test confusion matrix](final_model/outputs/figures/02_confusion_matrix.png) | ![Final test per-class metrics](final_model/outputs/figures/02_per_class_metrics.png) |

| Precision-recall curve | ROC curve |
|---|---|
| ![Final test precision-recall curve](final_model/outputs/figures/02_precision_recall_curve.png) | ![Final test ROC curve](final_model/outputs/figures/02_roc_curve.png) |

Additional figures and reports are located under [`final_model/outputs/`](final_model/outputs/).

Detailed documentation: [Final Model](final_model/README.md).

---

## 4. New Research: Cross-Dataset Generalization

**Research folder:** [`cross_dataset_research/`](cross_dataset_research/README.md)

After completing the original D2 modeling research, the study was extended to evaluate how the frozen model behaves on requirements from a different dataset source.

The investigation focused on:

1. Cross-source independence and contamination risks.
2. Generalization from D2 to D1.
3. FR/NFR classification errors.
4. Semantic ambiguity in requirement labels.
5. Reliability of exploratory evaluation conclusions.

The original DistilBERT checkpoint remained frozen throughout this investigation.

### D1 provenance and overlap screening

D1 contains 979 requirements.

Before classifier inference, the research examined source provenance, potential text overlap, semantic similarity, and candidate suitability.

A residual sample of 60 D1 requirements was compared against five retrieved D2 neighbors per candidate, resulting in 300 AI-assessed requirement pairs.

| Provisional semantic relationship | Pairs |
|---|---:|
| Same requirement | 4 |
| Materially related | 74 |
| Distinct | 130 |
| Unrelated | 92 |
| **Total** | **300** |

Four provisionally equivalent pairs involved two distinct D1 requirements:

- `RQP0080402`
- `RQP0100496`

These were provisional AI judgments, not independently verified contamination findings.

Retrieval of five neighbors per candidate does not guarantee detection of every possible cross-source equivalent.

### Frozen D1 evaluation populations

Two versioned populations were prepared.

| Population | FR | NFR | Total |
|---|---:|---:|---:|
| Original screened D1 P3 | 148 | 220 | 368 |
| Sensitivity population | 148 | 218 | 366 |

The sensitivity population excludes the two provisionally equivalent D1 requirements.

Both populations were frozen before classifier inference.

### Technical verification

The evaluation readiness stage verified:

- Frozen model architecture and label mapping.
- Original requirement text preservation.
- SHA-256 checksums of important artifacts.
- Frozen tokenizer compatibility.
- Maximum input length of 96 tokens.
- Zero truncations across the original 368 D1 requirements.
- No changes to the checkpoint or evaluation populations.

The evaluation was explicitly authorized for **exploratory inference only**.

It was not certified as an independently validated external test.

---

## 5. D1 Cross-Dataset Evaluation Results

The frozen DistilBERT was evaluated once on the original 368 D1 requirements.

The sensitivity results were calculated using the same saved predictions.

### Performance comparison

| Metric | Historical D2 test | D1 original | D1 sensitivity |
|---|---:|---:|---:|
| Accuracy | **89.27%** | **82.61%** | 82.51% |
| Macro-F1 | **88.04%** | **82.33%** | 82.26% |

The descriptive performance differences between historical D2 and exploratory D1 were:

- Accuracy: approximately **-6.66 percentage points**.
- Macro-F1: approximately **-5.71 percentage points**.

These results indicate lower observed classification performance against the original D1 labels.

They do not establish whether the difference resulted from source variation, label inconsistencies, requirement composition, or other factors.

### D1 confusion matrix

| Actual / Predicted | FR | NFR |
|---|---:|---:|
| FR | 129 | 19 |
| NFR | 45 | 175 |

| Metric | D1 result |
|---|---:|
| Correct predictions | 304 / 368 |
| Apparent classification errors | 64 |
| FR recall | 87.16% |
| NFR recall | 79.55% |
| NFR predicted as FR | 45 |
| FR predicted as NFR | 19 |

The dominant disagreement pattern was **NFR predicted as FR**, representing 70.31% of the 64 apparent errors.

### Sensitivity experiment

Both provisionally overlapping D1 requirements were predicted correctly.

Removing them produced:

- Original population: 304/368 correct.
- Sensitivity population: 302/366 correct.
- Apparent errors remaining: 64.

The small metric change indicates that removing these two candidates did not materially alter the descriptive results.

It does not establish that all other cross-source contamination risks are absent.

---

## 6. Classification Error and Semantic Ambiguity Analysis

The 64 apparent errors were examined to determine whether some disagreements might involve ambiguous or inconsistent original labels.

### Error confidence analysis

| Error direction | Count | Mean predicted-class confidence |
|---|---:|---:|
| FR predicted as NFR | 19 | 84.26% |
| NFR predicted as FR | 45 | 94.71% |

A total of 48 apparent errors had predicted-class softmax confidence of at least 90%.

Among the 45 NFR-to-FR disagreements, 39 had confidence of at least 90%.

These confidence values are not calibrated measures of correctness.

### Initial GPT-6 semantic review

GPT-6 provisionally examined all 64 model-label disagreements.

| Provisional judgment | Count |
|---|---:|
| Model label more defensible | 21 |
| Original label more defensible | 18 |
| Both labels defensible | 25 |

These judgments suggested possible ambiguity or label inconsistency but did not establish verified label errors.

### Expanded 144-requirement assessment

A broader semantic audit was subsequently prepared using:

- All 64 model-label disagreements.
- A stratified random sample of 80 model-label agreements.
- 34 FR agreement cases sampled from 129.
- 46 NFR agreement cases sampled from 175.

The 144 requirements were classified by GPT-6 using four categories:

| Label | Definition |
|---|---|
| FR | Functional behavior or system capability |
| NFR | Quality attribute or implementation/system constraint |
| MIXED | Substantive functional and non-functional obligations |
| UNCERTAIN | Insufficient evidence for reliable classification |

#### Observed AI assessment

| AI label | Count | Percentage |
|---|---:|---:|
| FR | 63 | 43.75% |
| NFR | 42 | 29.17% |
| MIXED | 39 | 27.08% |
| UNCERTAIN | 0 | 0.00% |
| **Total** | **144** | **100%** |

The 144 reviewed requirements were not a simple random sample of the entire D1 evaluation population.

### Sampling-weighted semantic estimates

The analysis used the recorded inclusion probabilities to account for the sampling design.

| Measure | Weighted estimate | Approximate 95% interval |
|---|---:|---:|
| AI-assessed FR | 42.94% | 38.80%-47.08% |
| AI-assessed NFR | 33.51% | 27.75%-39.27% |
| **AI-assessed MIXED** | **23.54%** | **17.33%-29.76%** |
| AI binary label differs from original | 9.08% | 6.13%-12.03% |
| AI binary label matches original | 67.38% | 60.92%-73.83% |

The confidence intervals quantify sampling uncertainty conditional on the recorded AI judgments.

They do not quantify semantic assessment uncertainty or establish verified ground truth.

The estimated 9.08% disagreement is **not a verified label-error rate**.

### Internal AI consistency

Two GPT-6 assessment schemes were compared for the same 64 apparent classification errors.

| Comparison outcome | Count |
|---|---:|
| Same binary preference | 37 |
| Category difference | 2 |
| Not directly comparable | 25 |
| Strict binary preference reversals | 0 |

The zero-reversal finding indicates no strict preference reversal under the comparison rules.

It does not establish independent inter-rater reliability because both reviews originated from the same AI system.

---

## 7. Research Findings

The completed research supports the following exploratory findings.

**Finding 1: Lower observed cross-source performance**

The frozen DistilBERT achieved 82.33% macro-F1 on the screened D1 population, compared with 88.04% on the historical D2 test set.

**Finding 2: Asymmetric classification disagreements**

Of the 64 apparent D1 classification errors, 45 involved requirements labeled NFR but predicted as FR.

**Finding 3: Limited impact of identified provisional overlaps**

Excluding two provisionally equivalent requirements caused only a small change in the reported performance metrics.

**Finding 4: Potential prevalence of mixed requirements**

The sampling-weighted AI audit estimated that 23.54% of the screened D1 population would receive a MIXED designation under the adopted semantic codebook.

**Finding 5: Potential binary-label inconsistency**

The weighted AI audit estimated 9.08% binary disagreement with the original labels.

These findings are exploratory. They do not establish that the original labels are incorrect or that semantic ambiguity caused the lower D1 performance.

---

## 8. Research Questions

The cross-dataset investigation was consolidated into three research questions.

**RQ1:** How does frozen DistilBERT performance on screened D1 compare descriptively with historical D2 test performance?

**RQ2:** What is the sampling-weighted distribution of provisional AI semantic labels in the screened D1 population?

**RQ3:** What exploratory association exists between AI-assessed semantic categories and model-original label disagreement?

RQ1 and RQ2 have descriptive exploratory results.

RQ3 is retained for controlled follow-up investigation.

The research design was frozen after the exploratory outcomes were known and is therefore not a prospective preregistration.

---

## 9. Complete Research Workflow

| Stage | Folder | Research activities |
|---|---|---|
| 1. Dataset exploration | [`dataset_exploration/`](dataset_exploration/README.md) | Source inventory, data quality, label taxonomy, duplicates, provenance, frozen D2 dataset and splits |
| 2. Classical ML research | [`research_modeling/`](research_modeling/README.md) | TF-IDF features, Logistic Regression, SVM and other baseline experiments |
| 3. Deep learning research | [`deep_learning_research/`](deep_learning_research/README.md) | TextCNN, BiLSTM, DistilBERT, BERT, RoBERTa, multi-seed validation |
| 4. Final model evaluation | [`final_model/`](final_model/README.md) | Frozen DistilBERT evaluation, final test metrics, figures, artifact verification |
| 5. Cross-dataset research | [`cross_dataset_research/`](cross_dataset_research/README.md) | D1 screening, semantic overlap assessment, frozen cross-source evaluation, error analysis, AI semantic audit and uncertainty estimation |
| 6. Research improvement | `research_improvement/` | Planned independent replication, comparative evaluation and controlled modeling improvements |

### Cross-dataset script milestones

| Scripts | Main task |
|---|---|
| 01-36 | D1 source inspection, screening, frozen protocol and governance |
| 37-45 | Semantic-neighbor retrieval and provisional overlap review |
| 46-49 | Sensitivity population, readiness checks, protocol and authorization |
| 50 | Frozen D1 DistilBERT inference |
| 51-52 | Error diagnostics and AI qualitative review |
| 53-54 | Review packet preparation and stratified sampling |
| 55-56 | AI semantic classification and sampling-weighted audit |
| 57-58 | AI consistency and sampling uncertainty |
| 59-60 | Evidence synthesis and research design |
| 61 | Final archival closure checkpoint |

---

## 10. Repository Structure

```text
.
├── A Unified Multi-Source Dataset of Software Require/
│   ├── Original Datasets/
│   ├── Original Datasets.zip
│   ├── Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv
│   └── Software Requirement Dataset (SR vs NSR) - After the Processing.csv
│
├── dataset_exploration/
│   ├── Docs/
│   ├── outputs/
│   ├── scripts_1/
│   ├── scripts_2/
│   ├── scripts_3/
│   ├── scripts_4/
│   └── README.md
│
├── research_modeling/
│   ├── Docs/
│   ├── outputs/
│   ├── scripts/
│   └── README.md
│
├── deep_learning_research/
│   ├── checkpoints/
│   ├── Docs/
│   ├── logs/
│   ├── models/
│   ├── outputs/
│   ├── scripts/
│   └── README.md
│
├── final_model/
│   ├── configs/
│   ├── logs/
│   ├── model/
│   ├── outputs/
│   ├── scripts/
│   └── README.md
│
├── cross_dataset_research/
│   ├── configs/
│   ├── outputs/
│   │   ├── reports/
│   │   └── tables/
│   ├── scripts/
│   └── README.md
│
├── research_improvement/        # Planned next phase
│
├── .gitignore
└── README.md
```

This is a condensed view of the local research workspace.

Large datasets, model checkpoints, selected prediction files, and other research artifacts may be excluded from the public Git repository.

---

## 11. Reproducibility

The experiments used Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy, and related tools.

The research maintains:

- Versioned Python scripts and research configurations.
- Frozen dataset split manifests.
- Source and candidate membership checks.
- SHA-256 artifact integrity records.
- Saved model predictions and evaluation summaries.
- Fixed random seeds where applicable.
- Documented model-selection decisions.
- Separate validation and test evaluation stages.
- Explicit exploratory evaluation authorization.
- Sampling probabilities and weights for semantic auditing.

The original final-model archive is recorded in:

`final_model/outputs/reports/04_final_research_archive.json`

The cross-dataset research evidence is summarized in:

`cross_dataset_research/outputs/reports/59_d1_research_evidence_synthesis.json`

The research design is recorded in:

`cross_dataset_research/configs/60_d1_research_design_v1.json`

The final cross-dataset closure manifest is produced by Script 61, once executed.

### Data and model availability

The original multi-source dataset is maintained locally. Reproducing the complete pipeline requires obtaining the dataset independently and respecting the applicable usage and redistribution terms.

Model weights in `deep_learning_research/checkpoints/` and `final_model/model/` may be excluded from Git.

Consequently, the public repository may preserve code and results without containing the full datasets or trained checkpoints.

Dependency versions and checkpoint-training provenance require additional verification before claiming complete end-to-end reproducibility.

---

## 12. Limitations

The current research has several limitations.

1. D2 similarity-group separation does not independently establish project-level split independence.
2. The historical DistilBERT checkpoint-training execution identity remains independently unverified.
3. Complete D1-D2 semantic independence has not been established.
4. The screened D1 population is an exploratory evaluation set, not an independently verified external benchmark.
5. The historical D2 and exploratory D1 comparisons are descriptive rather than causal.
6. The original FR/NFR labels have not received independent ground-truth validation.
7. Semantic label assessments were generated by GPT-6 and are provisional.
8. AI sampling intervals do not account for systematic AI-assessment errors.
9. Some requirements contain both functional and non-functional obligations.
10. No corrected accuracy or macro-F1 based on AI-proposed labels has been established.

These limitations should be preserved when interpreting or publishing the research results.

---

## 13. Next Phase: Research Improvement

The next research phase will be conducted in a separate workspace:

`research_improvement/`

### Planned objectives

**1. Provenance verification**

Audit historical training data, checkpoint lineage, project relationships, and possible cross-source overlap.

**2. Comparative modeling**

Establish controlled classical and transformer baselines using reproducible training and evaluation protocols.

**3. Generalization improvement**

Investigate approaches to improving performance across independent requirement sources and projects.

**4. Semantic ambiguity handling**

Explore classification strategies that can account for requirements containing mixed functional and non-functional obligations.

**5. Stronger validation**

Evaluate on additional independently screened sources, with fixed test populations and prespecified metrics.

**6. Statistical and experimental robustness**

Conduct repeated-seed experiments, ablation studies, error analysis, and suitable statistical comparisons.

**7. Research publication**

Develop a clearly defined contribution, reproducibility package, related-work comparison, and research manuscript.

The original datasets, frozen evaluation splits, checkpoint, and historical results will be preserved as reference artifacts.

---

## 14. Current Research Status

| Research stage | Status |
|---|---|
| Dataset exploration | Completed |
| Classical ML experiments | Completed |
| Deep learning experiments | Completed |
| Final frozen D2 evaluation | Completed |
| D1 provenance screening | Completed |
| D1 exploratory evaluation | Completed |
| AI semantic audit | Completed |
| Sampling uncertainty estimation | Completed |
| Research evidence synthesis | Completed |
| Post-analysis research design | Frozen |
| Final exploratory archive | Script 61 checkpoint |
| Research improvement | Next phase |
| Independent external validation | Not established |
| Research manuscript | Not finalized |

**Current working research direction:**

*Cross-Source Software Requirements Classification and Semantic Label Ambiguity*

The completed experiments provide a reproducible exploratory foundation for investigating cross-source generalization and the reliability of binary FR/NFR classification.

The next phase will focus on improving experimental validity, testing new hypotheses, and generating stronger evidence suitable for research publication.

---

## Detailed Documentation

- [Dataset exploration and frozen D2 split](dataset_exploration/README.md)
- [Classical machine learning experiments](research_modeling/README.md)
- [Deep learning experiments and model selection](deep_learning_research/README.md)
- [Final DistilBERT evaluation and figures](final_model/README.md)
- [D1 cross-dataset generalization and semantic audit](cross_dataset_research/README.md)
