
#!/usr/bin/env python3
"""
SCRIPT 60: RESEARCH QUESTIONS AND DESIGN FREEZE

Records a post-analysis research plan derived from
Scripts 50-59.

No inference, training, relabeling, or new statistics.

This is NOT prospective preregistration because the
D1 exploratory outcomes are already known.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

SOURCES = {
    "evaluation50":
        REPORTS / "50_d1_frozen_exploratory_evaluation.json",
    "audit56":
        REPORTS / "56_d1_sampling_weighted_semantic_audit.json",
    "consistency57":
        REPORTS / "57_d1_ai_review_consistency.json",
    "uncertainty58":
        REPORTS / "58_d1_sampling_uncertainty.json",
    "synthesis59":
        REPORTS / "59_d1_research_evidence_synthesis.json",
}

OUT_JSON = CONFIGS / "60_d1_research_design_v1.json"
OUT_TXT = REPORTS / "60_d1_research_design_v1.txt"


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    require(path.is_file(), f"Missing artifact: {path}")

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 60")
    print("RESEARCH QUESTIONS AND DESIGN FREEZE")
    print("=" * 72)

    for path in (OUT_JSON, OUT_TXT):
        require(
            not path.exists(),
            f"Refusing to overwrite: {path}",
        )

    data = {
        name: read_json(path)
        for name, path in SOURCES.items()
    }

    evaluation = data["evaluation50"]
    audit = data["audit56"]
    consistency = data["consistency57"]
    uncertainty = data["uncertainty58"]
    synthesis = data["synthesis59"]

    require(
        evaluation["scientific_status"]
        == "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected evaluation status",
    )

    require(
        evaluation["inference_records"] == 368,
        "Unexpected D1 evaluation population",
    )

    require(
        evaluation["training"] is False,
        "Training was unexpectedly reported",
    )

    require(
        audit["review_sample_size"] == 144,
        "Semantic audit size mismatch",
    )

    require(
        consistency["strict_reversal_count"] == 0,
        "Consistency report changed",
    )

    require(
        uncertainty["intervals_conditional_on_ai_assessments"]
        is True,
        "Uncertainty interpretation mismatch",
    )

    require(
        synthesis["research_status"]
        == "EXPLORATORY_EVIDENCE_SYNTHESIS",
        "Unexpected synthesis status",
    )

    require(
        synthesis["source_report_sha256"]["50"]
        == sha256(SOURCES["evaluation50"]),
        "Evaluation evidence differs from Script 59",
    )

    require(
        synthesis["source_report_sha256"]["56"]
        == sha256(SOURCES["audit56"]),
        "Semantic evidence differs from Script 59",
    )

    require(
        synthesis["source_report_sha256"]["57"]
        == sha256(SOURCES["consistency57"]),
        "Consistency evidence differs from Script 59",
    )

    require(
        synthesis["source_report_sha256"]["58"]
        == sha256(SOURCES["uncertainty58"]),
        "Uncertainty evidence differs from Script 59",
    )

    design = {
        "name": "D1_RESEARCH_DESIGN_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "design_type": "POST_ANALYSIS_EXPLORATORY",
        "prospectively_preregistered": False,
        "study_domain": "Software Requirements Engineering",
        "working_title": (
            "Cross-Source FR/NFR Classification "
            "and Semantic Label Ambiguity"
        ),
        "problem_statement": (
            "A requirements classifier trained on one "
            "dataset source may exhibit lower apparent "
            "performance on another source. Differences "
            "in requirement content, label conventions, "
            "and mixed functional/non-functional obligations "
            "may complicate interpretation of evaluation."
        ),
        "research_questions": {
            "RQ1": (
                "How does frozen DistilBERT performance "
                "on screened D1 compare descriptively with "
                "historical D2 test performance?"
            ),
            "RQ2": (
                "What is the sampling-weighted distribution "
                "of provisional AI semantic labels in "
                "the screened D1 population?"
            ),
            "RQ3": (
                "What exploratory association exists between "
                "AI-assessed semantic categories and "
                "model-label disagreement?"
            ),
        },
        "existing_evidence": {
            "d1_population": 368,
            "d1_correct_against_original_labels": 304,
            "d1_apparent_errors": 64,
            "d1_macro_f1_approx": 0.823326,
            "historical_d2_macro_f1_approx": 0.8804,
            "semantic_audit_sample": 144,
            "disagreement_census": 64,
            "sampled_agreements": 80,
            "weighted_ai_mixed_pct_approx": 23.544,
            "weighted_ai_binary_difference_pct_approx": 9.080,
            "strict_binary_preference_reversals": 0,
        },
        "rq1_design": {
            "status": "DESCRIPTIVE_ANALYSIS_COMPLETED",
            "no_causal_attribution": True,
            "independent_external_test_verified": False,
        },
        "rq2_design": {
            "status": "PROVISIONAL_AI_AUDIT_COMPLETED",
            "sample_design": (
                "64 disagreement census plus 80 "
                "stratified sampled agreements"
            ),
            "finite_population_correction": True,
            "sampling_weights_required": True,
            "uncertainty_conditional_on_ai_judgments": True,
        },
        "rq3_design": {
            "status": "FOLLOW_UP_EXPLORATORY_ANALYSIS_PROPOSED",
            "primary_exposure": "AI semantic category",
            "outcome": "Model-original label disagreement",
            "effect_descriptions": [
                "weighted_category_prevalence_by_outcome",
                "descriptive_risk_difference",
            ],
            "limitations": [
                "Labels were assessed after model outcomes were known.",
                "Earlier AI reviews may influence later AI decisions.",
                "Sampling is conditioned on model-label disagreement.",
                "Association does not establish a causal explanation.",
                "No confirmed label-error or model-error outcome exists.",
            ],
            "confirmatory_hypothesis_test_authorized": False,
        },
        "future_confirmatory_requirements": [
            "Obtain independent requirements not used "
            "to formulate the exploratory hypothesis.",
            "Freeze an operational FR/NFR/MIXED codebook "
            "before labeling the new evaluation sample.",
            "Use assessors blinded to model predictions.",
            "Preserve project and source provenance.",
            "Screen training overlap using documented methods.",
            "Avoid selecting models or thresholds using "
            "the evaluation population.",
            "Prespecify metrics and uncertainty procedures.",
        ],
        "governance": {
            "model_training_allowed": False,
            "new_classifier_inference_allowed_by_this_script":
                False,
            "label_modifications_allowed": False,
            "frozen_population_modifications_allowed": False,
            "corrected_accuracy_authorized": False,
            "independent_external_test_approved": False,
            "research_design_frozen": True,
        },
        "source_hashes": {
            name: sha256(path)
            for name, path in SOURCES.items()
        },
    }

    CONFIGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    OUT_JSON.write_text(
        json.dumps(
            design,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 60: RESEARCH DESIGN FREEZE",
        "=" * 72,
        "",
        "Study type: Post-analysis exploratory",
        "Prospective preregistration: NO",
        "",
        "WORKING TITLE",
        design["working_title"],
        "",
        "PROBLEM STATEMENT",
        design["problem_statement"],
        "",
        "RESEARCH QUESTIONS",
    ]

    for code, question in design["research_questions"].items():
        lines.append(f"{code}: {question}")

    lines.extend([
        "",
        "RQ1: DESCRIPTIVE ANALYSIS COMPLETED",
        "RQ2: PROVISIONAL AI AUDIT COMPLETED",
        "RQ3: FOLLOW-UP EXPLORATORY ANALYSIS PROPOSED",
        "",
        "FUTURE CONFIRMATORY REQUIREMENTS",
    ])

    for requirement in design["future_confirmatory_requirements"]:
        lines.append(f"- {requirement}")

    lines.extend([
        "",
        "Research design frozen: YES",
        "Model training allowed: NO",
        "Classifier inference performed: NO",
        "Original labels modified: NO",
        "External test independently verified: NO",
    ])

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nSOURCE VALIDATION")
    print("Evaluation 50: PASS")
    print("Semantic audit 56: PASS")
    print("Consistency 57: PASS")
    print("Uncertainty 58: PASS")
    print("Evidence synthesis 59: PASS")

    print("\nRESEARCH DESIGN")
    print("Working title:", design["working_title"])
    print("Research questions: 3")
    print("Design type: POST-ANALYSIS EXPLORATORY")
    print("New inference: NO")
    print("New training: NO")

    print("\nOUTPUTS")
    print(OUT_JSON)
    print(OUT_TXT)

    print("\nScript 60 completed.")


if __name__ == "__main__":
    main()
