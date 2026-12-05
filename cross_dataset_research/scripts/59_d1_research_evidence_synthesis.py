
#!/usr/bin/env python3
"""
SCRIPT 59: D1 RESEARCH EVIDENCE SYNTHESIS

Consolidates Scripts 50, 56, 57 and 58.

No model inference, training, threshold tuning,
relabeling or new statistical estimation.

This is an exploratory research summary.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"
REPORTS = BASE / "outputs/reports"

SOURCES = {
    50: REPORTS / "50_d1_frozen_exploratory_evaluation.json",
    56: REPORTS / "56_d1_sampling_weighted_semantic_audit.json",
    57: REPORTS / "57_d1_ai_review_consistency.json",
    58: REPORTS / "58_d1_sampling_uncertainty.json",
}

OUT_JSON = REPORTS / "59_d1_research_evidence_synthesis.json"
OUT_TXT = REPORTS / "59_d1_research_evidence_synthesis.txt"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get_metric(rows, population):
    matches = [
        row for row in rows
        if row["population"] == population
    ]
    require(len(matches) == 1, f"Missing metrics: {population}")
    return matches[0]


def get_interval(rows, measure):
    matches = [
        row for row in rows
        if row["measure"] == measure
    ]
    require(len(matches) == 1, f"Missing interval: {measure}")
    return matches[0]


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 59")
    print("RESEARCH EVIDENCE SYNTHESIS")
    print("=" * 72)

    for output in (OUT_JSON, OUT_TXT):
        require(
            not output.exists(),
            f"Refusing to overwrite {output}",
        )

    data = {}
    hashes = {}

    for number, path in SOURCES.items():
        require(path.is_file(), f"Missing source: {path}")
        data[number] = json.loads(
            path.read_text(encoding="utf-8")
        )
        hashes[str(number)] = sha256(path)

    m50 = data[50]
    m56 = data[56]
    m57 = data[57]
    m58 = data[58]

    require(
        m50["scientific_status"] ==
        "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Script 50 scope mismatch",
    )
    require(
        m50["inference_passes"] == 1,
        "Unexpected inference-pass count",
    )
    require(
        m50["inference_records"] == 368,
        "Unexpected inference population",
    )
    require(
        m50["training"] is False,
        "Unexpected training",
    )
    require(
        m50["external_test_approved"] is False,
        "External test status changed",
    )

    require(
        m56["population_size"] == 368
        and m56["review_sample_size"] == 144,
        "Semantic sample mismatch",
    )
    require(
        m56["verified_ground_truth"] is False,
        "Unexpected verified ground truth",
    )
    require(
        m57["requirements_compared"] == 64,
        "Consistency sample mismatch",
    )
    require(
        m58["population"] == 368
        and m58["reviewed_sample"] == 144,
        "Uncertainty population mismatch",
    )
    require(
        m58["intervals_conditional_on_ai_assessments"]
        is True,
        "Interval interpretation mismatch",
    )
    require(
        m58["semantic_judgment_uncertainty_estimated"]
        is False,
        "AI uncertainty status mismatch",
    )

    baseline = get_metric(
        m50["population_metrics"], "P3_ORIGINAL_368"
    )
    sensitivity = get_metric(
        m50["population_metrics"], "P3_SENSITIVITY_366"
    )

    require(
        baseline["records"] == 368
        and sensitivity["records"] == 366,
        "Frozen population size mismatch",
    )
    require(
        baseline["correct_predictions"] == 304
        and baseline["errors"] == 64,
        "Unexpected baseline results",
    )
    require(
        sensitivity["correct_predictions"] == 302
        and sensitivity["errors"] == 64,
        "Unexpected sensitivity results",
    )
    require(
        m57["strict_reversal_count"] == 0,
        "Consistency finding changed",
    )

    intervals = m58["intervals"]
    mixed = get_interval(intervals, "AI_MIXED")
    binary_diff = get_interval(
        intervals, "AI_DIFFERS_ORIGINAL_BINARY"
    )
    original_match = get_interval(
        intervals, "AI_MATCHES_ORIGINAL_BINARY"
    )
    uncertain = get_interval(intervals, "AI_UNCERTAIN")

    require(
        abs(baseline["accuracy"] - 304 / 368) < 1e-10,
        "Accuracy does not reconcile",
    )
    require(
        abs(sensitivity["accuracy"] - 302 / 366) < 1e-10,
        "Sensitivity accuracy does not reconcile",
    )

    # Do not infer that the zero-width normal interval
    # for AI_UNCERTAIN proves its population prevalence
    # is zero.
    require(
        uncertain["observed_sample_count"] == 0,
        "Unexpected UNCERTAIN review count",
    )

    synthesis = {
        "script": "59_d1_research_evidence_synthesis",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_report_sha256": hashes,
        "research_status": "EXPLORATORY_EVIDENCE_SYNTHESIS",
        "proposed_research_focus": (
            "Cross-source requirements classification "
            "and FR/NFR semantic label ambiguity"
        ),
        "frozen_evaluation": {
            "baseline": baseline,
            "sensitivity": sensitivity,
            "historical_d2_accuracy_approx": 0.8927,
            "historical_d2_macro_f1_approx": 0.8804,
            "accuracy_difference_d1_minus_d2_pp":
                (baseline["accuracy"] - 0.8927) * 100,
            "macro_f1_difference_d1_minus_d2_pp":
                (baseline["macro_f1"] - 0.8804) * 100,
            "historical_comparison_is_causal": False,
        },
        "semantic_audit": {
            "population": 368,
            "ai_reviewed": 144,
            "disagreement_census": 64,
            "agreement_sample": 80,
            "mixed_estimate": mixed,
            "binary_difference_estimate": binary_diff,
            "original_binary_match_estimate":
                original_match,
            "uncertain_estimate": uncertain,
            "zero_observed_uncertain_proves_zero_prevalence":
                False,
        },
        "ai_consistency": {
            "cases_compared": 64,
            "strict_reversals":
                m57["strict_reversal_count"],
            "status_counts":
                m57["consistency_status_counts"],
            "independent_inter_rater_validation": False,
        },
        "limitations": [
            "The D1 population is an exploratory screened subset.",
            "Historical D2 and D1 results are not a controlled causal comparison.",
            "Semantic assessments come from GPT-6.",
            "AI classifications are not verified ground truth.",
            "Sampling intervals omit AI judgment uncertainty.",
            "MIXED is outside the frozen binary taxonomy.",
            "Zero observed UNCERTAIN does not prove zero prevalence.",
            "Human adjudication has not been performed.",
            "Historical checkpoint training identity is not independently verified.",
            "Complete cross-source semantic independence is unproven.",
            "No corrected model performance is established.",
        ],
        "original_labels_modified": False,
        "model_predictions_modified": False,
        "classifier_inference_performed_by_script": False,
        "classifier_training_performed_by_script": False,
        "external_test_approved": False,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    OUT_JSON.write_text(
        json.dumps(synthesis, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 59: RESEARCH EVIDENCE SYNTHESIS",
        "=" * 72,
        "",
        "FROZEN D1 PERFORMANCE",
        f"Accuracy: {baseline['accuracy'] * 100:.2f}%",
        f"Macro-F1: {baseline['macro_f1'] * 100:.2f}%",
        f"Correct: {baseline['correct_predictions']} / 368",
        f"Apparent errors: {baseline['errors']}",
        "",
        "SENSITIVITY POPULATION",
        f"Accuracy: {sensitivity['accuracy'] * 100:.2f}%",
        f"Macro-F1: {sensitivity['macro_f1'] * 100:.2f}%",
        "Excluded provisional overlaps: 2",
        "",
        "CONDITIONAL SAMPLING INTERVALS",
    ]

    for label, result in [
        ("AI MIXED", mixed),
        ("AI binary differs from original", binary_diff),
        ("AI binary matches original", original_match),
    ]:
        lines.append(
            f"{label}: {result['estimated_percentage']:.2f}% "
            f"[{result['approx_95_lower_percentage']:.2f}%, "
            f"{result['approx_95_upper_percentage']:.2f}%]"
        )

    lines.extend([
        "",
        "AI REVIEW CONSISTENCY",
        f"Strict reversals: {m57['strict_reversal_count']}",
        "",
        "SCIENTIFIC LIMITATIONS",
        *synthesis["limitations"],
        "",
        "All semantic estimates are provisional.",
        "Frozen predictions and metrics remain unchanged.",
        "Classifier inference performed: NO",
        "Model training performed: NO",
    ])

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nEVIDENCE VALIDATION")
    print("Frozen model results: PASS")
    print("AI semantic audit: PASS")
    print("Consistency report: PASS")
    print("Sampling uncertainty report: PASS")

    print("\nRESEARCH SUMMARY")
    print(f"D1 accuracy: {baseline['accuracy'] * 100:.2f}%")
    print(f"D1 macro-F1: {baseline['macro_f1'] * 100:.2f}%")
    print(f"Weighted AI MIXED: {mixed['estimated_percentage']:.2f}%")
    print(
        "Weighted AI binary difference:",
        f"{binary_diff['estimated_percentage']:.2f}%",
    )
    print("Strict AI review reversals: 0")

    print("\nOUTPUTS")
    print(OUT_JSON)
    print(OUT_TXT)

    print("\nRESEARCH STATUS")
    print("Evidence synthesis: COMPLETED")
    print("Independent label validation: NO")
    print("External test approved: NO")
    print("Frozen model and labels: UNCHANGED")
    print("Classifier inference: NO")
    print("Training: NO")
    print("\nScript 59 completed.")


if __name__ == "__main__":
    main()
