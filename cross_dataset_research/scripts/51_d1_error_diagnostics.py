
#!/usr/bin/env python3
"""
SCRIPT 51: D1 EXPLORATORY CLASSIFICATION ERROR DIAGNOSTICS

Read-only analysis of frozen Script 50 predictions.

Produces:
- All 64 apparent errors
- Error summary by proposed class
- Confidence distribution
- Human-review packet
- Auditable JSON and text reports

No inference, training, relabeling, or threshold tuning.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

P49 = CONFIGS / "49_d1_exploratory_authorization_v1.json"
R50 = REPORTS / "50_d1_frozen_exploratory_evaluation.json"

PREDICTIONS = TABLES / "50_d1_p3_368_predictions.csv"
SENSITIVITY = TABLES / "50_d1_p3_366_sensitivity_predictions.csv"

OUT_ERRORS = TABLES / "51_d1_all_classification_errors.csv"
OUT_SUMMARY = TABLES / "51_d1_error_summary.csv"
OUT_REVIEW = TABLES / "51_d1_error_review_packet.csv"
OUT_JSON = REPORTS / "51_d1_error_diagnostics.json"
OUT_TXT = REPORTS / "51_d1_error_diagnostics.txt"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 51")
    print("D1 CLASSIFICATION ERROR DIAGNOSTICS")
    print("=" * 72)

    outputs = [
        OUT_ERRORS, OUT_SUMMARY, OUT_REVIEW,
        OUT_JSON, OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(path)

    authorization = load_json(P49)
    report50 = load_json(R50)

    require(
        authorization.get("exploratory_evaluation_authorized") is True,
        "Exploratory authorization missing",
    )

    require(
        report50.get("scientific_status")
        == "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected evaluation scope",
    )

    require(
        report50.get("authorization_sha256") == sha256(P49),
        "Authorization checksum changed",
    )

    require(
        report50.get("external_test_approved") is False,
        "Unexpected external test approval",
    )

    require(
        report50.get("training") is False,
        "Unexpected training status",
    )

    hashes = report50["output_hashes"]

    for path in (PREDICTIONS, SENSITIVITY):
        require(
            sha256(path) == hashes.get(path.name),
            f"Frozen predictions changed: {path}",
        )

    df = pd.read_csv(
        PREDICTIONS,
        dtype={"requirement_id": str},
    )

    sens = pd.read_csv(
        SENSITIVITY,
        dtype={"requirement_id": str},
    )

    required = {
        "requirement_id",
        "requirement_text",
        "proposed_binary_label",
        "predicted_label",
        "true_label_id",
        "predicted_label_id",
        "probability_fr",
        "probability_nfr",
        "confidence",
        "prediction_correct",
        "in_sensitivity",
    }

    require(
        required.issubset(df.columns),
        f"Missing columns: {sorted(required - set(df.columns))}",
    )

    require(len(df) == 368, "Expected 368 predictions")
    require(len(sens) == 366, "Expected 366 sensitivity predictions")
    require(df["requirement_id"].is_unique, "Duplicate prediction IDs")
    require(sens["requirement_id"].is_unique, "Duplicate sensitivity IDs")

    require(
        set(sens["requirement_id"]).issubset(set(df["requirement_id"])),
        "Sensitivity membership mismatch",
    )

    require(
        set(df.loc[df["in_sensitivity"], "requirement_id"])
        == set(sens["requirement_id"]),
        "Sensitivity flag mismatch",
    )

    expected_labels = {"FR": 0, "NFR": 1}

    require(
        df["proposed_binary_label"].map(expected_labels)
        .eq(df["true_label_id"]).all(),
        "Reference label encoding mismatch",
    )

    require(
        df["predicted_label"].map(expected_labels)
        .eq(df["predicted_label_id"]).all(),
        "Predicted label encoding mismatch",
    )

    require(
        df["prediction_correct"].eq(
            df["true_label_id"] == df["predicted_label_id"]
        ).all(),
        "Correctness flags inconsistent",
    )

    require(
        np.isfinite(
            df[["probability_fr", "probability_nfr", "confidence"]]
            .to_numpy(dtype=float)
        ).all(),
        "Nonfinite probabilities",
    )

    require(
        np.allclose(
            df["probability_fr"] + df["probability_nfr"],
            1.0,
            atol=1e-5,
        ),
        "Probabilities do not sum to one",
    )

    require(
        np.allclose(
            df[["probability_fr", "probability_nfr"]].max(axis=1),
            df["confidence"],
            atol=1e-5,
        ),
        "Confidence column mismatch",
    )

    errors = df.loc[~df["prediction_correct"]].copy()

    require(len(errors) == 64, "Expected 64 apparent errors")
    require(
        len(df) - len(errors) == 304,
        "Expected 304 correct predictions",
    )

    errors["error_direction"] = (
        errors["proposed_binary_label"]
        + "_TO_"
        + errors["predicted_label"]
    )

    errors["confidence_band"] = pd.cut(
        errors["confidence"],
        bins=[0.0, 0.6, 0.8, 0.9, 1.000001],
        labels=["0.50-0.60", "0.60-0.80", "0.80-0.90", "0.90-1.00"],
        include_lowest=True,
    )

    direction_counts = (
        errors["error_direction"].value_counts().to_dict()
    )

    require(
        direction_counts == {
            "NFR_TO_FR": 45,
            "FR_TO_NFR": 19,
        },
        f"Unexpected error directions: {direction_counts}",
    )

    summary_rows = []

    for label in ("FR", "NFR"):
        subset = df.loc[
            df["proposed_binary_label"].eq(label)
        ]

        mistakes = errors.loc[
            errors["proposed_binary_label"].eq(label)
        ]

        summary_rows.append({
            "proposed_class": label,
            "total_records": len(subset),
            "apparent_errors": len(mistakes),
            "error_rate": len(mistakes) / len(subset),
            "mean_error_confidence": float(
                mistakes["confidence"].mean()
            ),
            "median_error_confidence": float(
                mistakes["confidence"].median()
            ),
            "errors_confidence_ge_0_90": int(
                mistakes["confidence"].ge(0.90).sum()
            ),
        })

    summary = pd.DataFrame(summary_rows)

    # Review all 64 errors. Order is fixed and deterministic.
    errors = errors.sort_values(
        ["error_direction", "confidence", "requirement_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    review_columns = [
        "requirement_id",
        "requirement_text",
        "proposed_binary_label",
        "predicted_label",
        "error_direction",
        "confidence",
        "probability_fr",
        "probability_nfr",
        "in_sensitivity",
    ]

    review = errors[review_columns].copy()

    review["label_review_decision"] = "PENDING"
    review["error_category"] = ""
    review["review_explanation"] = ""
    review["independent_human_reviewed"] = False
    review["original_label_modified"] = False

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    errors.to_csv(OUT_ERRORS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    review.to_csv(OUT_REVIEW, index=False)

    metadata = {
        "script": "51_d1_error_diagnostics",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_predictions_sha256": sha256(PREDICTIONS),
        "source_evaluation_report_sha256": sha256(R50),
        "records": 368,
        "correct_predictions": 304,
        "apparent_errors": 64,
        "error_directions": direction_counts,
        "high_confidence_errors_ge_0_90": int(
            errors["confidence"].ge(0.90).sum()
        ),
        "outputs_sha256": {
            path.name: sha256(path)
            for path in (OUT_ERRORS, OUT_SUMMARY, OUT_REVIEW)
        },
        "human_label_validation": False,
        "review_packet_status": "PENDING",
        "classifier_inference": False,
        "classifier_training": False,
        "threshold_optimization": False,
        "frozen_labels_modified": False,
        "original_population_modified": False,
        "external_test_approved": False,
        "scientific_scope": "EXPLORATORY_DIAGNOSTIC",
        "limitations": [
            "Apparent errors are measured against provisional labels.",
            "Prediction confidence is not calibrated correctness.",
            "Review should distinguish model errors from label ambiguity.",
            "No error-based model selection or tuning is authorized.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 51: D1 ERROR DIAGNOSTICS",
        "=" * 72,
        "",
        f"Total records: {len(df)}",
        f"Correct: {304}",
        f"Apparent errors: {len(errors)}",
        "",
        "ERROR DIRECTIONS",
        json.dumps(direction_counts, indent=2),
        "",
        "CLASS SUMMARY",
        summary.to_string(index=False),
        "",
        "HIGH CONFIDENCE APPARENT ERRORS (>=0.90)",
        str(metadata["high_confidence_errors_ge_0_90"]),
        "",
        "Human label validation: PENDING",
        "Classifier inference: NO",
        "Model training: NO",
        "External test approved: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nERROR DIRECTIONS")
    for direction, count in direction_counts.items():
        print(f"{direction}: {count}")

    print("\nCLASS SUMMARY")
    print(summary.to_string(index=False))

    print("\nHIGH-CONFIDENCE APPARENT ERRORS")
    print(metadata["high_confidence_errors_ge_0_90"])

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Error diagnostics: COMPLETE")
    print("Qualitative error review: PENDING")
    print("Model and labels: UNCHANGED")
    print("Further inference: NO")
    print("Training: NO")
    print("Independent external test: NOT VERIFIED")


if __name__ == "__main__":
    main()
