
#!/usr/bin/env python3
"""
SCRIPT 57: AI SEMANTIC REVIEW CONSISTENCY AUDIT

Compare two provisional AI assessments of the same
64 D1 model-label disagreements:

Script 52:
 MODEL_MORE_DEFENSIBLE
 ORIGINAL_MORE_DEFENSIBLE
 BOTH_DEFENSIBLE
 INSUFFICIENT_CONTEXT

Script 55:
 FR, NFR, MIXED, UNCERTAIN

The two schemes are not equivalent. This script
identifies strict reversals separately from differences
in category definitions.

No independent-rater reliability claim, human validation,
classifier inference, training or dataset modification.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"
TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

REVIEW52 = TABLES / "52_d1_qualitative_error_assessments.csv"
META52 = REPORTS / "52_d1_qualitative_error_review.json"

KEY54 = TABLES / "54_d1_restricted_combined_review_key.csv"
META54 = REPORTS / "54_d1_agreement_sampling.json"

AI55 = TABLES / "55_d1_ai_semantic_assessments.csv"
META55 = REPORTS / "55_d1_ai_semantic_assessment.json"

OUT_ITEMS = TABLES / "57_d1_ai_review_consistency_items.csv"
OUT_MATRIX = TABLES / "57_d1_ai_review_consistency_matrix.csv"
OUT_REVERSALS = TABLES / "57_d1_strict_ai_review_reversals.csv"
OUT_JSON = REPORTS / "57_d1_ai_review_consistency.json"
OUT_TXT = REPORTS / "57_d1_ai_review_consistency.txt"


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path):
    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def semantic_relationship(row):
    """
    Map the Script 55 AI label to its relationship
    with the original and frozen model labels.

    This is descriptive, not ground-truth validation.
    """
    label = row["ai_label"]

    if label == "MIXED":
        return "MIXED"

    if label == "UNCERTAIN":
        return "UNCERTAIN"

    if label == row["predicted_label"]:
        return "MODEL_BINARY"

    if label == row["proposed_binary_label"]:
        return "ORIGINAL_BINARY"

    raise ValueError(
        f"Unexpected label relationship: {row['requirement_id']}"
    )


def consistency_status(row):
    earlier = row["label_review_decision"]
    later = row["script55_relationship"]

    if earlier == "MODEL_MORE_DEFENSIBLE":
        if later == "MODEL_BINARY":
            return "SAME_BINARY_PREFERENCE"
        if later == "ORIGINAL_BINARY":
            return "STRICT_REVERSAL"
        return "CATEGORY_DIFFERENCE"

    if earlier == "ORIGINAL_MORE_DEFENSIBLE":
        if later == "ORIGINAL_BINARY":
            return "SAME_BINARY_PREFERENCE"
        if later == "MODEL_BINARY":
            return "STRICT_REVERSAL"
        return "CATEGORY_DIFFERENCE"

    if earlier in (
        "BOTH_DEFENSIBLE",
        "INSUFFICIENT_CONTEXT",
    ):
        return "NOT_DIRECTLY_COMPARABLE"

    raise ValueError(
        f"Unexpected Script 52 decision: {earlier}"
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 57")
    print("AI SEMANTIC REVIEW CONSISTENCY")
    print("=" * 72)

    outputs = [
        OUT_ITEMS,
        OUT_MATRIX,
        OUT_REVERSALS,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    m52 = load_json(META52)
    m54 = load_json(META54)
    m55 = load_json(META55)

    require(
        sha256(REVIEW52) ==
        m52["outputs_sha256"][REVIEW52.name],
        "Script 52 assessment checksum mismatch",
    )

    require(
        sha256(KEY54) ==
        m54["outputs_sha256"][KEY54.name],
        "Script 54 restricted key checksum mismatch",
    )

    require(
        sha256(AI55) == m55["assessment_sha256"],
        "Script 55 assessment checksum mismatch",
    )

    require(
        m55.get("assessment_count") == 144,
        "Unexpected Script 55 assessment count",
    )

    require(
        m52.get("reviewed_requirements") == 64,
        "Unexpected Script 52 review count",
    )

    require(
        m55.get("human_review_completed") is False,
        "Unexpected claim of human validation",
    )

    old = load_csv(REVIEW52)
    key = load_csv(KEY54)
    new = load_csv(AI55)

    require(
        len(old) == 64,
        "Script 52 must contain 64 records",
    )

    require(
        len(key) == 144,
        "Script 54 must contain 144 records",
    )

    require(
        len(new) == 144,
        "Script 55 must contain 144 records",
    )

    for name, frame, column in (
        ("Script 52", old, "requirement_id"),
        ("Script 54", key, "requirement_id"),
        ("Script 54 IDs", key, "review_item_id"),
        ("Script 55", new, "review_item_id"),
    ):
        require(
            frame[column].is_unique,
            f"Duplicate identifiers in {name}",
        )

    disagreements = key.loc[
        key["review_stratum"].eq("DISAGREEMENT")
    ].copy()

    require(
        len(disagreements) == 64,
        "Expected 64 disagreement cases",
    )

    require(
        set(disagreements["requirement_id"]) ==
        set(old["requirement_id"]),
        "Scripts 52 and 54 disagreement IDs differ",
    )

    selected = disagreements[
        [
            "review_item_id",
            "requirement_id",
            "requirement_text",
            "proposed_binary_label",
            "predicted_label",
        ]
    ]

    joined = selected.merge(
        old[
            [
                "requirement_id",
                "requirement_text",
                "label_review_decision",
                "error_category",
                "review_explanation",
            ]
        ],
        on="requirement_id",
        how="left",
        validate="one_to_one",
        suffixes=("_key", "_52"),
    )

    joined = joined.merge(
        new[
            [
                "review_item_id",
                "requirement_text",
                "ai_label",
                "ai_confidence",
                "ai_rationale",
            ]
        ],
        on="review_item_id",
        how="left",
        validate="one_to_one",
    )

    require(
        len(joined) == 64,
        "Join changed disagreement count",
    )

    require(
        joined["requirement_text_key"]
        .equals(joined["requirement_text_52"]),
        "Script 52 requirement text differs from key",
    )

    require(
        joined["requirement_text_key"]
        .equals(joined["requirement_text"]),
        "Script 55 requirement text differs from key",
    )

    require(
        joined["ai_label"].isin(
            ["FR", "NFR", "MIXED", "UNCERTAIN"]
        ).all(),
        "Unexpected Script 55 label",
    )

    require(
        joined["label_review_decision"].isin(
            [
                "MODEL_MORE_DEFENSIBLE",
                "ORIGINAL_MORE_DEFENSIBLE",
                "BOTH_DEFENSIBLE",
                "INSUFFICIENT_CONTEXT",
            ]
        ).all(),
        "Unexpected Script 52 judgment",
    )

    joined["script55_relationship"] = joined.apply(
        semantic_relationship,
        axis=1,
    )

    joined["consistency_status"] = joined.apply(
        consistency_status,
        axis=1,
    )

    joined = joined.rename(
        columns={"requirement_text_key": "requirement_text_original"}
    )

    joined = joined.drop(
        columns=[
            "requirement_text_52",
            "requirement_text",
        ]
    )

    matrix = (
        joined.groupby(
            [
                "label_review_decision",
                "script55_relationship",
                "consistency_status",
            ],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "requirements"})
        .sort_values(
            [
                "label_review_decision",
                "script55_relationship",
            ]
        )
    )

    reversals = joined.loc[
        joined["consistency_status"].eq(
            "STRICT_REVERSAL"
        )
    ].copy()

    require(
        int(matrix["requirements"].sum()) == 64,
        "Comparison matrix does not reconcile",
    )

    statuses = (
        joined["consistency_status"]
        .value_counts()
        .to_dict()
    )

    relationships = (
        joined["script55_relationship"]
        .value_counts()
        .to_dict()
    )

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    joined.to_csv(OUT_ITEMS, index=False)
    matrix.to_csv(OUT_MATRIX, index=False)
    reversals.to_csv(OUT_REVERSALS, index=False)

    report = {
        "script": "57_d1_ai_review_consistency",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "script52_sha256": sha256(REVIEW52),
        "script54_key_sha256": sha256(KEY54),
        "script55_sha256": sha256(AI55),
        "requirements_compared": 64,
        "script55_relationship_counts": relationships,
        "consistency_status_counts": statuses,
        "strict_reversal_count": len(reversals),
        "output_hashes": {
            path.name: sha256(path)
            for path in (
                OUT_ITEMS,
                OUT_MATRIX,
                OUT_REVERSALS,
            )
        },
        "same_ai_assessor": True,
        "assessment_schemes_identical": False,
        "inter_rater_reliability_estimated": False,
        "verified_label_corrections": False,
        "independent_human_validation": False,
        "original_labels_modified": False,
        "model_predictions_modified": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "limitations": [
            "Both assessments originate from the same AI.",
            "The original review criteria differ.",
            "BOTH_DEFENSIBLE is not synonymous with MIXED.",
            "Category differences are not necessarily contradictions.",
            "Binary preference reversals are internal consistency signals.",
            "Agreement cannot establish semantic correctness.",
            "The earlier model-label disagreements were already selected.",
            "The assessments are not independent human annotations.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 57: AI REVIEW CONSISTENCY",
        "=" * 72,
        "",
        "Requirements compared: 64",
        "",
        "SCRIPT 55 RELATIONSHIP COUNTS",
        json.dumps(relationships, indent=2),
        "",
        "CONSISTENCY COUNTS",
        json.dumps(statuses, indent=2),
        "",
        "CROSS-REVIEW MATRIX",
        matrix.to_string(index=False),
        "",
        "STRICT REVERSALS",
        reversals[
            [
                "requirement_id",
                "label_review_decision",
                "ai_label",
                "script55_relationship",
            ]
        ].to_string(index=False),
        "",
        "Independent raters: NO",
        "Verified ground truth: NO",
        "Original labels modified: NO",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nSCRIPT 55 RELATIONSHIP TO ORIGINAL LABELS")
    for name, count in sorted(relationships.items()):
        print(f"{name}: {count}")

    print("\nCROSS-REVIEW CONSISTENCY")
    for name, count in sorted(statuses.items()):
        print(f"{name}: {count}")

    print("\nCOMPARISON MATRIX")
    print(matrix.to_string(index=False))

    print("\nSTRICT BINARY PREFERENCE REVERSALS")
    print(len(reversals))

    if len(reversals):
        print(
            reversals[
                [
                    "requirement_id",
                    "label_review_decision",
                    "ai_label",
                ]
            ].to_string(index=False)
        )

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Internal AI consistency audit: COMPLETE")
    print("Independent inter-rater agreement: NOT MEASURED")
    print("Verified label corrections: NO")
    print("Frozen predictions and labels: UNCHANGED")
    print("Classifier inference: NO")
    print("Training: NO")

    print("\nScript 57 completed.")


if __name__ == "__main__":
    main()
