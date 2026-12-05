
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
Script 07: Complete D3 Taxonomy Review

Uses previously verified D3-to-DOSSPRE matches.

Outputs:
  1. Original category inventory
  2. Original-to-unified label relationships
  3. Category review worksheet
  4. Record-level unresolved-case index
  5. Metadata and research report

No automatic FR/NFR mapping.
No model training or inference.
No modification of existing artifacts.
"""

from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

INPUT = (
    ROOT / "dataset_exploration/outputs/tables"
    / "18_d3_dosspre_comparison.csv"
)

OUT = ROOT / "cross_dataset_research/outputs"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"

ID = "Requirement ID"
PROJECT = "Project ID"
LABEL = "combined_label"
ORIGINAL = "original_labels"

EXPECTED_TOTAL = 1292
EXPECTED_MATCHED = 1267
EXPECTED_UNMATCHED = 25

# These are review hints, not validated binary classes.
REVIEW_HINTS = {
    "functionality": "FUNCTIONAL_CATEGORY_CANDIDATE",
    "performance": "QUALITY_CATEGORY_CANDIDATE",
    "usability": "QUALITY_CATEGORY_CANDIDATE",
    "portability": "QUALITY_CATEGORY_CANDIDATE",
    "availability": "QUALITY_ATTRIBUTE_REVIEW",
    "maintainability": "QUALITY_ATTRIBUTE_REVIEW",
    "maintanability": "QUALITY_ATTRIBUTE_REVIEW",
    "maintenability": "QUALITY_ATTRIBUTE_REVIEW",
    "confidentiality": "SECURITY_CATEGORY_REVIEW",
    "authentication": "SECURITY_CATEGORY_REVIEW",
    "authorisation": "SECURITY_CATEGORY_REVIEW",
    "authorization": "SECURITY_CATEGORY_REVIEW",
    "integrity": "SECURITY_CATEGORY_REVIEW",
    "auditing": "SECURITY_CATEGORY_REVIEW",
    "immunity": "SECURITY_CATEGORY_REVIEW",
    "intrusiond": "SECURITY_CATEGORY_REVIEW",
    "survivability": "RESILIENCE_CATEGORY_REVIEW",
    "detection": "BEHAVIOR_OR_SECURITY_REVIEW",
    "identification": "BEHAVIOR_OR_SECURITY_REVIEW",
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def categories(value):
    if pd.isna(value) or not str(value).strip():
        return []

    return [
        token.strip()
        for token in str(value).split("|")
        if token.strip()
    ]


def category_hint(value):
    return REVIEW_HINTS.get(
        value.strip().casefold(),
        "ORIGINAL_DEFINITION_REQUIRED"
    )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 07")
    print("COMPLETE D3 ORIGINAL TAXONOMY REVIEW")
    print("=" * 72)

    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(
        INPUT,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )

    required = {
        ID, PROJECT, LABEL, ORIGINAL, "_merge"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {sorted(required-set(df.columns))}"
        )

    if len(df) != EXPECTED_TOTAL:
        raise ValueError("Unexpected D3 record count")

    if (
        df[ID].isna().any()
        or df[ID].str.strip().eq("").any()
        or df[ID].duplicated().any()
    ):
        raise ValueError("Invalid requirement identifiers")

    status = df["_merge"].str.strip()

    if not set(status.unique()).issubset(
        {"both", "left_only"}
    ):
        raise ValueError("Unexpected match status")

    matched = df.loc[status.eq("both")].copy()
    unmatched = df.loc[status.eq("left_only")].copy()

    if (
        len(matched) != EXPECTED_MATCHED
        or len(unmatched) != EXPECTED_UNMATCHED
    ):
        raise ValueError(
            "Reference matching does not agree with Script 04"
        )

    if matched[ORIGINAL].str.strip().eq("").any():
        raise ValueError(
            "Matched rows contain missing original labels"
        )

    # One row per original category occurrence.
    expanded = []

    for _, row in matched.iterrows():
        original_categories = categories(row[ORIGINAL])

        for category in original_categories:
            expanded.append({
                "requirement_id": row[ID],
                "project_id": row[PROJECT],
                "original_category": category,
                "normalized_category": category.casefold(),
                "unified_label": row[LABEL].strip(),
                "multi_label_original": (
                    len(original_categories) > 1
                ),
                "review_hint": category_hint(category),
            })

    expanded = pd.DataFrame(expanded)

    # Inventory across all original categories.
    category_rows = []

    for name, group in expanded.groupby(
        "normalized_category", sort=True
    ):
        category_rows.append({
            "normalized_category": name,
            "original_spellings": "|".join(
                sorted(group["original_category"].unique())
            ),
            "record_count": int(
                group["requirement_id"].nunique()
            ),
            "project_count": int(
                group["project_id"].nunique()
            ),
            "multi_label_records": int(
                group.loc[
                    group["multi_label_original"],
                    "requirement_id",
                ].nunique()
            ),
            "review_hint": category_hint(name),
            "binary_mapping_approved": False,
        })

    inventory = pd.DataFrame(category_rows).sort_values(
        "record_count", ascending=False
    )

    # Original category -> unified category matrix.
    transformations = (
        expanded.groupby(
            [
                "normalized_category",
                "unified_label",
                "review_hint",
            ],
            as_index=False,
        )
        .agg(
            records=("requirement_id", "nunique"),
            projects=("project_id", "nunique"),
        )
        .sort_values(
            ["normalized_category", "records"],
            ascending=[True, False],
        )
    )

    # Review worksheet retains no original requirement text.
    worksheet = inventory.copy()
    worksheet["proposed_binary_category"] = ""
    worksheet["definition_source"] = ""
    worksheet["definition_verified"] = False
    worksheet["reviewer_decision"] = ""
    worksheet["review_notes"] = ""

    # Identify unmatched and multi-label records for review.
    unresolved_rows = []

    for _, row in unmatched.iterrows():
        unresolved_rows.append({
            "requirement_id": row[ID],
            "project_id": row[PROJECT],
            "unified_label": row[LABEL],
            "original_labels": "",
            "reason": "ORIGINAL_REFERENCE_UNMATCHED",
        })

    multi_label = matched.loc[
        matched[ORIGINAL].map(
            lambda value: len(categories(value)) > 1
        )
    ]

    for _, row in multi_label.iterrows():
        unresolved_rows.append({
            "requirement_id": row[ID],
            "project_id": row[PROJECT],
            "unified_label": row[LABEL],
            "original_labels": row[ORIGINAL],
            "reason": "MULTI_LABEL_ORIGINAL",
        })

    unresolved = pd.DataFrame(
        unresolved_rows,
        columns=[
            "requirement_id",
            "project_id",
            "unified_label",
            "original_labels",
            "reason",
        ],
    )

    # Record-level consistency checks.
    unique_matched_ids = set(matched[ID])
    unique_unmatched_ids = set(unmatched[ID])

    if unique_matched_ids & unique_unmatched_ids:
        raise ValueError(
            "Matched/unmatched record sets overlap"
        )

    if expanded["requirement_id"].nunique() != len(matched):
        raise ValueError(
            "Original category expansion lost matched records"
        )

    if len(unresolved) != (
        len(unmatched) + len(multi_label)
    ):
        raise ValueError(
            "Unresolved-case inventory is inconsistent"
        )

    paths = {
        "inventory": TABLES / "07_d3_original_category_inventory.csv",
        "transformations": TABLES / "07_d3_category_transformations.csv",
        "worksheet": TABLES / "07_d3_taxonomy_review_worksheet.csv",
        "unresolved": TABLES / "07_d3_unresolved_case_index.csv",
        "metadata": REPORTS / "07_d3_taxonomy_review.json",
        "report": REPORTS / "07_d3_taxonomy_review_report.txt",
    }

    inventory.to_csv(paths["inventory"], index=False)
    transformations.to_csv(
        paths["transformations"], index=False
    )
    worksheet.to_csv(paths["worksheet"], index=False)
    unresolved.to_csv(paths["unresolved"], index=False)

    summary = {
        "total_d3_records": len(df),
        "matched_records": len(matched),
        "unmatched_records": len(unmatched),
        "multi_label_records": len(multi_label),
        "distinct_original_categories": len(inventory),
        "category_occurrences": len(expanded),
        "category_mapping_approved": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    metadata = {
        "script": "07_d3_complete_taxonomy_review",
        "input_path": str(INPUT),
        "input_sha256": sha256(INPUT),
        "summary": summary,
        "limitations": [
            "Category names are not verified FR/NFR labels.",
            "Source taxonomy documentation is still required.",
            "Multi-label records require an explicit policy.",
            "Unmatched records require provenance review.",
            "External evaluation has not been approved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "COMPLETE D3 ORIGINAL TAXONOMY REVIEW",
        "=" * 72,
        "",
        "SUMMARY",
        json.dumps(summary, indent=2),
        "",
        "ORIGINAL CATEGORY INVENTORY",
        inventory.to_string(index=False),
        "",
        "ORIGINAL-TO-UNIFIED TRANSFORMATIONS",
        transformations.to_string(index=False),
        "",
        "INTERPRETATION",
        "Original categories require taxonomy verification.",
        "Functional and quality-related labels are only hints.",
        "Security-related categories remain under review.",
        "Unmatched and multi-label records are not approved.",
        "",
        "RESEARCH STATUS",
        "Taxonomy inventory: COMPLETE",
        "Binary mapping: NOT APPROVED",
        "External test set: NOT CREATED",
        "Model training: NO",
        "Model inference: NO",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nORIGINAL CATEGORY INVENTORY")
    print(inventory.to_string(index=False))

    print("\nSUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nScript 07 completed.")


if __name__ == "__main__":
    main()
