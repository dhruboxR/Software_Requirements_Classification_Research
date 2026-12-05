
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
Script 05: D3 Original Taxonomy Consistency Audit

Input:
    Existing D3-to-DOSSPRE record-level comparison.

Purpose:
    - Analyze original-source categories within unified D3 labels.
    - Examine the composition of NSR.
    - Identify multi-label original annotations.
    - Flag ambiguous transformations.
    - Preserve unmatched records separately.

No original records are modified.
No FR/NFR mapping is automatically approved.
No model training or inference is performed.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

INPUT = (
    ROOT
    / "dataset_exploration/outputs/tables"
    / "18_d3_dosspre_comparison.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

ID_COL = "Requirement ID"
UNIFIED_COL = "combined_label"
ORIGINAL_COL = "original_labels"

EXPECTED_TOTAL = 1292
EXPECTED_MATCHED = 1267
EXPECTED_UNMATCHED = 25

# Diagnostic semantic categories only.
# These are not approved evaluation labels.
CATEGORY_HINTS = {
    "functionality": "FUNCTIONAL_CATEGORY",
    "performance": "QUALITY_CATEGORY",
    "usability": "QUALITY_CATEGORY",
    "portability": "QUALITY_CATEGORY",
    "availability": "QUALITY_CATEGORY",
    "confidentiality": "QUALITY_CATEGORY",
    "integrity": "QUALITY_CATEGORY",
    "maintainability": "QUALITY_CATEGORY",
    "authentication": "SECURITY_RELATED_CATEGORY",
    "authorisation": "SECURITY_RELATED_CATEGORY",
    "authorization": "SECURITY_RELATED_CATEGORY",
    "auditing": "SECURITY_RELATED_CATEGORY",
}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def category_hint(label):
    token = str(label).strip().casefold()
    return CATEGORY_HINTS.get(
        token,
        "SOURCE_DEFINITION_REQUIRED"
    )


def get_original_categories(value):
    if pd.isna(value):
        return []

    return [
        token.strip()
        for token in str(value).split("|")
        if token.strip()
    ]


def classify_review(row):
    if row["match_status"] != "both":
        return "ORIGINAL_REFERENCE_UNMATCHED"

    categories = row["original_categories"]

    if len(categories) > 1:
        return "MULTIPLE_ORIGINAL_CATEGORIES"

    if not categories:
        return "ORIGINAL_CATEGORY_MISSING"

    original = categories[0].casefold()
    unified = str(row[UNIFIED_COL]).strip().upper()

    if unified == "NSR":
        if original == "functionality":
            return "NSR_FROM_FUNCTIONALITY"

        if original in {
            "performance",
            "usability",
            "portability",
        }:
            return "NSR_FROM_QUALITY_CATEGORY"

        return "NSR_OTHER_SOURCE_CATEGORY"

    return "SOURCE_TAXONOMY_REVIEW"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 05")
    print("D3 ORIGINAL TAXONOMY CONSISTENCY AUDIT")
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
        ID_COL,
        UNIFIED_COL,
        ORIGINAL_COL,
        "_merge",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if len(df) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} D3 records, "
            f"found {len(df)}"
        )

    if (
        df[ID_COL].isna().any()
        or df[ID_COL].eq("").any()
        or df[ID_COL].duplicated().any()
    ):
        raise ValueError(
            "Requirement IDs must be nonblank and unique."
        )

    df["match_status"] = (
        df["_merge"]
        .astype("string")
        .str.strip()
    )

    if not set(df["match_status"].unique()).issubset(
        {"both", "left_only"}
    ):
        raise ValueError("Unexpected reference match status")

    matched = df.loc[
        df["match_status"].eq("both")
    ].copy()

    unmatched = df.loc[
        df["match_status"].eq("left_only")
    ].copy()

    print("\nMATCH COVERAGE")
    print(f"Total D3 records: {len(df)}")
    print(f"Matched: {len(matched)}")
    print(f"Unmatched: {len(unmatched)}")

    if (
        len(matched) != EXPECTED_MATCHED
        or len(unmatched) != EXPECTED_UNMATCHED
    ):
        raise ValueError(
            "D3 counts disagree with Script 04."
        )

    if (
        matched[ORIGINAL_COL].isna().any()
        or matched[ORIGINAL_COL].eq("").any()
    ):
        raise ValueError(
            "A matched record lacks original labels."
        )

    df["original_categories"] = (
        df[ORIGINAL_COL]
        .map(get_original_categories)
    )

    df["original_category_count"] = (
        df["original_categories"].map(len)
    )

    df["review_reason"] = df.apply(
        classify_review,
        axis=1,
    )

    # ----------------------------------------------------
    # 1. Complete original-to-unified category composition
    # ----------------------------------------------------

    mapped = df.loc[
        df["match_status"].eq("both")
    ].copy()

    mapped["original_label_signature"] = (
        mapped["original_categories"].map(
            lambda items: "|".join(items)
        )
    )

    composition = (
        mapped.groupby(
            [UNIFIED_COL, "original_label_signature"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
    )

    composition["diagnostic_category"] = (
        composition["original_label_signature"].map(
            lambda label: (
                "MULTI_LABEL_ORIGINAL"
                if "|" in label
                else category_hint(label)
            )
        )
    )

    composition = composition.sort_values(
        [UNIFIED_COL, "records"],
        ascending=[True, False],
    )

    # ----------------------------------------------------
    # 2. Investigate the NSR category
    # ----------------------------------------------------

    nsr = mapped.loc[
        mapped[UNIFIED_COL]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("NSR")
    ].copy()

    nsr_summary = (
        nsr.groupby(
            "review_reason",
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
        .sort_values("records", ascending=False)
    )

    nsr_total = len(nsr)

    nsr_summary["percentage_of_matched_nsr"] = (
        nsr_summary["records"] / nsr_total * 100
    ).round(4) if nsr_total else 0.0

    # ----------------------------------------------------
    # 3. Identify potentially ambiguous records
    # ----------------------------------------------------

    review = df[
        [
            ID_COL,
            UNIFIED_COL,
            "match_status",
            ORIGINAL_COL,
            "original_category_count",
            "review_reason",
        ]
    ].copy()

    review = review.rename(columns={
        ID_COL: "requirement_id",
        UNIFIED_COL: "unified_label",
        ORIGINAL_COL: "original_labels",
    })

    review["binary_mapping_approved"] = False
    review["independent_review_complete"] = False
    review["review_notes"] = ""

    # ----------------------------------------------------
    # 4. Review category distribution
    # ----------------------------------------------------

    review_summary = (
        review.groupby(
            ["unified_label", "review_reason"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
        .sort_values(
            ["unified_label", "records"],
            ascending=[True, False],
        )
    )

    # ----------------------------------------------------
    # 5. Save outputs
    # ----------------------------------------------------

    composition_path = (
        TABLES / "05_d3_original_taxonomy_composition.csv"
    )

    nsr_path = (
        TABLES / "05_d3_nsr_category_summary.csv"
    )

    review_path = (
        TABLES / "05_d3_record_review.csv"
    )

    review_summary_path = (
        TABLES / "05_d3_review_reason_summary.csv"
    )

    metadata_path = (
        REPORTS / "05_d3_taxonomy_consistency.json"
    )

    report_path = (
        REPORTS / "05_d3_taxonomy_consistency_report.txt"
    )

    composition.to_csv(
        composition_path, index=False
    )

    nsr_summary.to_csv(
        nsr_path, index=False
    )

    review.to_csv(
        review_path, index=False
    )

    review_summary.to_csv(
        review_summary_path, index=False
    )

    metadata = {
        "script": "05_d3_taxonomy_consistency",
        "input_file": str(INPUT),
        "input_sha256": sha256_file(INPUT),
        "total_records": int(len(df)),
        "matched_records": int(len(matched)),
        "unmatched_records": int(len(unmatched)),
        "matched_nsr_records": int(nsr_total),
        "multi_label_matched_records": int(
            mapped["original_category_count"].gt(1).sum()
        ),
        "binary_mapping_approved": False,
        "independent_source_definition_verified": False,
        "external_evaluation_approved": False,
        "model_training_performed": False,
        "model_inference_performed": False,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 05: D3 ORIGINAL TAXONOMY AUDIT",
        "=" * 72,
        "",
        f"Total D3 records: {len(df)}",
        f"Reference matched: {len(matched)}",
        f"Reference unmatched: {len(unmatched)}",
        f"Matched NSR records: {nsr_total}",
        "",
        "ORIGINAL-TO-UNIFIED COMPOSITION",
        composition.to_string(index=False),
        "",
        "NSR REVIEW SUMMARY",
        nsr_summary.to_string(index=False),
        "",
        "ALL REVIEW CATEGORIES",
        review_summary.to_string(index=False),
        "",
        "LIMITATIONS",
        "- Category names provide diagnostic evidence only.",
        "- Original taxonomy definitions are not verified.",
        "- NSR is not automatically equivalent to NFR.",
        "- Multi-label cases remain unapproved.",
        "- Unmatched records lack verified original labels.",
        "- No automatic binary relabeling was performed.",
        "- No training or inference was performed.",
        "",
        "NEXT STEP",
        "Verify original source category definitions and",
        "assess whether a defensible binary task exists.",
    ]

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nNSR ORIGINAL-CATEGORY SUMMARY")
    print(
        composition.loc[
            composition[UNIFIED_COL].eq("NSR")
        ].to_string(index=False)
    )

    print("\nNSR REVIEW REASONS")
    print(nsr_summary.to_string(index=False))

    print("\nRESEARCH STATUS")
    print("D3 original taxonomy: CHARACTERIZED")
    print("NSR category composition: AUDITED")
    print("Original definitions: NOT VERIFIED")
    print("Binary FR/NFR mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nFILES GENERATED")
    for path in [
        composition_path,
        nsr_path,
        review_path,
        review_summary_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nScript 05 completed.")


if __name__ == "__main__":
    main()
