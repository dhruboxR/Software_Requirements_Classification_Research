
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
Script 06: D3 Binary Classification Feasibility Audit

Goals:
  - Inspect original D3 category annotations.
  - Identify provisional FR/NFR category candidates.
  - Keep multi-label, unmatched and other categories separate.
  - Screen candidates against original D2 and frozen D2 splits.
  - Identify duplicate normalized texts within D3.

IMPORTANT:
  Category candidates are NOT approved binary labels.
  This script does not create an evaluation dataset.
  No training, inference or existing data modification.
"""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

RAW_PATH = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

D3_PATH = (
    ROOT / "dataset_exploration/outputs/tables"
    / "18_d3_dosspre_comparison.csv"
)

FROZEN_PATH = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

TEXT = "Requirement Text (Original Requirement)"
ID = "Requirement ID"

# These are diagnostic category hints, not approved mappings.
FR_CANDIDATES = {"functionality"}
NFR_CANDIDATES = {
    "performance",
    "usability",
    "portability",
}

EXPECTED_D3 = 1292
EXPECTED_MATCHED = 1267
EXPECTED_FROZEN = 4833


def file_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize(value):
    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFKC", str(value))
    value = value.casefold()
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def classify_original(value, status):
    if status != "both":
        return "UNMATCHED_ORIGINAL_REFERENCE"

    categories = [
        item.strip().casefold()
        for item in str(value).split("|")
        if item.strip()
    ]

    if not categories:
        return "MISSING_ORIGINAL_CATEGORY"

    if len(categories) > 1:
        return "MULTI_LABEL_REVIEW"

    category = categories[0]

    if category in FR_CANDIDATES:
        return "PROVISIONAL_FR_CATEGORY"

    if category in NFR_CANDIDATES:
        return "PROVISIONAL_NFR_CATEGORY"

    return "OTHER_TAXONOMY_REVIEW"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 06")
    print("D3 BINARY CLASSIFICATION FEASIBILITY AUDIT")
    print("=" * 72)

    raw = read_csv(RAW_PATH)
    d3 = read_csv(D3_PATH)
    frozen = read_csv(FROZEN_PATH)

    for name, df, required in [
        ("raw", raw, ["Datasets", TEXT]),
        ("D3 comparison", d3, [
            ID, TEXT, "_merge",
            "original_labels", "combined_label"
        ]),
        ("frozen D2", frozen, [TEXT, "split"]),
    ]:
        missing = set(required) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}: missing columns {sorted(missing)}"
            )

    if len(d3) != EXPECTED_D3:
        raise ValueError("Unexpected D3 record count")

    if len(frozen) != EXPECTED_FROZEN:
        raise ValueError("Unexpected frozen D2 count")

    if d3[ID].duplicated().any():
        raise ValueError("Duplicate D3 requirement IDs")

    status = d3["_merge"].str.strip()

    if not set(status.unique()).issubset(
        {"both", "left_only"}
    ):
        raise ValueError("Unexpected matching status")

    if int(status.eq("both").sum()) != EXPECTED_MATCHED:
        raise ValueError("D3 mapping coverage differs")

    d3["normalized_text"] = d3[TEXT].map(normalize)

    if d3["normalized_text"].eq("").any():
        raise ValueError("D3 contains empty normalized texts")

    raw_source = (
        raw["Datasets"].astype("string").str.strip().str.upper()
    )

    original_d2 = set(
        raw.loc[raw_source.eq("D2"), TEXT].map(normalize)
    )

    frozen_splits = {}
    split_names = (
        frozen["split"].astype("string").str.strip().str.lower()
    )

    for split in ["train", "validation", "test"]:
        frozen_splits[split] = set(
            frozen.loc[
                split_names.eq(split), TEXT
            ].map(normalize)
        )

    if split_names.value_counts().to_dict() != {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }:
        raise ValueError("Unexpected frozen partition counts")

    d3["category_status"] = [
        classify_original(label, match)
        for label, match in zip(
            d3["original_labels"],
            status
        )
    ]

    d3["overlap_original_d2"] = (
        d3["normalized_text"].isin(original_d2)
    )

    for split, texts in frozen_splits.items():
        d3[f"overlap_frozen_{split}"] = (
            d3["normalized_text"].isin(texts)
        )

    duplicate_counts = (
        d3["normalized_text"].value_counts()
    )

    d3["same_text_occurrences_in_d3"] = (
        d3["normalized_text"].map(duplicate_counts)
    )

    d3["repeated_text_in_d3"] = (
        d3["same_text_occurrences_in_d3"] > 1
    )

    # Screening flags, NOT evaluation approval.
    d3["requires_overlap_review"] = (
        d3["overlap_original_d2"]
        | d3["repeated_text_in_d3"]
    )

    d3["category_candidate_only"] = d3[
        "category_status"
    ].isin({
        "PROVISIONAL_FR_CATEGORY",
        "PROVISIONAL_NFR_CATEGORY",
    })

    # Even apparently eligible cases require original
    # taxonomy and independent annotation verification.
    d3["binary_mapping_approved"] = False
    d3["external_test_approved"] = False

    summary = (
        d3.groupby(
            "category_status",
            as_index=False,
        )
        .agg(
            records=(ID, "size"),
            unique_normalized_texts=(
                "normalized_text", "nunique"
            ),
            overlap_original_d2=(
                "overlap_original_d2", "sum"
            ),
            repeated_text_records=(
                "repeated_text_in_d3", "sum"
            ),
            overlap_or_repetition_review=(
                "requires_overlap_review", "sum"
            ),
        )
        .sort_values(
            "records", ascending=False
        )
    )

    # Exclude all raw text from this diagnostic export.
    flags = d3[
        [
            ID,
            "combined_label",
            "original_labels",
            "category_status",
            "category_candidate_only",
            "overlap_original_d2",
            "overlap_frozen_train",
            "overlap_frozen_validation",
            "overlap_frozen_test",
            "repeated_text_in_d3",
            "same_text_occurrences_in_d3",
            "requires_overlap_review",
            "binary_mapping_approved",
            "external_test_approved",
        ]
    ].copy()

    flags = flags.rename(
        columns={
            ID: "requirement_id",
            "combined_label": "unified_label",
        }
    )

    overall = {
        "total_d3_records": int(len(d3)),
        "reference_matched": int(status.eq("both").sum()),
        "reference_unmatched": int(
            status.eq("left_only").sum()
        ),
        "provisional_category_candidates": int(
            d3["category_candidate_only"].sum()
        ),
        "candidate_records_without_normalized_d2_overlap": int(
            (
                d3["category_candidate_only"]
                & ~d3["overlap_original_d2"]
            ).sum()
        ),
        "candidate_records_without_d2_overlap_or_d3_repetition": int(
            (
                d3["category_candidate_only"]
                & ~d3["requires_overlap_review"]
            ).sum()
        ),
        "unique_d3_texts": int(
            d3["normalized_text"].nunique()
        ),
        "category_mappings_approved": False,
        "external_test_approved": False,
        "semantic_independence_established": False,
        "training_performed": False,
        "inference_performed": False,
    }

    summary_path = (
        TABLES / "06_d3_category_feasibility.csv"
    )
    flags_path = (
        TABLES / "06_d3_record_screening_flags.csv"
    )
    metadata_path = (
        REPORTS / "06_d3_feasibility.json"
    )
    report_path = (
        REPORTS / "06_d3_feasibility_report.txt"
    )

    summary.to_csv(summary_path, index=False)
    flags.to_csv(flags_path, index=False)

    metadata = {
        "script": "06_d3_binary_feasibility",
        "input_sha256": {
            "combined_dataset": file_sha256(RAW_PATH),
            "d3_comparison": file_sha256(D3_PATH),
            "frozen_d2": file_sha256(FROZEN_PATH),
        },
        "results": overall,
        "mapping_policy": (
            "Lexical category hints only. "
            "No approved binary FR/NFR mapping."
        ),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "D3 BINARY CLASSIFICATION FEASIBILITY AUDIT",
        "=" * 72,
        "",
        "CATEGORY STATUS SUMMARY",
        summary.to_string(index=False),
        "",
        "OVERALL RESULTS",
        json.dumps(overall, indent=2),
        "",
        "LIMITATIONS",
        "- Source category definitions remain unverified.",
        "- Category candidates are not approved FR/NFR labels.",
        "- Record semantics may disagree with category names.",
        "- Normalized overlap does not detect paraphrases.",
        "- Repetition flags are record-level.",
        "- Project-level independence remains unverified.",
        "- No external evaluation manifest was created.",
        "- No training or inference was performed.",
    ]

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nCATEGORY FEASIBILITY SUMMARY")
    print(summary.to_string(index=False))

    print("\nOVERALL FEASIBILITY")
    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in [
        summary_path,
        flags_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Original category inventory: VERIFIED AGAINST COMPARISON")
    print("Provisional category feasibility: MEASURED")
    print("Normalized D2 overlap: SCREENED")
    print("Original taxonomy approval: PENDING")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 06 completed.")


if __name__ == "__main__":
    main()
