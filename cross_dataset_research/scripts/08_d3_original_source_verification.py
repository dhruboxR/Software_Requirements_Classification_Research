
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 08: INDEPENDENT DOSSPRE SOURCE VERIFICATION

Read the original DOSSPRE CSV using Windows-1252.

Independently reconstruct normalized-text matches between
original DOSSPRE and the unified D3 partition.

Compare independently reconstructed matches with the
historical D3 comparison file.

No binary relabeling, training, inference, or modification
of existing research artifacts.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import unicodedata

import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path.home() / "THESIS_DATASET_2"

ORIGINAL = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Original Datasets"
    / "2 Datasets from Mendeley"
    / "DOSSPRE 1.0Original.csv"
)

COMBINED = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

HISTORICAL = (
    ROOT
    / "dataset_exploration/outputs/tables"
    / "18_d3_dosspre_comparison.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

EXPECTED_ORIGINAL = 1316
EXPECTED_D3 = 1292
HISTORICAL_MATCHED = 1267

ID_COL = "Requirement ID"
TEXT_COL = "Requirement Text (Original Requirement)"


# ============================================================
# 2. UTILITIES
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_csv(path, encoding="utf-8"):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        encoding=encoding,
        keep_default_na=False,
        low_memory=False,
    )


def normalize(value):
    """
    Conservative text normalization.

    1. Unicode NFKC normalization.
    2. Remove matching enclosing quotation marks.
    3. Collapse whitespace.
    4. Unicode case folding.

    Internal punctuation and words are preserved.
    """
    if pd.isna(value):
        return ""

    text = unicodedata.normalize(
        "NFKC", str(value)
    ).strip()

    matching_quotes = {
        ("'", "'"),
        ('"', '"'),
        ("‘", "’"),
        ("“", "”"),
    }

    if len(text) >= 2:
        if (text[0], text[-1]) in matching_quotes:
            text = text[1:-1].strip()

    text = re.sub(r"\s+", " ", text)
    return text.casefold()


def categories(values):
    """
    Preserve all original source categories.
    """
    return sorted({
        str(value).strip()
        for value in values
        if str(value).strip()
    })


def label_signature(values):
    return "|".join(categories(values))


def validate_columns(df, required, name):
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


# ============================================================
# 3. MAIN
# ============================================================

def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 08")
    print("INDEPENDENT DOSSPRE SOURCE VERIFICATION")
    print("=" * 72)

    # --------------------------------------------------------
    # Load all inputs
    # --------------------------------------------------------

    original = read_csv(
        ORIGINAL, encoding="cp1252"
    )

    combined = read_csv(COMBINED)
    historical = read_csv(HISTORICAL)

    validate_columns(
        original,
        ["Project ID", "Class", "Requirement"],
        "Original DOSSPRE",
    )

    validate_columns(
        combined,
        ["Datasets", ID_COL, "Class", TEXT_COL],
        "Combined dataset",
    )

    validate_columns(
        historical,
        [ID_COL, "_merge", "original_labels"],
        "Historical comparison",
    )

    d3 = combined.loc[
        combined["Datasets"]
        .str.strip()
        .str.upper()
        .eq("D3")
    ].copy()

    print("\nINPUT VERIFICATION")
    print(f"Original DOSSPRE records: {len(original)}")
    print(f"Unified D3 records: {len(d3)}")
    print(
        f"Historical comparison records: "
        f"{len(historical)}"
    )

    if len(original) != EXPECTED_ORIGINAL:
        raise ValueError(
            "Unexpected original DOSSPRE size"
        )

    if len(d3) != EXPECTED_D3:
        raise ValueError(
            "Unexpected unified D3 size"
        )

    if len(historical) != EXPECTED_D3:
        raise ValueError(
            "Unexpected historical comparison size"
        )

    for name, df in [
        ("D3", d3),
        ("Historical comparison", historical),
    ]:
        if (
            df[ID_COL].isna().any()
            or df[ID_COL].str.strip().eq("").any()
            or df[ID_COL].duplicated().any()
        ):
            raise ValueError(
                f"{name}: invalid requirement IDs"
            )

    if set(d3[ID_COL]) != set(historical[ID_COL]):
        raise ValueError(
            "Historical and unified D3 IDs disagree"
        )

    # --------------------------------------------------------
    # Original source normalization
    # --------------------------------------------------------

    original["_normalized"] = (
        original["Requirement"].map(normalize)
    )

    d3["_normalized"] = d3[TEXT_COL].map(normalize)

    if original["_normalized"].eq("").any():
        raise ValueError(
            "Original DOSSPRE contains empty normalized text"
        )

    if d3["_normalized"].eq("").any():
        raise ValueError(
            "Unified D3 contains empty normalized text"
        )

    # Preserve every original label associated with a
    # normalized requirement text.
    reference = defaultdict(list)
    project_reference = defaultdict(set)

    for _, row in original.iterrows():
        key = row["_normalized"]

        reference[key].append(row["Class"])
        project_reference[key].add(
            str(row["Project ID"]).strip()
        )

    original_categories = {
        key: label_signature(values)
        for key, values in reference.items()
    }

    # --------------------------------------------------------
    # Independent matching
    # --------------------------------------------------------

    d3["independent_match"] = (
        d3["_normalized"].isin(original_categories)
    )

    d3["independent_original_labels"] = (
        d3["_normalized"]
        .map(original_categories)
        .fillna("")
    )

    d3["source_occurrences"] = (
        d3["_normalized"].map(
            lambda key: len(reference.get(key, []))
        )
    )

    d3["source_project_count"] = (
        d3["_normalized"].map(
            lambda key: len(
                project_reference.get(key, set())
            )
        )
    )

    # --------------------------------------------------------
    # Compare against historical matching
    # --------------------------------------------------------

    historical_status = (
        historical[[ID_COL, "_merge", "original_labels"]]
        .rename(columns={
            "_merge": "historical_match_status",
            "original_labels": "historical_original_labels",
        })
    )

    historical_status["historical_match"] = (
        historical_status["historical_match_status"]
        .str.strip()
        .eq("both")
    )

    d3 = d3.merge(
        historical_status,
        on=ID_COL,
        how="left",
        validate="one_to_one",
    )

    if d3["historical_match"].isna().any():
        raise ValueError(
            "Some D3 records lack historical match status"
        )

    d3["match_status_agrees"] = (
        d3["independent_match"]
        == d3["historical_match"]
    )

    def labels_agree(row):
        if not (
            row["independent_match"]
            and row["historical_match"]
        ):
            return False

        # The historical file joins categories using '|'.
        # Compare as sets to avoid order-only differences.
        a = {
            value.strip()
            for value in str(
                row["independent_original_labels"]
            ).split("|")
            if value.strip()
        }

        b = {
            value.strip()
            for value in str(
                row["historical_original_labels"]
            ).split("|")
            if value.strip()
        }

        return a == b

    d3["original_labels_agree"] = d3.apply(
        labels_agree, axis=1
    )

    d3["requires_review"] = (
        ~d3["match_status_agrees"]
        | (
            d3["independent_match"]
            & d3["historical_match"]
            & ~d3["original_labels_agree"]
        )
    )

    # --------------------------------------------------------
    # Original category inventory
    # --------------------------------------------------------

    category_inventory = (
        original.groupby("Class", dropna=False)
        .agg(
            records=("Requirement", "size"),
            unique_texts=("_normalized", "nunique"),
            projects=("Project ID", "nunique"),
        )
        .reset_index()
        .rename(columns={"Class": "original_category"})
        .sort_values(
            "records", ascending=False
        )
    )

    # --------------------------------------------------------
    # Summary metrics
    # --------------------------------------------------------

    independently_matched = int(
        d3["independent_match"].sum()
    )

    historical_matched = int(
        d3["historical_match"].sum()
    )

    match_disagreements = int(
        (~d3["match_status_agrees"]).sum()
    )

    label_disagreements = int(
        (
            d3["independent_match"]
            & d3["historical_match"]
            & ~d3["original_labels_agree"]
        ).sum()
    )

    recovered = int(
        (
            d3["independent_match"]
            & ~d3["historical_match"]
        ).sum()
    )

    historical_only = int(
        (
            ~d3["independent_match"]
            & d3["historical_match"]
        ).sum()
    )

    summary = {
        "original_dosspre_rows": len(original),
        "original_unique_normalized_texts": (
            original["_normalized"].nunique()
        ),
        "unified_d3_rows": len(d3),
        "historical_matched_rows": historical_matched,
        "independently_matched_rows": independently_matched,
        "independently_unmatched_rows": (
            len(d3) - independently_matched
        ),
        "match_status_disagreements": match_disagreements,
        "original_label_disagreements": label_disagreements,
        "newly_matched_historical_unmatched": recovered,
        "historical_matched_not_reproduced": historical_only,
        "original_source_taxonomy_verified": False,
        "binary_mapping_approved": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    # --------------------------------------------------------
    # Record-level review index, without original texts
    # --------------------------------------------------------

    review_columns = [
        ID_COL,
        "Class",
        "independent_match",
        "historical_match",
        "independent_original_labels",
        "historical_original_labels",
        "source_occurrences",
        "source_project_count",
        "match_status_agrees",
        "original_labels_agree",
        "requires_review",
    ]

    review = d3[review_columns].copy()

    review = review.rename(columns={
        ID_COL: "requirement_id",
        "Class": "unified_label",
    })

    review["binary_mapping_approved"] = False

    # --------------------------------------------------------
    # Save artifacts
    # --------------------------------------------------------

    category_path = (
        TABLES / "08_dosspre_original_category_inventory.csv"
    )

    review_path = (
        TABLES / "08_d3_independent_source_matching.csv"
    )

    metadata_path = (
        REPORTS / "08_d3_source_verification.json"
    )

    report_path = (
        REPORTS / "08_d3_source_verification_report.txt"
    )

    category_inventory.to_csv(
        category_path, index=False
    )

    review.to_csv(
        review_path, index=False
    )

    metadata = {
        "script": "08_d3_original_source_verification",
        "input_sha256": {
            "original_dosspre": sha256_file(ORIGINAL),
            "combined_dataset": sha256_file(COMBINED),
            "historical_comparison": sha256_file(HISTORICAL),
        },
        "original_encoding": "cp1252",
        "normalization": (
            "NFKC, matching enclosing quotes, "
            "whitespace collapse, casefold"
        ),
        "results": summary,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 08: INDEPENDENT DOSSPRE VERIFICATION",
        "=" * 72,
        "",
        "ORIGINAL CATEGORY INVENTORY",
        category_inventory.to_string(index=False),
        "",
        "INDEPENDENT MATCHING RESULTS",
        json.dumps(summary, indent=2),
        "",
        "LIMITATIONS",
        "- Text equality does not prove full provenance.",
        "- Normalization may not recover all edited texts.",
        "- Original category semantics remain unverified.",
        "- Matching does not approve binary labels.",
        "- No model training or inference was performed.",
    ]

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\nORIGINAL DOSSPRE CATEGORIES")
    print(category_inventory.to_string(index=False))

    print("\nINDEPENDENT SOURCE VERIFICATION")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in [
        category_path,
        review_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Original DOSSPRE file: LOADED")
    print("Independent text matching: COMPLETED")
    print("Historical matching comparison: COMPLETED")
    print("Original category definitions: NOT VERIFIED")
    print("Binary mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 08 completed.")


if __name__ == "__main__":
    main()
