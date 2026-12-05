
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 03: ORIGINAL-TO-UNIFIED LABEL TRANSFORMATION AUDIT

Purpose:
    Examine existing D3 and D4 label transformation evidence.
    Compare observed mapping counts with the original dataset.
    Detect incomplete or inconsistent mapping coverage.
    Generate review worksheets for subsequent verification.

Important:
    - Does not modify any source dataset.
    - Does not approve FR/NFR label mappings.
    - Does not perform model training or inference.
    - Does not modify frozen D2 v1.1 artifacts.
    - Missing coverage is documented, not silently corrected.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path.home() / "THESIS_DATASET_2"

EXPLORATION = (
    ROOT / "dataset_exploration" / "outputs" / "tables"
)

ORIGINAL_DATASET = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs" / "tables"
REPORTS = BASE / "outputs" / "reports"

INPUTS = {
    "D3": EXPLORATION / "18_d3_label_mapping.csv",
    "D4": EXPLORATION / "16_d4_label_transformation_matrix.csv",
}

SOURCE_COLUMN = "Datasets"
LABEL_COLUMN = "Class"

SOURCES = ["D3", "D4"]

TABLES.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_label(value):
    if pd.isna(value):
        return ""

    return str(value).strip().casefold()


def load_original_inventory():
    """
    Read original combined dataset and derive actual
    D3/D4 label counts.

    This avoids relying on manually copied expectations.
    """

    if not ORIGINAL_DATASET.is_file():
        raise FileNotFoundError(
            f"Original dataset missing: {ORIGINAL_DATASET}"
        )

    df = pd.read_csv(
        ORIGINAL_DATASET,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )

    required = {SOURCE_COLUMN, LABEL_COLUMN}

    if not required.issubset(df.columns):
        raise ValueError(
            "Missing original dataset columns: "
            f"{required - set(df.columns)}"
        )

    df["_source"] = (
        df[SOURCE_COLUMN]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["_label"] = (
        df[LABEL_COLUMN]
        .astype("string")
        .str.strip()
    )

    if len(df) != 8854:
        raise ValueError(
            f"Unexpected original dataset size: {len(df)}"
        )

    inventory = {}

    for source in SOURCES:
        part = df.loc[df["_source"] == source]

        counts = (
            part["_label"]
            .fillna("")
            .replace("", "<BLANK>")
            .value_counts()
            .astype(int)
            .to_dict()
        )

        inventory[source] = {
            "total_records": int(len(part)),
            "label_counts": {
                str(label): int(count)
                for label, count in counts.items()
            },
        }

    return inventory


def review_reason(source, original, combined):
    """
    Return diagnostic review categories.

    A review flag is not evidence that a label is wrong.
    """

    original = normalize_label(original)
    combined = normalize_label(combined)

    if "|" in original:
        return "MULTI_LABEL_ORIGINAL"

    if source == "D3":

        if combined == "nsr":
            return "NSR_MIXED_ORIGINAL_CATEGORIES"

        return "D3_SOURCE_TAXONOMY_VERIFICATION"

    if source == "D4":

        if original == "functional" and combined == "nfr":
            return "FUNCTIONAL_TO_NFR_DISAGREEMENT"

        if original in {
            "non-functional",
            "nonfunctional",
        } and combined == "fr":
            return "NONFUNCTIONAL_TO_FR_DISAGREEMENT"

        if original in {"fr", "nfr"}:

            if original != combined:
                return "BINARY_LABEL_DISAGREEMENT"

            return "BINARY_LABEL_CONSISTENT"

        if original == "other":
            return "OTHER_CATEGORY_AMBIGUITY"

        if original in {
            "interface",
            "security",
            "performance",
        }:
            return "QUALITY_CATEGORY_MAPPING_REVIEW"

        return "ORIGINAL_TAXONOMY_VERIFICATION"

    return "UNCLASSIFIED_REVIEW"


# ============================================================
# 3. LOAD AND VALIDATE MAPPING TABLE
# ============================================================

def load_mapping(source, path):
    """
    Load the previously generated source mapping table.

    The table may contain incomplete coverage.
    This function validates its structure, not completeness.
    """

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )

    source_label_column = (
        "original_labels"
        if source == "D3"
        else "source_labels"
    )

    required = {
        source_label_column,
        "combined_label",
        "count",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{source}: missing columns: {sorted(missing)}"
        )

    frame["count"] = pd.to_numeric(
        frame["count"],
        errors="raise",
    )

    if frame["count"].isna().any():
        raise ValueError(
            f"{source}: null transformation counts"
        )

    if (frame["count"] <= 0).any():
        raise ValueError(
            f"{source}: nonpositive transformation counts"
        )

    if (frame["count"] % 1 != 0).any():
        raise ValueError(
            f"{source}: non-integer transformation counts"
        )

    frame["count"] = frame["count"].astype(int)

    frame["source"] = source

    frame["original_label"] = (
        frame[source_label_column]
        .astype("string")
        .str.strip()
    )

    frame["combined_label"] = (
        frame["combined_label"]
        .astype("string")
        .str.strip()
    )

    if (
        frame["original_label"].isna().any()
        or frame["original_label"].eq("").any()
        or frame["combined_label"].isna().any()
        or frame["combined_label"].eq("").any()
    ):
        raise ValueError(
            f"{source}: blank mapping label encountered"
        )

    frame["review_reason"] = frame.apply(
        lambda row: review_reason(
            source,
            row["original_label"],
            row["combined_label"],
        ),
        axis=1,
    )

    frame["mapping_status"] = "NOT_APPROVED"

    return frame[
        [
            "source",
            "original_label",
            "combined_label",
            "count",
            "review_reason",
            "mapping_status",
        ]
    ].copy()


# ============================================================
# 4. MAPPING COVERAGE AUDIT
# ============================================================

def audit_coverage(source, mapping, original_inventory):
    """
    Compare original combined-dataset label counts
    with counts represented in the historical mapping.

    Differences are preserved as audit findings.

    A negative difference means the mapping contains more
    occurrences than the original inventory for that label.
    """

    expected = original_inventory[source]["label_counts"]

    observed = (
        mapping.groupby("combined_label")["count"]
        .sum()
        .astype(int)
        .to_dict()
    )

    all_labels = sorted(
        set(expected) | set(observed)
    )

    comparison_rows = []

    for label in all_labels:

        expected_count = int(expected.get(label, 0))
        observed_count = int(observed.get(label, 0))

        difference = expected_count - observed_count

        comparison_rows.append({
            "source": source,
            "combined_label": label,
            "original_inventory_count": expected_count,
            "mapping_evidence_count": observed_count,
            "difference": difference,
            "reconciled": difference == 0,
        })

    expected_total = int(
        original_inventory[source]["total_records"]
    )

    mapped_total = int(mapping["count"].sum())

    unaccounted = expected_total - mapped_total

    complete = (
        unaccounted == 0
        and all(
            row["reconciled"]
            for row in comparison_rows
        )
    )

    coverage = {
        "source": source,
        "original_records": expected_total,
        "mapped_records": mapped_total,
        "unaccounted_records": unaccounted,
        "coverage_percentage": round(
            100 * mapped_total / expected_total, 4
        ) if expected_total else 0.0,
        "complete": bool(complete),
    }

    return coverage, comparison_rows


# ============================================================
# 5. MAIN AUDIT
# ============================================================

def main():

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 03")
    print("ORIGINAL-TO-UNIFIED LABEL TRANSFORMATION AUDIT")
    print("=" * 72)

    # --------------------------------------------------------
    # Original dataset inventory
    # --------------------------------------------------------

    inventory = load_original_inventory()

    print("\nORIGINAL SOURCE INVENTORY")
    print("-" * 72)

    for source in SOURCES:
        print(
            f"{source}: "
            f"{inventory[source]['total_records']:,} records"
        )

    # --------------------------------------------------------
    # Load mapping evidence
    # --------------------------------------------------------

    frames = []
    coverage_results = []
    discrepancy_rows = []
    source_hashes = {}

    for source, path in INPUTS.items():

        print(f"\nPROCESSING {source}")
        print("-" * 72)

        mapping = load_mapping(source, path)

        frames.append(mapping)

        source_hashes[source] = sha256_file(path)

        coverage, differences = audit_coverage(
            source,
            mapping,
            inventory,
        )

        coverage_results.append(coverage)
        discrepancy_rows.extend(differences)

        print(
            f"Original records: "
            f"{coverage['original_records']:,}"
        )

        print(
            f"Mapped records: "
            f"{coverage['mapped_records']:,}"
        )

        print(
            f"Unaccounted records: "
            f"{coverage['unaccounted_records']:,}"
        )

        print(
            f"Coverage: "
            f"{coverage['coverage_percentage']:.2f}%"
        )

        if coverage["complete"]:
            print("Mapping count reconciliation: PASS")

        else:
            print(
                "Mapping count reconciliation: "
                "INCOMPLETE / INCONSISTENT"
            )

            print("\nLABEL-LEVEL DIFFERENCES")

            for row in differences:
                if not row["reconciled"]:
                    print(
                        f"  {row['combined_label']}: "
                        f"original={row['original_inventory_count']}, "
                        f"mapped={row['mapping_evidence_count']}, "
                        f"difference={row['difference']}"
                    )

    # --------------------------------------------------------
    # Combine transformation evidence
    # --------------------------------------------------------

    evidence = (
        pd.concat(frames, ignore_index=True)
        .sort_values(
            [
                "source",
                "combined_label",
                "original_label",
            ]
        )
        .reset_index(drop=True)
    )

    coverage_table = pd.DataFrame(
        coverage_results
    )

    discrepancy_table = pd.DataFrame(
        discrepancy_rows
    )

    # --------------------------------------------------------
    # Diagnostic review categories
    # --------------------------------------------------------

    review_summary = (
        evidence.groupby(
            ["source", "review_reason"],
            as_index=False,
        )["count"]
        .sum()
        .rename(
            columns={"count": "mapped_records"}
        )
        .sort_values(
            ["source", "mapped_records"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Review worksheet
    # --------------------------------------------------------

    worksheet = evidence.copy()

    worksheet["proposed_binary_label"] = ""
    worksheet["original_definition_verified"] = ""
    worksheet["provenance_reference"] = ""
    worksheet["independent_review_decision"] = ""
    worksheet["review_notes"] = ""

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    evidence_path = (
        TABLES / "03_label_transformation_evidence.csv"
    )

    coverage_path = (
        TABLES / "03_mapping_coverage_summary.csv"
    )

    discrepancy_path = (
        TABLES / "03_label_mapping_discrepancies.csv"
    )

    review_summary_path = (
        TABLES / "03_transformation_review_summary.csv"
    )

    worksheet_path = (
        TABLES / "03_label_mapping_review_worksheet.csv"
    )

    metadata_path = (
        REPORTS / "03_transformation_audit.json"
    )

    report_path = (
        REPORTS / "03_transformation_audit_report.txt"
    )

    # --------------------------------------------------------
    # Save tables
    # --------------------------------------------------------

    evidence.to_csv(
        evidence_path,
        index=False,
    )

    coverage_table.to_csv(
        coverage_path,
        index=False,
    )

    discrepancy_table.to_csv(
        discrepancy_path,
        index=False,
    )

    review_summary.to_csv(
        review_summary_path,
        index=False,
    )

    worksheet.to_csv(
        worksheet_path,
        index=False,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    all_reconciled = all(
        result["complete"]
        for result in coverage_results
    )

    metadata = {
        "study": "cross_dataset_research",
        "script": "03_label_transformation_audit",
        "original_dataset": str(ORIGINAL_DATASET),
        "original_dataset_sha256": sha256_file(
            ORIGINAL_DATASET
        ),
        "mapping_sources": {
            source: {
                "path": str(INPUTS[source]),
                "sha256": source_hashes[source],
            }
            for source in SOURCES
        },
        "mapping_coverage": {
            result["source"]: {
                "original_records": result["original_records"],
                "mapped_records": result["mapped_records"],
                "unaccounted_records": result[
                    "unaccounted_records"
                ],
                "coverage_percentage": result[
                    "coverage_percentage"
                ],
                "complete": result["complete"],
            }
            for result in coverage_results
        },
        "all_mapping_counts_reconciled": all_reconciled,
        "binary_mapping_approved": False,
        "independent_annotation_completed": False,
        "cross_source_independence_established": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Research report
    # --------------------------------------------------------

    report_lines = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 03: LABEL TRANSFORMATION AUDIT",
        "=" * 72,
        "",
        "ORIGINAL-TO-UNIFIED TRANSFORMATION EVIDENCE",
        evidence.to_string(index=False),
        "",
        "MAPPING COVERAGE",
        coverage_table.to_string(index=False),
        "",
        "LABEL-LEVEL RECONCILIATION",
        discrepancy_table.to_string(index=False),
        "",
        "REVIEW CATEGORIES",
        review_summary.to_string(index=False),
        "",
        "INTERPRETATION",
        (
            "Historical source-mapping evidence was "
            "compared against the original combined dataset."
        ),
        (
            "Incomplete coverage does not automatically "
            "indicate incorrect source labels."
        ),
        (
            "D3 includes original category labels that "
            "cannot safely be assigned to FR/NFR without "
            "source verification."
        ),
        (
            "D4 contains transformations requiring "
            "additional taxonomy and provenance review."
        ),
        "",
        "LIMITATIONS",
        "- Mapping evidence may not cover all original records.",
        "- Aggregate counts cannot identify missing rows.",
        "- Mapping flags do not establish annotation errors.",
        "- Counts do not verify original label correctness.",
        "- Source/project independence is not established.",
        "- No binary mapping was approved.",
        "- No model training or inference was performed.",
        "- Frozen D2 v1.1 artifacts were not modified.",
        "",
        "NEXT STEP",
        (
            "Identify unmatched mapping records and verify "
            "original source label definitions before "
            "constructing external evaluation datasets."
        ),
    ]

    report_path.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("FINAL MAPPING COVERAGE SUMMARY")
    print("=" * 72)

    print(
        coverage_table.to_string(index=False)
    )

    print("\nTRANSFORMATION REVIEW SUMMARY")
    print(
        review_summary.to_string(index=False)
    )

    print("\nFILES GENERATED")

    for path in [
        evidence_path,
        coverage_path,
        discrepancy_path,
        review_summary_path,
        worksheet_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nRESEARCH STATUS")

    if all_reconciled:
        print("Mapping count reconciliation: PASS")
    else:
        print(
            "Mapping count reconciliation: "
            "INCOMPLETE / INCONSISTENT"
        )

    print("Original transformation evidence: CONSOLIDATED")
    print("Mapping discrepancies: DOCUMENTED")
    print("FR/NFR mapping: NOT APPROVED")
    print("Independent annotation verification: PENDING")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 03 completed.")


if __name__ == "__main__":
    main()
