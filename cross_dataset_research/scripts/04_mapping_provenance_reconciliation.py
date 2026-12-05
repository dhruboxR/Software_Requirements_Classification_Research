
#!/usr/bin/env python3
"""
Cross-Dataset Research
Script 04: Mapping Provenance Reconciliation

Reconciles D3 and D4 source-mapping coverage against
existing record-level evidence.

Read-only with respect to original and historical data.
No automatic relabeling, model training, or inference.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

EXPLORATION = ROOT / "dataset_exploration/outputs/tables"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

SOURCE_DATA = {
    "D3": {
        "comparison": EXPLORATION / "18_d3_dosspre_comparison.csv",
        "unmatched": EXPLORATION / "18_d3_unmatched_requirements.csv",
        "mapping": EXPLORATION / "18_d3_label_mapping.csv",
        "expected": 1292,
        "expected_mapped": 1267,
    },
    "D4": {
        "comparison": EXPLORATION / "16_d4_label_mapping_records.csv",
        "unmatched": None,
        "mapping": EXPLORATION / "16_d4_label_transformation_matrix.csv",
        "expected": 1520,
        "expected_mapped": 1518,
    },
}

ID_COL = "Requirement ID"
LABEL_COL = "combined_label"


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def require_columns(df, names, title):
    missing = set(names) - set(df.columns)

    if missing:
        raise ValueError(
            f"{title} missing columns: {sorted(missing)}"
        )


def validate_ids(df, expected, title):
    require_columns(df, [ID_COL], title)

    ids = df[ID_COL].str.strip()

    if len(df) != expected:
        raise ValueError(
            f"{title}: expected {expected} rows, "
            f"found {len(df)}"
        )

    if ids.isna().any() or ids.eq("").any():
        raise ValueError(
            f"{title}: blank requirement IDs"
        )

    if ids.duplicated().any():
        raise ValueError(
            f"{title}: duplicate requirement IDs"
        )


def mapping_counts(df, label_column):
    """
    Aggregate source-to-combined label pairs.

    Source label strings remain unchanged.
    """
    return (
        df.groupby(
            [label_column, LABEL_COL],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
        .sort_values(
            [label_column, LABEL_COL]
        )
        .reset_index(drop=True)
    )


def historical_counts(path, label_column):
    df = read_csv(path)

    require_columns(
        df,
        [label_column, LABEL_COL, "count"],
        str(path),
    )

    df["count"] = pd.to_numeric(
        df["count"],
        errors="raise",
    )

    if df["count"].isna().any():
        raise ValueError(
            f"Missing mapping counts: {path}"
        )

    if (df["count"] <= 0).any():
        raise ValueError(
            f"Invalid mapping counts: {path}"
        )

    if (df["count"] % 1 != 0).any():
        raise ValueError(
            f"Non-integer mapping counts: {path}"
        )

    df["count"] = df["count"].astype(int)

    return (
        df.groupby(
            [label_column, LABEL_COL],
            as_index=False,
        )["count"]
        .sum()
        .sort_values(
            [label_column, LABEL_COL]
        )
        .reset_index(drop=True)
    )


def reconcile_d3(config):
    comparison = read_csv(config["comparison"])
    unmatched = read_csv(config["unmatched"])

    validate_ids(
        comparison,
        config["expected"],
        "D3 comparison",
    )

    require_columns(
        comparison,
        [
            "_merge",
            "original_labels",
            LABEL_COL,
        ],
        "D3 comparison",
    )

    require_columns(
        unmatched,
        [ID_COL],
        "D3 unmatched file",
    )

    status = comparison["_merge"].str.strip()

    unexpected = set(status.unique()) - {
        "both",
        "left_only",
    }

    if unexpected:
        raise ValueError(
            f"Unexpected D3 match statuses: {unexpected}"
        )

    matched = comparison.loc[
        status.eq("both")
    ].copy()

    missing = comparison.loc[
        status.eq("left_only")
    ].copy()

    historical = historical_counts(
        config["mapping"],
        "original_labels",
    )

    reconstructed = mapping_counts(
        matched,
        "original_labels",
    )

    reconstructed_equals_historical = (
        reconstructed.equals(historical)
    )

    missing_ids = set(missing[ID_COL])
    unmatched_ids = set(unmatched[ID_COL])

    unmatched_file_agrees = (
        len(unmatched) == len(missing)
        and len(unmatched_ids) == len(unmatched)
        and missing_ids == unmatched_ids
    )

    flags = []

    for _, row in missing.iterrows():
        flags.append({
            "source": "D3",
            "requirement_id": row[ID_COL],
            "combined_label": row[LABEL_COL],
            "original_source_labels": "",
            "reconciliation_status": (
                "UNMATCHED_TO_ORIGINAL_REFERENCE"
            ),
            "mapping_approved": False,
        })

    summary = {
        "source": "D3",
        "original_records": len(comparison),
        "mapped_records": len(matched),
        "unaccounted_records": len(missing),
        "expected_mapped_records": (
            config["expected_mapped"]
        ),
        "historical_mapping_reproduced": bool(
            reconstructed_equals_historical
        ),
        "unmatched_file_agrees": bool(
            unmatched_file_agrees
        ),
        "reconciliation_passed": bool(
            len(matched) == config["expected_mapped"]
            and len(missing) == 25
            and reconstructed_equals_historical
            and unmatched_file_agrees
        ),
        "remaining_issue": (
            "Original source labels unavailable "
            "for unmatched records"
        ),
    }

    return summary, flags


def reconcile_d4(config):
    comparison = read_csv(config["comparison"])

    validate_ids(
        comparison,
        config["expected"],
        "D4 comparison",
    )

    require_columns(
        comparison,
        [
            "source_labels",
            "source_label_count",
            LABEL_COL,
        ],
        "D4 comparison",
    )

    counts = pd.to_numeric(
        comparison["source_label_count"],
        errors="coerce",
    )

    single = comparison.loc[
        counts.eq(1)
    ].copy()

    multiple = comparison.loc[
        counts.gt(1)
    ].copy()

    unresolved = comparison.loc[
        counts.isna() | counts.le(0)
    ].copy()

    historical = historical_counts(
        config["mapping"],
        "source_labels",
    )

    reconstructed = mapping_counts(
        single,
        "source_labels",
    )

    reconstructed_equals_historical = (
        reconstructed.equals(historical)
    )

    flags = []

    for _, row in multiple.iterrows():
        flags.append({
            "source": "D4",
            "requirement_id": row[ID_COL],
            "combined_label": row[LABEL_COL],
            "original_source_labels": (
                row["source_labels"]
            ),
            "reconciliation_status": (
                "MULTIPLE_ORIGINAL_SOURCE_LABELS"
            ),
            "mapping_approved": False,
        })

    for _, row in unresolved.iterrows():
        flags.append({
            "source": "D4",
            "requirement_id": row[ID_COL],
            "combined_label": row[LABEL_COL],
            "original_source_labels": (
                row["source_labels"]
            ),
            "reconciliation_status": (
                "NO_VALID_SOURCE_LABEL_COUNT"
            ),
            "mapping_approved": False,
        })

    summary = {
        "source": "D4",
        "original_records": len(comparison),
        "mapped_records": len(single),
        "unaccounted_records": (
            len(multiple) + len(unresolved)
        ),
        "expected_mapped_records": (
            config["expected_mapped"]
        ),
        "multiple_source_label_records": len(multiple),
        "invalid_source_label_records": len(unresolved),
        "historical_mapping_reproduced": bool(
            reconstructed_equals_historical
        ),
        "reconciliation_passed": bool(
            len(single) == config["expected_mapped"]
            and len(multiple) == 2
            and len(unresolved) == 0
            and reconstructed_equals_historical
        ),
        "remaining_issue": (
            "Multiple source labels require "
            "an explicit annotation policy"
        ),
    }

    return summary, flags


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 04")
    print("MAPPING PROVENANCE RECONCILIATION")
    print("=" * 72)

    summaries = []
    flagged_records = []
    input_hashes = {}

    for source, config in SOURCE_DATA.items():

        if source == "D3":
            summary, flags = reconcile_d3(config)
        else:
            summary, flags = reconcile_d4(config)

        summaries.append(summary)
        flagged_records.extend(flags)

        paths = {
            "comparison": config["comparison"],
            "mapping": config["mapping"],
        }

        if config["unmatched"] is not None:
            paths["unmatched"] = config["unmatched"]

        input_hashes[source] = {
            name: sha256(path)
            for name, path in paths.items()
        }

        print(f"\n{source}")
        print("-" * 50)

        for key, value in summary.items():
            print(f"{key}: {value}")

    summary_df = pd.DataFrame(summaries)
    flags_df = pd.DataFrame(
        flagged_records,
        columns=[
            "source",
            "requirement_id",
            "combined_label",
            "original_source_labels",
            "reconciliation_status",
            "mapping_approved",
        ],
    )

    summary_path = (
        TABLES / "04_mapping_reconciliation_summary.csv"
    )

    flags_path = (
        TABLES / "04_unresolved_mapping_records.csv"
    )

    report_path = (
        REPORTS / "04_mapping_reconciliation_report.txt"
    )

    metadata_path = (
        REPORTS / "04_mapping_reconciliation.json"
    )

    summary_df.to_csv(summary_path, index=False)
    flags_df.to_csv(flags_path, index=False)

    all_passed = all(
        summary["reconciliation_passed"]
        for summary in summaries
    )

    metadata = {
        "script": "04_mapping_provenance_reconciliation",
        "input_sha256": input_hashes,
        "reconciliation_results": summaries,
        "historical_mapping_reconciled": all_passed,
        "original_annotations_fully_verified": False,
        "fr_nfr_mapping_approved": False,
        "external_evaluation_approved": False,
        "model_training_performed": False,
        "model_inference_performed": False,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 04: MAPPING PROVENANCE RECONCILIATION",
        "=" * 72,
        "",
        "RECONCILIATION SUMMARY",
        summary_df.to_string(index=False),
        "",
        "UNRESOLVED RECORD COUNTS",
        flags_df.groupby(
            ["source", "reconciliation_status"]
        ).size().to_string(),
        "",
        "INTERPRETATION",
        (
            "This audit tests whether the historical "
            "mapping tables can be reconstructed from "
            "their existing record-level source matches."
        ),
        (
            "Successful reconciliation explains the "
            "aggregate coverage difference but does "
            "not independently validate original labels."
        ),
        "",
        "RESEARCH LIMITATIONS",
        "- Historical matching rules are reused.",
        "- Unmatched D3 annotations remain unresolved.",
        "- Multiple-label D4 annotations remain unapproved.",
        "- Semantic source independence is unverified.",
        "- Binary FR/NFR mapping is not approved.",
        "- No model training or inference occurred.",
    ]

    report_path.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("FINAL RECONCILIATION SUMMARY")
    print("=" * 72)
    print(summary_df.to_string(index=False))

    print("\nFILES GENERATED")
    for path in [
        summary_path,
        flags_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print(
        "Historical mapping reconciliation:",
        "PASS" if all_passed else "REQUIRES INVESTIGATION",
    )
    print("Original annotation verification: PENDING")
    print("FR/NFR mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 04 completed.")


if __name__ == "__main__":
    main()
