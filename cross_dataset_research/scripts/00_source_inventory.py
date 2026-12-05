
#!/usr/bin/env python3
"""
00_source_inventory.py

Cross-Dataset Research
Phase 1: Original Dataset Source Inventory

Read-only audit of the original combined dataset.
No dataset filtering, relabeling, model training, or inference.
"""

from pathlib import Path
import json
import re

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATASET = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

OUTPUT = ROOT / "cross_dataset_research" / "outputs"
REPORTS = OUTPUT / "reports"
TABLES = OUTPUT / "tables"

EXPECTED_SOURCES = ["D1", "D2", "D3", "D4", "D5"]

for folder in (REPORTS, TABLES):
    folder.mkdir(parents=True, exist_ok=True)


def normalize_column(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def detect_column(df, candidates):
    """Match candidate column names without punctuation sensitivity."""
    names = {normalize_column(c): c for c in df.columns}

    for candidate in candidates:
        key = normalize_column(candidate)
        if key in names:
            return names[key]

    return None


def detect_source_column(df):
    """
    Prefer a source-like column whose nonempty values are D1-D5.

    Never infer source membership from row ordering.
    """
    candidates = [
        "Source",
        "Source Dataset",
        "Dataset Source",
        "Dataset",
        "Data Source",
        "Source ID",
        "Dataset ID",
    ]

    candidate = detect_column(df, candidates)

    if candidate:
        return candidate

    for column in df.columns:
        values = (
            df[column]
            .astype("string")
            .str.strip()
            .str.upper()
            .dropna()
        )

        if len(values) == 0:
            continue

        observed = set(values.unique())

        if observed and observed.issubset(set(EXPECTED_SOURCES)):
            return column

    return None


def missing_count(series):
    values = series.astype("string").str.strip()
    return int((values.isna() | values.eq("")).sum())


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 00")
    print("SOURCE INVENTORY AND FEASIBILITY AUDIT")
    print("=" * 72)

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    df = pd.read_csv(
        DATASET,
        dtype="string",
        low_memory=False,
        keep_default_na=False,
    )

    print(f"\nInput: {DATASET.name}")
    print(f"Records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nCOLUMN SCHEMA")
    for i, column in enumerate(df.columns, start=1):
        print(f"{i:02d}. {column}")

    source_col = detect_source_column(df)

    label_col = detect_column(
        df,
        [
            "Class",
            "Label",
            "Requirement Type",
            "Requirement Class",
            "Type",
            "Category",
        ],
    )

    text_col = detect_column(
        df,
        [
            "Requirement Text (Original Requirement)",
            "Requirement Text",
            "Original Requirement",
            "Requirement",
            "Text",
        ],
    )

    project_col = detect_column(
        df,
        [
            "Project ID",
            "ProjectID",
            "Project",
            "Project Name",
        ],
    )

    columns = {
        "source": source_col,
        "label": label_col,
        "text": text_col,
        "project": project_col,
    }

    print("\nDETECTED COLUMNS")
    for role, column in columns.items():
        print(f"{role:10s}: {column or 'NOT DETECTED'}")

    if source_col is None:
        raise ValueError(
            "Source column could not be determined safely. "
            "Inspect the column schema above before proceeding."
        )

    sources = df[source_col].astype("string").str.strip().str.upper()

    source_rows = []
    label_rows = []

    print("\nSOURCE DISTRIBUTION")
    print("-" * 72)

    for source in EXPECTED_SOURCES:
        subset = df.loc[sources.eq(source)]
        count = len(subset)

        record = {
            "source": source,
            "records": count,
            "percentage": round(100 * count / len(df), 4),
            "projects": (
                int(subset[project_col].nunique())
                if project_col else None
            ),
            "missing_text": (
                missing_count(subset[text_col])
                if text_col else None
            ),
            "missing_labels": (
                missing_count(subset[label_col])
                if label_col else None
            ),
        }

        source_rows.append(record)

        print(
            f"{source}: {count:,} records "
            f"({record['percentage']:.2f}%)"
        )

        if label_col:
            counts = (
                subset[label_col]
                .astype("string")
                .str.strip()
                .replace("", "<BLANK>")
                .value_counts(dropna=False)
            )

            for label, n in counts.items():
                label_rows.append({
                    "source": source,
                    "original_label": str(label),
                    "records": int(n),
                })

    unexpected = sorted(
        set(sources.dropna().unique()) - set(EXPECTED_SOURCES)
    )

    if unexpected:
        print("\nUNEXPECTED SOURCE VALUES:")
        print(unexpected)

    source_table = pd.DataFrame(source_rows)
    label_table = pd.DataFrame(
        label_rows,
        columns=["source", "original_label", "records"],
    )

    source_table.to_csv(
        TABLES / "00_source_inventory.csv",
        index=False,
    )

    label_table.to_csv(
        TABLES / "00_source_label_distribution.csv",
        index=False,
    )

    metadata = {
        "study": "cross_dataset_research",
        "phase": "source_inventory",
        "input_dataset": str(DATASET),
        "total_records": int(len(df)),
        "columns": list(df.columns),
        "detected_columns": columns,
        "source_counts": {
            row["source"]: row["records"]
            for row in source_rows
        },
        "unexpected_source_values": unexpected,
        "source_mapping_verified": False,
        "label_mapping_verified": False,
        "external_test_eligibility_established": False,
        "model_training_performed": False,
        "model_inference_performed": False,
    }

    with open(
        REPORTS / "00_source_inventory.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)

    with open(
        REPORTS / "00_source_inventory_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write("CROSS-DATASET SOURCE INVENTORY\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Total records: {len(df)}\n")
        file.write(f"Input: {DATASET}\n\n")

        file.write("DETECTED COLUMNS\n")
        for role, column in columns.items():
            file.write(f"{role}: {column}\n")

        file.write("\nSOURCE DISTRIBUTION\n")
        file.write(source_table.to_string(index=False))

        file.write("\n\nSOURCE LABEL DISTRIBUTION\n")
        file.write(label_table.to_string(index=False))

        file.write("\n\nLIMITATIONS\n")
        file.write(
            "Source provenance has not been independently "
            "verified by this script.\n"
        )
        file.write(
            "Original labels have not been harmonized "
            "into FR/NFR.\n"
        )
        file.write(
            "Overlap with D2 training, validation, and test "
            "requirements has not yet been assessed.\n"
        )
        file.write(
            "No external evaluation dataset has been approved.\n"
        )

    print("\nOUTPUTS")
    print(TABLES / "00_source_inventory.csv")
    print(TABLES / "00_source_label_distribution.csv")
    print(REPORTS / "00_source_inventory.json")
    print(REPORTS / "00_source_inventory_report.txt")

    print("\nRESEARCH STATUS")
    print("Source inventory: COMPLETED")
    print("Source verification: PENDING")
    print("Label harmonization: PENDING")
    print("Cross-source overlap audit: PENDING")
    print("External evaluation: NOT STARTED")


if __name__ == "__main__":
    main()
