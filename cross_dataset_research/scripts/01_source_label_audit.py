
#!/usr/bin/env python3
"""
Cross-Dataset Research
Script 01: Source and Label Taxonomy Audit

Purpose:
- Examine original labels separately for D1-D5.
- Measure source-level label support.
- Check missing labels, text and project identifiers.
- Identify labels needing manual taxonomy verification.
- Preserve original data and frozen D2 research artifacts.

No relabeling, training, inference, or dataset modification.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATASET = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

BASE = ROOT / "cross_dataset_research"

REPORTS = BASE / "outputs" / "reports"
TABLES = BASE / "outputs" / "tables"

SOURCES = ["D1", "D2", "D3", "D4", "D5"]

SOURCE_COL = "Datasets"
LABEL_COL = "Class"
TEXT_COL = "Requirement Text (Original Requirement)"
PROJECT_COL = "Project ID"
ID_COL = "Requirement ID"

REQUIRED_COLUMNS = [
    SOURCE_COL,
    LABEL_COL,
    TEXT_COL,
    PROJECT_COL,
    ID_COL,
]


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def clean(series):
    return series.astype("string").str.strip()


def missing(series):
    values = clean(series)
    return values.isna() | values.eq("")


def normalize_text(series):
    """
    Diagnostic-only normalization.

    This is not the D2 v1.1 frozen similarity grouping
    algorithm and must not be used to claim independence.
    """
    return (
        clean(series)
        .fillna("")
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def label_hint(label):
    """
    Return only a lexical hint.

    This is NOT an approved FR/NFR mapping.
    """
    token = str(label).strip().upper()

    if token in {"FR", "F"}:
        return "FR-LIKE NAME"

    if token == "NFR":
        return "NFR-LIKE NAME"

    if token == "":
        return "MISSING LABEL"

    return "REQUIRES TAXONOMY REVIEW"


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 01")
    print("SOURCE AND LABEL TAXONOMY AUDIT")
    print("=" * 72)

    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)

    df = pd.read_csv(
        DATASET,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )

    absent = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if absent:
        raise ValueError(
            f"Required columns missing: {absent}"
        )

    if len(df) != 8854:
        raise ValueError(
            f"Unexpected dataset size: {len(df)}"
        )

    source = clean(df[SOURCE_COL]).str.upper()

    observed = set(source.dropna().unique())
    unexpected = observed - set(SOURCES)

    if unexpected:
        raise ValueError(
            f"Unexpected sources: {sorted(unexpected)}"
        )

    source_summary = []
    label_summary = []
    project_summary = []

    print("\nSOURCE-LEVEL AUDIT")
    print("-" * 72)

    for src in SOURCES:
        part = df.loc[source.eq(src)].copy()

        labels = clean(part[LABEL_COL])
        texts = clean(part[TEXT_COL])
        projects = clean(part[PROJECT_COL])
        ids = clean(part[ID_COL])

        normalized = normalize_text(part[TEXT_COL])
        valid_text = ~missing(part[TEXT_COL])

        distinct_texts = normalized.loc[
            valid_text
        ].nunique()

        source_summary.append({
            "source": src,
            "records": int(len(part)),
            "unique_original_labels": int(
                labels.loc[~missing(labels)].nunique()
            ),
            "unique_projects": int(
                projects.loc[~missing(projects)].nunique()
            ),
            "missing_labels": int(
                missing(labels).sum()
            ),
            "missing_texts": int(
                missing(texts).sum()
            ),
            "missing_project_ids": int(
                missing(projects).sum()
            ),
            "missing_requirement_ids": int(
                missing(ids).sum()
            ),
            "unique_normalized_texts": int(
                distinct_texts
            ),
            "extra_normalized_text_occurrences": int(
                valid_text.sum() - distinct_texts
            ),
        })

        counts = (
            labels
            .fillna("")
            .replace("", "<BLANK>")
            .value_counts()
        )

        print(
            f"\n{src}: {len(part):,} records | "
            f"{len(counts)} observed label values"
        )

        for label, count in counts.items():
            hint = (
                "MISSING LABEL"
                if label == "<BLANK>"
                else label_hint(label)
            )

            label_summary.append({
                "source": src,
                "original_label": str(label),
                "records": int(count),
                "source_percentage": round(
                    100 * count / len(part), 4
                ),
                "lexical_hint_only": hint,
                "mapping_approved": False,
            })

            print(
                f"  {str(label):12s} "
                f"{count:5d}  {hint}"
            )

        project_counts = (
            projects
            .fillna("")
            .replace("", "<BLANK>")
            .value_counts()
        )

        for project_id, count in project_counts.items():
            project_summary.append({
                "source": src,
                "project_id": str(project_id),
                "records": int(count),
            })

    source_table = pd.DataFrame(source_summary)
    label_table = pd.DataFrame(label_summary)
    project_table = pd.DataFrame(project_summary)

    source_path = (
        TABLES / "01_source_quality_summary.csv"
    )

    label_path = (
        TABLES / "01_source_label_taxonomy.csv"
    )

    project_path = (
        TABLES / "01_source_project_support.csv"
    )

    source_table.to_csv(source_path, index=False)
    label_table.to_csv(label_path, index=False)
    project_table.to_csv(project_path, index=False)

    metadata = {
        "study": "cross_dataset_research",
        "script": "01_source_label_audit",
        "input_file": str(DATASET),
        "input_sha256": sha256_file(DATASET),
        "total_records": len(df),
        "source_counts": {
            src: int(source.eq(src).sum())
            for src in SOURCES
        },
        "mapping_policy": (
            "No labels have been approved for binary "
            "FR/NFR mapping by this audit."
        ),
        "previous_research_reference_files": [
            "dataset_exploration/outputs/reports/"
            "25_label_taxonomy_audit.txt",
            "dataset_exploration/outputs/reports/"
            "26_source_label_verification.txt",
            "dataset_exploration/outputs/tables/"
            "18_d3_label_mapping.csv",
            "dataset_exploration/outputs/tables/"
            "16_d4_label_transformation_matrix.csv",
        ],
        "source_provenance_verified": False,
        "external_evaluation_approved": False,
        "model_inference_performed": False,
    }

    metadata_path = (
        REPORTS / "01_source_label_audit.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 01: SOURCE AND LABEL TAXONOMY AUDIT",
        "=" * 72,
        "",
        f"Dataset: {DATASET.name}",
        f"Dataset SHA256: {metadata['input_sha256']}",
        f"Total records: {len(df)}",
        "",
        "SOURCE QUALITY",
        source_table.to_string(index=False),
        "",
        "ORIGINAL LABEL DISTRIBUTION",
        label_table.to_string(index=False),
        "",
        "METHODOLOGICAL RESTRICTIONS",
        "- Label hints are based on names only.",
        "- No source-to-FR/NFR mapping has been approved.",
        "- No independent provenance verification was performed.",
        "- Project counts do not prove project independence.",
        "- Text repetition was checked only within each source.",
        "- Cross-source and D2 overlap remain unverified.",
        "- No external test set has been established.",
        "- D2 v1.1 artifacts remain unchanged.",
        "",
        "NEXT ACTION",
        "Review original source label definitions and existing",
        "dataset exploration evidence before approving mappings.",
    ]

    report_path = (
        REPORTS / "01_source_label_audit_report.txt"
    )

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nSOURCE QUALITY SUMMARY")
    print(source_table.to_string(index=False))

    print("\nOUTPUTS")
    for path in [
        source_path,
        label_path,
        project_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Original labels: INVENTORIED")
    print("Source quality: DESCRIBED")
    print("FR/NFR mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")


if __name__ == "__main__":
    main()
