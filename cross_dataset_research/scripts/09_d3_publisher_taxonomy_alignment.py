
#!/usr/bin/env python3
"""
Cross-Dataset Research - Script 09

Align the matched DOSSPRE category names with the
publisher-documented SR/NSR taxonomy.

This is a taxonomy audit, not FR/NFR relabeling.
Original data, models and frozen splits remain unchanged.
"""

from pathlib import Path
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

SOURCE_URL = "https://data.mendeley.com/datasets/23xtbvk6yp/1"
SOURCE_DOI = "10.17632/23xtbvk6yp.1"

# Categories explicitly described by the publisher.
PUBLISHER_NSR = {
    "functionality", "performance",
    "usability", "portability",
}

PUBLISHER_SR = {
    "availability", "authentication",
    "authorisation", "authorization",
    "immunity", "integrity",
    "intrusiond", "confidentiality",
    "auditing", "survivability",
    "maintainability",
}

# Diagnostic normalization of obvious spelling variants.
# These are recorded separately from the source spelling.
SPELLING_VARIANTS = {
    "maintanability": "maintainability",
    "maintenability": "maintainability",
}


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    key = str(value).strip().casefold()
    return SPELLING_VARIANTS.get(key, key)


def family(value):
    if value in PUBLISHER_NSR:
        return "PUBLISHER_NSR"

    if value in PUBLISHER_SR:
        return "PUBLISHER_SR"

    return "UNLISTED_OR_UNVERIFIED"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 09")
    print("DOSSPRE PUBLISHER TAXONOMY ALIGNMENT")
    print("=" * 72)

    df = pd.read_csv(
        INPUT,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )

    required = {
        "Requirement ID", "_merge",
        "original_labels", "combined_label",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    if len(df) != 1292:
        raise ValueError("Unexpected D3 record count")

    if (
        df["Requirement ID"].str.strip().eq("").any()
        or df["Requirement ID"].duplicated().any()
    ):
        raise ValueError("Invalid requirement identifiers")

    matched = df[df["_merge"].eq("both")].copy()
    unmatched = df[df["_merge"].eq("left_only")].copy()

    if len(matched) != 1267 or len(unmatched) != 25:
        raise ValueError("Reference coverage changed")

    rows = []

    for _, record in df.iterrows():
        labels = (
            [
                label.strip()
                for label in record["original_labels"].split("|")
                if label.strip()
            ]
            if record["_merge"] == "both"
            else []
        )

        normalized = [canonical(x) for x in labels]
        families = sorted(set(family(x) for x in normalized))

        if not labels:
            status = "ORIGINAL_REFERENCE_UNMATCHED"
        elif len(labels) > 1:
            status = "MULTI_LABEL_REVIEW"
        elif families == ["UNLISTED_OR_UNVERIFIED"]:
            status = "CATEGORY_NOT_IN_PUBLISHER_LIST"
        elif families == ["PUBLISHER_NSR"]:
            status = "DOCUMENTED_NSR_CATEGORY"
        elif families == ["PUBLISHER_SR"]:
            status = "DOCUMENTED_SR_CATEGORY"
        else:
            status = "TAXONOMY_REVIEW"

        rows.append({
            "requirement_id": record["Requirement ID"],
            "unified_label": record["combined_label"],
            "original_labels": record["original_labels"],
            "canonical_categories": "|".join(normalized),
            "publisher_families": "|".join(families),
            "status": status,
            "fr_nfr_mapping_approved": False,
            "external_test_approved": False,
        })

    result = pd.DataFrame(rows)

    summary = (
        result.groupby(
            ["status", "unified_label"],
            as_index=False
        )
        .size()
        .rename(columns={"size": "records"})
        .sort_values(
            ["status", "unified_label"]
        )
    )

    if len(result) != 1292 or int(summary["records"].sum()) != 1292:
        raise ValueError("Record accounting failed")

    record_path = TABLES / "09_d3_publisher_taxonomy_records.csv"
    summary_path = TABLES / "09_d3_publisher_taxonomy_summary.csv"
    report_path = REPORTS / "09_d3_publisher_taxonomy_report.txt"
    metadata_path = REPORTS / "09_d3_publisher_taxonomy.json"

    result.to_csv(record_path, index=False)
    summary.to_csv(summary_path, index=False)

    metadata = {
        "script": "09_d3_publisher_taxonomy_alignment",
        "input_sha256": file_hash(INPUT),
        "publisher_url": SOURCE_URL,
        "publisher_doi": SOURCE_DOI,
        "original_task": "Security vs Non-Security Requirements",
        "research_task": "Functional vs Non-Functional Requirements",
        "matched": len(matched),
        "unmatched": len(unmatched),
        "mapping_fr_nfr_approved": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "DOSSPRE PUBLISHER TAXONOMY ALIGNMENT",
        "=" * 72,
        f"Publisher: {SOURCE_URL}",
        f"DOI: {SOURCE_DOI}",
        "",
        "Original classification task: SR vs NSR",
        "Research classification task: FR vs NFR",
        "",
        "The classification tasks are not equivalent.",
        "Publisher category alignment does not establish",
        "FR/NFR ground-truth annotations.",
        "",
        "RECORD SUMMARY",
        summary.to_string(index=False),
        "",
        "LIMITATIONS",
        "- Spelling normalization is diagnostic only.",
        "- Multi-label records require separate review.",
        "- Unlisted categories require source verification.",
        "- Individual requirement semantics are unverified.",
        "- No binary FR/NFR labels were approved.",
        "- No external evaluation was conducted.",
    ]

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nTAXONOMY ALIGNMENT SUMMARY")
    print(summary.to_string(index=False))

    print("\nFILES GENERATED")
    for path in [
        record_path, summary_path,
        metadata_path, report_path
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Publisher taxonomy: DOCUMENTED")
    print("Original SR/NSR distinction: RECORDED")
    print("FR/NFR binary mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")


if __name__ == "__main__":
    main()
