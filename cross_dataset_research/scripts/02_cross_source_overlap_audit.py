
#!/usr/bin/env python3
"""
Cross-Dataset Research
Script 02: Cross-Source Overlap and Independence Audit

Compare external source partitions with:
1. The original D2 source
2. The frozen D2 v1.1 research dataset
3. Other external source partitions

Read-only audit. No model inference or data modification.

Exact/normalized text matches only.
Semantic near-duplicate independence is NOT established.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATASET = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

FROZEN = (
    ROOT
    / "dataset_exploration/outputs/validated/"
    "54_d2_v11_frozen_split_manifest.csv"
)

BASE = ROOT / "cross_dataset_research"
TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

SOURCE_COL = "Datasets"
TEXT_COL = "Requirement Text (Original Requirement)"
SPLIT_COL = "split"

EXTERNAL = ["D1", "D3", "D4", "D5"]
ALL_SOURCES = ["D1", "D2", "D3", "D4", "D5"]
SPLITS = ["train", "validation", "test"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(value):
    """
    Conservative diagnostic normalization.

    Does not replace the original D2 similarity-group
    construction or detect semantic paraphrases.
    """
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data():
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not FROZEN.exists():
        raise FileNotFoundError(FROZEN)

    raw = pd.read_csv(
        DATASET,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )

    frozen = pd.read_csv(
        FROZEN,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )

    for col in [SOURCE_COL, TEXT_COL]:
        if col not in raw.columns:
            raise ValueError(f"Missing raw column: {col}")

    for col in [TEXT_COL, SPLIT_COL]:
        if col not in frozen.columns:
            raise ValueError(f"Missing frozen column: {col}")

    raw["_source"] = (
        raw[SOURCE_COL].astype(str).str.strip().str.upper()
    )

    raw["_exact"] = raw[TEXT_COL].astype(str)
    raw["_normalized"] = raw[TEXT_COL].map(normalize)

    frozen["_exact"] = frozen[TEXT_COL].astype(str)
    frozen["_normalized"] = frozen[TEXT_COL].map(normalize)
    frozen["_split"] = (
        frozen[SPLIT_COL].astype(str).str.strip().str.lower()
    )

    if len(raw) != 8854:
        raise ValueError(
            f"Unexpected raw dataset size: {len(raw)}"
        )

    if len(frozen) != 4833:
        raise ValueError(
            f"Unexpected frozen dataset size: {len(frozen)}"
        )

    if set(raw["_source"]) != set(ALL_SOURCES):
        raise ValueError("Unexpected source identifiers")

    if set(frozen["_split"]) != set(SPLITS):
        raise ValueError("Unexpected frozen split labels")

    expected_split_counts = {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }

    actual_split_counts = (
        frozen["_split"].value_counts().to_dict()
    )

    if actual_split_counts != expected_split_counts:
        raise ValueError(
            f"Frozen split counts differ: {actual_split_counts}"
        )

    if (raw["_normalized"] == "").any():
        raise ValueError("Empty normalized text in raw data")

    if (frozen["_normalized"] == "").any():
        raise ValueError("Empty normalized text in frozen data")

    return raw, frozen


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 02")
    print("CROSS-SOURCE OVERLAP AND INDEPENDENCE AUDIT")
    print("=" * 72)

    raw, frozen = load_data()

    d2 = raw.loc[raw["_source"] == "D2"]

    d2_exact = set(d2["_exact"])
    d2_normalized = set(d2["_normalized"])

    frozen_exact = set(frozen["_exact"])
    frozen_normalized = set(frozen["_normalized"])

    split_sets = {
        split: set(
            frozen.loc[
                frozen["_split"] == split,
                "_normalized",
            ]
        )
        for split in SPLITS
    }

    source_sets = {
        source: set(
            raw.loc[
                raw["_source"] == source,
                "_normalized",
            ]
        )
        for source in ALL_SOURCES
    }

    summary = []
    overlap_details = []

    print("\nEXTERNAL SOURCE COMPARISON")
    print("-" * 72)

    for source in EXTERNAL:
        part = raw.loc[raw["_source"] == source]

        normalized = part["_normalized"]
        exact = part["_exact"]

        # Flags are record-level, not unique-text counts.
        raw_d2_exact = exact.isin(d2_exact)
        raw_d2_normalized = normalized.isin(d2_normalized)

        frozen_exact_match = exact.isin(frozen_exact)
        frozen_norm_match = normalized.isin(frozen_normalized)

        split_match = {
            split: normalized.isin(values)
            for split, values in split_sets.items()
        }

        other_external = set().union(
            *[
                source_sets[s]
                for s in EXTERNAL
                if s != source
            ]
        )

        cross_external_match = normalized.isin(
            other_external
        )

        unique_count = normalized.nunique()

        record = {
            "source": source,
            "records": len(part),
            "unique_normalized_texts": unique_count,
            "extra_duplicate_occurrences": (
                len(part) - unique_count
            ),
            "exact_overlap_raw_d2": int(
                raw_d2_exact.sum()
            ),
            "normalized_overlap_raw_d2": int(
                raw_d2_normalized.sum()
            ),
            "exact_overlap_frozen_d2": int(
                frozen_exact_match.sum()
            ),
            "normalized_overlap_frozen_d2": int(
                frozen_norm_match.sum()
            ),
            "overlap_frozen_train": int(
                split_match["train"].sum()
            ),
            "overlap_frozen_validation": int(
                split_match["validation"].sum()
            ),
            "overlap_frozen_test": int(
                split_match["test"].sum()
            ),
            "overlap_other_external_sources": int(
                cross_external_match.sum()
            ),
            "no_normalized_overlap_raw_d2": int(
                (~raw_d2_normalized).sum()
            ),
        }

        summary.append(record)

        print(f"\n{source}")
        for key, value in record.items():
            if key != "source":
                print(f"  {key}: {value}")

        # Save flags for review without publishing
        # the original requirement text.
        for row_index, row in part.iterrows():
            token = row["_normalized"]

            overlap_details.append({
                "source": source,
                "original_row_index": int(row_index),
                "normalized_text_sha256": hashlib.sha256(
                    token.encode("utf-8")
                ).hexdigest(),
                "in_raw_d2": token in d2_normalized,
                "in_frozen_d2": token in frozen_normalized,
                "in_frozen_train": (
                    token in split_sets["train"]
                ),
                "in_frozen_validation": (
                    token in split_sets["validation"]
                ),
                "in_frozen_test": (
                    token in split_sets["test"]
                ),
                "in_other_external_source": (
                    token in other_external
                ),
            })

    summary_df = pd.DataFrame(summary)
    details_df = pd.DataFrame(overlap_details)

    pairwise = []

    for i, left in enumerate(ALL_SOURCES):
        for right in ALL_SOURCES[i + 1:]:
            shared = source_sets[left] & source_sets[right]

            pairwise.append({
                "source_a": left,
                "source_b": right,
                "shared_unique_normalized_texts": (
                    len(shared)
                ),
                "source_a_unique_texts": (
                    len(source_sets[left])
                ),
                "source_b_unique_texts": (
                    len(source_sets[right])
                ),
            })

    pairwise_df = pd.DataFrame(pairwise)

    summary_path = (
        TABLES / "02_external_overlap_summary.csv"
    )

    details_path = (
        TABLES / "02_external_overlap_flags.csv"
    )

    pairwise_path = (
        TABLES / "02_pairwise_source_overlap.csv"
    )

    summary_df.to_csv(summary_path, index=False)
    details_df.to_csv(details_path, index=False)
    pairwise_df.to_csv(pairwise_path, index=False)

    metadata = {
        "script": "02_cross_source_overlap_audit",
        "raw_dataset_sha256": sha256(DATASET),
        "frozen_manifest_sha256": sha256(FROZEN),
        "raw_records": len(raw),
        "frozen_records": len(frozen),
        "comparison": (
            "Exact and conservatively normalized "
            "text equality"
        ),
        "near_duplicate_audit_completed": False,
        "semantic_independence_established": False,
        "external_dataset_approved": False,
        "training_performed": False,
        "inference_performed": False,
        "outputs": [
            str(summary_path),
            str(details_path),
            str(pairwise_path),
        ],
    }

    metadata_path = (
        REPORTS / "02_cross_source_overlap.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 02: CROSS-SOURCE OVERLAP AUDIT",
        "=" * 72,
        "",
        "EXTERNAL SOURCE SUMMARY",
        summary_df.to_string(index=False),
        "",
        "PAIRWISE UNIQUE-TEXT OVERLAP",
        pairwise_df.to_string(index=False),
        "",
        "LIMITATIONS",
        "- Normalized equality does not detect all paraphrases.",
        "- Matches are record-level unless marked unique-text.",
        "- External source project identity is unverified.",
        "- Source-label harmonization has not been approved.",
        "- No external test set has been approved.",
        "- No model inference or training was performed.",
    ]

    report_path = (
        REPORTS / "02_cross_source_overlap_report.txt"
    )

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nPAIRWISE SOURCE OVERLAP")
    print(pairwise_df.to_string(index=False))

    print("\nFILES GENERATED")
    for path in [
        summary_path,
        details_path,
        pairwise_path,
        metadata_path,
        report_path,
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Exact text overlap: CHECKED")
    print("Normalized text overlap: CHECKED")
    print("Semantic near-duplicate overlap: PENDING")
    print("Source independence: NOT ESTABLISHED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")


if __name__ == "__main__":
    main()
