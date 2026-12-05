
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 11: D1 PRELIMINARY CANDIDATE SCREENING

Checks:
  1. Original PROMISE matching and label consistency
  2. Normalized-text overlap with raw D2
  3. Internal D1 duplicate requirements
  4. Candidate class distribution
  5. Record-level exclusion reasons

This is an eligibility audit, NOT a final evaluation set.

No label mapping, training, inference, or modifications
to existing dataset/model artifacts.
"""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

AUDIT = (
    ROOT / "cross_dataset_research/outputs/tables"
    / "10_d1_provenance_review.csv"
)

OUT = ROOT / "cross_dataset_research/outputs"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_D1 = 979
EXPECTED_D2 = 4993


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def normalize(value):
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def require(df, cols, name):
    missing = set(cols) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 11")
    print("D1 PRELIMINARY CANDIDATE SCREENING")
    print("=" * 72)

    raw = load(RAW)
    audit = load(AUDIT)

    require(
        raw,
        [ID, "Datasets", "Class", TEXT],
        "Combined dataset"
    )

    require(
        audit,
        [
            "requirement_id",
            "label_status",
            "original_labels",
            "unified_label",
            "overlap_raw_d2",
            "matched_promise",
        ],
        "Script 10 audit"
    )

    source = raw["Datasets"].str.strip().str.upper()

    d1 = raw.loc[source.eq("D1")].copy()
    d2 = raw.loc[source.eq("D2")].copy()

    if len(d1) != EXPECTED_D1:
        raise ValueError("Unexpected D1 record count")

    if len(d2) != EXPECTED_D2:
        raise ValueError("Unexpected D2 record count")

    if len(audit) != EXPECTED_D1:
        raise ValueError(
            "Script 10 record count mismatch"
        )

    for name, df, column in [
        ("D1", d1, ID),
        ("Audit", audit, "requirement_id"),
    ]:
        values = df[column].str.strip()

        if values.eq("").any() or values.duplicated().any():
            raise ValueError(
                f"{name}: missing or duplicate IDs"
            )

    if set(d1[ID]) != set(audit["requirement_id"]):
        raise ValueError(
            "D1 IDs and Script 10 IDs differ"
        )

    # --------------------------------------------------------
    # 1. Rebuild conservative text-overlap evidence
    # --------------------------------------------------------

    d1["_norm"] = d1[TEXT].map(normalize)

    d2_norms = set(d2[TEXT].map(normalize))

    if d1["_norm"].eq("").any():
        raise ValueError("D1 has empty normalized text")

    d1["recomputed_d2_overlap"] = (
        d1["_norm"].isin(d2_norms)
    )

    frequencies = d1["_norm"].value_counts()

    d1["same_text_occurrences"] = (
        d1["_norm"].map(frequencies)
    )

    d1["repeated_within_d1"] = (
        d1["same_text_occurrences"] > 1
    )

    # --------------------------------------------------------
    # 2. Join previously verified provenance evidence
    # --------------------------------------------------------

    df = d1.merge(
        audit,
        left_on=ID,
        right_on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    if df["label_status"].isna().any():
        raise ValueError(
            "Missing Script 10 provenance rows"
        )

    stored_overlap = (
        df["overlap_raw_d2"]
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    if stored_overlap.isna().any():
        raise ValueError(
            "Invalid stored overlap flags"
        )

    if not (
        stored_overlap.astype(bool)
        == df["recomputed_d2_overlap"]
    ).all():
        raise ValueError(
            "D2 overlap differs from Script 10"
        )

    if int(df["recomputed_d2_overlap"].sum()) != 138:
        raise ValueError(
            "D2 overlap does not match Script 10"
        )

    status_counts = (
        df["label_status"].value_counts().to_dict()
    )

    expected_status = {
        "ORIGINAL_LABEL_AGREES": 937,
        "ORIGINAL_LABEL_DISAGREES": 9,
        "UNMATCHED_ORIGINAL_REFERENCE": 33,
    }

    if status_counts != expected_status:
        raise ValueError(
            f"Unexpected label status: {status_counts}"
        )

    # --------------------------------------------------------
    # 3. Define conservative screening rules
    # --------------------------------------------------------

    df["original_annotation_agrees"] = (
        df["label_status"].eq(
            "ORIGINAL_LABEL_AGREES"
        )
    )

    df["no_raw_d2_overlap"] = (
        ~df["recomputed_d2_overlap"]
    )

    # Exclude all members of repeated-text groups.
    # We can later reconsider deduplication with a
    # predefined, non-outcome-based policy.
    df["unique_text_within_d1"] = (
        ~df["repeated_within_d1"]
    )

    df["preliminary_candidate"] = (
        df["original_annotation_agrees"]
        & df["no_raw_d2_overlap"]
        & df["unique_text_within_d1"]
    )

    def exclusion_reason(row):
        reasons = []

        if not row["original_annotation_agrees"]:
            reasons.append(row["label_status"])

        if not row["no_raw_d2_overlap"]:
            reasons.append("OVERLAP_WITH_ORIGINAL_D2")

        if not row["unique_text_within_d1"]:
            reasons.append("REPEATED_WITHIN_D1")

        return (
            "|".join(reasons)
            if reasons else "PASSES_INITIAL_SCREENING"
        )

    df["screening_reason"] = df.apply(
        exclusion_reason, axis=1
    )

    # --------------------------------------------------------
    # 4. Compute aggregate summaries
    # --------------------------------------------------------

    category_summary = (
        df.groupby("Class", dropna=False)
        .agg(
            total_records=(ID, "size"),
            matched_agreement=(
                "original_annotation_agrees", "sum"
            ),
            overlapping_d2=(
                "recomputed_d2_overlap", "sum"
            ),
            repeated_text_records=(
                "repeated_within_d1", "sum"
            ),
            preliminary_candidates=(
                "preliminary_candidate", "sum"
            ),
        )
        .reset_index()
        .rename(columns={"Class": "unified_label"})
        .sort_values("total_records", ascending=False)
    )

    reason_summary = (
        df.groupby("screening_reason")
        .size()
        .reset_index(name="records")
        .sort_values("records", ascending=False)
    )

    # No requirement texts are exported.
    flags = df[
        [
            ID,
            "Class",
            "original_labels",
            "label_status",
            "recomputed_d2_overlap",
            "repeated_within_d1",
            "same_text_occurrences",
            "preliminary_candidate",
            "screening_reason",
        ]
    ].rename(columns={
        ID: "requirement_id",
        "Class": "unified_label",
    }).copy()

    flags["fr_nfr_mapping_approved"] = False
    flags["external_test_approved"] = False

    # --------------------------------------------------------
    # 5. Save reports and tables
    # --------------------------------------------------------

    paths = {
        "category": (
            TABLES / "11_d1_candidate_class_summary.csv"
        ),
        "reasons": (
            TABLES / "11_d1_screening_reason_summary.csv"
        ),
        "flags": (
            TABLES / "11_d1_candidate_screening_flags.csv"
        ),
        "metadata": (
            REPORTS / "11_d1_candidate_screening.json"
        ),
        "report": (
            REPORTS / "11_d1_candidate_screening_report.txt"
        ),
    }

    category_summary.to_csv(
        paths["category"], index=False
    )

    reason_summary.to_csv(
        paths["reasons"], index=False
    )

    flags.to_csv(
        paths["flags"], index=False
    )

    counts = {
        "original_d1_records": len(df),
        "original_label_agreements": int(
            df["original_annotation_agrees"].sum()
        ),
        "d2_overlapping_records": int(
            df["recomputed_d2_overlap"].sum()
        ),
        "repeated_text_records": int(
            df["repeated_within_d1"].sum()
        ),
        "unique_normalized_texts": int(
            df["_norm"].nunique()
        ),
        "preliminary_candidates": int(
            df["preliminary_candidate"].sum()
        ),
        "excluded_records": int(
            (~df["preliminary_candidate"]).sum()
        ),
    }

    if (
        counts["preliminary_candidates"]
        + counts["excluded_records"]
        != len(df)
    ):
        raise ValueError("Screening counts do not reconcile")

    metadata = {
        "script": "11_d1_candidate_screening",
        "input_sha256": {
            "combined_dataset": sha256_file(RAW),
            "script10_audit": sha256_file(AUDIT),
        },
        "screening_policy": {
            "require_original_label_agreement": True,
            "exclude_normalized_overlap_with_raw_d2": True,
            "exclude_all_repeated_d1_texts": True,
        },
        "results": counts,
        "original_taxonomy_definitions_verified": False,
        "semantic_independence_verified": False,
        "project_independence_verified": False,
        "fr_nfr_mapping_approved": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "CROSS-DATASET RESEARCH",
        "SCRIPT 11: D1 PRELIMINARY CANDIDATE SCREENING",
        "=" * 72,
        "",
        "CLASS-SPECIFIC SCREENING",
        category_summary.to_string(index=False),
        "",
        "SCREENING REASONS",
        reason_summary.to_string(index=False),
        "",
        "COUNTS",
        json.dumps(counts, indent=2),
        "",
        "LIMITATIONS",
        "- Screening does not verify FR/NFR semantics.",
        "- Only normalized exact overlap is excluded.",
        "- Semantic near-duplicates remain unexamined.",
        "- Original project independence is not verified.",
        "- All members of D1 repeated groups are excluded.",
        "- No external test manifest was approved.",
        "- No model inference or training was performed.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nCLASS-SPECIFIC SCREENING")
    print(category_summary.to_string(index=False))

    print("\nSCREENING REASONS")
    print(reason_summary.to_string(index=False))

    print("\nOVERALL SCREENING")
    for key, value in counts.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("PROMISE label agreement: VERIFIED")
    print("Normalized D2 overlap: SCREENED")
    print("D1 repeated texts: SCREENED")
    print("Preliminary candidates: IDENTIFIED")
    print("Original FR/NFR taxonomy: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 11 completed.")


if __name__ == "__main__":
    main()
