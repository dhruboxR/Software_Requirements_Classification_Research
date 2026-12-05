
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 10: D1 PROMISE PROVENANCE AND TAXONOMY VERIFICATION

Audits:
  1. D1-to-PROMISE matching coverage
  2. Original vs unified label agreement
  3. Multiple source labels and project identifiers
  4. Exact/normalized overlap with original D2
  5. Overlap with frozen D2 train/validation/test

Historical source evidence is checked independently
against the parsed original PROMISE reference.

No source modification, binary relabeling, model training,
or model inference.
"""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATASET_DIR = (
    ROOT / "A Unified Multi-Source Dataset of Software Require"
)

COMBINED = DATASET_DIR / (
    "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

EXPLORE = ROOT / "dataset_exploration/outputs"

PROMISE = (
    EXPLORE / "tables/18_promise_parsed_reference.csv"
)

HISTORICAL = (
    EXPLORE / "tables/18_promise_matched_records.csv"
)

FROZEN = (
    EXPLORE / "validated/54_d2_v11_frozen_split_manifest.csv"
)

OUTPUT = ROOT / "cross_dataset_research/outputs"
TABLES = OUTPUT / "tables"
REPORTS = OUTPUT / "reports"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"
LABEL = "Class"
SOURCE = "Datasets"

EXPECTED_D1 = 979
EXPECTED_PROMISE = 969
EXPECTED_MATCHED_D1 = 946
EXPECTED_FROZEN = 4833


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def normalized(value):
    """
    Conservative normalization used for overlap screening.
    Does not detect semantic paraphrases.
    """
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


def promise_normalized(value):
    """
    Reproduce the normalization documented in the
    earlier PROMISE parser.

    Only matching enclosing quotes are removed.
    """
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).strip()

    pairs = {
        ("'", "'"),
        ('"', '"'),
        ("‘", "’"),
        ("“", "”"),
    }

    if len(text) >= 2:
        if (text[0], text[-1]) in pairs:
            text = text[1:-1].strip()

    return re.sub(r"\s+", " ", text).casefold()


def signature(values):
    return "|".join(
        sorted({
            str(value).strip()
            for value in values
            if str(value).strip()
        })
    )


def split_labels(value):
    return {
        label.strip()
        for label in str(value).split("|")
        if label.strip()
    }


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 10")
    print("D1 PROMISE PROVENANCE AND TAXONOMY VERIFICATION")
    print("=" * 72)

    combined = load(COMBINED)
    original = load(PROMISE)
    historical = load(HISTORICAL)
    frozen = load(FROZEN)

    require(
        combined, [ID, TEXT, LABEL, SOURCE, "Project ID"],
        "Combined dataset"
    )
    require(
        original,
        [
            "normalized_text",
            "original_label",
            "original_project_id",
        ],
        "Original PROMISE reference"
    )
    require(
        historical,
        [
            ID, SOURCE, "promise_labels",
            "promise_projects", "promise_occurrences",
        ],
        "Historical matched records"
    )
    require(
        frozen, [TEXT, "split"],
        "Frozen D2 manifest"
    )

    d1 = combined.loc[
        combined[SOURCE].str.strip().eq("D1")
    ].copy()

    d2 = combined.loc[
        combined[SOURCE].str.strip().eq("D2")
    ].copy()

    historical_d1 = historical.loc[
        historical[SOURCE].str.strip().eq("D1")
    ].copy()

    if len(d1) != EXPECTED_D1:
        raise ValueError("Unexpected D1 size")

    if len(original) != EXPECTED_PROMISE:
        raise ValueError("Unexpected original PROMISE size")

    if len(frozen) != EXPECTED_FROZEN:
        raise ValueError("Unexpected frozen D2 size")

    if len(historical_d1) != EXPECTED_MATCHED_D1:
        raise ValueError(
            "Historical D1 PROMISE coverage differs"
        )

    for name, frame in [
        ("D1", d1),
        ("Historical D1", historical_d1),
    ]:
        ids = frame[ID].str.strip()

        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError(
                f"{name}: invalid requirement identifiers"
            )

    # ------------------------------------------------------
    # 1. Reconstruct PROMISE source reference
    # ------------------------------------------------------

    source_ref = original.copy()

    source_ref["_norm"] = (
        source_ref["normalized_text"]
        .map(promise_normalized)
    )

    ref = (
        source_ref.groupby("_norm")
        .agg(
            reference_labels=(
                "original_label", signature
            ),
            reference_projects=(
                "original_project_id", signature
            ),
            reference_occurrences=(
                "original_label", "size"
            ),
        )
        .reset_index()
    )

    d1["_promise_norm"] = d1[TEXT].map(
        promise_normalized
    )

    d1["_overlap_norm"] = d1[TEXT].map(
        normalized
    )

    d1 = d1.merge(
        ref,
        left_on="_promise_norm",
        right_on="_norm",
        how="left",
        validate="many_to_one",
    )

    d1["matched_promise"] = (
        d1["reference_labels"].notna()
    )

    matched = int(d1["matched_promise"].sum())

    if matched != EXPECTED_MATCHED_D1:
        raise ValueError(
            f"Independent PROMISE matches: {matched}; "
            f"historical: {EXPECTED_MATCHED_D1}"
        )

    # ------------------------------------------------------
    # 2. Check historical evidence
    # ------------------------------------------------------

    history = historical_d1[
        [
            ID,
            "promise_labels",
            "promise_projects",
            "promise_occurrences",
        ]
    ].rename(
        columns={
            "promise_labels": "historical_labels",
            "promise_projects": "historical_projects",
            "promise_occurrences": "historical_occurrences",
        }
    )

    d1 = d1.merge(
        history,
        on=ID,
        how="left",
        validate="one_to_one",
    )

    d1["historical_match"] = (
        d1["historical_labels"].notna()
    )

    if not (
        d1["historical_match"]
        == d1["matched_promise"]
    ).all():
        raise ValueError(
            "Independent and historical match sets differ"
        )

    def historical_agreement(row):
        if not row["matched_promise"]:
            return True

        return (
            split_labels(row["reference_labels"])
            == split_labels(row["historical_labels"])
            and split_labels(row["reference_projects"])
            == split_labels(row["historical_projects"])
            and int(row["reference_occurrences"])
            == int(float(row["historical_occurrences"]))
        )

    d1["historical_evidence_agrees"] = (
        d1.apply(historical_agreement, axis=1)
    )

    if not d1["historical_evidence_agrees"].all():
        raise ValueError(
            "Original PROMISE evidence differs from history"
        )

    # ------------------------------------------------------
    # 3. Check original/unified label agreement
    # ------------------------------------------------------

    def label_status(row):
        if not row["matched_promise"]:
            return "UNMATCHED_ORIGINAL_REFERENCE"

        original_labels = split_labels(
            row["reference_labels"]
        )

        unified = str(row[LABEL]).strip()

        if not unified:
            return "BLANK_UNIFIED_LABEL"

        if len(original_labels) > 1:
            if unified in original_labels:
                return "MULTIPLE_ORIGINAL_LABELS"
            return "MULTIPLE_LABELS_DISAGREEMENT"

        if unified in original_labels:
            return "ORIGINAL_LABEL_AGREES"

        return "ORIGINAL_LABEL_DISAGREES"

    d1["label_status"] = d1.apply(
        label_status, axis=1
    )

    d1["multiple_original_labels"] = (
        d1["reference_labels"].fillna("").map(
            lambda value: len(split_labels(value)) > 1
        )
    )

    # ------------------------------------------------------
    # 4. Project provenance diagnostics
    # ------------------------------------------------------

    d1["original_project_count"] = (
        d1["reference_projects"].fillna("").map(
            lambda value: len(split_labels(value))
        )
    )

    # Project numbers can be renumbered in the unified
    # dataset. No equality is assumed here.
    d1["project_identity_verified"] = False

    # ------------------------------------------------------
    # 5. D2 overlap screening
    # ------------------------------------------------------

    original_d2_texts = set(
        d2[TEXT].map(normalized)
    )

    d1["overlap_raw_d2"] = (
        d1["_overlap_norm"].isin(original_d2_texts)
    )

    split_names = (
        frozen["split"].str.strip().str.lower()
    )

    expected_splits = {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }

    if split_names.value_counts().to_dict() != expected_splits:
        raise ValueError("Frozen D2 splits have changed")

    for split in expected_splits:
        texts = set(
            frozen.loc[
                split_names.eq(split), TEXT
            ].map(normalized)
        )

        d1[f"overlap_frozen_{split}"] = (
            d1["_overlap_norm"].isin(texts)
        )

    # ------------------------------------------------------
    # 6. Aggregate tables
    # ------------------------------------------------------

    status_summary = (
        d1.groupby("label_status")
        .size()
        .reset_index(name="records")
        .sort_values("records", ascending=False)
    )

    matched_d1 = d1.loc[
        d1["matched_promise"]
    ].copy()

    transformation = (
        matched_d1.groupby(
            ["reference_labels", LABEL],
            dropna=False
        )
        .size()
        .reset_index(name="records")
        .rename(columns={
            "reference_labels": "original_labels",
            LABEL: "unified_label",
        })
        .sort_values("records", ascending=False)
    )

    label_overlap = (
        d1.groupby(LABEL, dropna=False)
        .agg(
            records=(ID, "size"),
            promise_matches=("matched_promise", "sum"),
            original_d2_overlap=("overlap_raw_d2", "sum"),
            train_overlap=("overlap_frozen_train", "sum"),
            validation_overlap=(
                "overlap_frozen_validation", "sum"
            ),
            test_overlap=("overlap_frozen_test", "sum"),
        )
        .reset_index()
        .rename(columns={LABEL: "unified_label"})
    )

    # Diagnostic output excludes original requirement text.
    record_columns = [
        ID, "Project ID", LABEL,
        "matched_promise",
        "reference_labels",
        "reference_projects",
        "reference_occurrences",
        "label_status",
        "multiple_original_labels",
        "original_project_count",
        "project_identity_verified",
        "overlap_raw_d2",
        "overlap_frozen_train",
        "overlap_frozen_validation",
        "overlap_frozen_test",
    ]

    records = d1[record_columns].copy()

    records = records.rename(columns={
        ID: "requirement_id",
        "Project ID": "unified_project_id",
        LABEL: "unified_label",
        "reference_labels": "original_labels",
        "reference_projects": "original_project_ids",
        "reference_occurrences": "source_occurrences",
    })

    records["fr_nfr_mapping_approved"] = False
    records["external_test_approved"] = False

    # ------------------------------------------------------
    # 7. Save outputs
    # ------------------------------------------------------

    paths = {
        "status": TABLES / "10_d1_label_agreement_summary.csv",
        "transformation": TABLES / "10_d1_label_transformations.csv",
        "overlap": TABLES / "10_d1_label_overlap_summary.csv",
        "records": TABLES / "10_d1_provenance_review.csv",
        "metadata": REPORTS / "10_d1_promise_verification.json",
        "report": REPORTS / "10_d1_promise_verification_report.txt",
    }

    status_summary.to_csv(paths["status"], index=False)
    transformation.to_csv(
        paths["transformation"], index=False
    )
    label_overlap.to_csv(paths["overlap"], index=False)
    records.to_csv(paths["records"], index=False)

    summary = {
        "d1_records": len(d1),
        "original_promise_records": len(original),
        "matched_to_promise": matched,
        "unmatched_to_promise": len(d1) - matched,
        "historical_matches_reproduced": True,
        "original_label_agreements": int(
            d1["label_status"].eq(
                "ORIGINAL_LABEL_AGREES"
            ).sum()
        ),
        "original_label_disagreements": int(
            d1["label_status"].eq(
                "ORIGINAL_LABEL_DISAGREES"
            ).sum()
        ),
        "multiple_original_label_records": int(
            d1["multiple_original_labels"].sum()
        ),
        "raw_d2_overlap_records": int(
            d1["overlap_raw_d2"].sum()
        ),
        "frozen_train_overlap": int(
            d1["overlap_frozen_train"].sum()
        ),
        "frozen_validation_overlap": int(
            d1["overlap_frozen_validation"].sum()
        ),
        "frozen_test_overlap": int(
            d1["overlap_frozen_test"].sum()
        ),
        "source_project_identity_verified": False,
        "fr_nfr_mapping_approved": False,
        "external_evaluation_approved": False,
        "semantic_independence_verified": False,
        "training_performed": False,
        "inference_performed": False,
    }

    metadata = {
        "script": "10_d1_promise_taxonomy_verification",
        "input_sha256": {
            "combined": sha256(COMBINED),
            "original_promise_reference": sha256(PROMISE),
            "historical_matches": sha256(HISTORICAL),
            "frozen_d2": sha256(FROZEN),
        },
        "results": summary,
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "D1 PROMISE PROVENANCE AND TAXONOMY VERIFICATION",
        "=" * 72,
        "",
        "LABEL STATUS",
        status_summary.to_string(index=False),
        "",
        "ORIGINAL-TO-UNIFIED LABEL TRANSFORMATIONS",
        transformation.to_string(index=False),
        "",
        "LABEL-SPECIFIC D2 OVERLAP",
        label_overlap.to_string(index=False),
        "",
        "SUMMARY",
        json.dumps(summary, indent=2),
        "",
        "LIMITATIONS",
        "- Text matching does not prove dataset independence.",
        "- Unmatched D1 source annotations remain unresolved.",
        "- Unified project IDs may differ from PROMISE IDs.",
        "- Original F/NFR categories need taxonomy review.",
        "- Normalized matches do not detect paraphrases.",
        "- No external test manifest was created.",
        "- No model training or inference was performed.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nD1 LABEL AGREEMENT SUMMARY")
    print(status_summary.to_string(index=False))

    print("\nORIGINAL-TO-UNIFIED TRANSFORMATIONS")
    print(transformation.to_string(index=False))

    print("\nD1 OVERLAP BY UNIFIED LABEL")
    print(label_overlap.to_string(index=False))

    print("\nRESEARCH SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("PROMISE text matching: VERIFIED")
    print("Original label comparison: COMPLETED")
    print("Project identity: NOT VERIFIED")
    print("FR/NFR mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 10 completed.")


if __name__ == "__main__":
    main()
