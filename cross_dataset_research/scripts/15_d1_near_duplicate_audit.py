
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 15: D1 NEAR-DUPLICATE SIMILARITY AUDIT

Compare the 476 lower-overlap-risk D1 candidates against:
  - Frozen D2 train (3378)
  - Frozen D2 validation (728)
  - Frozen D2 test (727)
  - Full raw D2 (4993)

Method:
  Character-level TF-IDF, n-grams (3, 5).
  Cosine similarity with L2-normalized vectors.

Outputs:
  - Candidate-level maximum similarities
  - Top 3 neighbors per reference group
  - Similarity threshold diagnostics
  - Class-level similarity summary
  - Reports and input checksums

No automatic exclusions.
No model inference or training.
No external evaluation set created.
"""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path.home() / "THESIS_DATASET_2"

RAW = (
    ROOT / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

FLAGS = (
    ROOT / "cross_dataset_research/outputs/tables"
    / "14_d1_binary_taxonomy_flags.csv"
)

OUT = ROOT / "cross_dataset_research/outputs"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_CANDIDATES = 476

SPLIT_COUNTS = {
    "train": 3378,
    "validation": 728,
    "test": 727,
}

THRESHOLDS = [0.75, 0.85, 0.95]

TOP_K = 3


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def hash_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def normalize(text):
    text = unicodedata.normalize(
        "NFKC", str(text)
    )

    text = text.casefold()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def as_bool(value):
    value = str(value).strip().casefold()

    if value == "true":
        return True

    if value == "false":
        return False

    raise ValueError(
        f"Invalid boolean value: {value}"
    )


def require(df, cols, name):
    missing = set(cols) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def verify_ids(df, column, name):
    ids = df[column].str.strip()

    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(
            f"{name}: blank or duplicate IDs"
        )


def similarity_band(score):
    if score >= 0.95:
        return "VERY_HIGH_LEXICAL_SIMILARITY"

    if score >= 0.85:
        return "HIGH_LEXICAL_SIMILARITY"

    if score >= 0.75:
        return "MODERATE_HIGH_LEXICAL_SIMILARITY"

    return "BELOW_REVIEW_THRESHOLDS"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 15")
    print("D1 NEAR-DUPLICATE SIMILARITY AUDIT")
    print("=" * 72)

    raw = load(RAW)
    frozen = load(FROZEN)
    flags = load(FLAGS)

    require(
        raw,
        [ID, TEXT, "Datasets"],
        "Combined dataset",
    )

    require(
        frozen,
        [TEXT, "split"],
        "Frozen D2 manifest",
    )

    require(
        flags,
        [
            "requirement_id",
            "no_detected_shared_d2_project",
            "proposed_binary_label",
        ],
        "Script 14",
    )

    d1 = raw.loc[
        raw["Datasets"]
        .str.strip()
        .str.upper()
        .eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"]
        .str.strip()
        .str.upper()
        .eq("D2")
    ].copy()

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError(
            "Unexpected combined source counts"
        )

    if len(flags) != 979:
        raise ValueError(
            "Script 14 flag count changed"
        )

    verify_ids(d1, ID, "D1")
    verify_ids(flags, "requirement_id", "Script 14")

    if set(d1[ID]) != set(flags["requirement_id"]):
        raise ValueError(
            "D1 and Script 14 record IDs disagree"
        )

    frozen["normalized_split"] = (
        frozen["split"]
        .str.strip()
        .str.lower()
    )

    actual_splits = (
        frozen["normalized_split"]
        .value_counts()
        .to_dict()
    )

    if actual_splits != SPLIT_COUNTS:
        raise ValueError(
            f"Frozen split counts changed: {actual_splits}"
        )

    # --------------------------------------------------
    # 1. Select the previously screened candidate pool
    # --------------------------------------------------

    df = d1.merge(
        flags[
            [
                "requirement_id",
                "no_detected_shared_d2_project",
                "proposed_binary_label",
            ]
        ],
        left_on=ID,
        right_on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    selected = df[
        "no_detected_shared_d2_project"
    ].map(as_bool)

    candidates = df.loc[selected].copy()

    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError(
            "Candidate count differs from Script 14"
        )

    if set(
        candidates["proposed_binary_label"]
    ) != {"FR", "NFR"}:
        raise ValueError(
            "Unexpected candidate binary label"
        )

    candidates = candidates.reset_index(drop=True)

    candidates["normalized_text"] = (
        candidates[TEXT].map(normalize)
    )

    if candidates["normalized_text"].eq("").any():
        raise ValueError(
            "Candidate has empty normalized text"
        )

    # --------------------------------------------------
    # 2. Build reference groups
    # --------------------------------------------------

    groups = {}

    for split in SPLIT_COUNTS:
        subset = frozen.loc[
            frozen["normalized_split"].eq(split)
        ].copy().reset_index(drop=True)

        groups[split] = subset

    groups["raw_d2"] = d2.reset_index(drop=True)

    for name, frame in groups.items():
        frame["normalized_text"] = (
            frame[TEXT].map(normalize)
        )

        if frame["normalized_text"].eq("").any():
            raise ValueError(
                f"{name}: empty normalized requirement"
            )

    # --------------------------------------------------
    # 3. Fit a shared character-level TF-IDF space
    # --------------------------------------------------

    candidate_texts = (
        candidates["normalized_text"].tolist()
    )

    reference_texts = []

    group_ranges = {}

    offset = len(candidate_texts)

    for name, frame in groups.items():
        texts = frame["normalized_text"].tolist()

        group_ranges[name] = (
            offset,
            offset + len(texts),
        )

        reference_texts.extend(texts)
        offset += len(texts)

    all_texts = candidate_texts + reference_texts

    print("\nTF-IDF CONFIGURATION")
    print("Analyzer: char_wb")
    print("N-gram range: (3, 5)")
    print("Similarity: cosine")
    print(f"Candidates: {len(candidates)}")

    for name, frame in groups.items():
        print(f"{name}: {len(frame)}")

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        norm="l2",
        sublinear_tf=True,
        dtype=np.float32,
    )

    matrix = vectorizer.fit_transform(all_texts)

    query_vectors = matrix[
        :len(candidates)
    ]

    # --------------------------------------------------
    # 4. Find top matches for each reference group
    # --------------------------------------------------

    result = candidates[
        [ID, "proposed_binary_label"]
    ].rename(
        columns={ID: "requirement_id"}
    ).copy()

    neighbors = []

    for group_name, frame in groups.items():
        print(
            f"\nComparing against {group_name}..."
        )

        start, end = group_ranges[group_name]

        reference_vectors = matrix[start:end]

        # Both query and reference vectors are L2-
        # normalized. Their dot product equals cosine
        # similarity. Matrix fits comfortably for
        # 476 x 4993 comparisons.
        similarities = (
            query_vectors @ reference_vectors.T
        ).toarray()

        max_scores = similarities.max(axis=1)

        result[f"max_similarity_{group_name}"] = (
            max_scores
        )

        for i in range(len(candidates)):
            row = similarities[i]

            top_indices = np.argsort(
                -row,
                kind="stable"
            )[:TOP_K]

            for rank, index in enumerate(
                top_indices, start=1
            ):
                reference_row = frame.iloc[
                    int(index)
                ]

                reference_id = ""

                if ID in frame.columns:
                    reference_id = str(
                        reference_row[ID]
                    )

                neighbors.append({
                    "candidate_id": str(
                        candidates.iloc[i][ID]
                    ),
                    "candidate_proposed_label": str(
                        candidates.iloc[i][
                            "proposed_binary_label"
                        ]
                    ),
                    "reference_group": group_name,
                    "reference_row_position": (
                        int(index)
                    ),
                    "reference_requirement_id": (
                        reference_id
                    ),
                    "rank": rank,
                    "cosine_similarity": round(
                        float(row[index]), 6
                    ),
                })

        del similarities

    # --------------------------------------------------
    # 5. Summarize maximum similarities
    # --------------------------------------------------

    group_names = list(groups)

    score_columns = [
        f"max_similarity_{name}"
        for name in group_names
    ]

    result["max_similarity_any_d2_reference"] = (
        result[score_columns].max(axis=1)
    )

    result["similarity_band"] = (
        result["max_similarity_any_d2_reference"]
        .map(similarity_band)
    )

    result["review_similarity_075"] = (
        result["max_similarity_any_d2_reference"]
        .ge(0.75)
    )

    result["review_similarity_085"] = (
        result["max_similarity_any_d2_reference"]
        .ge(0.85)
    )

    result["review_similarity_095"] = (
        result["max_similarity_any_d2_reference"]
        .ge(0.95)
    )

    # These are only screening signals.
    result["semantic_duplicate_confirmed"] = False
    result["independence_approved"] = False
    result["external_test_approved"] = False

    # --------------------------------------------------
    # 6. Threshold diagnostics
    # --------------------------------------------------

    threshold_rows = []

    for group in group_names + ["any_d2_reference"]:
        column = f"max_similarity_{group}"

        for threshold in THRESHOLDS:
            threshold_rows.append({
                "reference_group": group,
                "threshold": threshold,
                "candidate_records_at_or_above": int(
                    result[column].ge(
                        threshold
                    ).sum()
                ),
                "candidate_records_below": int(
                    result[column].lt(
                        threshold
                    ).sum()
                ),
                "total_candidates": len(result),
            })

    thresholds = pd.DataFrame(threshold_rows)

    # --------------------------------------------------
    # 7. Class-specific score distribution
    # --------------------------------------------------

    class_summary = (
        result.groupby(
            "proposed_binary_label",
            as_index=False,
        )
        .agg(
            records=("requirement_id", "size"),
            mean_max_similarity=(
                "max_similarity_any_d2_reference",
                "mean",
            ),
            median_max_similarity=(
                "max_similarity_any_d2_reference",
                "median",
            ),
            similarity_ge_075=(
                "review_similarity_075",
                "sum",
            ),
            similarity_ge_085=(
                "review_similarity_085",
                "sum",
            ),
            similarity_ge_095=(
                "review_similarity_095",
                "sum",
            ),
        )
    )

    # --------------------------------------------------
    # 8. Save audit artifacts
    # --------------------------------------------------

    paths = {
        "scores": (
            TABLES / "15_d1_candidate_similarity_scores.csv"
        ),
        "neighbors": (
            TABLES / "15_d1_top_similarity_neighbors.csv"
        ),
        "thresholds": (
            TABLES / "15_d1_similarity_threshold_summary.csv"
        ),
        "classes": (
            TABLES / "15_d1_similarity_class_summary.csv"
        ),
        "metadata": (
            REPORTS / "15_d1_near_duplicate_audit.json"
        ),
        "report": (
            REPORTS / "15_d1_near_duplicate_audit_report.txt"
        ),
    }

    result.to_csv(
        paths["scores"], index=False
    )

    pd.DataFrame(neighbors).to_csv(
        paths["neighbors"], index=False
    )

    thresholds.to_csv(
        paths["thresholds"], index=False
    )

    class_summary.to_csv(
        paths["classes"], index=False
    )

    metadata = {
        "script": "15_d1_near_duplicate_audit",
        "inputs_sha256": {
            str(path): hash_file(path)
            for path in [RAW, FROZEN, FLAGS]
        },
        "method": {
            "vectorizer": "TfidfVectorizer",
            "analyzer": "char_wb",
            "ngram_range": [3, 5],
            "norm": "l2",
            "sublinear_tf": True,
            "similarity": "cosine",
            "top_neighbors_per_group": TOP_K,
            "diagnostic_thresholds": THRESHOLDS,
        },
        "candidate_count": len(result),
        "reference_group_sizes": {
            name: len(frame)
            for name, frame in groups.items()
        },
        "thresholds_are_automatic_exclusions": False,
        "semantic_independence_verified": False,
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
        "SCRIPT 15: D1 NEAR-DUPLICATE SIMILARITY AUDIT",
        "=" * 72,
        "",
        "SIMILARITY THRESHOLDS",
        thresholds.to_string(index=False),
        "",
        "CLASS-LEVEL SUMMARY",
        class_summary.to_string(index=False),
        "",
        "LIMITATIONS",
        "- TF-IDF measures lexical similarity.",
        "- Similarity scores do not establish duplication.",
        "- Thresholds are diagnostic, not exclusions.",
        "- Low similarity does not prove semantic independence.",
        "- Reference groups can contain the same requirements.",
        "- Human review is required for suspicious pairs.",
        "- No external test set was created.",
        "- No model training or inference was performed.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nSIMILARITY THRESHOLD SUMMARY")
    print(thresholds.to_string(index=False))

    print("\nCLASS-LEVEL SIMILARITY")
    print(class_summary.to_string(index=False))

    print("\nFILES GENERATED")

    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Lexical near-duplicate screening: COMPLETED")
    print("Semantic independence: NOT VERIFIED")
    print("Automatic exclusions: NONE")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 15 completed.")


if __name__ == "__main__":
    main()
