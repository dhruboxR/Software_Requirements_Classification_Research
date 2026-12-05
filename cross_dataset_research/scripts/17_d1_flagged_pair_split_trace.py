
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 17: FLAGGED D1-D2 PAIR SPLIT TRACE

Trace the top three raw-D2 neighbors for each of the
14 flagged D1 candidates into frozen D2 partitions.

Methods:
  - Conservative normalized-text equality
  - Optional requirement-ID agreement when available
  - Retain similarity to each frozen partition

No model predictions, automatic exclusions, or relabeling.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATA = (
    ROOT / "A Unified Multi-Source Dataset of Software Require"
)

RAW = DATA / (
    "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

PAIRS = TABLES / "16_d1_similarity_pair_review.csv"
SCORES = TABLES / "15_d1_candidate_similarity_scores.csv"

TEXT = "Requirement Text (Original Requirement)"
ID = "Requirement ID"

EXPECTED_FLAGGED = 14
SPLITS = {"train", "validation", "test"}


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def normalize(value):
    value = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", value).strip()


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 17")
    print("FLAGGED D1-D2 PAIR SPLIT TRACE")
    print("=" * 72)

    raw = load(RAW)
    frozen = load(FROZEN)
    pairs = load(PAIRS)
    scores = load(SCORES)

    require(raw, ["Datasets", ID, TEXT], "Combined")
    require(frozen, ["split", TEXT], "Frozen")
    require(
        pairs,
        [
            "candidate_id",
            "reference_group",
            "reference_row_position",
            "reference_requirement_id",
            "similarity_rank",
            "cosine_similarity",
            "reference_requirement",
        ],
        "Pair review",
    )
    require(
        scores,
        [
            "requirement_id",
            "max_similarity_train",
            "max_similarity_validation",
            "max_similarity_test",
            "max_similarity_raw_d2",
            "max_similarity_any_d2_reference",
        ],
        "Similarity scores",
    )

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].reset_index(drop=True)

    if len(d2) != 4993 or len(frozen) != 4833:
        raise ValueError("D2 source sizes have changed")

    frozen["_split"] = (
        frozen["split"].str.strip().str.lower()
    )

    if frozen["_split"].value_counts().to_dict() != {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }:
        raise ValueError("Frozen split counts differ")

    frozen["_norm"] = frozen[TEXT].map(normalize)

    # One text may appear in multiple frozen splits.
    # Preserve all observed split memberships.
    text_to_splits = defaultdict(set)
    text_id_to_splits = defaultdict(set)

    has_frozen_id = ID in frozen.columns

    for _, row in frozen.iterrows():
        key = row["_norm"]
        split = row["_split"]

        text_to_splits[key].add(split)

        if has_frozen_id:
            text_id_to_splits[
                (str(row[ID]).strip(), key)
            ].add(split)

    raw_pairs = pairs.loc[
        pairs["reference_group"].eq("raw_d2")
    ].copy()

    if raw_pairs["candidate_id"].nunique() != EXPECTED_FLAGGED:
        raise ValueError("Unexpected flagged candidate count")

    if len(raw_pairs) != EXPECTED_FLAGGED * 3:
        raise ValueError(
            "Expected three raw-D2 neighbors per candidate"
        )

    raw_pairs["similarity_rank"] = pd.to_numeric(
        raw_pairs["similarity_rank"],
        errors="raise",
    )

    raw_pairs["reference_row_position"] = pd.to_numeric(
        raw_pairs["reference_row_position"],
        errors="raise",
    ).astype(int)

    if not raw_pairs.groupby("candidate_id")[
        "similarity_rank"
    ].apply(lambda s: set(s) == {1, 2, 3}).all():
        raise ValueError("Invalid neighbor ranks")

    results = []

    for _, pair in raw_pairs.iterrows():
        position = int(pair["reference_row_position"])

        if not 0 <= position < len(d2):
            raise ValueError("Invalid D2 row position")

        original_row = d2.iloc[position]

        expected_text = str(original_row[TEXT])
        provided_text = str(pair["reference_requirement"])

        if expected_text != provided_text:
            raise ValueError(
                "Stored reference text differs from original D2"
            )

        reference_id = str(original_row[ID]).strip()
        stored_id = str(
            pair["reference_requirement_id"]
        ).strip()

        if stored_id and stored_id != reference_id:
            raise ValueError("D2 requirement ID mismatch")

        key = normalize(expected_text)

        matched_splits = text_to_splits.get(key, set())

        if has_frozen_id:
            id_splits = text_id_to_splits.get(
                (reference_id, key), set()
            )
            id_status = "CHECKED"
        else:
            id_splits = set()
            id_status = "ID_COLUMN_UNAVAILABLE"

        results.append({
            "candidate_id": pair["candidate_id"],
            "proposed_label": pair[
                "candidate_proposed_binary_label"
            ],
            "raw_d2_reference_id": reference_id,
            "raw_d2_row_position": position,
            "neighbor_rank": int(
                pair["similarity_rank"]
            ),
            "cosine_similarity": float(
                pair["cosine_similarity"]
            ),
            "frozen_text_match": bool(matched_splits),
            "frozen_text_splits": "|".join(
                sorted(matched_splits)
            ),
            "frozen_id_text_match": bool(id_splits),
            "frozen_id_text_splits": "|".join(
                sorted(id_splits)
            ),
            "id_check_status": id_status,
            "raw_d2_text": expected_text,
            "manual_semantic_review": "PENDING",
        })

    traced = pd.DataFrame(results)

    score_index = scores.set_index("requirement_id")

    summaries = []

    for candidate_id, group in traced.groupby("candidate_id"):
        top = group.loc[
            group["neighbor_rank"].eq(1)
        ]

        if len(top) != 1:
            raise ValueError("Missing rank-one neighbor")

        row = top.iloc[0]
        score = score_index.loc[candidate_id]

        summaries.append({
            "candidate_id": candidate_id,
            "proposed_label": row["proposed_label"],
            "closest_raw_d2_id": row["raw_d2_reference_id"],
            "closest_raw_d2_similarity": row[
                "cosine_similarity"
            ],
            "closest_raw_d2_frozen_splits": row[
                "frozen_text_splits"
            ],
            "any_top3_raw_d2_text_in_frozen": bool(
                group["frozen_text_match"].any()
            ),
            "max_similarity_train": float(
                score["max_similarity_train"]
            ),
            "max_similarity_validation": float(
                score["max_similarity_validation"]
            ),
            "max_similarity_test": float(
                score["max_similarity_test"]
            ),
            "max_similarity_raw_d2": float(
                score["max_similarity_raw_d2"]
            ),
            "manual_review_status": "PENDING",
            "independence_approved": False,
            "external_test_approved": False,
        })

    summary = pd.DataFrame(summaries).sort_values(
        "closest_raw_d2_similarity",
        ascending=False,
    )

    paths = {
        "traces": (
            TABLES / "17_d1_raw_d2_neighbor_split_traces.csv"
        ),
        "summary": (
            TABLES / "17_d1_flagged_split_trace_summary.csv"
        ),
        "metadata": (
            REPORTS / "17_d1_flagged_split_trace.json"
        ),
        "report": (
            REPORTS / "17_d1_flagged_split_trace_report.txt"
        ),
    }

    traced.to_csv(paths["traces"], index=False)
    summary.to_csv(paths["summary"], index=False)

    metadata = {
        "script": "17_d1_flagged_pair_split_trace",
        "inputs_sha256": {
            str(p): sha256(p)
            for p in [RAW, FROZEN, PAIRS, SCORES]
        },
        "flagged_candidates": len(summary),
        "raw_d2_pairs_traced": len(traced),
        "frozen_id_column_available": has_frozen_id,
        "closest_raw_d2_text_present_in_frozen": int(
            summary["closest_raw_d2_frozen_splits"]
            .ne("").sum()
        ),
        "limitations": [
            "Text membership does not establish row identity.",
            "An ID-and-text match is stronger evidence when "
            "IDs are available and consistent.",
            "Absence of an exact match does not exclude paraphrases.",
            "Similarity scores are not proof of contamination.",
            "No model inference or external test approval.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    paths["report"].write_text(
        "\n".join([
            "SCRIPT 17: FLAGGED PAIR SPLIT TRACE",
            "=" * 72,
            "",
            summary.to_string(index=False),
            "",
            "LIMITATIONS",
            *metadata["limitations"],
        ]) + "\n",
        encoding="utf-8",
    )

    print("\nFLAGGED CANDIDATE SPLIT TRACE")
    print(summary.to_string(index=False))

    print("\nSUMMARY")
    print("Flagged candidates:", len(summary))
    print("Raw D2 pairs traced:", len(traced))
    print(
        "Closest raw D2 texts present in frozen:",
        metadata["closest_raw_d2_text_present_in_frozen"],
    )
    print(
        "Frozen requirement ID column available:",
        has_frozen_id,
    )

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Frozen split membership: SCREENED")
    print("Human pair adjudication: PENDING")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 17 completed.")


if __name__ == "__main__":
    main()
