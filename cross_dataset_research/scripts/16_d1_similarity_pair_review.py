
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 16: D1-D2 SIMILARITY PAIR REVIEW

Recover original requirement texts for candidates with
TF-IDF cosine similarity >= 0.75.

Create:
  - Detailed pair-review worksheet
  - Candidate-level review worksheet
  - Review summary
  - Reproducibility metadata

All decisions remain unreviewed.
No automatic exclusions, training, or inference.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

SCORES = TABLES / "15_d1_candidate_similarity_scores.csv"
NEIGHBORS = TABLES / "15_d1_top_similarity_neighbors.csv"

TEXT = "Requirement Text (Original Requirement)"
ID = "Requirement ID"

THRESHOLD = 0.75
EXPECTED_CANDIDATES = 476
EXPECTED_FLAGGED = 14

GROUPS = ("train", "validation", "test", "raw_d2")


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def check_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{name}: missing {sorted(missing)}"
        )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)
    return digest.hexdigest()


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 16")
    print("D1-D2 SUSPICIOUS REQUIREMENT PAIR REVIEW")
    print("=" * 72)

    raw = load(RAW)
    frozen = load(FROZEN)
    scores = load(SCORES)
    neighbors = load(NEIGHBORS)

    check_columns(
        raw,
        [ID, TEXT, "Datasets", "Class"],
        "Combined dataset",
    )

    check_columns(
        frozen, [TEXT, "split"], "Frozen manifest"
    )

    check_columns(
        scores,
        [
            "requirement_id",
            "proposed_binary_label",
            "max_similarity_any_d2_reference",
        ],
        "Similarity scores",
    )

    check_columns(
        neighbors,
        [
            "candidate_id",
            "reference_group",
            "reference_row_position",
            "reference_requirement_id",
            "rank",
            "cosine_similarity",
        ],
        "Similarity neighbors",
    )

    d1 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].reset_index(drop=True)

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError("Source counts changed")

    if len(scores) != EXPECTED_CANDIDATES:
        raise ValueError("Candidate count changed")

    if (
        d1[ID].duplicated().any()
        or scores["requirement_id"].duplicated().any()
    ):
        raise ValueError("Duplicate candidate identifiers")

    d1_index = d1.set_index(ID)

    if not set(scores["requirement_id"]).issubset(
        set(d1_index.index)
    ):
        raise ValueError("Candidate IDs missing from D1")

    frozen_splits = (
        frozen["split"].str.strip().str.lower()
    )

    if frozen_splits.value_counts().to_dict() != {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }:
        raise ValueError("Frozen split counts changed")

    references = {
        split: frozen.loc[
            frozen_splits.eq(split)
        ].reset_index(drop=True)
        for split in ("train", "validation", "test")
    }

    references["raw_d2"] = d2

    scores = scores.copy()
    scores["max_score"] = pd.to_numeric(
        scores["max_similarity_any_d2_reference"],
        errors="raise",
    )

    flagged = scores.loc[
        scores["max_score"].ge(THRESHOLD)
    ].copy()

    if len(flagged) != EXPECTED_FLAGGED:
        raise ValueError(
            f"Expected {EXPECTED_FLAGGED} flagged candidates, "
            f"found {len(flagged)}"
        )

    flagged_ids = set(flagged["requirement_id"])

    selected_neighbors = neighbors.loc[
        neighbors["candidate_id"].isin(flagged_ids)
    ].copy()

    selected_neighbors["row_index"] = pd.to_numeric(
        selected_neighbors["reference_row_position"],
        errors="raise",
    ).astype(int)

    selected_neighbors["rank_number"] = pd.to_numeric(
        selected_neighbors["rank"],
        errors="raise",
    ).astype(int)

    selected_neighbors["score"] = pd.to_numeric(
        selected_neighbors["cosine_similarity"],
        errors="raise",
    )

    if not set(
        selected_neighbors["reference_group"]
    ).issubset(set(GROUPS)):
        raise ValueError("Unexpected reference group")

    # Verify that each flagged candidate has its stored
    # top-three neighbors from every reference group.
    per_group = selected_neighbors.groupby(
        ["candidate_id", "reference_group"]
    ).size()

    if (
        len(per_group) != EXPECTED_FLAGGED * len(GROUPS)
        or not per_group.eq(3).all()
    ):
        raise ValueError(
            "Incomplete top-three neighbor evidence"
        )

    candidate_info = flagged.set_index(
        "requirement_id"
    )

    pair_rows = []

    for _, match in selected_neighbors.iterrows():
        candidate_id = str(match["candidate_id"])
        group = str(match["reference_group"])
        position = int(match["row_index"])

        frame = references[group]

        if position < 0 or position >= len(frame):
            raise ValueError(
                f"Out-of-range reference row: {group}/{position}"
            )

        source_row = d1_index.loc[candidate_id]
        target_row = frame.iloc[position]

        reference_id = (
            str(target_row[ID])
            if ID in frame.columns
            else ""
        )

        stored_id = str(
            match["reference_requirement_id"]
        ).strip()

        if stored_id and stored_id != reference_id:
            raise ValueError(
                "Stored reference ID disagrees with source"
            )

        pair_rows.append({
            "candidate_id": candidate_id,
            "candidate_original_label": str(
                source_row["Class"]
            ),
            "candidate_proposed_binary_label": str(
                candidate_info.loc[
                    candidate_id,
                    "proposed_binary_label"
                ]
            ),
            "candidate_requirement": str(
                source_row[TEXT]
            ),
            "reference_group": group,
            "reference_row_position": position,
            "reference_requirement_id": reference_id,
            "reference_requirement": str(
                target_row[TEXT]
            ),
            "reference_original_label": (
                str(target_row["Class"])
                if "Class" in frame.columns
                else ""
            ),
            "similarity_rank": int(
                match["rank_number"]
            ),
            "cosine_similarity": float(
                match["score"]
            ),
            "manual_pair_decision": "",
            "same_underlying_requirement": "",
            "material_constraint_difference": "",
            "reviewer_notes": "",
        })

    pairs = pd.DataFrame(pair_rows)

    if len(pairs) != EXPECTED_FLAGGED * len(GROUPS) * 3:
        raise ValueError("Pair-review count mismatch")

    # Reconcile each candidate's top stored neighbor
    # against its Script 15 maximum score.
    observed_max = pairs.groupby(
        "candidate_id"
    )["cosine_similarity"].max()

    for candidate_id, max_score in observed_max.items():
        expected = float(
            candidate_info.loc[candidate_id, "max_score"]
        )

        if abs(float(max_score) - expected) > 0.00002:
            raise ValueError(
                f"Maximum similarity mismatch: {candidate_id}"
            )

    pairs = pairs.sort_values(
        [
            "candidate_id",
            "cosine_similarity",
            "reference_group",
        ],
        ascending=[True, False, True],
    )

    # One row per candidate for final review.
    best_pairs = (
        pairs.sort_values(
            ["candidate_id", "cosine_similarity"],
            ascending=[True, False],
        )
        .drop_duplicates("candidate_id")
        .copy()
    )

    review = best_pairs[
        [
            "candidate_id",
            "candidate_original_label",
            "candidate_proposed_binary_label",
            "candidate_requirement",
            "reference_group",
            "reference_requirement_id",
            "reference_requirement",
            "cosine_similarity",
        ]
    ].copy()

    review["review_status"] = "PENDING"
    review["confirmed_duplicate"] = ""
    review["confirmed_semantic_paraphrase"] = ""
    review["material_constraint_difference"] = ""
    review["reviewer_1"] = ""
    review["reviewer_2"] = ""
    review["adjudication"] = ""
    review["review_notes"] = ""
    review["evaluation_eligibility_approved"] = False

    summary = (
        review.groupby(
            "candidate_proposed_binary_label"
        )
        .agg(
            flagged_candidates=("candidate_id", "size"),
            highest_similarity=("cosine_similarity", "max"),
            mean_similarity=("cosine_similarity", "mean"),
        )
        .reset_index()
    )

    paths = {
        "pairs": TABLES / "16_d1_similarity_pair_review.csv",
        "worksheet": TABLES / "16_d1_candidate_review_worksheet.csv",
        "summary": TABLES / "16_d1_review_summary.csv",
        "metadata": REPORTS / "16_d1_similarity_review.json",
        "report": REPORTS / "16_d1_similarity_review_report.txt",
    }

    pairs.to_csv(paths["pairs"], index=False)
    review.to_csv(paths["worksheet"], index=False)
    summary.to_csv(paths["summary"], index=False)

    metadata = {
        "script": "16_d1_similarity_pair_review",
        "inputs_sha256": {
            str(path): sha256(path)
            for path in [
                RAW, FROZEN, SCORES, NEIGHBORS
            ]
        },
        "threshold": THRESHOLD,
        "flagged_candidates": len(flagged),
        "review_pairs": len(pairs),
        "candidate_reviews_completed": 0,
        "automatic_exclusions": 0,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "SCRIPT 16: D1 SIMILARITY PAIR REVIEW",
        "=" * 72,
        "",
        "FLAGGED CANDIDATE SUMMARY",
        summary.to_string(index=False),
        "",
        f"Total candidates flagged: {len(flagged)}",
        f"Detailed candidate-reference pairs: {len(pairs)}",
        "",
        "REVIEW GUIDELINES",
        "Inspect whether each pair expresses the same",
        "underlying requirement, including numbers,",
        "negations, actors, and relevant constraints.",
        "",
        "A lexical similarity score is not proof of",
        "semantic duplication or data contamination.",
        "",
        "No automatic exclusions or model inference.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nFLAGGED CANDIDATE SUMMARY")
    print(summary.to_string(index=False))

    print("\nREVIEW WORKLOAD")
    print(f"Candidates requiring review: {len(review)}")
    print(f"Detailed reference pairs: {len(pairs)}")
    print("Review decisions completed: 0")
    print("Automatic exclusions: 0")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Pair evidence: PREPARED")
    print("Human duplicate review: PENDING")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 16 completed.")


if __name__ == "__main__":
    main()
