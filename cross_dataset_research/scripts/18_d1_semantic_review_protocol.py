
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 18: SEMANTIC REVIEW PROTOCOL

Prepare a reproducible sample for manual review:
- All 14 D1 candidates with similarity >= 0.75
- 10 highest-scoring subthreshold FR candidates
- 10 highest-scoring subthreshold NFR candidates
- 10 randomly selected remaining FR candidates
- 10 randomly selected remaining NFR candidates

The random sample uses a fixed seed.

No automatic duplicate decisions.
No FR/NFR relabeling.
No model training, inference, or external-test approval.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATA = ROOT / "A Unified Multi-Source Dataset of Software Require"

RAW = DATA / (
    "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

SCORES = TABLES / "15_d1_candidate_similarity_scores.csv"
NEIGHBORS = TABLES / "15_d1_top_similarity_neighbors.csv"
TRACES = TABLES / "17_d1_flagged_split_trace_summary.csv"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

THRESHOLD = 0.75
SEED = 42

EXPECTED_CANDIDATES = 476
EXPECTED_FLAGGED = 14

NEAR_PER_CLASS = 10
RANDOM_PER_CLASS = 10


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


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 18")
    print("SEMANTIC REVIEW SAMPLING AND PROTOCOL")
    print("=" * 72)

    raw = load(RAW)
    scores = load(SCORES)
    neighbors = load(NEIGHBORS)
    traces = load(TRACES)

    require(
        raw,
        [ID, TEXT, "Datasets", "Class"],
        "Combined data",
    )
    require(
        scores,
        [
            "requirement_id",
            "proposed_binary_label",
            "max_similarity_any_d2_reference",
            "max_similarity_train",
            "max_similarity_validation",
            "max_similarity_test",
        ],
        "Similarity scores",
    )
    require(
        neighbors,
        [
            "candidate_id",
            "reference_group",
            "reference_row_position",
            "rank",
            "cosine_similarity",
        ],
        "Nearest neighbors",
    )
    require(
        traces,
        [
            "candidate_id",
            "closest_raw_d2_frozen_splits",
        ],
        "Split traces",
    )

    d1 = raw.loc[
        raw["Datasets"].str.strip().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().eq("D2")
    ].reset_index(drop=True)

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError("Source counts changed")

    if len(scores) != EXPECTED_CANDIDATES:
        raise ValueError("Candidate count changed")

    if (
        d1[ID].duplicated().any()
        or scores["requirement_id"].duplicated().any()
    ):
        raise ValueError("Duplicate requirement IDs")

    if not set(scores["requirement_id"]).issubset(
        set(d1[ID])
    ):
        raise ValueError("Missing D1 candidate IDs")

    scores = scores.copy()

    score_cols = [
        "max_similarity_any_d2_reference",
        "max_similarity_train",
        "max_similarity_validation",
        "max_similarity_test",
    ]

    for column in score_cols:
        scores[column] = pd.to_numeric(
            scores[column],
            errors="raise",
        )

    # -----------------------------------------------
    # 1. Define review sample before adjudication
    # -----------------------------------------------

    flagged = scores.loc[
        scores["max_similarity_any_d2_reference"]
        .ge(THRESHOLD)
    ].copy()

    if len(flagged) != EXPECTED_FLAGGED:
        raise ValueError(
            f"Expected {EXPECTED_FLAGGED} flagged records"
        )

    flagged["sample_group"] = "FLAGGED_GE_075"

    below = scores.loc[
        scores["max_similarity_any_d2_reference"]
        .lt(THRESHOLD)
    ].copy()

    samples = [flagged]

    rng = np.random.default_rng(SEED)

    for label in ["FR", "NFR"]:
        subset = below.loc[
            below["proposed_binary_label"].eq(label)
        ].sort_values(
            [
                "max_similarity_any_d2_reference",
                "requirement_id",
            ],
            ascending=[False, True],
        )

        if len(subset) < (
            NEAR_PER_CLASS + RANDOM_PER_CLASS
        ):
            raise ValueError(
                f"Insufficient controls for {label}"
            )

        near = subset.head(
            NEAR_PER_CLASS
        ).copy()

        near["sample_group"] = (
            "SUBTHRESHOLD_NEAR_075"
        )

        remaining = subset.iloc[
            NEAR_PER_CLASS:
        ].copy().sort_values("requirement_id")

        selected_indices = rng.choice(
            len(remaining),
            size=RANDOM_PER_CLASS,
            replace=False,
        )

        random_sample = remaining.iloc[
            selected_indices
        ].copy()

        random_sample["sample_group"] = (
            "SUBTHRESHOLD_RANDOM"
        )

        samples.extend([
            near,
            random_sample,
        ])

    selected = pd.concat(
        samples,
        ignore_index=True,
    )

    if (
        len(selected) != EXPECTED_FLAGGED + 40
        or selected["requirement_id"].duplicated().any()
    ):
        raise ValueError(
            "Sample count or uniqueness failure"
        )

    # -----------------------------------------------
    # 2. Retrieve closest original D2 requirement
    # -----------------------------------------------

    raw_neighbors = neighbors.loc[
        neighbors["reference_group"].eq("raw_d2")
        & neighbors["rank"].eq("1")
    ].copy()

    if (
        len(raw_neighbors) != EXPECTED_CANDIDATES
        or raw_neighbors["candidate_id"].duplicated().any()
    ):
        raise ValueError(
            "Rank-one raw D2 evidence is incomplete"
        )

    selected = selected.merge(
        raw_neighbors[
            [
                "candidate_id",
                "reference_row_position",
                "cosine_similarity",
            ]
        ],
        left_on="requirement_id",
        right_on="candidate_id",
        how="left",
        validate="one_to_one",
    )

    selected["reference_row_position"] = (
        pd.to_numeric(
            selected["reference_row_position"],
            errors="raise",
        ).astype(int)
    )

    selected["neighbor_similarity"] = (
        pd.to_numeric(
            selected["cosine_similarity"],
            errors="raise",
        )
    )

    if not np.allclose(
        selected["neighbor_similarity"].to_numpy(),
        selected[
            "max_similarity_any_d2_reference"
        ].to_numpy(),
        atol=0.00002,
    ):
        raise ValueError(
            "Closest raw D2 score differs from Script 15"
        )

    if not selected[
        "reference_row_position"
    ].between(0, len(d2) - 1).all():
        raise ValueError("Invalid raw D2 row position")

    d1_index = d1.set_index(ID)

    # -----------------------------------------------
    # 3. Prepare review worksheet
    # -----------------------------------------------

    review_rows = []

    for _, row in selected.iterrows():
        candidate_id = str(row["requirement_id"])
        reference = d2.iloc[
            int(row["reference_row_position"])
        ]
        candidate = d1_index.loc[candidate_id]

        review_rows.append({
            "candidate_id": candidate_id,
            "sample_group": row["sample_group"],
            "proposed_binary_label": (
                row["proposed_binary_label"]
            ),
            "candidate_requirement": candidate[TEXT],
            "closest_d2_id": reference[ID],
            "closest_d2_requirement": reference[TEXT],
            "closest_d2_unified_label": reference["Class"],
            "cosine_similarity": round(
                float(row["neighbor_similarity"]), 6
            ),
            "max_similarity_train": round(
                float(row["max_similarity_train"]), 6
            ),
            "max_similarity_validation": round(
                float(row["max_similarity_validation"]), 6
            ),
            "max_similarity_test": round(
                float(row["max_similarity_test"]), 6
            ),
            "pair_relationship": "",
            "material_difference": "",
            "reviewer_1": "",
            "reviewer_2": "",
            "adjudicated_relationship": "",
            "adjudication_notes": "",
            "review_completed": False,
            "external_test_approved": False,
        })

    review = pd.DataFrame(review_rows)

    # Keep tracing information separate from the blind
    # semantic-review worksheet.
    trace_index = traces.set_index("candidate_id")

    trace_rows = []

    for _, row in review.iterrows():
        cid = row["candidate_id"]

        trace_rows.append({
            "candidate_id": cid,
            "sample_group": row["sample_group"],
            "closest_d2_id": row["closest_d2_id"],
            "frozen_splits_of_closest_d2": (
                trace_index.loc[
                    cid,
                    "closest_raw_d2_frozen_splits"
                ]
                if cid in trace_index.index
                else "NOT_TRACED"
            ),
            "exposure_verification_status": (
                "TEXT_MEMBERSHIP_CHECKED"
                if cid in trace_index.index
                else "PENDING"
            ),
        })

    trace_table = pd.DataFrame(trace_rows)

    summary = (
        review.groupby(
            ["sample_group", "proposed_binary_label"],
            as_index=False,
        )
        .agg(
            records=("candidate_id", "size"),
            min_similarity=("cosine_similarity", "min"),
            max_similarity=("cosine_similarity", "max"),
        )
    )

    paths = {
        "review": (
            TABLES / "18_d1_semantic_review_worksheet.csv"
        ),
        "trace": (
            TABLES / "18_d1_review_split_trace.csv"
        ),
        "summary": (
            TABLES / "18_d1_review_sampling_summary.csv"
        ),
        "metadata": (
            REPORTS / "18_d1_semantic_review_protocol.json"
        ),
        "report": (
            REPORTS / "18_d1_semantic_review_protocol.txt"
        ),
    }

    review.to_csv(
        paths["review"], index=False
    )
    trace_table.to_csv(
        paths["trace"], index=False
    )
    summary.to_csv(
        paths["summary"], index=False
    )

    metadata = {
        "script": "18_d1_semantic_review_protocol",
        "input_sha256": {
            str(path): sha256(path)
            for path in [
                RAW, SCORES, NEIGHBORS, TRACES
            ]
        },
        "seed": SEED,
        "threshold": THRESHOLD,
        "flagged_records": len(flagged),
        "controls": len(selected) - len(flagged),
        "total_review_records": len(review),
        "sampling": {
            "flagged": "all scores >= 0.75",
            "near_threshold": (
                "10 highest subthreshold per class"
            ),
            "random": (
                "10 sampled from remaining records "
                "per class, seed 42"
            ),
        },
        "review_completed": False,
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
        "SCRIPT 18: D1 SEMANTIC REVIEW PROTOCOL",
        "=" * 72,
        "",
        summary.to_string(index=False),
        "",
        "REVIEW DECISION VOCABULARY",
        "SAME_REQUIREMENT",
        "RELATED_MATERIAL_DIFFERENCE",
        "RELATED_DISTINCT_REQUIREMENT",
        "UNRELATED",
        "UNCERTAIN",
        "",
        "REVIEW RULES",
        "Evaluate actor, action, object, context,",
        "quantitative constraints, and negation.",
        "Use independent reviewers where available.",
        "Resolve disagreements through adjudication.",
        "Reviewers should not see model predictions.",
        "Reviewers should preferably assess text pairs",
        "without using similarity scores as evidence.",
        "No automatic exclusion or external-test approval.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nREVIEW SAMPLING SUMMARY")
    print(summary.to_string(index=False))

    print("\nREVIEW WORKLOAD")
    print("Flagged pairs:", len(flagged))
    print(
        "Subthreshold controls:",
        len(selected) - len(flagged)
    )
    print("Total pairs:", len(review))
    print("Completed decisions: 0")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Review sample: FROZEN FOR MANUAL REVIEW")
    print("Pair adjudication: PENDING")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 18 completed.")


if __name__ == "__main__":
    main()
