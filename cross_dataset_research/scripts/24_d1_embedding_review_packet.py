
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 24: EMBEDDING SEMANTIC REVIEW PACKET

Select:
- All previously unreviewed candidates with embedding
  cosine similarity >= 0.75
- Five FR and five NFR near-threshold controls
- Five FR and five NFR lower-score random controls

Produces requirement-text review packets for AI assessment.

No semantic decisions, automatic exclusions, relabeling,
FR/NFR model inference, or test-set approval.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

SCORES = TABLES / "23_d1_embedding_similarity_scores.csv"
NEIGHBORS = TABLES / "23_d1_embedding_top_neighbors.csv"
POLICY = TABLES / "21_d1_policy_record_flags.csv"

THRESHOLD = 0.75
CONTROL_FLOOR = 0.65
SEED = 42

EXPECTED_UNREVIEWED = 422
EXPECTED_FLAGGED = 41
NEAR_PER_CLASS = 5
RANDOM_PER_CLASS = 5


def read(path):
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

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing {sorted(missing)}"
        )


def to_bool(value):
    token = str(value).strip().casefold()

    if token == "true":
        return True
    if token == "false":
        return False

    raise ValueError(f"Invalid boolean: {value}")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 24")
    print("EMBEDDING SEMANTIC REVIEW PREPARATION")
    print("=" * 72)

    scores = read(SCORES)
    neighbors = read(NEIGHBORS)
    policy = read(POLICY)

    require(
        scores,
        [
            "candidate_id",
            "proposed_label",
            "max_embedding_similarity",
            "closest_d2_id",
        ],
        "Script 23 scores",
    )

    require(
        neighbors,
        [
            "candidate_id",
            "candidate_requirement",
            "reference_id",
            "reference_requirement",
            "reference_class",
            "reference_frozen_splits",
            "rank",
            "embedding_cosine_similarity",
        ],
        "Script 23 neighbors",
    )

    require(
        policy,
        ["requirement_id", "reviewed"],
        "Script 21 policy",
    )

    if len(scores) != EXPECTED_UNREVIEWED:
        raise ValueError("Unexpected candidate count")

    if scores["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    if len(policy) != 476:
        raise ValueError("Unexpected policy record count")

    unreviewed_ids = set(
        policy.loc[
            ~policy["reviewed"].map(to_bool),
            "requirement_id",
        ]
    )

    if set(scores["candidate_id"]) != unreviewed_ids:
        raise ValueError(
            "Script 23 does not match unreviewed candidates"
        )

    if len(neighbors) != EXPECTED_UNREVIEWED * 5:
        raise ValueError(
            "Expected five neighbors per candidate"
        )

    if set(neighbors["candidate_id"]) != unreviewed_ids:
        raise ValueError("Neighbor candidate coverage changed")

    scores["score"] = pd.to_numeric(
        scores["max_embedding_similarity"],
        errors="raise",
    )

    neighbors["rank"] = pd.to_numeric(
        neighbors["rank"], errors="raise"
    ).astype(int)

    neighbors["neighbor_score"] = pd.to_numeric(
        neighbors["embedding_cosine_similarity"],
        errors="raise",
    )

    if not (
        neighbors.groupby("candidate_id")["rank"]
        .apply(lambda x: set(x) == {1, 2, 3, 4, 5})
    ).all():
        raise ValueError("Neighbor ranks incomplete")

    # --------------------------------------------------
    # 1. Select high-scoring candidates
    # --------------------------------------------------

    flagged = scores.loc[
        scores["score"].ge(THRESHOLD)
    ].copy()

    if len(flagged) != EXPECTED_FLAGGED:
        raise ValueError(
            f"Expected {EXPECTED_FLAGGED} flagged, "
            f"found {len(flagged)}"
        )

    flagged["sample_group"] = "EMBEDDING_GE_075"

    # --------------------------------------------------
    # 2. Select near-threshold controls
    # --------------------------------------------------

    near_pool = scores.loc[
        scores["score"].ge(CONTROL_FLOOR)
        & scores["score"].lt(THRESHOLD)
    ].copy()

    selections = [flagged]

    rng = np.random.default_rng(SEED)

    for label in ("FR", "NFR"):
        subset = near_pool.loc[
            near_pool["proposed_label"].eq(label)
        ].sort_values(
            ["score", "candidate_id"],
            ascending=[False, True],
        )

        if len(subset) < NEAR_PER_CLASS:
            raise ValueError(
                f"Insufficient near controls: {label}"
            )

        chosen = subset.head(NEAR_PER_CLASS).copy()
        chosen["sample_group"] = "EMBEDDING_NEAR_CONTROL"

        selections.append(chosen)

    # --------------------------------------------------
    # 3. Select random lower-score controls
    # --------------------------------------------------

    lower_pool = scores.loc[
        scores["score"].lt(CONTROL_FLOOR)
    ].copy()

    for label in ("FR", "NFR"):
        subset = lower_pool.loc[
            lower_pool["proposed_label"].eq(label)
        ].sort_values("candidate_id")

        if len(subset) < RANDOM_PER_CLASS:
            raise ValueError(
                f"Insufficient random controls: {label}"
            )

        indices = rng.choice(
            len(subset),
            size=RANDOM_PER_CLASS,
            replace=False,
        )

        chosen = subset.iloc[indices].copy()
        chosen["sample_group"] = (
            "EMBEDDING_RANDOM_CONTROL"
        )

        selections.append(chosen)

    selected = pd.concat(
        selections,
        ignore_index=True,
    ).sort_values(
        ["sample_group", "candidate_id"]
    ).reset_index(drop=True)

    if (
        len(selected) != EXPECTED_FLAGGED + 20
        or selected["candidate_id"].duplicated().any()
    ):
        raise ValueError("Sample accounting failed")

    # --------------------------------------------------
    # 4. Recover original requirement pairs
    # --------------------------------------------------

    first_neighbors = neighbors.loc[
        neighbors["rank"].eq(1)
    ].copy()

    if first_neighbors["candidate_id"].duplicated().any():
        raise ValueError("Duplicate rank-one neighbors")

    packet = selected.merge(
        first_neighbors[
            [
                "candidate_id",
                "candidate_requirement",
                "reference_id",
                "reference_requirement",
                "reference_class",
                "reference_frozen_splits",
                "neighbor_score",
            ]
        ],
        on="candidate_id",
        how="left",
        validate="one_to_one",
    )

    if packet["reference_id"].isna().any():
        raise ValueError("Missing closest reference")

    if not np.allclose(
        packet["score"].astype(float),
        packet["neighbor_score"].astype(float),
        atol=0.00002,
    ):
        raise ValueError("Top-neighbor score mismatch")

    if not (
        packet["closest_d2_id"]
        == packet["reference_id"]
    ).all():
        raise ValueError("Closest D2 reference ID mismatch")

    # Assessment fields start empty.
    packet["ai_semantic_relationship"] = ""
    packet["ai_assessment_explanation"] = ""
    packet["assessment_status"] = "PENDING"
    packet["independence_verified"] = False
    packet["external_test_approved"] = False

    # Retain five neighbors for every selected candidate.
    # This allows later inspection of alternatives.
    all_selected_neighbors = neighbors.loc[
        neighbors["candidate_id"].isin(
            set(selected["candidate_id"])
        )
    ].copy()

    group_map = selected.set_index(
        "candidate_id"
    )["sample_group"].to_dict()

    all_selected_neighbors["sample_group"] = (
        all_selected_neighbors["candidate_id"]
        .map(group_map)
    )

    if len(all_selected_neighbors) != len(selected) * 5:
        raise ValueError("Top-five packet incomplete")

    # --------------------------------------------------
    # 5. Sampling summary
    # --------------------------------------------------

    summary = (
        packet.groupby(
            ["sample_group", "proposed_label"],
            as_index=False,
        )
        .agg(
            records=("candidate_id", "size"),
            min_similarity=("score", "min"),
            max_similarity=("score", "max"),
        )
    )

    # --------------------------------------------------
    # 6. Save files
    # --------------------------------------------------

    paths = {
        "packet": (
            TABLES / "24_d1_embedding_review_packet.csv"
        ),
        "neighbors": (
            TABLES / "24_d1_review_top5_neighbors.csv"
        ),
        "summary": (
            TABLES / "24_d1_embedding_review_summary.csv"
        ),
        "metadata": (
            REPORTS / "24_d1_embedding_review_packet.json"
        ),
        "report": (
            REPORTS / "24_d1_embedding_review_packet.txt"
        ),
    }

    for path in paths.values():
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    packet.to_csv(
        paths["packet"], index=False
    )

    all_selected_neighbors.to_csv(
        paths["neighbors"], index=False
    )

    summary.to_csv(
        paths["summary"], index=False
    )

    metadata = {
        "script": "24_d1_embedding_review_packet",
        "input_sha256": {
            str(path): sha256(path)
            for path in [SCORES, NEIGHBORS, POLICY]
        },
        "seed": SEED,
        "embedding_threshold": THRESHOLD,
        "near_control_floor": CONTROL_FLOOR,
        "flagged": len(flagged),
        "controls": len(selected) - len(flagged),
        "review_pairs": len(packet),
        "neighbors_per_candidate": 5,
        "review_completed": False,
        "automatic_exclusions": 0,
        "external_evaluation_approved": False,
        "classifier_inference_performed": False,
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    paths["report"].write_text(
        "\n".join([
            "SCRIPT 24: EMBEDDING REVIEW PACKET",
            "=" * 72,
            "",
            summary.to_string(index=False),
            "",
            "ASSESSMENT POLICY",
            "Review closest D2 text for semantic equivalence.",
            "Check actor, action, object, scope, negation,",
            "and quantitative constraints.",
            "Retain all five retrieval neighbors for follow-up.",
            "",
            "No automatic exclusions.",
            "No external evaluation approval.",
        ]) + "\n",
        encoding="utf-8",
    )

    print("\nREVIEW SAMPLING SUMMARY")
    print(summary.to_string(index=False))

    print("\nREVIEW WORKLOAD")
    print("High-similarity candidates:", len(flagged))
    print("Control candidates:", len(selected) - len(flagged))
    print("Primary review pairs:", len(packet))
    print(
        "Total neighbor pairs retained:",
        len(all_selected_neighbors),
    )

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Embedding review packet: PREPARED")
    print("AI semantic assessment: PENDING")
    print("Automatic exclusions: NONE")
    print("External evaluation: NOT APPROVED")
    print("Classifier training: NO")
    print("Classifier inference: NO")

    print("\nScript 24 completed.")


if __name__ == "__main__":
    main()
