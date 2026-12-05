
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 40: RESIDUAL ALTERNATIVE-NEIGHBOR REVIEW PACKETS

Prepare 240 unreviewed D1-D2 pairs:
- 60 sampled D1 candidates
- D2 neighbors ranked 2 through 5
- Four review batches
- 15 candidates and 60 pairs per batch

Preserves Script 39 primary-neighbor judgments.

No semantic decisions, classifier inference,
training, or external evaluation approval.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

TOP5 = TABLES / "38_d1_residual_top5_neighbors.csv"
PRIMARY = TABLES / "39_d1_primary_ai_assessments.csv"
SAMPLE = TABLES / "37_d1_residual_review_sample.csv"

RETRIEVAL_META = (
    REPORTS / "38_d1_residual_retrieval.json"
)

PRIMARY_META = (
    REPORTS / "39_d1_primary_assessment.json"
)

SAMPLE_META = (
    CONFIGS / "37_d1_sampling_protocol_v1.json"
)

OUT_ALL = (
    TABLES / "40_d1_residual_alternative_review_all.csv"
)

OUT_SUMMARY = (
    TABLES / "40_d1_residual_alternative_batch_summary.csv"
)

OUT_JSON = (
    REPORTS / "40_d1_residual_alternative_packets.json"
)

OUT_TXT = (
    REPORTS / "40_d1_residual_alternative_packets.txt"
)

BATCH_SIZE = 15
EXPECTED_CANDIDATES = 60
EXPECTED_TOP5_PAIRS = 300
EXPECTED_PRIMARY = 60
EXPECTED_ALTERNATIVES = 240
EXPECTED_BATCHES = 4


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing {sorted(missing)}"
        )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 40")
    print("RESIDUAL ALTERNATIVE-NEIGHBOR REVIEW PACKETS")
    print("=" * 72)

    retrieval_meta = load_json(RETRIEVAL_META)
    primary_meta = load_json(PRIMARY_META)
    sample_meta = load_json(SAMPLE_META)

    top5 = load_csv(TOP5)
    primary = load_csv(PRIMARY)
    sample = load_csv(SAMPLE)

    if sha256(TOP5) != retrieval_meta.get(
        "neighbors_sha256"
    ):
        raise ValueError(
            "Script 38 neighbor table checksum mismatch"
        )

    if sha256(PRIMARY) != primary_meta.get(
        "assessments_sha256"
    ):
        raise ValueError(
            "Script 39 assessment checksum mismatch"
        )

    if sha256(SAMPLE) != sample_meta.get(
        "sample_sha256"
    ):
        raise ValueError(
            "Script 37 sample checksum mismatch"
        )

    require(
        top5,
        [
            "candidate_id",
            "proposed_label",
            "candidate_requirement",
            "neighbor_rank",
            "reference_id",
            "reference_requirement",
            "reference_class",
            "reference_frozen_splits",
            "embedding_cosine_similarity",
        ],
        "Script 38",
    )

    require(
        primary,
        [
            "candidate_id",
            "reference_id",
            "neighbor_rank",
            "ai_semantic_relationship",
            "assessment_status",
        ],
        "Script 39",
    )

    require(
        sample,
        [
            "requirement_id",
            "proposed_binary_label",
            "requirement_text",
        ],
        "Script 37",
    )

    if len(top5) != EXPECTED_TOP5_PAIRS:
        raise ValueError("Expected 300 retrieved pairs")

    if len(primary) != EXPECTED_PRIMARY:
        raise ValueError("Expected 60 primary assessments")

    if len(sample) != EXPECTED_CANDIDATES:
        raise ValueError("Expected 60 sampled candidates")

    if sample["requirement_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs")

    top5["neighbor_rank"] = pd.to_numeric(
        top5["neighbor_rank"],
        errors="raise",
    ).astype(int)

    primary["neighbor_rank"] = pd.to_numeric(
        primary["neighbor_rank"],
        errors="raise",
    ).astype(int)

    if top5[
        ["candidate_id", "neighbor_rank"]
    ].duplicated().any():
        raise ValueError("Duplicate top-five ranks")

    if primary["candidate_id"].duplicated().any():
        raise ValueError("Duplicate primary candidates")

    if not primary["neighbor_rank"].eq(1).all():
        raise ValueError("Primary packet includes other ranks")

    if not primary["assessment_status"].eq(
        "AI_ASSESSED"
    ).all():
        raise ValueError("Primary assessments incomplete")

    sample_ids = set(sample["requirement_id"])

    if (
        set(top5["candidate_id"]) != sample_ids
        or set(primary["candidate_id"]) != sample_ids
    ):
        raise ValueError(
            "Candidate ID membership differs between inputs"
        )

    # Check all five retrieved ranks and the primary
    # assessment's reference ID for every candidate.
    sample_lookup = sample.set_index("requirement_id")
    primary_lookup = primary.set_index("candidate_id")

    for cid, group in top5.groupby("candidate_id"):
        if set(group["neighbor_rank"]) != {
            1, 2, 3, 4, 5
        }:
            raise ValueError(
                f"Incomplete top-five neighbors: {cid}"
            )

        candidate = sample_lookup.loc[cid]

        if not group["candidate_requirement"].eq(
            candidate["requirement_text"]
        ).all():
            raise ValueError(
                f"Sample text mismatch: {cid}"
            )

        if not group["proposed_label"].eq(
            candidate["proposed_binary_label"]
        ).all():
            raise ValueError(
                f"Sample class mismatch: {cid}"
            )

        rank1 = group.loc[
            group["neighbor_rank"].eq(1)
        ].iloc[0]

        old = primary_lookup.loc[cid]

        if rank1["reference_id"] != old["reference_id"]:
            raise ValueError(
                f"Primary neighbor mismatch: {cid}"
            )

    # ---------------------------------------------
    # 1. Select unassessed ranks 2-5
    # ---------------------------------------------

    alternative = top5.loc[
        top5["neighbor_rank"].between(2, 5)
    ].copy()

    if len(alternative) != EXPECTED_ALTERNATIVES:
        raise ValueError("Expected 240 alternative pairs")

    if alternative["candidate_id"].nunique() != 60:
        raise ValueError("Alternative candidate coverage changed")

    # Confirm these pairs have not already been assessed.
    if not alternative["assessment_status"].eq(
        "PENDING"
    ).all():
        raise ValueError(
            "Alternative-neighbor review status changed"
        )

    candidate_ids = sorted(sample_ids)

    batch_lookup = {
        cid: (index // BATCH_SIZE) + 1
        for index, cid in enumerate(candidate_ids)
    }

    alternative["review_batch"] = (
        alternative["candidate_id"].map(
            batch_lookup
        ).astype(int)
    )

    alternative["new_ai_relationship"] = ""
    alternative["new_ai_explanation"] = ""
    alternative["review_status"] = "PENDING"

    alternative["independent_human_reviewed"] = False
    alternative["semantic_independence_verified"] = False
    alternative["external_test_approved"] = False

    alternative = alternative.sort_values(
        [
            "review_batch",
            "candidate_id",
            "neighbor_rank",
        ]
    ).reset_index(drop=True)

    # ---------------------------------------------
    # 2. Validate batch coverage
    # ---------------------------------------------

    summary_rows = []
    batch_frames = {}

    for batch in range(1, EXPECTED_BATCHES + 1):
        frame = alternative.loc[
            alternative["review_batch"].eq(batch)
        ].copy()

        unique_candidates = (
            frame["candidate_id"].nunique()
        )

        if len(frame) != 60 or unique_candidates != 15:
            raise ValueError(
                f"Batch {batch} workload mismatch"
            )

        for cid, group in frame.groupby("candidate_id"):
            if set(group["neighbor_rank"]) != {
                2, 3, 4, 5
            }:
                raise ValueError(
                    f"Batch {batch}: incomplete {cid}"
                )

        batch_frames[batch] = frame

        summary_rows.append({
            "batch": batch,
            "candidate_count": unique_candidates,
            "pair_count": len(frame),
            "fr_candidates": frame.loc[
                frame["proposed_label"].eq("FR"),
                "candidate_id",
            ].nunique(),
            "nfr_candidates": frame.loc[
                frame["proposed_label"].eq("NFR"),
                "candidate_id",
            ].nunique(),
            "semantic_reviews_completed": 0,
        })

    summary = pd.DataFrame(summary_rows)

    if int(summary["pair_count"].sum()) != 240:
        raise ValueError("Batch totals do not reconcile")

    # ---------------------------------------------
    # 3. Save without overwriting earlier research
    # ---------------------------------------------

    batch_paths = {
        batch: (
            TABLES
            / f"40_d1_residual_review_batch_{batch:02d}.csv"
        )
        for batch in range(1, EXPECTED_BATCHES + 1)
    }

    outputs = [
        OUT_ALL,
        OUT_SUMMARY,
        OUT_JSON,
        OUT_TXT,
        *batch_paths.values(),
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    alternative.to_csv(OUT_ALL, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    batch_hashes = {}

    for batch, path in batch_paths.items():
        batch_frames[batch].to_csv(
            path, index=False
        )
        batch_hashes[str(batch)] = sha256(path)

    metadata = {
        "script": "40_d1_residual_alternative_review_packets",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "sample_sha256": sha256(SAMPLE),
        "retrieved_top5_sha256": sha256(TOP5),
        "primary_assessments_sha256": sha256(PRIMARY),
        "candidate_count": 60,
        "alternative_neighbor_ranks": [2, 3, 4, 5],
        "alternative_pair_count": 240,
        "review_batches": 4,
        "candidates_per_batch": 15,
        "pairs_per_batch": 60,
        "all_pairs_sha256": sha256(OUT_ALL),
        "batch_sha256": batch_hashes,
        "human_review": False,
        "semantic_assessment_completed": False,
        "semantic_independence_verified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "All four alternative neighbors require assessment.",
            "Top-five retrieval is not exhaustive against D2.",
            "AI-assisted review is not independent annotation.",
            "The original 368-record baseline is unchanged.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    report = [
        "SCRIPT 40: RESIDUAL ALTERNATIVE-NEIGHBOR PACKETS",
        "=" * 72,
        "",
        "REVIEW WORKLOAD",
        summary.to_string(index=False),
        "",
        "TOTAL CANDIDATES: 60",
        "ALTERNATIVE PAIRS: 240",
        "PRIMARY PAIRS ALREADY ASSESSED: 60",
        "",
        "LIMITATIONS",
        *metadata["limitations"],
        "",
        "Semantic review: PENDING",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nREVIEW BATCH SUMMARY")
    print(summary.to_string(index=False))

    print("\nREVIEW WORKLOAD")
    print("Sampled D1 candidates:", 60)
    print("Primary pairs already assessed:", 60)
    print("Alternative pairs prepared:", len(alternative))
    print("Review batches:", len(batch_paths))

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Alternative review packets: PREPARED")
    print("Alternative AI assessments: PENDING")
    print("Frozen screening baseline: UNCHANGED")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Training: NO")

    print("\nScript 40 completed.")


if __name__ == "__main__":
    main()
