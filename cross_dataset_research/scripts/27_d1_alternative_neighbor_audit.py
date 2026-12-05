
#!/usr/bin/env python3
"""
SCRIPT 27: ALTERNATIVE-NEIGHBOR SEMANTIC AUDIT

Investigate previously reviewed D1 candidates whose
closest D2 match was RELATED_DISTINCT or UNRELATED.

TF-IDF batch:
    Retrieve raw-D2 neighbors ranked 2 and 3.

Embedding batch:
    Retrieve neighbors ranked 2 through 5.

The output is a new AI-review packet.
No semantic decisions or exclusions are made.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

COMBINED = TABLES / "26_d1_combined_reviewed_pairs.csv"
TFIDF = TABLES / "15_d1_top_similarity_neighbors.csv"
EMBEDDING = TABLES / "24_d1_review_top5_neighbors.csv"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

OUTPUT = TABLES / "27_d1_alternative_neighbor_review.csv"
SUMMARY = TABLES / "27_d1_alternative_neighbor_summary.csv"
METADATA = REPORTS / "27_d1_alternative_neighbor_audit.json"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

TARGET_RELATIONSHIPS = {
    "RELATED_DISTINCT_REQUIREMENT",
    "UNRELATED",
}


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def require(df, names, source):
    missing = set(names) - set(df.columns)

    if missing:
        raise ValueError(
            f"{source}: missing columns {sorted(missing)}"
        )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 27")
    print("ALTERNATIVE D2 NEIGHBOR REVIEW")
    print("=" * 72)

    combined = load(COMBINED)
    tfidf = load(TFIDF)
    embedding = load(EMBEDDING)
    raw = load(RAW)

    require(
        combined,
        [
            "candidate_id",
            "d2_reference_id",
            "retrieval_method",
            "ai_semantic_relationship",
            "d1_requirement",
        ],
        "Script 26",
    )

    require(
        tfidf,
        [
            "candidate_id",
            "reference_group",
            "reference_row_position",
            "rank",
            "cosine_similarity",
        ],
        "Script 15",
    )

    require(
        embedding,
        [
            "candidate_id",
            "reference_id",
            "reference_requirement",
            "reference_frozen_splits",
            "rank",
            "embedding_cosine_similarity",
        ],
        "Script 24",
    )

    require(
        raw,
        [ID, TEXT, "Datasets"],
        "Combined dataset",
    )

    if len(combined) != 115:
        raise ValueError("Combined review count changed")

    targets = combined.loc[
        combined["ai_semantic_relationship"].isin(
            TARGET_RELATIONSHIPS
        )
    ].copy()

    if len(targets) != 27:
        raise ValueError(
            f"Expected 27 target candidates, found {len(targets)}"
        )

    if targets["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].reset_index(drop=True)

    if len(d2) != 4993:
        raise ValueError("D2 source count changed")

    tfidf = tfidf.loc[
        tfidf["reference_group"].eq("raw_d2")
    ].copy()

    tfidf["rank_num"] = pd.to_numeric(
        tfidf["rank"], errors="raise"
    ).astype(int)

    tfidf["position"] = pd.to_numeric(
        tfidf["reference_row_position"],
        errors="raise",
    ).astype(int)

    embedding["rank_num"] = pd.to_numeric(
        embedding["rank"], errors="raise"
    ).astype(int)

    rows = []

    for _, candidate in targets.iterrows():
        cid = str(candidate["candidate_id"])
        method = str(candidate["retrieval_method"])

        if method == "TFIDF":
            neighbors = tfidf.loc[
                tfidf["candidate_id"].eq(cid)
            ].sort_values("rank_num")

            if set(neighbors["rank_num"]) != {1, 2, 3}:
                raise ValueError(
                    f"Incomplete TF-IDF neighbors: {cid}"
                )

            first = neighbors.loc[
                neighbors["rank_num"].eq(1)
            ].iloc[0]

            first_ref = d2.iloc[int(first["position"])]

            if str(first_ref[ID]) != str(
                candidate["d2_reference_id"]
            ):
                raise ValueError(
                    f"First neighbor mismatch: {cid}"
                )

            for _, match in neighbors.loc[
                neighbors["rank_num"].between(2, 3)
            ].iterrows():

                position = int(match["position"])

                if not 0 <= position < len(d2):
                    raise ValueError(
                        f"Invalid D2 position: {position}"
                    )

                ref = d2.iloc[position]

                rows.append({
                    "candidate_id": cid,
                    "retrieval_method": method,
                    "previous_relationship": candidate[
                        "ai_semantic_relationship"
                    ],
                    "candidate_requirement": candidate[
                        "d1_requirement"
                    ],
                    "neighbor_rank": int(
                        match["rank_num"]
                    ),
                    "d2_reference_id": ref[ID],
                    "d2_requirement": ref[TEXT],
                    "similarity_score": float(
                        match["cosine_similarity"]
                    ),
                    "new_ai_relationship": "",
                    "new_ai_explanation": "",
                    "review_status": "PENDING",
                })

        elif method == "EMBEDDING":
            neighbors = embedding.loc[
                embedding["candidate_id"].eq(cid)
            ].sort_values("rank_num")

            if set(neighbors["rank_num"]) != {
                1, 2, 3, 4, 5
            }:
                raise ValueError(
                    f"Incomplete embedding neighbors: {cid}"
                )

            first = neighbors.loc[
                neighbors["rank_num"].eq(1)
            ].iloc[0]

            if str(first["reference_id"]) != str(
                candidate["d2_reference_id"]
            ):
                raise ValueError(
                    f"First neighbor mismatch: {cid}"
                )

            for _, match in neighbors.loc[
                neighbors["rank_num"].between(2, 5)
            ].iterrows():

                rows.append({
                    "candidate_id": cid,
                    "retrieval_method": method,
                    "previous_relationship": candidate[
                        "ai_semantic_relationship"
                    ],
                    "candidate_requirement": candidate[
                        "d1_requirement"
                    ],
                    "neighbor_rank": int(
                        match["rank_num"]
                    ),
                    "d2_reference_id": match[
                        "reference_id"
                    ],
                    "d2_requirement": match[
                        "reference_requirement"
                    ],
                    "similarity_score": float(
                        match[
                            "embedding_cosine_similarity"
                        ]
                    ),
                    "new_ai_relationship": "",
                    "new_ai_explanation": "",
                    "review_status": "PENDING",
                })

        else:
            raise ValueError(
                f"Unknown retrieval method: {method}"
            )

    packet = pd.DataFrame(rows)

    if packet.empty:
        raise ValueError("Review packet is empty")

    expected_pairs = (
        2 * int(targets["retrieval_method"].eq("TFIDF").sum())
        + 4 * int(
            targets["retrieval_method"].eq("EMBEDDING").sum()
        )
    )

    if len(packet) != expected_pairs:
        raise ValueError(
            "Alternative-neighbor count mismatch"
        )

    if packet[
        ["candidate_id", "neighbor_rank"]
    ].duplicated().any():
        raise ValueError("Duplicate neighbor ranks")

    summary = (
        packet.groupby(
            ["retrieval_method", "previous_relationship"],
            as_index=False,
        )
        .agg(
            candidates=("candidate_id", "nunique"),
            neighbor_pairs=("d2_reference_id", "size"),
            max_similarity=("similarity_score", "max"),
        )
    )

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    for path in [OUTPUT, SUMMARY, METADATA]:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    packet.to_csv(OUTPUT, index=False)
    summary.to_csv(SUMMARY, index=False)

    metadata = {
        "script": "27_d1_alternative_neighbor_audit",
        "input_sha256": {
            str(path): sha256(path)
            for path in [
                COMBINED, TFIDF, EMBEDDING, RAW
            ]
        },
        "candidates": len(targets),
        "alternative_pairs": len(packet),
        "review_scope": (
            "Ranks 2-3 for TF-IDF; ranks 2-5 for embeddings"
        ),
        "scores_not_comparable_between_methods": True,
        "assessment_completed": False,
        "automatic_exclusions": 0,
        "external_evaluation_approved": False,
        "classifier_training": False,
        "classifier_inference": False,
    }

    METADATA.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nALTERNATIVE NEIGHBOR SUMMARY")
    print(summary.to_string(index=False))

    print("\nREVIEW WORKLOAD")
    print("D1 candidates:", len(targets))
    print("Additional D1-D2 pairs:", len(packet))
    print("Semantic decisions completed: 0")

    print("\nFILES GENERATED")
    for path in [OUTPUT, SUMMARY, METADATA]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Alternative neighbors: PREPARED")
    print("AI assessment: PENDING")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classifier inference: NO")

    print("\nScript 27 completed.")


if __name__ == "__main__":
    main()
