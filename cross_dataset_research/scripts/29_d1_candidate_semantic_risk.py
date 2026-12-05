
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 29: CANDIDATE-LEVEL SEMANTIC RISK

Consolidates:
  Script 26: 115 primary AI-assessed pairs
  Script 28: 76 alternative-neighbor pairs

Produces:
  - All 191 reviewed pairs
  - One risk record for each of 476 D1 candidates
  - Frozen D2 split exposure summary
  - Contamination-policy sensitivity
  - Checksums and methodological limitations

No classifier inference, training, or evaluation.
No automatic exclusions or final benchmark approval.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

PRIMARY = TABLES / "26_d1_combined_reviewed_pairs.csv"
ALTERNATIVE = TABLES / "28_d1_alternative_ai_assessments.csv"
POOL = TABLES / "26_d1_combined_candidate_flags.csv"

PREFIX = "29_d1"

EXPECTED_POOL = 476
EXPECTED_PRIMARY = 115
EXPECTED_ALTERNATIVE = 76
EXPECTED_PAIRS = 191

AMBIGUOUS_ID = "RQP0460965"

RELATIONSHIPS = {
    "SAME_REQUIREMENT": 4,
    "RELATED_MATERIAL_DIFFERENCE": 3,
    "RELATED_DISTINCT_REQUIREMENT": 2,
    "UNRELATED": 1,
}

PRIORITY = {
    value: key
    for key, value in RELATIONSHIPS.items()
}


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing {sorted(missing)}"
        )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def as_bool(value):
    text = str(value).strip().lower()

    if text == "true":
        return True

    if text == "false":
        return False

    raise ValueError(f"Unexpected boolean: {value}")


def splits(value):
    value = str(value).strip().lower()

    if not value:
        return set()

    result = set(value.split("|"))

    if not result.issubset(
        {"train", "validation", "test"}
    ):
        raise ValueError(f"Unexpected frozen split: {value}")

    return result


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 29")
    print("CANDIDATE-LEVEL SEMANTIC RISK CONSOLIDATION")
    print("=" * 72)

    primary = load(PRIMARY)
    alternative = load(ALTERNATIVE)
    pool = load(POOL)

    require(
        primary,
        [
            "candidate_id",
            "d2_reference_id",
            "ai_semantic_relationship",
            "retrieval_method",
            "frozen_d2_splits",
        ],
        "Script 26",
    )

    require(
        alternative,
        [
            "candidate_id",
            "d2_reference_id",
            "new_ai_relationship",
            "retrieval_method",
            "neighbor_rank",
            "frozen_d2_splits",
        ],
        "Script 28",
    )

    require(
        pool,
        [
            "requirement_id",
            "proposed_binary_label",
        ],
        "Candidate pool",
    )

    if (
        len(primary) != EXPECTED_PRIMARY
        or len(alternative) != EXPECTED_ALTERNATIVE
        or len(pool) != EXPECTED_POOL
    ):
        raise ValueError("Input record counts changed")

    if (
        primary["candidate_id"].duplicated().any()
        or pool["requirement_id"].duplicated().any()
    ):
        raise ValueError("Duplicate candidate IDs")

    if not pool["proposed_binary_label"].isin(
        ["FR", "NFR"]
    ).all():
        raise ValueError("Invalid proposed binary label")

    pool_ids = set(pool["requirement_id"])
    reviewed_ids = set(primary["candidate_id"])

    if not reviewed_ids.issubset(pool_ids):
        raise ValueError("Reviewed IDs outside D1 pool")

    if not set(
        alternative["candidate_id"]
    ).issubset(reviewed_ids):
        raise ValueError(
            "Alternative pair without primary assessment"
        )

    # -----------------------------------------------
    # 1. Standardize all pair records
    # -----------------------------------------------

    p = primary[
        [
            "candidate_id",
            "d2_reference_id",
            "retrieval_method",
            "ai_semantic_relationship",
            "frozen_d2_splits",
        ]
    ].copy()

    p = p.rename(columns={
        "ai_semantic_relationship": "relationship",
    })

    p["neighbor_rank"] = 1
    p["evidence_source"] = "PRIMARY"

    a = alternative[
        [
            "candidate_id",
            "d2_reference_id",
            "retrieval_method",
            "new_ai_relationship",
            "frozen_d2_splits",
            "neighbor_rank",
        ]
    ].copy()

    a = a.rename(columns={
        "new_ai_relationship": "relationship",
    })

    a["neighbor_rank"] = pd.to_numeric(
        a["neighbor_rank"],
        errors="raise",
    ).astype(int)

    a["evidence_source"] = "ALTERNATIVE"

    pairs = pd.concat(
        [p, a],
        ignore_index=True,
    )

    if len(pairs) != EXPECTED_PAIRS:
        raise ValueError("Combined pair count mismatch")

    if not pairs["relationship"].isin(
        RELATIONSHIPS
    ).all():
        raise ValueError("Invalid semantic decision")

    if pairs[
        [
            "candidate_id",
            "retrieval_method",
            "neighbor_rank",
        ]
    ].duplicated().any():
        raise ValueError("Duplicate candidate-neighbor pair")

    pairs["risk_priority"] = pairs[
        "relationship"
    ].map(RELATIONSHIPS)

    pairs["split_set"] = pairs[
        "frozen_d2_splits"
    ].map(splits)

    # -----------------------------------------------
    # 2. Aggregate to unique D1 candidates
    # -----------------------------------------------

    candidate_rows = []

    for candidate_id, group in pairs.groupby(
        "candidate_id", sort=True
    ):

        max_priority = int(
            group["risk_priority"].max()
        )

        relationship = PRIORITY[max_priority]

        # Collect all frozen split memberships of
        # semantically equivalent retrieved neighbors.
        equivalent = group.loc[
            group["relationship"].eq(
                "SAME_REQUIREMENT"
            )
        ]

        equivalent_splits = set()

        for value in equivalent["split_set"]:
            equivalent_splits.update(value)

        # Retain the strongest related pair for review.
        evidence = group.sort_values(
            [
                "risk_priority",
                "neighbor_rank",
                "d2_reference_id",
            ],
            ascending=[False, True, True],
        ).iloc[0]

        candidate_rows.append({
            "requirement_id": candidate_id,
            "candidate_risk": relationship,
            "pairs_assessed": len(group),
            "equivalent_pairs": len(equivalent),
            "strongest_d2_reference_id": evidence[
                "d2_reference_id"
            ],
            "strongest_retrieval_method": evidence[
                "retrieval_method"
            ],
            "strongest_neighbor_rank": int(
                evidence["neighbor_rank"]
            ),
            "equivalent_frozen_splits": "|".join(
                sorted(equivalent_splits)
            ),
            "equivalent_to_train": (
                "train" in equivalent_splits
            ),
            "equivalent_to_validation": (
                "validation" in equivalent_splits
            ),
            "equivalent_to_test": (
                "test" in equivalent_splits
            ),
            "ambiguity_flag": (
                candidate_id == AMBIGUOUS_ID
            ),
        })

    candidate_table = pd.DataFrame(candidate_rows)

    if len(candidate_table) != EXPECTED_PRIMARY:
        raise ValueError("Candidate summary count mismatch")

    risk_counts = Counter(
        candidate_table["candidate_risk"]
    )

    expected = {
        "SAME_REQUIREMENT": 47,
        "RELATED_MATERIAL_DIFFERENCE": 50,
        "RELATED_DISTINCT_REQUIREMENT": 11,
        "UNRELATED": 7,
    }

    if dict(risk_counts) != expected:
        raise ValueError(
            f"Unexpected candidate counts: {dict(risk_counts)}"
        )

    ambiguous = candidate_table.loc[
        candidate_table["requirement_id"].eq(
            AMBIGUOUS_ID
        )
    ]

    if (
        len(ambiguous) != 1
        or ambiguous.iloc[0]["candidate_risk"]
        != "SAME_REQUIREMENT"
    ):
        raise ValueError(
            "Provisional portability case not found"
        )

    # -----------------------------------------------
    # 3. Join all 476 preliminary candidates
    # -----------------------------------------------

    final = pool[
        [
            "requirement_id",
            "proposed_binary_label",
        ]
    ].merge(
        candidate_table,
        on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    final["reviewed"] = final[
        "candidate_risk"
    ].notna()

    final["candidate_risk"] = final[
        "candidate_risk"
    ].fillna("NOT_REVIEWED")

    if (
        len(final) != EXPECTED_POOL
        or int(final["reviewed"].sum()) != 115
    ):
        raise ValueError("Review coverage mismatch")

    final["semantic_independence_verified"] = False
    final["external_test_approved"] = False

    # -----------------------------------------------
    # 4. Policy sensitivity
    # -----------------------------------------------

    same = final["candidate_risk"].eq(
        "SAME_REQUIREMENT"
    )

    material = final["candidate_risk"].eq(
        "RELATED_MATERIAL_DIFFERENCE"
    )

    distinct = final["candidate_risk"].eq(
        "RELATED_DISTINCT_REQUIREMENT"
    )

    ambiguous_mask = final[
        "requirement_id"
    ].eq(AMBIGUOUS_ID)

    policies = {
        "P1_EXCLUDE_EQUIVALENT": same,
        "P2_EXCLUDE_EQUIVALENT_OR_MATERIAL": (
            same | material
        ),
        "P3_EXCLUDE_ALL_RELATED": (
            same | material | distinct
        ),
        "P1_SENSITIVITY_AMBIGUOUS_NOT_EQUIVALENT": (
            same & ~ambiguous_mask
        ),
    }

    scenarios = []
    class_balance = []

    for name, excluded in policies.items():
        excluded = excluded.astype(bool)

        final[f"diagnostic_excluded_{name}"] = excluded

        retained = ~excluded

        scenarios.append({
            "policy": name,
            "starting": len(final),
            "excluded": int(excluded.sum()),
            "retained": int(retained.sum()),
            "unreviewed_retained": int(
                (retained & ~final["reviewed"]).sum()
            ),
            "external_test_approved": False,
        })

        for label in ["FR", "NFR"]:
            mask = final[
                "proposed_binary_label"
            ].eq(label)

            class_balance.append({
                "policy": name,
                "label": label,
                "starting": int(mask.sum()),
                "excluded": int(
                    (mask & excluded).sum()
                ),
                "retained": int(
                    (mask & retained).sum()
                ),
            })

    scenario_df = pd.DataFrame(scenarios)
    class_df = pd.DataFrame(class_balance)

    # -----------------------------------------------
    # 5. Frozen-partition evidence
    # -----------------------------------------------

    split_summary = []

    equivalent_candidates = candidate_table.loc[
        candidate_table["candidate_risk"].eq(
            "SAME_REQUIREMENT"
        )
    ]

    for split, column in [
        ("train", "equivalent_to_train"),
        ("validation", "equivalent_to_validation"),
        ("test", "equivalent_to_test"),
    ]:
        split_summary.append({
            "frozen_split": split,
            "unique_equivalent_d1_candidates": int(
                equivalent_candidates[column].sum()
            ),
        })

    split_df = pd.DataFrame(split_summary)

    # -----------------------------------------------
    # 6. Save all outputs
    # -----------------------------------------------

    paths = {
        "pairs": (
            TABLES / f"{PREFIX}_all_pair_assessments.csv"
        ),
        "candidates": (
            TABLES / f"{PREFIX}_candidate_risk_flags.csv"
        ),
        "scenarios": (
            TABLES / f"{PREFIX}_policy_sensitivity.csv"
        ),
        "classes": (
            TABLES / f"{PREFIX}_class_balance.csv"
        ),
        "splits": (
            TABLES / f"{PREFIX}_equivalent_split_summary.csv"
        ),
        "metadata": (
            REPORTS / f"{PREFIX}_semantic_risk.json"
        ),
        "report": (
            REPORTS / f"{PREFIX}_semantic_risk_report.txt"
        ),
    }

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    for path in paths.values():
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    # Set columns are internal; export plain columns.
    pairs.drop(
        columns=["split_set"]
    ).to_csv(paths["pairs"], index=False)

    final.to_csv(
        paths["candidates"], index=False
    )
    scenario_df.to_csv(
        paths["scenarios"], index=False
    )
    class_df.to_csv(
        paths["classes"], index=False
    )
    split_df.to_csv(
        paths["splits"], index=False
    )

    metadata = {
        "script": "29_d1_candidate_semantic_risk",
        "input_sha256": {
            str(path): sha256(path)
            for path in [
                PRIMARY, ALTERNATIVE, POOL
            ]
        },
        "preliminary_pool": 476,
        "unique_candidates_assessed": 115,
        "pairs_assessed": 191,
        "candidate_risk_counts": dict(risk_counts),
        "unreviewed_candidates": 361,
        "ambiguous_equivalence_id": AMBIGUOUS_ID,
        "assessor": "single AI-assisted assessment",
        "human_verified": False,
        "all_d2_neighbors_reviewed": False,
        "semantic_independence_verified": False,
        "final_contamination_policy_approved": False,
        "external_test_approved": False,
        "classifier_training": False,
        "classifier_inference": False,
        "limitations": [
            "Semantic relationships are provisional AI assessments.",
            "Only retrieved D2 neighbors were assessed.",
            "Unreviewed records remain in every policy scenario.",
            "Additional semantic overlaps may remain undetected.",
            "The portability equivalence is ambiguous.",
            "No final evaluation set has been approved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 29: CANDIDATE SEMANTIC RISK",
        "=" * 72,
        "",
        "CANDIDATE-LEVEL COUNTS",
        json.dumps(dict(risk_counts), indent=2),
        "",
        "FROZEN SPLIT EVIDENCE",
        split_df.to_string(index=False),
        "",
        "POLICY SENSITIVITY",
        scenario_df.to_string(index=False),
        "",
        "CLASS BALANCE",
        class_df.to_string(index=False),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
    ]

    paths["report"].write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nCANDIDATE-LEVEL SEMANTIC RISK")
    for name, count in risk_counts.items():
        print(f"{name}: {count}")

    print("NOT_REVIEWED: 361")

    print("\nFROZEN PARTITION EVIDENCE")
    print(split_df.to_string(index=False))

    print("\nPOLICY SENSITIVITY")
    print(scenario_df.to_string(index=False))

    print("\nPROPOSED CLASS BALANCE")
    print(class_df.to_string(index=False))

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Pair assessments: 191 CONSOLIDATED")
    print("Candidate risks: 476 RECORDED")
    print("Independent verification: NOT COMPLETED")
    print("Final evaluation policy: NOT APPROVED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classifier inference: NO")

    print("\nScript 29 completed.")


if __name__ == "__main__":
    main()
