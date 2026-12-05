
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 26: COMBINED SEMANTIC CONTAMINATION AUDIT

Merge:
  Script 20: 54 AI-assisted TF-IDF-neighbor assessments
  Script 25: 61 AI-assisted embedding-neighbor assessments

Trace reviewed D2 references into the frozen manifest.
Compare diagnostic contamination-control policies.

IMPORTANT:
- Single AI assessor, not independent human validation.
- Only one retrieved neighbor assessed per D1 candidate.
- Unreviewed candidates are NOT verified independent.
- No final exclusion policy is approved.
- No training, classifier inference or evaluation.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

FIRST = TABLES / "20_d1_ai_semantic_assessments.csv"
SECOND = TABLES / "25_d1_ai_embedding_assessments.csv"
POLICY = TABLES / "21_d1_policy_record_flags.csv"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT
    / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_POOL = 476
EXPECTED_FIRST = 54
EXPECTED_SECOND = 61

LABELS = {
    "SAME_REQUIREMENT",
    "RELATED_MATERIAL_DIFFERENCE",
    "RELATED_DISTINCT_REQUIREMENT",
    "UNRELATED",
}

EXPECTED_COUNTS = {
    "SAME_REQUIREMENT": 46,
    "RELATED_MATERIAL_DIFFERENCE": 42,
    "RELATED_DISTINCT_REQUIREMENT": 13,
    "UNRELATED": 14,
}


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

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def normalize(value):
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing {sorted(missing)}"
        )


def as_bool(value):
    token = str(value).strip().casefold()

    if token == "true":
        return True

    if token == "false":
        return False

    raise ValueError(f"Invalid boolean: {value}")


def clean_assessments(df, source):
    if source == "TFIDF":
        columns = {
            "candidate_id": "candidate_id",
            "closest_d2_id": "d2_id",
            "candidate_requirement": "d1_text",
            "closest_d2_requirement": "d2_text",
            "ai_semantic_relationship": "relationship",
            "ai_assessment_explanation": "explanation",
            "sample_group": "sample_group",
            "proposed_binary_label": "proposed_label",
        }

    elif source == "EMBEDDING":
        columns = {
            "candidate_id": "candidate_id",
            "reference_id": "d2_id",
            "candidate_requirement": "d1_text",
            "reference_requirement": "d2_text",
            "ai_semantic_relationship": "relationship",
            "ai_assessment_explanation": "explanation",
            "sample_group": "sample_group",
            "proposed_label": "proposed_label",
        }

    else:
        raise ValueError("Unknown assessment source")

    require(df, columns.keys(), source)

    result = df[list(columns)].rename(
        columns=columns
    ).copy()

    result["retrieval_method"] = source

    if (
        result["candidate_id"].duplicated().any()
        or result["candidate_id"].eq("").any()
    ):
        raise ValueError(
            f"Invalid candidate IDs in {source}"
        )

    if not set(result["relationship"]).issubset(LABELS):
        raise ValueError(
            f"Unknown relationship in {source}"
        )

    if not result["proposed_label"].isin(
        ["FR", "NFR"]
    ).all():
        raise ValueError(
            f"Unexpected proposed label in {source}"
        )

    return result


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 26")
    print("COMBINED D1 SEMANTIC CONTAMINATION AUDIT")
    print("=" * 72)

    first = load(FIRST)
    second = load(SECOND)
    policy = load(POLICY)
    raw = load(RAW)
    frozen = load(FROZEN)

    if (
        len(first) != EXPECTED_FIRST
        or len(second) != EXPECTED_SECOND
        or len(policy) != EXPECTED_POOL
    ):
        raise ValueError("Input record counts changed")

    require(
        policy,
        [
            "requirement_id",
            "proposed_binary_label",
            "reviewed",
        ],
        "Script 21",
    )

    require(
        raw,
        [ID, TEXT, "Datasets"],
        "Original combined dataset",
    )

    require(
        frozen,
        [ID, TEXT, "split"],
        "Frozen manifest",
    )

    a = clean_assessments(first, "TFIDF")
    b = clean_assessments(second, "EMBEDDING")

    first_ids = set(a["candidate_id"])
    second_ids = set(b["candidate_id"])

    if first_ids & second_ids:
        raise ValueError(
            "Assessment batches have overlapping D1 IDs"
        )

    reviewed = pd.concat(
        [a, b],
        ignore_index=True,
    )

    reviewed_ids = set(reviewed["candidate_id"])

    if len(reviewed) != 115:
        raise ValueError("Expected 115 unique assessments")

    observed_counts = Counter(
        reviewed["relationship"]
    )

    if dict(observed_counts) != EXPECTED_COUNTS:
        raise ValueError(
            f"Assessment count mismatch: {observed_counts}"
        )

    if policy["requirement_id"].duplicated().any():
        raise ValueError("Duplicate policy IDs")

    pool_ids = set(policy["requirement_id"])

    if not reviewed_ids.issubset(pool_ids):
        raise ValueError(
            "Reviewed candidates outside policy pool"
        )

    # Verify that the first review was covered by
    # Script 21 and second review was previously unreviewed.
    old_reviewed_ids = set(
        policy.loc[
            policy["reviewed"].map(as_bool),
            "requirement_id",
        ]
    )

    if old_reviewed_ids != first_ids:
        raise ValueError(
            "Script 21 review membership differs from Script 20"
        )

    if old_reviewed_ids & second_ids:
        raise ValueError(
            "Script 25 candidates were already reviewed"
        )

    d1 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].copy()

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError("Original source sizes changed")

    if d1[ID].duplicated().any() or d2[ID].duplicated().any():
        raise ValueError("Duplicate original requirement IDs")

    d1_index = d1.set_index(ID)
    d2_index = d2.set_index(ID)

    frozen = frozen.copy()

    frozen["split"] = (
        frozen["split"].str.strip().str.lower()
    )

    if frozen["split"].value_counts().to_dict() != {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }:
        raise ValueError("Frozen partition counts changed")

    # Strict ID + normalized text membership.
    membership = {}

    for _, row in frozen.iterrows():
        key = (
            str(row[ID]).strip(),
            normalize(row[TEXT]),
        )

        membership.setdefault(key, set()).add(
            str(row["split"])
        )

    # --------------------------------------------------
    # 1. Verify original texts and trace partitions
    # --------------------------------------------------

    reviewed_rows = []

    for _, item in reviewed.iterrows():
        d1_id = str(item["candidate_id"])
        d2_id = str(item["d2_id"])

        if d1_id not in d1_index.index:
            raise ValueError(f"Missing D1 ID: {d1_id}")

        if d2_id not in d2_index.index:
            raise ValueError(f"Missing D2 ID: {d2_id}")

        actual_d1 = str(d1_index.loc[d1_id, TEXT])
        actual_d2 = str(d2_index.loc[d2_id, TEXT])

        if (
            actual_d1 != str(item["d1_text"])
            or actual_d2 != str(item["d2_text"])
        ):
            raise ValueError(
                f"Original text mismatch for {d1_id}"
            )

        splits = membership.get(
            (d2_id, normalize(actual_d2)),
            set(),
        )

        reviewed_rows.append({
            "candidate_id": d1_id,
            "d2_reference_id": d2_id,
            "proposed_binary_label": item[
                "proposed_label"
            ],
            "retrieval_method": item[
                "retrieval_method"
            ],
            "sample_group": item["sample_group"],
            "ai_semantic_relationship": item[
                "relationship"
            ],
            "ai_assessment_explanation": item[
                "explanation"
            ],
            "d1_requirement": actual_d1,
            "d2_requirement": actual_d2,
            "frozen_d2_splits": "|".join(
                sorted(splits)
            ),
            "matched_frozen_train": "train" in splits,
            "matched_frozen_validation": (
                "validation" in splits
            ),
            "matched_frozen_test": "test" in splits,
            "matched_frozen_any": bool(splits),
            "independent_human_reviewed": False,
            "semantic_ground_truth_verified": False,
            "external_test_approved": False,
        })

    reviewed_table = pd.DataFrame(reviewed_rows)

    # --------------------------------------------------
    # 2. Combine record-level flags
    # --------------------------------------------------

    pool = policy[
        [
            "requirement_id",
            "proposed_binary_label",
        ]
    ].copy()

    pool = pool.merge(
        reviewed_table[
            [
                "candidate_id",
                "retrieval_method",
                "ai_semantic_relationship",
                "matched_frozen_train",
                "matched_frozen_validation",
                "matched_frozen_test",
                "matched_frozen_any",
            ]
        ],
        left_on="requirement_id",
        right_on="candidate_id",
        how="left",
        validate="one_to_one",
    )

    pool["review_status"] = (
        pool["ai_semantic_relationship"]
        .fillna("NOT_REVIEWED")
    )

    pool["reviewed_any_method"] = (
        pool["review_status"].ne("NOT_REVIEWED")
    )

    if int(pool["reviewed_any_method"].sum()) != 115:
        raise ValueError("Review coverage mismatch")

    if int((~pool["reviewed_any_method"]).sum()) != 361:
        raise ValueError("Unreviewed count mismatch")

    same = pool["review_status"].eq(
        "SAME_REQUIREMENT"
    )

    material = pool["review_status"].eq(
        "RELATED_MATERIAL_DIFFERENCE"
    )

    distinct = pool["review_status"].eq(
        "RELATED_DISTINCT_REQUIREMENT"
    )

    # Each policy is diagnostic, not an approved split.
    scenarios = {
        "P1_EXCLUDE_AI_EQUIVALENT": same,
        "P2_EXCLUDE_EQUIVALENT_OR_MATERIAL": (
            same | material
        ),
        "P3_EXCLUDE_ALL_RELATED": (
            same | material | distinct
        ),
        "P4_EXCLUDE_ALL_REVIEWED": (
            pool["reviewed_any_method"]
        ),
    }

    summary_rows = []
    class_rows = []

    for name, excluded in scenarios.items():
        excluded = excluded.astype(bool)
        retained = ~excluded

        pool[f"diagnostic_excluded_{name}"] = excluded

        summary_rows.append({
            "scenario": name,
            "starting_pool": len(pool),
            "excluded": int(excluded.sum()),
            "retained": int(retained.sum()),
            "unreviewed_retained": int(
                (retained & ~pool["reviewed_any_method"]).sum()
            ),
            "evaluation_approved": False,
        })

        for label in ("FR", "NFR"):
            label_mask = pool[
                "proposed_binary_label"
            ].eq(label)

            class_rows.append({
                "scenario": name,
                "proposed_label": label,
                "starting": int(label_mask.sum()),
                "excluded": int(
                    (label_mask & excluded).sum()
                ),
                "retained": int(
                    (label_mask & retained).sum()
                ),
            })

    scenario_summary = pd.DataFrame(summary_rows)
    class_summary = pd.DataFrame(class_rows)

    # --------------------------------------------------
    # 3. Summaries by relationship and frozen split
    # --------------------------------------------------

    relationship_summary = (
        reviewed_table.groupby(
            [
                "retrieval_method",
                "ai_semantic_relationship",
            ],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
    )

    split_rows = []

    for relationship in sorted(LABELS):
        subset = reviewed_table.loc[
            reviewed_table["ai_semantic_relationship"]
            .eq(relationship)
        ]

        split_rows.append({
            "relationship": relationship,
            "reviewed_pairs": len(subset),
            "train_matches": int(
                subset["matched_frozen_train"].sum()
            ),
            "validation_matches": int(
                subset["matched_frozen_validation"].sum()
            ),
            "test_matches": int(
                subset["matched_frozen_test"].sum()
            ),
            "outside_frozen": int(
                (~subset["matched_frozen_any"]).sum()
            ),
        })

    split_summary = pd.DataFrame(split_rows)

    # --------------------------------------------------
    # 4. Save outputs
    # --------------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    paths = {
        "reviewed": (
            TABLES / "26_d1_combined_reviewed_pairs.csv"
        ),
        "pool": (
            TABLES / "26_d1_combined_candidate_flags.csv"
        ),
        "relationships": (
            TABLES / "26_d1_relationship_summary.csv"
        ),
        "splits": (
            TABLES / "26_d1_semantic_split_summary.csv"
        ),
        "scenarios": (
            TABLES / "26_d1_policy_scenario_summary.csv"
        ),
        "classes": (
            TABLES / "26_d1_policy_class_balance.csv"
        ),
        "metadata": (
            REPORTS / "26_d1_semantic_contamination.json"
        ),
        "report": (
            REPORTS / "26_d1_semantic_contamination_report.txt"
        ),
    }

    for path in paths.values():
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    reviewed_table.to_csv(
        paths["reviewed"], index=False
    )
    pool.to_csv(paths["pool"], index=False)
    relationship_summary.to_csv(
        paths["relationships"], index=False
    )
    split_summary.to_csv(
        paths["splits"], index=False
    )
    scenario_summary.to_csv(
        paths["scenarios"], index=False
    )
    class_summary.to_csv(
        paths["classes"], index=False
    )

    metadata = {
        "script": "26_d1_combined_semantic_contamination",
        "input_sha256": {
            str(path): sha256(path)
            for path in [
                FIRST, SECOND, POLICY, RAW, FROZEN
            ]
        },
        "starting_candidates": 476,
        "first_assessment_records": 54,
        "second_assessment_records": 61,
        "combined_reviewed": 115,
        "unreviewed": 361,
        "assessment_counts": dict(observed_counts),
        "assessor": "single AI-assisted assessment",
        "independent_human_review": False,
        "reviewed_neighbor_count_per_candidate": 1,
        "semantic_independence_verified": False,
        "automatic_exclusions": 0,
        "final_policy_approved": False,
        "external_test_approved": False,
        "classifier_training": False,
        "classifier_inference": False,
        "limitations": [
            "Only one retrieved D2 neighbor assessed per D1 record.",
            "Retrieval methods differ across two review batches.",
            "AI judgments are not verified semantic ground truth.",
            "All scenarios retain unreviewed records except P4, "
            "which also retains the 361 unreviewed records.",
            "Low similarity or an unrelated nearest match "
            "does not establish independence.",
            "Project provenance has not been fully resolved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "D1 COMBINED SEMANTIC CONTAMINATION AUDIT",
        "=" * 72,
        "",
        "RELATIONSHIP SUMMARY",
        relationship_summary.to_string(index=False),
        "",
        "FROZEN SPLIT MATCHES",
        split_summary.to_string(index=False),
        "",
        "POLICY SCENARIOS",
        scenario_summary.to_string(index=False),
        "",
        "CLASS BALANCE",
        class_summary.to_string(index=False),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nCOMBINED RELATIONSHIP SUMMARY")
    print(relationship_summary.to_string(index=False))

    print("\nFROZEN D2 PARTITION MATCHES")
    print(split_summary.to_string(index=False))

    print("\nDIAGNOSTIC POLICY SCENARIOS")
    print(scenario_summary.to_string(index=False))

    print("\nPROPOSED CLASS BALANCE")
    print(class_summary.to_string(index=False))

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Combined AI assessments: CONSOLIDATED")
    print("Unreviewed candidates: 361")
    print("Final exclusion policy: NOT APPROVED")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classifier inference: NO")

    print("\nScript 26 completed.")


if __name__ == "__main__":
    main()
