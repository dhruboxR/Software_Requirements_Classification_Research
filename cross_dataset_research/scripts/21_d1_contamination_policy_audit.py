
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 21: D1 CONTAMINATION POLICY SENSITIVITY AUDIT

Inputs:
    Script 14: D1 candidate pool
    Script 15: TF-IDF similarity scores
    Script 20: AI-assisted semantic assessments

Compare diagnostic exclusion policies:
    A: Exclude similarity >= 0.75
    B: Exclude AI-assessed SAME_REQUIREMENT
    C: Exclude SAME_REQUIREMENT or MATERIAL_DIFFERENCE
    D: Exclude similarity >= 0.75 OR SAME_REQUIREMENT
    E: Exclude similarity >= 0.75 OR
       SAME_REQUIREMENT OR MATERIAL_DIFFERENCE

These policies are sensitivity scenarios, NOT approved
external test sets.

Unreviewed records are not considered verified independent.

No training, inference, relabeling or model evaluation.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

FLAGS = TABLES / "14_d1_binary_taxonomy_flags.csv"
SCORES = TABLES / "15_d1_candidate_similarity_scores.csv"
ASSESSMENTS = TABLES / "20_d1_ai_semantic_assessments.csv"

THRESHOLD = 0.75
EXPECTED_POOL = 476
EXPECTED_REVIEWED = 54

VALID_RELATIONSHIPS = {
    "SAME_REQUIREMENT",
    "RELATED_MATERIAL_DIFFERENCE",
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
        low_memory=False,
    )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require(frame, columns, name):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def check_ids(frame, name):
    ids = frame["requirement_id"].str.strip()

    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(
            f"{name}: invalid requirement IDs"
        )


def boolean(value):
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
    print("CROSS-DATASET RESEARCH - SCRIPT 21")
    print("D1 CONTAMINATION POLICY SENSITIVITY AUDIT")
    print("=" * 72)

    flags = load(FLAGS)
    scores = load(SCORES)
    assessed = load(ASSESSMENTS)

    require(
        flags,
        [
            "requirement_id",
            "no_detected_shared_d2_project",
            "proposed_binary_label",
        ],
        "Script 14",
    )

    require(
        scores,
        [
            "requirement_id",
            "proposed_binary_label",
            "max_similarity_any_d2_reference",
        ],
        "Script 15",
    )

    require(
        assessed,
        [
            "candidate_id",
            "sample_group",
            "ai_semantic_relationship",
        ],
        "Script 20",
    )

    check_ids(flags, "Script 14")
    check_ids(scores, "Script 15")

    if (
        assessed["candidate_id"].str.strip().eq("").any()
        or assessed["candidate_id"].duplicated().any()
    ):
        raise ValueError(
            "Script 20 has invalid candidate IDs"
        )

    selected = flags.loc[
        flags[
            "no_detected_shared_d2_project"
        ].map(boolean)
    ].copy()

    if len(selected) != EXPECTED_POOL:
        raise ValueError(
            "Unexpected D1 candidate pool size"
        )

    if len(scores) != EXPECTED_POOL:
        raise ValueError(
            "Script 15 candidate size changed"
        )

    if len(assessed) != EXPECTED_REVIEWED:
        raise ValueError(
            "Script 20 review count changed"
        )

    pool_ids = set(selected["requirement_id"])

    if pool_ids != set(scores["requirement_id"]):
        raise ValueError(
            "Script 14 and 15 candidate IDs differ"
        )

    if not set(
        assessed["candidate_id"]
    ).issubset(pool_ids):
        raise ValueError(
            "Reviewed IDs outside the candidate pool"
        )

    observed_relationships = set(
        assessed["ai_semantic_relationship"]
    )

    if not observed_relationships.issubset(
        VALID_RELATIONSHIPS
    ):
        raise ValueError(
            "Unexpected semantic relationship"
        )

    if set(assessed["sample_group"]) != {
        "FLAGGED_GE_075",
        "SUBTHRESHOLD_NEAR_075",
        "SUBTHRESHOLD_RANDOM",
    }:
        raise ValueError("Unexpected sample groups")

    # --------------------------------------------------
    # 1. Merge the screened pool and similarity scores
    # --------------------------------------------------

    score_data = scores[
        [
            "requirement_id",
            "proposed_binary_label",
            "max_similarity_any_d2_reference",
        ]
    ].rename(columns={
        "proposed_binary_label": "score_label",
    })

    df = selected[
        [
            "requirement_id",
            "proposed_binary_label",
        ]
    ].merge(
        score_data,
        on="requirement_id",
        validate="one_to_one",
    )

    if not (
        df["proposed_binary_label"]
        == df["score_label"]
    ).all():
        raise ValueError(
            "Proposed labels differ between scripts"
        )

    df["similarity"] = pd.to_numeric(
        df["max_similarity_any_d2_reference"],
        errors="raise",
    )

    if not df["similarity"].between(0, 1.0001).all():
        raise ValueError(
            "Cosine similarity outside expected range"
        )

    # --------------------------------------------------
    # 2. Join AI-assisted assessment evidence
    # --------------------------------------------------

    review_data = assessed[
        [
            "candidate_id",
            "sample_group",
            "ai_semantic_relationship",
        ]
    ].rename(columns={
        "candidate_id": "requirement_id",
    })

    df = df.merge(
        review_data,
        on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    df["reviewed"] = (
        df["ai_semantic_relationship"].notna()
    )

    df["review_status"] = (
        df["ai_semantic_relationship"]
        .fillna("NOT_REVIEWED")
    )

    if int(df["reviewed"].sum()) != EXPECTED_REVIEWED:
        raise ValueError(
            "AI-assessment coverage mismatch"
        )

    # --------------------------------------------------
    # 3. Diagnostic exclusion flags
    # --------------------------------------------------

    df["lexical_ge_075"] = (
        df["similarity"].ge(THRESHOLD)
    )

    df["ai_same_requirement"] = (
        df["review_status"].eq(
            "SAME_REQUIREMENT"
        )
    )

    df["ai_material_difference"] = (
        df["review_status"].eq(
            "RELATED_MATERIAL_DIFFERENCE"
        )
    )

    df["ai_related_distinct"] = (
        df["review_status"].eq(
            "RELATED_DISTINCT_REQUIREMENT"
        )
    )

    df["ai_unrelated"] = (
        df["review_status"].eq("UNRELATED")
    )

    if int(df["lexical_ge_075"].sum()) != 14:
        raise ValueError(
            "Script 15 lexical flag count changed"
        )

    if int(df["ai_same_requirement"].sum()) != 22:
        raise ValueError(
            "Script 20 same-requirement count changed"
        )

    if int(df["ai_material_difference"].sum()) != 16:
        raise ValueError(
            "Script 20 material-difference count changed"
        )

    # Every high-similarity case was included in
    # the AI review sample.
    if (
        df["lexical_ge_075"]
        & ~df["reviewed"]
    ).any():
        raise ValueError(
            "High-similarity candidate lacks review"
        )

    # --------------------------------------------------
    # 4. Define sensitivity scenarios
    # --------------------------------------------------

    policies = {
        "A_LEXICAL_GE_075": (
            df["lexical_ge_075"]
        ),
        "B_AI_SAME": (
            df["ai_same_requirement"]
        ),
        "C_AI_SAME_OR_MATERIAL": (
            df["ai_same_requirement"]
            | df["ai_material_difference"]
        ),
        "D_LEXICAL_OR_AI_SAME": (
            df["lexical_ge_075"]
            | df["ai_same_requirement"]
        ),
        "E_LEXICAL_OR_AI_SAME_OR_MATERIAL": (
            df["lexical_ge_075"]
            | df["ai_same_requirement"]
            | df["ai_material_difference"]
        ),
    }

    summary_rows = []
    class_rows = []

    for name, excluded in policies.items():
        excluded = excluded.astype(bool)
        retained = ~excluded

        df[f"excluded_{name}"] = excluded

        summary_rows.append({
            "policy": name,
            "starting_records": len(df),
            "diagnostic_exclusions": int(
                excluded.sum()
            ),
            "diagnostic_retained": int(
                retained.sum()
            ),
            "retained_percent": round(
                retained.mean() * 100, 4
            ),
            "unreviewed_records_retained": int(
                (retained & ~df["reviewed"]).sum()
            ),
            "external_test_approved": False,
        })

        for label in ["FR", "NFR"]:
            label_mask = (
                df["proposed_binary_label"].eq(label)
            )

            class_rows.append({
                "policy": name,
                "proposed_label": label,
                "starting_records": int(
                    label_mask.sum()
                ),
                "diagnostic_exclusions": int(
                    (label_mask & excluded).sum()
                ),
                "diagnostic_retained": int(
                    (label_mask & retained).sum()
                ),
            })

    policy_summary = pd.DataFrame(summary_rows)
    class_summary = pd.DataFrame(class_rows)

    if not all(
        policy_summary["starting_records"]
        == (
            policy_summary["diagnostic_exclusions"]
            + policy_summary["diagnostic_retained"]
        )
    ):
        raise ValueError(
            "Policy summary does not reconcile"
        )

    # --------------------------------------------------
    # 5. Review coverage diagnostics
    # --------------------------------------------------

    coverage = (
        df.groupby(
            ["sample_group", "review_status"],
            dropna=False,
        )
        .size()
        .reset_index(name="records")
    )

    coverage["sample_group"] = (
        coverage["sample_group"]
        .fillna("NOT_SAMPLED")
    )

    # --------------------------------------------------
    # 6. Record-level flags, not an evaluation manifest
    # --------------------------------------------------

    columns = [
        "requirement_id",
        "proposed_binary_label",
        "similarity",
        "sample_group",
        "review_status",
        "reviewed",
        "lexical_ge_075",
        "ai_same_requirement",
        "ai_material_difference",
        "ai_related_distinct",
        "ai_unrelated",
    ] + [
        f"excluded_{name}"
        for name in policies
    ]

    records = df[columns].copy()

    records["semantic_independence_verified"] = False
    records["external_test_approved"] = False

    # --------------------------------------------------
    # 7. Save outputs
    # --------------------------------------------------

    paths = {
        "policies": (
            TABLES / "21_d1_policy_sensitivity.csv"
        ),
        "classes": (
            TABLES / "21_d1_policy_class_balance.csv"
        ),
        "coverage": (
            TABLES / "21_d1_review_coverage.csv"
        ),
        "records": (
            TABLES / "21_d1_policy_record_flags.csv"
        ),
        "metadata": (
            REPORTS / "21_d1_contamination_policy.json"
        ),
        "report": (
            REPORTS / "21_d1_contamination_policy_report.txt"
        ),
    }

    policy_summary.to_csv(
        paths["policies"], index=False
    )

    class_summary.to_csv(
        paths["classes"], index=False
    )

    coverage.to_csv(
        paths["coverage"], index=False
    )

    records.to_csv(
        paths["records"], index=False
    )

    metadata = {
        "script": "21_d1_contamination_policy_audit",
        "input_sha256": {
            str(path): sha256(path)
            for path in [FLAGS, SCORES, ASSESSMENTS]
        },
        "starting_candidate_pool": EXPECTED_POOL,
        "ai_reviewed_pairs": EXPECTED_REVIEWED,
        "unreviewed_candidates": int(
            (~df["reviewed"]).sum()
        ),
        "threshold": THRESHOLD,
        "policies": list(policies),
        "semantic_ground_truth_verified": False,
        "all_candidates_semantically_screened": False,
        "policies_are_approved_evaluation_rules": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
        "limitations": [
            "AI assessments are not human ground truth.",
            "Only closest D2 pairs were semantically reviewed.",
            "Unreviewed candidates remain in some scenarios.",
            "Related requirements may share source provenance.",
            "Policy results are sensitivity counts, not test sets.",
            "No model predictions were examined.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "D1 CONTAMINATION POLICY SENSITIVITY AUDIT",
        "=" * 72,
        "",
        "POLICY SUMMARY",
        policy_summary.to_string(index=False),
        "",
        "PROPOSED CLASS BALANCE",
        class_summary.to_string(index=False),
        "",
        "REVIEW COVERAGE",
        coverage.to_string(index=False),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
        "",
        "External evaluation remains unapproved.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nPOLICY SENSITIVITY SUMMARY")
    print(policy_summary.to_string(index=False))

    print("\nPROPOSED CLASS BALANCE")
    print(class_summary.to_string(index=False))

    print("\nREVIEW COVERAGE")
    print(coverage.to_string(index=False))

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("AI semantic assessments: RECORDED")
    print("Contamination scenarios: COMPARED")
    print("Final exclusion policy: NOT APPROVED")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 21 completed.")


if __name__ == "__main__":
    main()
