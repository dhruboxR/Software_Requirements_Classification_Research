
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
Script 19: Blinded Human Semantic Review

Creates independent review sheets for 54 requirement pairs.

Reviewers see:
- Anonymous pair identifier
- Requirement A
- Requirement B
- Decision fields

Reviewers do NOT see:
- Similarity score
- FR/NFR category
- Dataset partition
- Original requirement IDs

No model inference, exclusions, or annotations are made.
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

INPUT = (
    TABLES / "18_d1_semantic_review_worksheet.csv"
)

REVIEW_DIR = TABLES / "human_review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EXPECTED = 54

VALID_DECISIONS = [
    "SAME_REQUIREMENT",
    "RELATED_MATERIAL_DIFFERENCE",
    "RELATED_DISTINCT_REQUIREMENT",
    "UNRELATED",
    "UNCERTAIN",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 70)
    print("CROSS-DATASET RESEARCH - SCRIPT 19")
    print("BLINDED HUMAN SEMANTIC REVIEW PREPARATION")
    print("=" * 70)

    df = pd.read_csv(
        INPUT,
        dtype="string",
        keep_default_na=False,
    )

    required = {
        "candidate_id",
        "candidate_requirement",
        "closest_d2_id",
        "closest_d2_requirement",
        "sample_group",
        "cosine_similarity",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != EXPECTED:
        raise ValueError(
            f"Expected {EXPECTED} pairs, found {len(df)}"
        )

    if df["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    if (
        df["candidate_requirement"].str.strip().eq("").any()
        or df["closest_d2_requirement"].str.strip().eq("").any()
    ):
        raise ValueError("Empty requirement text")

    # Stable anonymous identifiers.
    identifiers = []

    for _, row in df.iterrows():
        source = (
            str(row["candidate_id"])
            + "|"
            + str(row["closest_d2_id"])
        )

        token = hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()[:12]

        identifiers.append("PAIR_" + token.upper())

    if len(set(identifiers)) != EXPECTED:
        raise ValueError("Anonymous identifier collision")

    df["pair_id"] = identifiers

    # Keep this mapping separate from reviewer sheets.
    mapping_columns = [
        "pair_id",
        "candidate_id",
        "closest_d2_id",
        "sample_group",
        "cosine_similarity",
    ]

    if "proposed_binary_label" in df.columns:
        mapping_columns.append(
            "proposed_binary_label"
        )

    mapping = df[mapping_columns].copy()

    mapping_path = (
        REVIEW_DIR / "19_private_review_mapping.csv"
    )

    mapping.to_csv(mapping_path, index=False)

    # Reviewer template, without labels or scores.
    template = df[
        [
            "pair_id",
            "candidate_requirement",
            "closest_d2_requirement",
        ]
    ].rename(columns={
        "candidate_requirement": "requirement_A",
        "closest_d2_requirement": "requirement_B",
    }).copy()

    template["semantic_relationship"] = ""
    template["material_difference"] = ""
    template["reasoning"] = ""
    template["reviewer_confidence"] = ""

    paths = {}

    for reviewer_number in [1, 2]:
        rng = np.random.default_rng(
            SEED + reviewer_number
        )

        order = rng.permutation(len(template))

        reviewer_sheet = (
            template.iloc[order]
            .reset_index(drop=True)
        )

        path = (
            REVIEW_DIR
            / f"19_reviewer_{reviewer_number}_blind.csv"
        )

        reviewer_sheet.to_csv(
            path, index=False
        )

        paths[f"reviewer_{reviewer_number}"] = str(path)

    guide = [
        "D1-D2 SEMANTIC REQUIREMENT REVIEW",
        "=" * 65,
        "",
        "Review each requirement pair independently.",
        "Use the requirements' meaning only.",
        "",
        "DECISIONS:",
        *VALID_DECISIONS,
        "",
        "SAME_REQUIREMENT:",
        "Same actor, action, object and material constraints.",
        "Minor wording differences are acceptable.",
        "",
        "RELATED_MATERIAL_DIFFERENCE:",
        "Same general intent, but meaningful numerical,",
        "actor, object, scope or negation differences.",
        "",
        "RELATED_DISTINCT_REQUIREMENT:",
        "Related topic but a distinct required behavior",
        "or property.",
        "",
        "UNRELATED:",
        "Different requirements despite shared words.",
        "",
        "UNCERTAIN:",
        "Insufficient context to decide.",
        "",
        "MATERIAL DIFFERENCE:",
        "Record changes in actors, numbers, constraints,",
        "negation, system scope, or intended behavior.",
        "",
        "CONFIDENCE:",
        "HIGH, MEDIUM, or LOW.",
        "",
        "Complete both reviews independently.",
        "Do not consult similarity scores, class labels,",
        "model predictions, or the other reviewer.",
        "",
        "After both reviews, resolve disagreements using",
        "a documented adjudication process.",
        "",
        "Do not change the sample or approval status",
        "based on model performance.",
    ]

    guide_path = (
        REVIEW_DIR / "19_human_review_guidelines.txt"
    )

    guide_path.write_text(
        "\n".join(guide) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "script": "19_d1_blinded_review",
        "input_sha256": sha256(INPUT),
        "seed": SEED,
        "pairs": EXPECTED,
        "reviewers": 2,
        "valid_decisions": VALID_DECISIONS,
        "blind_fields": [
            "similarity",
            "proposed_binary_label",
            "source_requirement_ids",
            "frozen_partition",
            "sample_group",
            "model_predictions",
        ],
        "mapping_file": str(mapping_path),
        "reviewer_files": paths,
        "review_completed": False,
        "evaluation_approved": False,
    }

    metadata_path = (
        REPORTS / "19_d1_blinded_review.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nREVIEW PREPARATION")
    print("Requirement pairs:", len(df))
    print("Independent reviewer sheets: 2")
    print("Similarity scores visible to reviewers: NO")
    print("Class labels visible to reviewers: NO")
    print("Review decisions completed: 0")

    print("\nFILES GENERATED")
    print(mapping_path)

    for path in paths.values():
        print(path)

    print(guide_path)
    print(metadata_path)

    print("\nRESEARCH STATUS")
    print("Review sheets: PREPARED")
    print("Independent reviews: PENDING")
    print("Adjudication: PENDING")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")


if __name__ == "__main__":
    main()
