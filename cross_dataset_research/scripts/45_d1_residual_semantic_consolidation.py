
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 45: RESIDUAL SEMANTIC-OVERLAP CONSOLIDATION

Consolidates:
- 60 rank-1 assessments (Script 39)
- 60 Batch 01 assessments (Script 41)
- 60 Batch 02 assessments (Script 42)
- 60 Batch 03 assessments (Script 43)
- 60 Batch 04 assessments (Script 44)

Unit of analysis: distinct sampled D1 candidate.

Produces:
1. Consolidated 300 pair assessments
2. Candidate-level highest-risk classification
3. Provisional equivalent-pair evidence
4. FR/NFR detection summary
5. JSON and text reports

LIMITATIONS:
- Single AI assessor, no independent human validation
- Only top-five MiniLM neighbors inspected
- Retrieval sensitivity unknown
- No verified population contamination rate
- No external classifier inference or training
- No changes to frozen screening or evaluation protocols
"""

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from math import sqrt
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

SAMPLE = TABLES / "37_d1_residual_review_sample.csv"
SAMPLE_META = CONFIGS / "37_d1_sampling_protocol_v1.json"

TOP5 = TABLES / "38_d1_residual_top5_neighbors.csv"
RETRIEVAL_META = REPORTS / "38_d1_residual_retrieval.json"

FROZEN_PROTOCOL = (
    CONFIGS / "32_d1_external_protocol_v1.json"
)
FROZEN_MANIFEST = (
    TABLES / "32_d1_external_candidate_manifest.csv"
)

INPUTS = [
    {
        "name": "primary",
        "file": TABLES / "39_d1_primary_ai_assessments.csv",
        "meta": REPORTS / "39_d1_primary_assessment.json",
        "hash_key": "assessments_sha256",
        "rank_start": 1,
        "rank_end": 1,
        "expected_rows": 60,
        "relationship_column": "ai_semantic_relationship",
        "explanation_column": "ai_assessment_explanation",
        "status_column": "assessment_status",
    },
    {
        "name": "batch01",
        "file": TABLES / "41_d1_batch01_ai_assessments.csv",
        "meta": REPORTS / "41_d1_batch01_assessment.json",
        "hash_key": "assessment_sha256",
        "rank_start": 2,
        "rank_end": 5,
        "expected_rows": 60,
        "relationship_column": "new_ai_relationship",
        "explanation_column": "new_ai_explanation",
        "status_column": "review_status",
    },
    {
        "name": "batch02",
        "file": TABLES / "42_d1_batch02_ai_assessments.csv",
        "meta": REPORTS / "42_d1_batch02_assessment.json",
        "hash_key": "assessments_sha256",
        "rank_start": 2,
        "rank_end": 5,
        "expected_rows": 60,
        "relationship_column": "new_ai_relationship",
        "explanation_column": "new_ai_explanation",
        "status_column": "review_status",
    },
    {
        "name": "batch03",
        "file": TABLES / "43_d1_batch03_ai_assessments.csv",
        "meta": REPORTS / "43_d1_batch03_assessment.json",
        "hash_key": "assessment_sha256",
        "rank_start": 2,
        "rank_end": 5,
        "expected_rows": 60,
        "relationship_column": "new_ai_relationship",
        "explanation_column": "new_ai_explanation",
        "status_column": "review_status",
    },
    {
        "name": "batch04",
        "file": TABLES / "44_d1_batch04_ai_assessments.csv",
        "meta": REPORTS / "44_d1_batch04_assessment.json",
        "hash_key": "assessments_sha256",
        "rank_start": 2,
        "rank_end": 5,
        "expected_rows": 60,
        "relationship_column": "new_ai_relationship",
        "explanation_column": "new_ai_explanation",
        "status_column": "review_status",
    },
]

OUT_PAIRS = (
    TABLES / "45_d1_consolidated_300_pairs.csv"
)
OUT_CANDIDATES = (
    TABLES / "45_d1_consolidated_60_candidates.csv"
)
OUT_EQUIVALENTS = (
    TABLES / "45_d1_provisional_equivalent_pairs.csv"
)
OUT_CLASS = (
    TABLES / "45_d1_class_level_detection_summary.csv"
)
OUT_JSON = (
    REPORTS / "45_d1_residual_semantic_consolidation.json"
)
OUT_TXT = (
    REPORTS / "45_d1_residual_semantic_consolidation.txt"
)

RELATIONSHIPS = [
    "SAME_REQUIREMENT",
    "UNCERTAIN",
    "RELATED_MATERIAL_DIFFERENCE",
    "RELATED_DISTINCT_REQUIREMENT",
    "UNRELATED",
]

# Conservative diagnostic priority.
PRIORITY = RELATIONSHIPS

EXPECTED_SAME = {
    ("RQP0080402", 2, "RQP0481392"): "train",
    ("RQP0100496", 2, "RQP0482072"): "test",
    ("RQP0100496", 4, "RQP0494672"): "train",
    ("RQP0100496", 5, "RQP0481428"): "train",
}

EXPECTED_PAIR_COUNTS = {
    "SAME_REQUIREMENT": 4,
    "UNCERTAIN": 0,
    "RELATED_MATERIAL_DIFFERENCE": 74,
    "RELATED_DISTINCT_REQUIREMENT": 130,
    "UNRELATED": 92,
}

Z_95 = 1.959963984540054


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def require_columns(df, names, description):
    missing = set(names) - set(df.columns)

    if missing:
        raise ValueError(
            f"{description} missing columns: {sorted(missing)}"
        )


def wilson_interval(successes, total):
    """
    Descriptive binomial Wilson interval.

    This is NOT an interval for true contamination:
    semantic labels and retrieval are unvalidated.
    """
    if total <= 0:
        return None, None

    p = successes / total
    z2 = Z_95 ** 2
    denominator = 1 + z2 / total

    center = (
        p + z2 / (2 * total)
    ) / denominator

    half_width = (
        Z_95
        * sqrt(
            p * (1 - p) / total
            + z2 / (4 * total * total)
        )
        / denominator
    )

    return (
        max(0.0, center - half_width),
        min(1.0, center + half_width),
    )


def pair_key(row):
    return (
        str(row["candidate_id"]),
        int(row["neighbor_rank"]),
        str(row["reference_id"]),
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 45")
    print("RESIDUAL SEMANTIC-OVERLAP CONSOLIDATION")
    print("=" * 72)

    outputs = [
        OUT_PAIRS,
        OUT_CANDIDATES,
        OUT_EQUIVALENTS,
        OUT_CLASS,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    # -------------------------------------------------
    # 1. Validate frozen inputs and prior protocols
    # -------------------------------------------------

    sampling_meta = load_json(SAMPLE_META)
    retrieval_meta = load_json(RETRIEVAL_META)
    frozen_protocol = load_json(FROZEN_PROTOCOL)

    if sampling_meta.get("protocol") != (
        "D1_RESIDUAL_REVIEW_V1"
    ):
        raise ValueError("Unexpected sampling protocol")

    if sha256(SAMPLE) != sampling_meta.get(
        "sample_sha256"
    ):
        raise ValueError("Sample checksum mismatch")

    if sha256(TOP5) != retrieval_meta.get(
        "neighbors_sha256"
    ):
        raise ValueError("Retrieved-pair checksum mismatch")

    if retrieval_meta.get("sample_sha256") != sha256(
        SAMPLE
    ):
        raise ValueError(
            "Sampling and retrieval evidence disagree"
        )

    if frozen_protocol.get("name") != (
        "D1_EXTERNAL_PROTOCOL_V1"
    ):
        raise ValueError("Unexpected external protocol")

    if frozen_protocol.get(
        "external_test_approved"
    ) is not False:
        raise ValueError(
            "External evaluation permission changed"
        )

    if frozen_protocol.get(
        "classifier_inference_allowed"
    ) is not False:
        raise ValueError(
            "Classifier inference permission changed"
        )

    if sha256(FROZEN_MANIFEST) != frozen_protocol.get(
        "candidate_manifest_sha256"
    ):
        raise ValueError(
            "Frozen 368-row manifest checksum mismatch"
        )

    sample = load_csv(SAMPLE)
    top5 = load_csv(TOP5)

    require_columns(
        sample,
        [
            "requirement_id",
            "proposed_binary_label",
            "requirement_text",
        ],
        "Script 37 sample",
    )

    require_columns(
        top5,
        [
            "candidate_id",
            "neighbor_rank",
            "reference_id",
            "candidate_requirement",
            "reference_requirement",
            "proposed_label",
            "reference_class",
            "reference_frozen_splits",
            "retrieval_method",
        ],
        "Script 38 retrieval",
    )

    if len(sample) != 60:
        raise ValueError("Expected 60 sampled candidates")

    if len(top5) != 300:
        raise ValueError("Expected 300 retrieved pairs")

    if sample["requirement_id"].nunique() != 60:
        raise ValueError("Duplicate sampled candidate IDs")

    if sample["proposed_binary_label"].value_counts().to_dict() != {
        "FR": 24,
        "NFR": 36,
    }:
        raise ValueError("Sample class distribution changed")

    top5["neighbor_rank"] = pd.to_numeric(
        top5["neighbor_rank"],
        errors="raise",
    ).astype(int)

    top5_keys = [
        pair_key(row)
        for _, row in top5.iterrows()
    ]

    if len(set(top5_keys)) != 300:
        raise ValueError(
            "Duplicate or missing retrieved pair identifiers"
        )

    sample_lookup = sample.set_index(
        "requirement_id"
    )

    if set(top5["candidate_id"]) != set(
        sample["requirement_id"]
    ):
        raise ValueError("Retrieval candidate coverage changed")

    for cid, group in top5.groupby("candidate_id"):
        if set(group["neighbor_rank"]) != {
            1, 2, 3, 4, 5
        }:
            raise ValueError(
                f"Incomplete retrieval ranks for {cid}"
            )

        original = sample_lookup.loc[cid]

        if not group["candidate_requirement"].eq(
            original["requirement_text"]
        ).all():
            raise ValueError(
                f"Candidate text mismatch: {cid}"
            )

        if not group["proposed_label"].eq(
            original["proposed_binary_label"]
        ).all():
            raise ValueError(
                f"Candidate label mismatch: {cid}"
            )

    # -------------------------------------------------
    # 2. Collect and verify all five assessment files
    # -------------------------------------------------

    consolidated = []
    source_hashes = {}

    for specification in INPUTS:
        path = specification["file"]
        meta_path = specification["meta"]

        meta = load_json(meta_path)

        hash_key = specification["hash_key"]

        if sha256(path) != meta.get(hash_key):
            raise ValueError(
                f"Assessment checksum mismatch: {path}"
            )

        df = load_csv(path)

        required = [
            "candidate_id",
            "neighbor_rank",
            "reference_id",
            "candidate_requirement",
            "reference_requirement",
            "proposed_label",
            "reference_class",
            "reference_frozen_splits",
            "retrieval_method",
            specification["relationship_column"],
            specification["explanation_column"],
            specification["status_column"],
        ]

        require_columns(
            df, required, specification["name"]
        )

        if len(df) != specification["expected_rows"]:
            raise ValueError(
                f"Unexpected rows in {specification['name']}"
            )

        df["neighbor_rank"] = pd.to_numeric(
            df["neighbor_rank"],
            errors="raise",
        ).astype(int)

        if not df["neighbor_rank"].between(
            specification["rank_start"],
            specification["rank_end"],
        ).all():
            raise ValueError(
                f"Unexpected ranks: {specification['name']}"
            )

        if not df[
            specification["status_column"]
        ].eq("AI_ASSESSED").all():
            raise ValueError(
                f"Incomplete AI reviews: {specification['name']}"
            )

        relationships = df[
            specification["relationship_column"]
        ]

        if not relationships.isin(RELATIONSHIPS).all():
            raise ValueError(
                f"Unknown semantic decision: {specification['name']}"
            )

        if df[
            specification["explanation_column"]
        ].str.strip().eq("").any():
            raise ValueError(
                f"Missing explanations: {specification['name']}"
            )

        for _, row in df.iterrows():
            consolidated.append({
                "candidate_id": str(
                    row["candidate_id"]
                ),
                "proposed_label": str(
                    row["proposed_label"]
                ),
                "candidate_requirement": str(
                    row["candidate_requirement"]
                ),
                "neighbor_rank": int(
                    row["neighbor_rank"]
                ),
                "reference_id": str(
                    row["reference_id"]
                ),
                "reference_class": str(
                    row["reference_class"]
                ),
                "reference_requirement": str(
                    row["reference_requirement"]
                ),
                "reference_frozen_splits": str(
                    row["reference_frozen_splits"]
                ),
                "retrieval_method": str(
                    row["retrieval_method"]
                ),
                "ai_semantic_relationship": str(
                    row[
                        specification["relationship_column"]
                    ]
                ),
                "ai_assessment_explanation": str(
                    row[
                        specification["explanation_column"]
                    ]
                ),
                "assessment_source": specification["name"],
                "assessor_type": "SINGLE_AI_ASSESSOR",
                "human_verified": False,
                "semantic_independence_verified": False,
                "external_test_approved": False,
            })

        source_hashes[specification["name"]] = {
            "csv_sha256": sha256(path),
            "metadata_sha256": sha256(meta_path),
        }

    pairs = pd.DataFrame(consolidated)

    if len(pairs) != 300:
        raise ValueError(
            f"Expected 300 assessed pairs, found {len(pairs)}"
        )

    pairs["neighbor_rank"] = pairs[
        "neighbor_rank"
    ].astype(int)

    assessed_keys = [
        pair_key(row)
        for _, row in pairs.iterrows()
    ]

    if len(set(assessed_keys)) != 300:
        raise ValueError(
            "Assessment contains duplicate pair keys"
        )

    if set(assessed_keys) != set(top5_keys):
        raise ValueError(
            "Assessed pairs differ from frozen retrieval"
        )

    # Check that annotation source records exactly
    # match the originally retrieved pair texts,
    # classes, and split information.
    retrieved_lookup = {
        pair_key(row): row
        for _, row in top5.iterrows()
    }

    invariant_columns = [
        "candidate_requirement",
        "reference_requirement",
        "proposed_label",
        "reference_class",
        "reference_frozen_splits",
        "retrieval_method",
    ]

    for _, row in pairs.iterrows():
        key = pair_key(row)
        original = retrieved_lookup[key]

        for column in invariant_columns:
            if str(row[column]) != str(
                original[column]
            ):
                raise ValueError(
                    f"Source mismatch {key}, column {column}"
                )

    pairs = pairs.sort_values(
        ["candidate_id", "neighbor_rank"]
    ).reset_index(drop=True)

    # -------------------------------------------------
    # 3. Reconcile pair-level semantic relationships
    # -------------------------------------------------

    counts = Counter(
        pairs["ai_semantic_relationship"]
    )

    actual_pair_counts = {
        name: counts.get(name, 0)
        for name in RELATIONSHIPS
    }

    if actual_pair_counts != EXPECTED_PAIR_COUNTS:
        raise ValueError(
            "Pair relationship totals do not match "
            f"the five recorded reviews: {actual_pair_counts}"
        )

    equivalents = pairs.loc[
        pairs["ai_semantic_relationship"].eq(
            "SAME_REQUIREMENT"
        )
    ].copy()

    actual_equivalents = {
        pair_key(row): row["reference_frozen_splits"]
        for _, row in equivalents.iterrows()
    }

    if actual_equivalents != EXPECTED_SAME:
        raise ValueError(
            "Equivalent-pair IDs, ranks, or frozen "
            "D2 split assignments do not reconcile"
        )

    equivalents["review_status"] = (
        "PROVISIONAL_AI_EQUIVALENCE"
    )

    # -------------------------------------------------
    # 4. Calculate candidate-level highest risk
    # -------------------------------------------------

    candidates = []

    for cid, group in pairs.groupby("candidate_id"):
        observed = set(
            group["ai_semantic_relationship"]
        )

        highest = next(
            relationship
            for relationship in PRIORITY
            if relationship in observed
        )

        same = group.loc[
            group["ai_semantic_relationship"].eq(
                "SAME_REQUIREMENT"
            )
        ]

        splits = set()

        for value in same["reference_frozen_splits"]:
            splits.update(
                part.strip().lower()
                for part in str(value).split("|")
                if part.strip()
            )

        candidates.append({
            "candidate_id": cid,
            "proposed_label": group[
                "proposed_label"
            ].iloc[0],
            "reviewed_pairs": len(group),
            "same_requirement_pairs": len(same),
            "material_difference_pairs": int(
                group["ai_semantic_relationship"].eq(
                    "RELATED_MATERIAL_DIFFERENCE"
                ).sum()
            ),
            "related_distinct_pairs": int(
                group["ai_semantic_relationship"].eq(
                    "RELATED_DISTINCT_REQUIREMENT"
                ).sum()
            ),
            "unrelated_pairs": int(
                group["ai_semantic_relationship"].eq(
                    "UNRELATED"
                ).sum()
            ),
            "uncertain_pairs": int(
                group["ai_semantic_relationship"].eq(
                    "UNCERTAIN"
                ).sum()
            ),
            "highest_observed_risk": highest,
            "detected_equivalent": bool(len(same)),
            "equivalent_d2_train": "train" in splits,
            "equivalent_d2_validation": (
                "validation" in splits
            ),
            "equivalent_d2_test": "test" in splits,
            "equivalent_reference_ids": "|".join(
                same["reference_id"].tolist()
            ),
            "human_verified": False,
            "semantic_independence_verified": False,
            "external_test_approved": False,
        })

    candidate_df = pd.DataFrame(candidates)

    if len(candidate_df) != 60:
        raise ValueError(
            "Expected exactly 60 distinct D1 candidates"
        )

    if not candidate_df["reviewed_pairs"].eq(5).all():
        raise ValueError(
            "Some candidates have fewer than five assessments"
        )

    if int(
        candidate_df["same_requirement_pairs"].sum()
    ) != 4:
        raise ValueError(
            "Equivalent pair count failed reconciliation"
        )

    affected = candidate_df.loc[
        candidate_df["detected_equivalent"]
    ]

    if len(affected) != 2:
        raise ValueError(
            "Expected two affected D1 candidates"
        )

    if set(affected["candidate_id"]) != {
        "RQP0080402",
        "RQP0100496",
    }:
        raise ValueError(
            "Unexpected candidate-level equivalent IDs"
        )

    if not affected["equivalent_d2_train"].all():
        raise ValueError(
            "Expected both candidates to match D2 train"
        )

    candidate_counts = Counter(
        candidate_df["highest_observed_risk"]
    )

    # -------------------------------------------------
    # 5. Detection proportions and uncertainty
    # -------------------------------------------------

    population_counts = sampling_meta.get(
        "class_population", {}
    )

    if population_counts != {
        "FR": 142,
        "NFR": 219,
    }:
        raise ValueError(
            "Frozen sampling population composition changed"
        )

    if sum(population_counts.values()) != 361:
        raise ValueError(
            "Unreviewed population total changed"
        )

    class_results = []

    for label in ("FR", "NFR"):
        frame = candidate_df.loc[
            candidate_df["proposed_label"].eq(label)
        ]

        n = len(frame)
        k = int(frame["detected_equivalent"].sum())

        lower, upper = wilson_interval(k, n)

        class_results.append({
            "class": label,
            "unreviewed_population": (
                population_counts[label]
            ),
            "reviewed_candidates": n,
            "detected_equivalent_candidates": k,
            "observed_detection_fraction": k / n,
            "wilson_lower_descriptive": lower,
            "wilson_upper_descriptive": upper,
            "independently_verified": False,
        })

    class_df = pd.DataFrame(class_results)

    detected_count = int(
        candidate_df["detected_equivalent"].sum()
    )

    observed_rate = detected_count / 60

    pooled_lower, pooled_upper = wilson_interval(
        detected_count, 60
    )

    # Descriptive proportional-strata adjustment.
    # Not an estimate of true semantic contamination.
    weighted_rate = sum(
        (
            row["unreviewed_population"] / 361
        ) * row["observed_detection_fraction"]
        for _, row in class_df.iterrows()
    )

    # -------------------------------------------------
    # 6. Verify no old research files are overwritten
    # -------------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    pairs.to_csv(OUT_PAIRS, index=False)
    candidate_df.to_csv(
        OUT_CANDIDATES, index=False
    )
    equivalents.to_csv(
        OUT_EQUIVALENTS, index=False
    )
    class_df.to_csv(
        OUT_CLASS, index=False
    )

    report = {
        "script": "45_d1_residual_semantic_consolidation",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_protocol": "D1_EXTERNAL_PROTOCOL_V1",
        "review_protocol": "D1_RESIDUAL_REVIEW_V1",
        "sample_sha256": sha256(SAMPLE),
        "retrieval_sha256": sha256(TOP5),
        "frozen_manifest_sha256": sha256(
            FROZEN_MANIFEST
        ),
        "assessment_source_hashes": source_hashes,
        "output_sha256": {
            "pairs": sha256(OUT_PAIRS),
            "candidates": sha256(OUT_CANDIDATES),
            "equivalents": sha256(OUT_EQUIVALENTS),
            "class_summary": sha256(OUT_CLASS),
        },
        "total_reviewed_pairs": 300,
        "unique_d1_candidates": 60,
        "neighbors_per_candidate": 5,
        "pair_relationship_counts": actual_pair_counts,
        "candidate_highest_risk_counts": {
            name: candidate_counts.get(name, 0)
            for name in PRIORITY
        },
        "provisional_equivalent_pairs": 4,
        "distinct_d1_with_detected_equivalents": 2,
        "d1_with_d2_train_equivalents": int(
            candidate_df[
                "equivalent_d2_train"
            ].sum()
        ),
        "d1_with_d2_validation_equivalents": int(
            candidate_df[
                "equivalent_d2_validation"
            ].sum()
        ),
        "d1_with_d2_test_equivalents": int(
            candidate_df[
                "equivalent_d2_test"
            ].sum()
        ),
        "observed_top5_detection_rate": observed_rate,
        "class_stratified_descriptive_rate": weighted_rate,
        "wilson_interval_pooled_descriptive": {
            "lower": pooled_lower,
            "upper": pooled_upper,
            "confidence_nominal": 0.95,
        },
        "uncertainty_interpretation": (
            "Intervals summarize detected labels under "
            "an idealized binomial model. They do not "
            "account for retrieval misses, assessor errors, "
            "cluster dependence, or all sampling features. "
            "They are not confidence intervals for true "
            "D1-D2 contamination prevalence."
        ),
        "original_unreviewed_population": 361,
        "original_frozen_screened_population": 368,
        "human_review": False,
        "semantic_ground_truth_verified": False,
        "semantic_independence_verified": False,
        "true_population_contamination_rate_established": False,
        "screening_population_modified": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "limitations": [
            "One AI assessor provided all semantic judgments.",
            "No independent human confirmation.",
            "Only the five highest-ranked embedding neighbors "
            "were assessed for each sampled candidate.",
            "Model revision was not pinned during retrieval.",
            "Semantic retrieval may miss equivalent records.",
            "Random sample was stratified by FR/NFR only.",
            "Project clustering was not accounted for.",
            "True contamination prevalence remains unknown.",
            "The frozen 368-row pool has not been changed.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 45: RESIDUAL SEMANTIC OVERLAP",
        "=" * 72,
        "",
        "REVIEW COVERAGE",
        "Reviewed D1 candidates: 60",
        "D2 neighbors per candidate: 5",
        "Total reviewed pairs: 300",
        "",
        "PAIR RELATIONSHIPS",
        json.dumps(
            actual_pair_counts, indent=2
        ),
        "",
        "CANDIDATE-LEVEL HIGHEST RISK",
        json.dumps(
            report["candidate_highest_risk_counts"],
            indent=2,
        ),
        "",
        "EQUIVALENCE DETECTION",
        f"Equivalent pairs: 4",
        f"Affected D1 candidates: {detected_count}",
        f"Observed detection proportion: "
        f"{observed_rate:.4%}",
        f"Stratified descriptive proportion: "
        f"{weighted_rate:.4%}",
        f"Descriptive pooled Wilson interval: "
        f"[{pooled_lower:.4%}, {pooled_upper:.4%}]",
        "",
        "CLASS-LEVEL RESULTS",
        class_df.to_string(index=False),
        "",
        "PROVISIONAL EQUIVALENT PAIRS",
        equivalents[
            [
                "candidate_id",
                "reference_id",
                "neighbor_rank",
                "reference_frozen_splits",
            ]
        ].to_string(index=False),
        "",
        "LIMITATIONS",
        *report["limitations"],
        "",
        "True population contamination: NOT ESTABLISHED",
        "Semantic independence: NOT VERIFIED",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nREVIEW COVERAGE")
    print("Unique D1 candidates:", len(candidate_df))
    print("Reviewed D1-D2 pairs:", len(pairs))
    print("Neighbors per D1 candidate: 5")

    print("\nPAIR-LEVEL RELATIONSHIPS")
    for relationship in RELATIONSHIPS:
        print(
            f"{relationship}: "
            f"{actual_pair_counts[relationship]}"
        )

    print("\nCANDIDATE-LEVEL HIGHEST RISK")
    for relationship in PRIORITY:
        print(
            f"{relationship}: "
            f"{candidate_counts.get(relationship, 0)}"
        )

    print("\nPROVISIONAL EQUIVALENCE DETECTION")
    print("Equivalent D1-D2 pairs:", len(equivalents))
    print("Affected D1 candidates:", detected_count)
    print(
        "Observed sample detection proportion:",
        f"{observed_rate:.4%}",
    )
    print(
        "Class-stratified descriptive proportion:",
        f"{weighted_rate:.4%}",
    )
    print(
        "Pooled descriptive Wilson 95% interval:",
        f"[{pooled_lower:.4%}, {pooled_upper:.4%}]",
    )

    print("\nCLASS-LEVEL DETECTION")
    print(class_df.to_string(index=False))

    print("\nEQUIVALENT PAIRS")
    print(
        equivalents[
            [
                "candidate_id",
                "reference_id",
                "neighbor_rank",
                "reference_frozen_splits",
            ]
        ].to_string(index=False)
    )

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Semantic review consolidation: COMPLETE")
    print("Independent human validation: NO")
    print("True contamination prevalence: UNKNOWN")
    print("Frozen 368-row baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 45 completed.")


if __name__ == "__main__":
    main()
