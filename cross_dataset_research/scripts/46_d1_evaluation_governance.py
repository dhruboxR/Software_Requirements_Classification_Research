
#!/usr/bin/env python3
"""
SCRIPT 46: D1 EVALUATION GOVERNANCE

Prepare two exploratory external evaluation populations:

1. Original P3 screening pool: 368 records
2. Sensitivity pool: 366 records

The sensitivity pool excludes the two D1
candidates with provisional AI-detected
equivalents in the frozen D2 training split.

This script:
- Verifies frozen input checksums
- Validates review results
- Preserves all original manifests
- Writes a new sensitivity manifest
- Records unresolved evaluation limitations

This script does NOT approve inference.
No model training or predictions.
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

PROTOCOL32 = (
    CONFIGS / "32_d1_external_protocol_v1.json"
)

MANIFEST32 = (
    TABLES / "32_d1_external_candidate_manifest.csv"
)

REVIEW45 = (
    REPORTS / "45_d1_residual_semantic_consolidation.json"
)

CANDIDATES45 = (
    TABLES / "45_d1_consolidated_60_candidates.csv"
)

EQUIVALENTS45 = (
    TABLES / "45_d1_provisional_equivalent_pairs.csv"
)

OUT_BASELINE = (
    TABLES / "46_d1_p3_baseline_with_review_flags.csv"
)

OUT_SENSITIVITY = (
    TABLES / "46_d1_p3_sensitivity_366.csv"
)

OUT_EXCLUSIONS = (
    TABLES / "46_d1_provisional_exclusion_evidence.csv"
)

OUT_JSON = (
    CONFIGS / "46_d1_evaluation_governance_v1.json"
)

OUT_TXT = (
    REPORTS / "46_d1_evaluation_governance.txt"
)

EXPECTED_EXCLUSIONS = {
    "RQP0080402",
    "RQP0100496",
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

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
    )


def require_columns(frame, columns, description):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{description}: missing {sorted(missing)}"
        )


def label_counts(frame):
    return (
        frame["proposed_binary_label"]
        .value_counts()
        .to_dict()
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 46")
    print("D1 EXTERNAL EVALUATION GOVERNANCE")
    print("=" * 72)

    outputs = [
        OUT_BASELINE,
        OUT_SENSITIVITY,
        OUT_EXCLUSIONS,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    protocol = load_json(PROTOCOL32)
    review = load_json(REVIEW45)

    if protocol.get("name") != "D1_EXTERNAL_PROTOCOL_V1":
        raise ValueError("Unexpected protocol")

    if protocol.get("external_test_approved") is not False:
        raise ValueError(
            "Original protocol approval changed"
        )

    if protocol.get(
        "classifier_inference_allowed"
    ) is not False:
        raise ValueError(
            "Original inference permission changed"
        )

    if sha256(MANIFEST32) != protocol.get(
        "candidate_manifest_sha256"
    ):
        raise ValueError(
            "Frozen baseline checksum mismatch"
        )

    original = load_csv(MANIFEST32)
    candidates = load_csv(CANDIDATES45)
    equivalents = load_csv(EQUIVALENTS45)

    recorded_hashes = review.get(
        "output_sha256", {}
    )

    if sha256(CANDIDATES45) != recorded_hashes.get(
        "candidates"
    ):
        raise ValueError(
            "Script 45 candidate checksum mismatch"
        )

    if sha256(EQUIVALENTS45) != recorded_hashes.get(
        "equivalents"
    ):
        raise ValueError(
            "Script 45 equivalent-pair checksum mismatch"
        )

    if review.get("unique_d1_candidates") != 60:
        raise ValueError(
            "Unexpected semantic-review sample size"
        )

    if review.get(
        "distinct_d1_with_detected_equivalents"
    ) != 2:
        raise ValueError(
            "Unexpected equivalent candidate count"
        )

    if review.get("human_review") is not False:
        raise ValueError(
            "Unexpected independent review status"
        )

    require_columns(
        original,
        [
            "requirement_id",
            "proposed_binary_label",
        ],
        "Original baseline",
    )

    require_columns(
        candidates,
        [
            "candidate_id",
            "proposed_label",
            "detected_equivalent",
            "equivalent_d2_train",
            "highest_observed_risk",
        ],
        "Script 45 candidates",
    )

    require_columns(
        equivalents,
        [
            "candidate_id",
            "reference_id",
            "neighbor_rank",
            "reference_frozen_splits",
        ],
        "Equivalent pairs",
    )

    if len(original) != 368:
        raise ValueError(
            "Expected original 368-record baseline"
        )

    if label_counts(original) != {
        "FR": 148,
        "NFR": 220,
    }:
        raise ValueError(
            "Original class counts changed"
        )

    if original["requirement_id"].duplicated().any():
        raise ValueError(
            "Duplicate original requirement IDs"
        )

    if candidates["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate reviewed candidate IDs"
        )

    if len(candidates) != 60:
        raise ValueError(
            "Expected 60 reviewed candidates"
        )

    # Reconstruct detected equivalents directly
    # from the verified pair-level evidence.
    if len(equivalents) != 4:
        raise ValueError(
            "Expected four equivalent pairs"
        )

    if not equivalents[
        "reference_frozen_splits"
    ].isin(["train", "validation", "test"]).all():
        raise ValueError(
            "Unexpected D2 split assignments"
        )

    exclusion_ids = set(
        equivalents["candidate_id"]
    )

    if exclusion_ids != EXPECTED_EXCLUSIONS:
        raise ValueError(
            "Unexpected exclusion candidate IDs"
        )

    train_equivalent_ids = set(
        equivalents.loc[
            equivalents[
                "reference_frozen_splits"
            ].eq("train"),
            "candidate_id",
        ]
    )

    if train_equivalent_ids != exclusion_ids:
        raise ValueError(
            "Not all excluded candidates have "
            "a detected D2 training equivalent"
        )

    # Cross-check candidate-level review status.
    selected = candidates.loc[
        candidates["candidate_id"].isin(
            exclusion_ids
        )
    ]

    if len(selected) != 2:
        raise ValueError(
            "Candidate-review evidence mismatch"
        )

    if not selected[
        "detected_equivalent"
    ].str.lower().eq("true").all():
        raise ValueError(
            "Candidate equivalence flags disagree"
        )

    if not selected[
        "equivalent_d2_train"
    ].str.lower().eq("true").all():
        raise ValueError(
            "Training-overlap flags disagree"
        )

    if not selected[
        "highest_observed_risk"
    ].eq("SAME_REQUIREMENT").all():
        raise ValueError(
            "Highest-risk classification mismatch"
        )

    original_ids = set(
        original["requirement_id"]
    )

    if not exclusion_ids.issubset(original_ids):
        raise ValueError(
            "Excluded candidates absent from baseline"
        )

    sample_ids = set(
        candidates["candidate_id"]
    )

    if not sample_ids.issubset(original_ids):
        raise ValueError(
            "Reviewed candidates absent from baseline"
        )

    # ---------------------------------------------
    # 1. Preserve the original screening population
    # ---------------------------------------------

    reviewed_lookup = candidates.set_index(
        "candidate_id"
    )

    baseline = original.copy()

    baseline["reviewed_in_residual_sample"] = (
        baseline["requirement_id"].isin(sample_ids)
    )

    baseline["provisional_d2_train_equivalent"] = (
        baseline["requirement_id"].isin(
            train_equivalent_ids
        )
    )

    baseline["sensitivity_exclusion"] = (
        baseline["requirement_id"].isin(
            exclusion_ids
        )
    )

    baseline["population_version"] = (
        "P3_ORIGINAL_368"
    )

    baseline["human_semantic_verified"] = False

    baseline["external_evaluation_approved"] = False

    if int(
        baseline["sensitivity_exclusion"].sum()
    ) != 2:
        raise ValueError(
            "Baseline exclusion flags mismatch"
        )

    # ---------------------------------------------
    # 2. Construct sensitivity population
    # ---------------------------------------------

    sensitivity = baseline.loc[
        ~baseline["sensitivity_exclusion"]
    ].copy()

    sensitivity["population_version"] = (
        "P3_SENSITIVITY_366"
    )

    if len(sensitivity) != 366:
        raise ValueError(
            "Expected 366 sensitivity records"
        )

    if label_counts(sensitivity) != {
        "FR": 148,
        "NFR": 218,
    }:
        raise ValueError(
            "Sensitivity class counts mismatch"
        )

    if exclusion_ids & set(
        sensitivity["requirement_id"]
    ):
        raise ValueError(
            "Excluded IDs remain in sensitivity set"
        )

    # All remaining records are a subset of
    # the original screening baseline.
    if not set(
        sensitivity["requirement_id"]
    ).issubset(original_ids):
        raise ValueError(
            "Unexpected sensitivity records"
        )

    exclusion_evidence = equivalents.sort_values(
        ["candidate_id", "neighbor_rank"]
    ).copy()

    exclusion_evidence[
        "human_verified"
    ] = False

    exclusion_evidence[
        "proposed_action"
    ] = "EXCLUDE_FROM_SENSITIVITY_ONLY"

    exclusion_evidence[
        "original_baseline_retained"
    ] = True

    # ---------------------------------------------
    # 3. Save new versioned research artifacts
    # ---------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)

    baseline.to_csv(
        OUT_BASELINE, index=False
    )

    sensitivity.to_csv(
        OUT_SENSITIVITY, index=False
    )

    exclusion_evidence.to_csv(
        OUT_EXCLUSIONS, index=False
    )

    governance = {
        "name": "D1_EVALUATION_GOVERNANCE_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_protocol": "D1_EXTERNAL_PROTOCOL_V1",
        "screening_manifest_sha256": sha256(
            MANIFEST32
        ),
        "semantic_review_report_sha256": sha256(
            REVIEW45
        ),
        "baseline_population": {
            "name": "P3_ORIGINAL_368",
            "records": 368,
            "FR": 148,
            "NFR": 220,
            "csv_sha256": sha256(OUT_BASELINE),
        },
        "sensitivity_population": {
            "name": "P3_SENSITIVITY_366",
            "records": 366,
            "FR": 148,
            "NFR": 218,
            "csv_sha256": sha256(
                OUT_SENSITIVITY
            ),
        },
        "exclusions": {
            "candidate_ids": sorted(
                exclusion_ids
            ),
            "reason": (
                "Provisional semantic equivalence "
                "to frozen D2 training requirements"
            ),
            "evidence_csv_sha256": sha256(
                OUT_EXCLUSIONS
            ),
            "human_verified": False,
        },
        "planned_evaluation_type": (
            "CONTAMINATION_SCREENED_EXPLORATORY"
        ),
        "planned_analyses": [
            "Frozen-model performance on unchanged "
            "368-record baseline",
            "Frozen-model sensitivity comparison "
            "on 366-record population",
            "Per-class precision recall F1",
            "Macro-F1 and accuracy",
            "Confusion matrices",
            "Paired comparison using common records",
        ],
        "governance_status": (
            "POPULATIONS_PREPARED_NOT_APPROVED"
        ),
        "historical_checkpoint_identity_verified": False,
        "semantic_independence_verified": False,
        "independent_human_review_completed": False,
        "classifier_inference_allowed": False,
        "external_test_approved": False,
        "classifier_training_allowed": False,
        "limitations": [
            "AI-only semantic equivalence decisions.",
            "The top-five retrieval process is incomplete "
            "relative to all possible D2 equivalents.",
            "The 366-record sensitivity population "
            "is not independently clean.",
            "Original D1 labels remain provisional.",
            "Historical checkpoint training identity "
            "has not been independently verified.",
            "Potential project and source dependence "
            "remains unresolved.",
            "Inference requires a separate recorded "
            "evaluation-governance decision.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            governance,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 46: D1 EVALUATION GOVERNANCE",
        "=" * 72,
        "",
        "ORIGINAL P3 BASELINE",
        "Records: 368",
        "FR: 148",
        "NFR: 220",
        "",
        "PROPOSED SENSITIVITY POPULATION",
        "Records: 366",
        "FR: 148",
        "NFR: 218",
        "",
        "PROVISIONAL EXCLUSION IDS",
        *sorted(exclusion_ids),
        "",
        "EVIDENCE",
        "Equivalent pair count: 4",
        "Affected D1 candidates: 2",
        "Both candidates match frozen D2 train",
        "",
        "RESEARCH LIMITATIONS",
        *governance["limitations"],
        "",
        "Governance: PREPARED, NOT APPROVED",
        "Classifier inference: NOT ALLOWED",
        "External test: NOT APPROVED",
        "Model training: NOT ALLOWED",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPOPULATION COMPARISON")
    print("Original P3: 368 (FR=148, NFR=220)")
    print("Sensitivity: 366 (FR=148, NFR=218)")

    print("\nPROVISIONAL EXCLUSIONS")
    for candidate_id in sorted(exclusion_ids):
        print(candidate_id)

    print("\nINTEGRITY")
    print("Original manifest: VERIFIED")
    print("Script 45 evidence: VERIFIED")
    print("Original baseline: UNCHANGED")
    print("New sensitivity population: PREPARED")

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Governance protocol: PREPARED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 46 completed.")


if __name__ == "__main__":
    main()
