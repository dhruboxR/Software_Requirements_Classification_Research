
#!/usr/bin/env python3
"""
SCRIPT 49: EXPLORATORY EVALUATION AUTHORIZATION

Requires an explicit --authorize-exploratory flag.

Authorizes only:
- Frozen-model exploratory D1 evaluation
- Original 368-row P3 population
- Separately defined 366-row sensitivity population
- Fixed inference settings from Script 48

Does NOT approve:
- Claims of independent external test validity
- Claims of semantic independence
- Model training or checkpoint changes
- Threshold or hyperparameter optimization

No model inference occurs in this script.
"""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"
CONFIGS = BASE / "configs"
TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

P32 = CONFIGS / "32_d1_external_protocol_v1.json"
P46 = CONFIGS / "46_d1_evaluation_governance_v1.json"
P48 = CONFIGS / "48_d1_evaluation_protocol_v1.json"

R45 = REPORTS / "45_d1_residual_semantic_consolidation.json"
R47 = REPORTS / "47_d1_evaluation_readiness.json"

BASELINE = TABLES / "46_d1_p3_baseline_with_review_flags.csv"
SENSITIVITY = TABLES / "46_d1_p3_sensitivity_366.csv"
TOKENS = TABLES / "47_d1_tokenization_readiness.csv"

OUT_JSON = CONFIGS / "49_d1_exploratory_authorization_v1.json"
OUT_TXT = REPORTS / "49_d1_exploratory_authorization_v1.txt"

EXPECTED_EXCLUSIONS = {
    "RQP0080402",
    "RQP0100496",
}


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--authorize-exploratory",
        action="store_true",
        help=(
            "Explicitly authorize the limited exploratory "
            "evaluation defined in Script 48"
        ),
    )

    args = parser.parse_args()

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 49")
    print("D1 EXPLORATORY EVALUATION AUTHORIZATION")
    print("=" * 72)

    if not args.authorize_exploratory:
        print("\nAuthorization: NOT GRANTED")
        print("No files were created.")
        print(
            "Use --authorize-exploratory to explicitly "
            "accept the documented limitations."
        )
        return

    for output in (OUT_JSON, OUT_TXT):
        if output.exists():
            raise FileExistsError(
                f"Authorization already exists: {output}"
            )

    p32 = read_json(P32)
    p46 = read_json(P46)
    p48 = read_json(P48)
    r45 = read_json(R45)
    r47 = read_json(R47)

    verify(
        p32.get("name") == "D1_EXTERNAL_PROTOCOL_V1",
        "Unexpected parent protocol",
    )

    verify(
        p46.get("name") == "D1_EVALUATION_GOVERNANCE_V1",
        "Unexpected governance version",
    )

    verify(
        p48.get("name") == "D1_EXTERNAL_EVALUATION_PLAN_V1",
        "Unexpected frozen evaluation plan",
    )

    verify(
        p48.get("evaluation_status") == "NOT_AUTHORIZED",
        "Frozen evaluation plan has changed",
    )

    verify(
        p48.get("technical_preflight") == "PASSED",
        "Technical preflight not passed",
    )

    verify(
        r47.get("status") ==
        "TECHNICAL_PREFLIGHT_PASSED_EVALUATION_NOT_APPROVED",
        "Script 47 readiness status mismatch",
    )

    # Earlier protocols must remain unchanged.
    for name, data in [
        ("Script 32", p32),
        ("Script 46", p46),
        ("Script 48", p48),
    ]:
        verify(
            data.get("classifier_inference_allowed") is False,
            f"{name} inference policy changed",
        )

        verify(
            data.get("external_test_approved") is False,
            f"{name} approval policy changed",
        )

    verify(
        r47.get("classifier_inference_performed") is False,
        "Inference was already reported as performed",
    )

    verify(
        p48.get("classifier_inference_performed") is False,
        "Frozen plan already reports inference",
    )

    verify(
        p48["parent_artifact_sha256"]["protocol32"] ==
        digest(P32),
        "Script 32 hash mismatch",
    )

    verify(
        p48["parent_artifact_sha256"]["governance46"] ==
        digest(P46),
        "Script 46 hash mismatch",
    )

    verify(
        p48["parent_artifact_sha256"]["review45"] ==
        digest(R45),
        "Script 45 hash mismatch",
    )

    verify(
        p48["parent_artifact_sha256"]["readiness47"] ==
        digest(R47),
        "Script 47 hash mismatch",
    )

    verify(
        p48["parent_artifact_sha256"]["tokenization47"] ==
        digest(TOKENS),
        "Tokenization audit hash mismatch",
    )

    verify(
        p48["populations"]["baseline"]["sha256"] ==
        digest(BASELINE),
        "Baseline checksum mismatch",
    )

    verify(
        p48["populations"]["sensitivity"]["sha256"] ==
        digest(SENSITIVITY),
        "Sensitivity checksum mismatch",
    )

    baseline = read_csv(BASELINE)
    sensitivity = read_csv(SENSITIVITY)
    tokens = read_csv(TOKENS)

    verify(len(baseline) == 368, "Baseline size changed")
    verify(len(sensitivity) == 366, "Sensitivity size changed")
    verify(len(tokens) == 368, "Token audit coverage changed")

    verify(
        baseline["requirement_id"].is_unique,
        "Duplicate baseline IDs",
    )

    verify(
        sensitivity["requirement_id"].is_unique,
        "Duplicate sensitivity IDs",
    )

    verify(
        tokens["requirement_id"].is_unique,
        "Duplicate token audit IDs",
    )

    baseline_ids = set(baseline["requirement_id"])
    sensitivity_ids = set(sensitivity["requirement_id"])

    verify(
        baseline_ids == set(tokens["requirement_id"]),
        "Token audit membership mismatch",
    )

    verify(
        baseline_ids - sensitivity_ids == EXPECTED_EXCLUSIONS,
        "Unexpected sensitivity exclusions",
    )

    verify(
        sensitivity_ids.issubset(baseline_ids),
        "Unexpected sensitivity membership",
    )

    verify(
        baseline["proposed_binary_label"]
        .value_counts().to_dict()
        == {"FR": 148, "NFR": 220},
        "Baseline labels changed",
    )

    verify(
        sensitivity["proposed_binary_label"]
        .value_counts().to_dict()
        == {"FR": 148, "NFR": 218},
        "Sensitivity labels changed",
    )

    verify(
        not tokens["would_truncate_at_96"]
        .str.lower().eq("true").any(),
        "Unexpected truncation at 96 tokens",
    )

    verify(
        p48["provisional_exclusions"] ==
        sorted(EXPECTED_EXCLUSIONS),
        "Frozen provisional exclusion list changed",
    )

    verify(
        r45.get("provisional_equivalent_pairs") == 4,
        "Semantic equivalence evidence mismatch",
    )

    verify(
        r45.get("distinct_d1_with_detected_equivalents") == 2,
        "Equivalent candidate evidence mismatch",
    )

    settings = p48["planned_inference"]

    verify(
        settings["max_length"] == 96,
        "Maximum length changed",
    )

    verify(
        settings["batch_size"] == 16,
        "Batch size changed",
    )

    verify(
        settings["class_decision_rule"] == "argmax_logits",
        "Class decision rule changed",
    )

    verify(
        settings["threshold_optimization"] is False,
        "Threshold optimization unexpectedly allowed",
    )

    verify(
        settings["model_updates_allowed"] is False,
        "Model updates unexpectedly allowed",
    )

    verify(
        p48["frozen_model"]["label2id"] ==
        {"FR": 0, "NFR": 1},
        "Frozen label mapping changed",
    )

    model_dir = Path(p48["frozen_model"]["path"])
    expected_hashes = p48["frozen_model"][
        "model_artifact_hashes"
    ]

    actual_files = {
        path.name
        for path in model_dir.iterdir()
        if path.is_file()
    }

    verify(
        actual_files == set(expected_hashes),
        "Frozen model artifact inventory changed",
    )

    for filename, expected in expected_hashes.items():
        verify(
            digest(model_dir / filename) == expected,
            f"Model artifact changed: {filename}",
        )

    limitations = list(
        dict.fromkeys(
            p48["unresolved_limitations"] + [
                "This is exploratory evaluation only.",
                "D1 labels are not independently verified.",
                "D1-D2 semantic independence is unproven.",
                "Top-five retrieval may miss equivalents.",
                "Historical checkpoint training identity "
                "is not independently established.",
                "The 366-record population is a "
                "sensitivity analysis, not a clean test.",
            ]
        )
    )

    authorization = {
        "name": "D1_EXPLORATORY_AUTHORIZATION_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "authorization_method": (
            "EXPLICIT_CLI_FLAG_AUTHORIZE_EXPLORATORY"
        ),
        "parent_plan_sha256": digest(P48),
        "parent_readiness_sha256": digest(R47),
        "scope": "EXPLORATORY_ONLY",
        "allowed_population_names": [
            "P3_ORIGINAL_368",
            "P3_SENSITIVITY_366",
        ],
        "baseline_sha256": digest(BASELINE),
        "sensitivity_sha256": digest(SENSITIVITY),
        "tokenization_audit_sha256": digest(TOKENS),
        "model_artifact_hashes": expected_hashes,
        "inference_settings": settings,
        "metrics": p48["planned_metrics"],
        "classifier_inference_allowed": True,
        "exploratory_evaluation_authorized": True,
        "external_test_approved": False,
        "independent_validation_completed": False,
        "semantic_independence_verified": False,
        "model_training_allowed": False,
        "threshold_tuning_allowed": False,
        "dataset_membership_changes_allowed": False,
        "classifier_inference_performed": False,
        "research_limitations": limitations,
    }

    CONFIGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    OUT_JSON.write_text(
        json.dumps(
            authorization,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 49: EXPLORATORY AUTHORIZATION",
        "=" * 72,
        "",
        "EXPLICIT AUTHORIZATION: RECORDED",
        "SCOPE: EXPLORATORY ONLY",
        "",
        "Original P3: 368 records",
        "Sensitivity P3: 366 records",
        "Frozen model: VERIFIED",
        "MAX_LENGTH: 96",
        "Batch size: 16",
        "Decision rule: argmax logits",
        "",
        "REMAINING LIMITATIONS",
        *limitations,
        "",
        "Exploratory inference allowed: YES",
        "Independent external test approved: NO",
        "Training allowed: NO",
        "Inference performed by Script 49: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nAUTHORIZATION RESULT")
    print("Explicit exploratory authorization: RECORDED")
    print("Frozen model checksums: PASS")
    print("Population membership and checksums: PASS")
    print("Proposed inference settings: VERIFIED")

    print("\nAUTHORIZED SCOPE")
    print("Original P3: 368")
    print("Sensitivity P3: 366")
    print("Evaluation type: EXPLORATORY ONLY")

    print("\nOUTPUTS")
    print(OUT_JSON)
    print(OUT_TXT)

    print("\nRESEARCH STATUS")
    print("Exploratory inference: AUTHORIZED")
    print("Independent external test: NOT APPROVED")
    print("Classifier inference performed: NO")
    print("Model training: NO")
    print("\nScript 49 completed.")


if __name__ == "__main__":
    main()
