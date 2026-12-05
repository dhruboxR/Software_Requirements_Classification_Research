
#!/usr/bin/env python3
"""
SCRIPT 48: EVALUATION PROTOCOL FREEZE

Records a reproducible, proposed evaluation plan.

Verifies previous research artifacts and preserves
all population and model files.

IMPORTANT:
- This script does not authorize inference.
- It does not load classifier weights.
- It does not produce predictions.
- It does not train or modify the model.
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

P32 = CONFIGS / "32_d1_external_protocol_v1.json"
P46 = CONFIGS / "46_d1_evaluation_governance_v1.json"
R45 = REPORTS / "45_d1_residual_semantic_consolidation.json"
R47 = REPORTS / "47_d1_evaluation_readiness.json"

BASELINE = TABLES / "46_d1_p3_baseline_with_review_flags.csv"
SENSITIVITY = TABLES / "46_d1_p3_sensitivity_366.csv"
TOKENS = TABLES / "47_d1_tokenization_readiness.csv"

MODEL = ROOT / "final_model/model/distilbert_seed42"
MODEL_CONFIG = MODEL / "config.json"

OUT_JSON = CONFIGS / "48_d1_evaluation_protocol_v1.json"
OUT_TXT = REPORTS / "48_d1_evaluation_protocol_v1.txt"


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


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


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 48")
    print("D1 EVALUATION PROTOCOL FREEZE")
    print("=" * 72)

    for path in (OUT_JSON, OUT_TXT):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    p32 = load_json(P32)
    p46 = load_json(P46)
    r45 = load_json(R45)
    r47 = load_json(R47)
    config = load_json(MODEL_CONFIG)

    # Original governance must remain restrictive.
    check(
        p32.get("external_test_approved") is False,
        "Original external test approval changed",
    )

    check(
        p32.get("classifier_inference_allowed") is False,
        "Original inference permission changed",
    )

    check(
        p46.get("classifier_inference_allowed") is False,
        "Script 46 inference permission changed",
    )

    check(
        p46.get("external_test_approved") is False,
        "Script 46 external test approval changed",
    )

    check(
        r47.get("classifier_inference_allowed") is False,
        "Script 47 inference permission changed",
    )

    check(
        r47.get("classifier_inference_performed") is False,
        "Script 47 unexpectedly reports inference",
    )

    check(
        r47.get("external_test_approved") is False,
        "Script 47 unexpectedly reports approval",
    )

    check(
        r47.get("status") ==
        "TECHNICAL_PREFLIGHT_PASSED_EVALUATION_NOT_APPROVED",
        "Script 47 technical readiness status unexpected",
    )

    # Verify all named preflight checks.
    audit_checks = r47.get("checks", {})

    check(
        bool(audit_checks)
        and all(
            value == "PASS"
            for value in audit_checks.values()
        ),
        "Script 47 preflight contains failed checks",
    )

    check(
        r47.get("max_length") == 96,
        "Expected frozen maximum length of 96",
    )

    check(
        r47.get("label2id") == {
            "FR": 0,
            "NFR": 1,
        },
        "Frozen label mapping mismatch",
    )

    check(
        sha256(MODEL_CONFIG) ==
        r47["model_config_sha256"],
        "Frozen model config checksum mismatch",
    )

    check(
        "DistilBertForSequenceClassification"
        in config.get("architectures", []),
        "Unexpected model architecture",
    )

    # Verify population checksums.
    check(
        sha256(BASELINE) ==
        p46["baseline_population"]["csv_sha256"],
        "Baseline checksum mismatch",
    )

    check(
        sha256(SENSITIVITY) ==
        p46["sensitivity_population"]["csv_sha256"],
        "Sensitivity checksum mismatch",
    )

    check(
        sha256(TOKENS) ==
        r47["tokenization_csv_sha256"],
        "Token audit checksum mismatch",
    )

    check(
        sha256(R45) ==
        p46["semantic_review_report_sha256"],
        "Semantic evidence checksum mismatch",
    )

    original = load_csv(BASELINE)
    sensitivity = load_csv(SENSITIVITY)
    tokens = load_csv(TOKENS)

    check(
        len(original) == 368,
        "Original population count mismatch",
    )

    check(
        len(sensitivity) == 366,
        "Sensitivity population count mismatch",
    )

    check(
        len(tokens) == 368,
        "Token audit coverage mismatch",
    )

    check(
        original["proposed_binary_label"]
        .value_counts().to_dict()
        == {"FR": 148, "NFR": 220},
        "Original class distribution mismatch",
    )

    check(
        sensitivity["proposed_binary_label"]
        .value_counts().to_dict()
        == {"FR": 148, "NFR": 218},
        "Sensitivity class distribution mismatch",
    )

    excluded = (
        set(original["requirement_id"])
        - set(sensitivity["requirement_id"])
    )

    check(
        excluded == {
            "RQP0080402",
            "RQP0100496",
        },
        "Sensitivity exclusion identities mismatch",
    )

    check(
        int(
            tokens["would_truncate_at_96"]
            .str.lower().eq("true").sum()
        ) == 0,
        "Unexpected input truncation",
    )

    check(
        r45.get("provisional_equivalent_pairs") == 4,
        "Semantic equivalence count mismatch",
    )

    check(
        r45.get(
            "distinct_d1_with_detected_equivalents"
        ) == 2,
        "Affected D1 candidate count mismatch",
    )

    # Freeze hashes of the local model directory.
    model_hashes = {}

    for path in sorted(MODEL.iterdir()):
        if path.is_file():
            model_hashes[path.name] = sha256(path)

    check(
        bool(model_hashes),
        "No frozen model artifacts found",
    )

    # The evaluation protocol is a planned procedure.
    # It does not supersede earlier governance decisions.

    protocol = {
        "name": "D1_EXTERNAL_EVALUATION_PLAN_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "parent_protocol": "D1_EXTERNAL_PROTOCOL_V1",

        "technical_preflight": "PASSED",

        "evaluation_status": "NOT_AUTHORIZED",

        "evaluation_design": {
            "type": "EXPLORATORY_CROSS_SOURCE",
            "primary_population": "P3_ORIGINAL_368",
            "sensitivity_population": "P3_SENSITIVITY_366",
            "paired_comparison": True,
            "population_selection": (
                "Fixed before classifier predictions"
            ),
        },

        "populations": {
            "baseline": {
                "records": 368,
                "FR": 148,
                "NFR": 220,
                "sha256": sha256(BASELINE),
            },
            "sensitivity": {
                "records": 366,
                "FR": 148,
                "NFR": 218,
                "sha256": sha256(SENSITIVITY),
            },
        },

        "provisional_exclusions": sorted(excluded),

        "frozen_model": {
            "path": str(MODEL),
            "architecture": (
                "DistilBertForSequenceClassification"
            ),
            "label2id": {
                "FR": 0,
                "NFR": 1,
            },
            "model_artifact_hashes": model_hashes,
        },

        "planned_inference": {
            "max_length": 96,
            "truncation": True,
            "padding": "dynamic",
            "batch_size": 16,
            "mode": "evaluation",
            "gradient_calculation": False,
            "class_decision_rule": "argmax_logits",
            "threshold_optimization": False,
            "checkpoint_selection": "FROZEN_EXISTING",
            "model_updates_allowed": False,
        },

        "planned_metrics": [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "per_class_precision",
            "per_class_recall",
            "per_class_f1",
            "confusion_matrix",
            "paired_error_analysis",
        ],

        "semantic_review": {
            "reviewed_d1_candidates": 60,
            "reviewed_pairs": 300,
            "provisional_equivalent_pairs": 4,
            "affected_d1_candidates": 2,
            "independent_human_reviewed": False,
            "full_d2_independence_established": False,
        },

        "unresolved_limitations": r47[
            "unresolved_blockers"
        ],

        "human_semantic_validation_completed": False,
        "historical_checkpoint_identity_verified": False,
        "true_contamination_rate_established": False,
        "external_test_approved": False,
        "classifier_inference_allowed": False,
        "classifier_training_allowed": False,
        "classifier_inference_performed": False,
        "frozen_populations_modified": False,

        "parent_artifact_sha256": {
            "protocol32": sha256(P32),
            "governance46": sha256(P46),
            "review45": sha256(R45),
            "readiness47": sha256(R47),
            "tokenization47": sha256(TOKENS),
        },

        "next_required_decision": (
            "Document and authorize an explicitly "
            "exploratory evaluation with limitations, "
            "or complete further independent validation."
        ),
    }

    CONFIGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    OUT_JSON.write_text(
        json.dumps(
            protocol,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    text = [
        "SCRIPT 48: EVALUATION PROTOCOL FREEZE",
        "=" * 72,
        "",
        "TECHNICAL PREFLIGHT: PASSED",
        "",
        "PRIMARY POPULATION",
        "P3_ORIGINAL_368",
        "FR=148 NFR=220",
        "",
        "SENSITIVITY POPULATION",
        "P3_SENSITIVITY_366",
        "FR=148 NFR=218",
        "",
        "MODEL",
        "DistilBERT, frozen checkpoint",
        "FR=0 NFR=1",
        "MAX_LENGTH=96",
        "Dynamic padding",
        "Batch size=16",
        "Argmax logits",
        "No threshold optimization",
        "",
        "SEMANTIC REVIEW",
        "300 reviewed pairs",
        "60 D1 candidates",
        "4 provisional equivalent pairs",
        "2 affected D1 candidates",
        "",
        "REMAINING LIMITATIONS",
        *protocol["unresolved_limitations"],
        "",
        "Evaluation authorization: NOT GRANTED",
        "External test approval: NO",
        "Classifier inference: NOT ALLOWED",
        "Model training: NOT ALLOWED",
        "",
        "Script 48 completed.",
    ]

    OUT_TXT.write_text(
        "\n".join(text) + "\n",
        encoding="utf-8",
    )

    print("\nTECHNICAL VERIFICATION")
    print("Script 47 preflight: PASS")
    print("Frozen population hashes: PASS")
    print("Model configuration: PASS")
    print("Tokenization at MAX_LENGTH=96: PASS")
    print("Semantic review consistency: PASS")

    print("\nPROPOSED EVALUATION")
    print("Primary population: 368")
    print("Sensitivity population: 366")
    print("Provisional exclusions: 2")
    print("Model: Frozen DistilBERT")
    print("FR=0, NFR=1")
    print("Batch size: 16")
    print("MAX_LENGTH: 96")

    print("\nOUTPUTS")
    print(OUT_JSON)
    print(OUT_TXT)

    print("\nRESEARCH STATUS")
    print("Evaluation plan: FROZEN")
    print("Technical readiness: PASSED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 48 completed.")


if __name__ == "__main__":
    main()
