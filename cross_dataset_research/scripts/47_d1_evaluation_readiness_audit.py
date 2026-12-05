
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 47: EXTERNAL EVALUATION READINESS AUDIT

Read-only checks for the original P3 baseline (368)
and proposed sensitivity population (366).

Checks:
- Frozen protocol and source checksums
- Population membership and label consistency
- Two expected provisional exclusions
- Model architecture and label mapping
- Local tokenizer and MAX_LENGTH=96 processing
- Input text completeness and token lengths
- Outstanding governance limitations

NO classifier weight loading, prediction, training,
population modification, or evaluation approval.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re

import pandas as pd
from transformers import AutoTokenizer


ROOT = Path.home() / "THESIS_DATASET_2"
SOURCE_DATASET = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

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

GOVERNANCE46 = (
    CONFIGS / "46_d1_evaluation_governance_v1.json"
)

BASELINE46 = (
    TABLES / "46_d1_p3_baseline_with_review_flags.csv"
)

SENSITIVITY46 = (
    TABLES / "46_d1_p3_sensitivity_366.csv"
)

EXCLUSIONS46 = (
    TABLES / "46_d1_provisional_exclusion_evidence.csv"
)

MODEL_DIR = (
    ROOT / "final_model/model/distilbert_seed42"
)

MODEL_CONFIG = MODEL_DIR / "config.json"

TRAINING_SCRIPT = (
    ROOT / "deep_learning_research/scripts/"
    "05_distilbert_baseline.py"
)

FREEZE_SCRIPT = (
    ROOT / "deep_learning_research/scripts/"
    "18_freeze_final_model.py"
)

VERIFICATION_SCRIPT = (
    ROOT / "final_model/scripts/"
    "00_verify_final_model.py"
)

OUT_ROWS = (
    TABLES / "47_d1_tokenization_readiness.csv"
)

OUT_JSON = (
    REPORTS / "47_d1_evaluation_readiness.json"
)

OUT_TXT = (
    REPORTS / "47_d1_evaluation_readiness.txt"
)

MAX_LENGTH = 96

EXPECTED_EXCLUSIONS = {
    "RQP0080402",
    "RQP0100496",
}

TEXT_COLUMN_CANDIDATES = [
    "requirement_text",
    "candidate_requirement",
    "Requirement Text (Original Requirement)",
]

EXPECTED_LABEL_COUNTS = {
    "baseline": {"FR": 148, "NFR": 220},
    "sensitivity": {"FR": 148, "NFR": 218},
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def resolve_text_column(frame):
    present = [
        column
        for column in TEXT_COLUMN_CANDIDATES
        if column in frame.columns
    ]

    if not present:
        raise ValueError(
            "Could not resolve requirement text column. "
            f"Available: {list(frame.columns)}"
        )

    # Prefer the original requirement field if present.
    if "Requirement Text (Original Requirement)" in present:
        return "Requirement Text (Original Requirement)"

    return present[0]


def normalized_text(value):
    return " ".join(
        str(value).split()
    ).casefold()


def get_label_counts(frame):
    return (
        frame["proposed_binary_label"]
        .value_counts()
        .to_dict()
    )


def validate_population(frame, name, expected):
    require_columns(
        frame,
        ["requirement_id", "proposed_binary_label"],
        name,
    )

    if len(frame) != sum(expected.values()):
        raise ValueError(
            f"{name}: incorrect population size"
        )

    counts = get_label_counts(frame)

    if counts != expected:
        raise ValueError(
            f"{name}: unexpected labels {counts}"
        )

    if frame["requirement_id"].duplicated().any():
        raise ValueError(
            f"{name}: duplicate requirement IDs"
        )

    if frame["requirement_id"].str.strip().eq("").any():
        raise ValueError(
            f"{name}: blank requirement IDs"
        )

    column = resolve_text_column(frame)

    if frame[column].str.strip().eq("").any():
        raise ValueError(
            f"{name}: blank requirement texts"
        )

    return column


def verify_script_settings():
    """
    Inspect frozen source code without executing it.

    MAX_LENGTH = 96 was established previously.
    This is a consistency check, not proof of
    which code ran during historical training.
    """
    scripts = [
        TRAINING_SCRIPT,
        FREEZE_SCRIPT,
        VERIFICATION_SCRIPT,
    ]

    results = {}

    for path in scripts:
        if not path.is_file():
            raise FileNotFoundError(
                f"Historical source missing: {path}"
            )

        source = path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        matches = re.findall(
            r"(?m)^\s*(?:MAX_LENGTH|EXPECTED_MAX_LENGTH)"
            r"\s*=\s*(\d+)\s*(?:#.*)?$",
            source,
        )

        values = [int(value) for value in matches]

        if MAX_LENGTH not in values:
            raise ValueError(
                f"MAX_LENGTH=96 not found in {path}"
            )

        results[str(path.relative_to(ROOT))] = {
            "sha256": sha256(path),
            "declared_sequence_lengths": values,
            "has_expected_96": True,
        }

    return results

def attach_original_requirement_text(frame, source_lookup):
    result = frame.copy()

    if "requirement_text" in result.columns:
        raise ValueError("Text column already exists")

    if result["requirement_id"].duplicated().any():
        raise ValueError("Duplicate requirement IDs")

    missing = (
        set(result["requirement_id"])
        - set(source_lookup.index)
    )

    if missing:
        raise ValueError(
            f"Missing source texts for {len(missing)} IDs"
        )

    result["requirement_text"] = (
        result["requirement_id"].map(
            source_lookup[
                "Requirement Text (Original Requirement)"
            ]
        )
    )

    if result["requirement_text"].isna().any():
        raise ValueError("Missing requirement texts")

    return result


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 47")
    print("D1 EXTERNAL EVALUATION READINESS AUDIT")
    print("=" * 72)

    for path in (OUT_ROWS, OUT_JSON, OUT_TXT):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    protocol = read_json(PROTOCOL32)
    review = read_json(REVIEW45)
    governance = read_json(GOVERNANCE46)

    # ------------------------------------------
    # 1. Frozen protocol checks
    # ------------------------------------------

    if protocol.get("name") != (
        "D1_EXTERNAL_PROTOCOL_V1"
    ):
        raise ValueError("Wrong original protocol")

    if protocol.get(
        "classifier_inference_allowed"
    ) is not False:
        raise ValueError(
            "Original protocol permits inference"
        )

    if protocol.get(
        "external_test_approved"
    ) is not False:
        raise ValueError(
            "Original protocol unexpectedly approved"
        )

    if governance.get("name") != (
        "D1_EVALUATION_GOVERNANCE_V1"
    ):
        raise ValueError("Wrong governance version")

    if governance.get(
        "classifier_inference_allowed"
    ) is not False:
        raise ValueError(
            "Governance unexpectedly permits inference"
        )

    if governance.get(
        "external_test_approved"
    ) is not False:
        raise ValueError(
            "Governance unexpectedly approved"
        )

    if governance.get(
        "historical_checkpoint_identity_verified"
    ) is not False:
        raise ValueError(
            "Unexpected checkpoint identity status"
        )

    if sha256(MANIFEST32) != protocol.get(
        "candidate_manifest_sha256"
    ):
        raise ValueError(
            "Script 32 manifest checksum mismatch"
        )

    if sha256(MANIFEST32) != governance.get(
        "screening_manifest_sha256"
    ):
        raise ValueError(
            "Governance manifest checksum mismatch"
        )

    if sha256(REVIEW45) != governance.get(
        "semantic_review_report_sha256"
    ):
        raise ValueError(
            "Semantic review report checksum mismatch"
        )

    baseline_meta = governance["baseline_population"]
    sensitivity_meta = governance["sensitivity_population"]

    if sha256(BASELINE46) != baseline_meta["csv_sha256"]:
        raise ValueError(
            "Baseline checksum mismatch"
        )

    if sha256(SENSITIVITY46) != sensitivity_meta[
        "csv_sha256"
    ]:
        raise ValueError(
            "Sensitivity checksum mismatch"
        )

    if sha256(EXCLUSIONS46) != governance[
        "exclusions"
    ]["evidence_csv_sha256"]:
        raise ValueError(
            "Exclusion evidence checksum mismatch"
        )

    # ------------------------------------------
    # 2. Population integrity
    # ------------------------------------------

    original = read_csv(MANIFEST32)
    baseline = read_csv(BASELINE46)
    sensitivity = read_csv(SENSITIVITY46)

    # Load the original requirement dataset
    source = read_csv(SOURCE_DATASET)

    require_columns(
        source,
        [
            "Requirement ID",
            "Requirement Text (Original Requirement)",
            "Datasets",
        ],
        "Original dataset",
    )

    # Use D1 requirements only
    source = source.loc[
        source["Datasets"].eq("D1")
    ].copy()

    if source["Requirement ID"].duplicated().any():
        raise ValueError("Duplicate D1 IDs")

    source_lookup = source.set_index("Requirement ID")

    # Attach original text in memory
    original = attach_original_requirement_text(
        original, source_lookup
    )

    baseline = attach_original_requirement_text(
        baseline, source_lookup
    )

    sensitivity = attach_original_requirement_text(
        sensitivity, source_lookup
    )

    original_text_col = validate_population(
        original,
        "Original manifest",
        EXPECTED_LABEL_COUNTS["baseline"],
    )

    baseline_text_col = validate_population(
        baseline,
        "Baseline",
        EXPECTED_LABEL_COUNTS["baseline"],
    )

    sensitivity_text_col = validate_population(
        sensitivity,
        "Sensitivity",
        EXPECTED_LABEL_COUNTS["sensitivity"],
    )

    original_ids = set(original["requirement_id"])
    baseline_ids = set(baseline["requirement_id"])
    sensitivity_ids = set(
        sensitivity["requirement_id"]
    )

    if original_ids != baseline_ids:
        raise ValueError(
            "Baseline membership differs from original"
        )

    if not sensitivity_ids.issubset(original_ids):
        raise ValueError(
            "Sensitivity includes unexpected records"
        )

    missing_from_sensitivity = (
        original_ids - sensitivity_ids
    )

    if missing_from_sensitivity != EXPECTED_EXCLUSIONS:
        raise ValueError(
            "Unexpected sensitivity exclusions: "
            f"{sorted(missing_from_sensitivity)}"
        )

    if set(governance["exclusions"]["candidate_ids"]) != (
        EXPECTED_EXCLUSIONS
    ):
        raise ValueError(
            "Governance exclusion IDs changed"
        )

    original_lookup = original.set_index(
        "requirement_id"
    )

    def compare_source_rows(frame, text_col, name):
        for _, row in frame.iterrows():
            cid = row["requirement_id"]
            reference = original_lookup.loc[cid]

            if row["proposed_binary_label"] != (
                reference["proposed_binary_label"]
            ):
                raise ValueError(
                    f"{name}: changed label for {cid}"
                )

            if row[text_col] != reference[
                original_text_col
            ]:
                raise ValueError(
                    f"{name}: changed text for {cid}"
                )

    compare_source_rows(
        baseline, baseline_text_col, "Baseline"
    )

    compare_source_rows(
        sensitivity,
        sensitivity_text_col,
        "Sensitivity",
    )

    exclusions = original.loc[
        original["requirement_id"].isin(
            EXPECTED_EXCLUSIONS
        )
    ]

    if not exclusions[
        "proposed_binary_label"
    ].eq("NFR").all():
        raise ValueError(
            "Expected two NFR exclusions"
        )

    # ------------------------------------------
    # 3. Frozen checkpoint configuration
    # ------------------------------------------

    if not MODEL_CONFIG.is_file():
        raise FileNotFoundError(
            f"Model config missing: {MODEL_CONFIG}"
        )

    config = read_json(MODEL_CONFIG)

    architecture = config.get(
        "architectures", []
    )

    if "DistilBertForSequenceClassification" not in (
        architecture
    ):
        raise ValueError(
            f"Unexpected classifier: {architecture}"
        )

    if config.get("model_type") != "distilbert":
        raise ValueError(
            "Unexpected model architecture"
        )

    # Hugging Face may derive num_labels from id2label.
    # Validate both the label count and explicit mappings.
    id2label = config.get("id2label", {})
    label2id = config.get("label2id", {})

    if len(id2label) != 2:
        raise ValueError(
            f"Expected two labels in id2label, got: {id2label}"
        )

    if len(label2id) != 2:
        raise ValueError(
            f"Expected two labels in label2id, got: {label2id}"
        )

    if "num_labels" in config:
        if int(config["num_labels"]) != 2:
            raise ValueError(
                "Explicit num_labels is not 2"
            )

    # Model label mapping must follow the frozen
    # D2 research protocol: FR=0, NFR=1.
    label2id = config.get("label2id", {})
    id2label = config.get("id2label", {})

    normalized_label2id = {
        str(k).upper(): int(v)
        for k, v in label2id.items()
    }

    normalized_id2label = {
        str(k): str(v).upper()
        for k, v in id2label.items()
    }

    if normalized_label2id != {
        "FR": 0,
        "NFR": 1,
    }:
        raise ValueError(
            f"Unexpected label2id: {label2id}"
        )

    if normalized_id2label != {
        "0": "FR",
        "1": "NFR",
    }:
        raise ValueError(
            f"Unexpected id2label: {id2label}"
        )

    training_sources = verify_script_settings()

    # ------------------------------------------
    # 4. Tokenization, without model inference
    # ------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        use_fast=True,
    )

    rows = []

    for _, row in baseline.iterrows():
        cid = row["requirement_id"]
        text = row[baseline_text_col]

        # Complete tokenized length before truncation.
        full_tokens = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )["input_ids"]

        # Exact inference-side truncation policy.
        processed = tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

        n_full = len(full_tokens)
        n_kept = len(processed["input_ids"])

        if not 1 <= n_kept <= MAX_LENGTH:
            raise ValueError(
                f"Invalid token length: {cid}"
            )

        rows.append({
            "requirement_id": cid,
            "proposed_binary_label": row[
                "proposed_binary_label"
            ],
            "in_original_p3": True,
            "in_sensitivity": (
                cid in sensitivity_ids
            ),
            "excluded_for_provisional_overlap": (
                cid in EXPECTED_EXCLUSIONS
            ),
            "word_count": len(text.split()),
            "character_count": len(text),
            "full_token_count": n_full,
            "token_count_after_truncation": n_kept,
            "would_truncate_at_96": (
                n_full > MAX_LENGTH
            ),
            "tokens_removed": max(
                0, n_full - n_kept
            ),
            "label_id": (
                0 if row["proposed_binary_label"] == "FR"
                else 1
            ),
            "tokenization_only": True,
        })

    token_df = pd.DataFrame(rows)

    if len(token_df) != 368:
        raise ValueError(
            "Token audit did not cover all baseline rows"
        )

    if int(
        token_df["in_sensitivity"].sum()
    ) != 366:
        raise ValueError(
            "Sensitivity token coverage mismatch"
        )

    if int(
        token_df[
            "excluded_for_provisional_overlap"
        ].sum()
    ) != 2:
        raise ValueError(
            "Exclusion token coverage mismatch"
        )

    # Count text duplicates as a diagnostic.
    # Do not remove any record.
    normalized = baseline[
        baseline_text_col
    ].map(normalized_text)

    duplicate_occurrences = int(
        normalized.duplicated().sum()
    )

    truncated_total = int(
        token_df["would_truncate_at_96"].sum()
    )

    truncated_sensitivity = int(
        token_df.loc[
            token_df["in_sensitivity"],
            "would_truncate_at_96",
        ].sum()
    )

    token_statistics = {
        "baseline": {
            "records": 368,
            "truncated_at_96": truncated_total,
            "max_full_tokens": int(
                token_df["full_token_count"].max()
            ),
            "mean_full_tokens": float(
                token_df["full_token_count"].mean()
            ),
        },
        "sensitivity": {
            "records": 366,
            "truncated_at_96": truncated_sensitivity,
            "max_full_tokens": int(
                token_df.loc[
                    token_df["in_sensitivity"],
                    "full_token_count",
                ].max()
            ),
        },
    }

    model_files = {}

    for path in sorted(MODEL_DIR.iterdir()):
        if path.is_file():
            model_files[path.name] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }

    # ------------------------------------------
    # 5. Record unresolved governance blockers
    # ------------------------------------------

    blockers = [
        "Independent semantic assessment unavailable.",
        "Top-five neighbor retrieval does not establish "
        "complete D1-D2 independence.",
        "Original requirement labels have not received "
        "independent validation.",
        "Historical model-checkpoint training identity "
        "has not been independently verified.",
        "A separate evaluation-authorization decision "
        "has not been recorded.",
    ]

    audit = {
        "script": "47_d1_evaluation_readiness_audit",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_governance": (
            "D1_EVALUATION_GOVERNANCE_V1"
        ),
        "checks": {
            "protocol32_checksum": "PASS",
            "manifest32_checksum": "PASS",
            "review45_checksum": "PASS",
            "governance46_checksums": "PASS",
            "population_membership": "PASS",
            "label_and_text_preservation": "PASS",
            "model_config": "PASS",
            "tokenizer_local_load": "PASS",
            "max_length_96_source_check": "PASS",
            "tokenization_only": "PASS",
        },
        "source_sha256": {
            "original_manifest": sha256(MANIFEST32),
            "governance46": sha256(GOVERNANCE46),
            "baseline46": sha256(BASELINE46),
            "sensitivity46": sha256(SENSITIVITY46),
            "review45": sha256(REVIEW45),
        },
        "model_directory": str(MODEL_DIR),
        "model_architecture": architecture,
        "model_config_sha256": sha256(MODEL_CONFIG),
        "label2id": normalized_label2id,
        "id2label": normalized_id2label,
        "max_length": MAX_LENGTH,
        "tokenizer_name": type(
            tokenizer
        ).__name__,
        "model_artifact_hashes": model_files,
        "training_source_checks": training_sources,
        "tokenization_statistics": token_statistics,
        "normalized_duplicate_text_occurrences": (
            duplicate_occurrences
        ),
        "provisional_excluded_ids": sorted(
            EXPECTED_EXCLUSIONS
        ),
        "unresolved_blockers": blockers,
        "human_semantic_verified": False,
        "historical_checkpoint_identity_verified": False,
        "semantic_independence_verified": False,
        "external_test_approved": False,
        "classifier_inference_allowed": False,
        "classifier_inference_performed": False,
        "classifier_training_performed": False,
        "screening_population_modified": False,
        "status": "TECHNICAL_PREFLIGHT_PASSED_"
                  "EVALUATION_NOT_APPROVED",
    }

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    token_df.to_csv(OUT_ROWS, index=False)

    audit["tokenization_csv_sha256"] = sha256(
        OUT_ROWS
    )

    OUT_JSON.write_text(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 47: EXTERNAL EVALUATION READINESS",
        "=" * 72,
        "",
        "INPUT AND POPULATION INTEGRITY: PASS",
        "Original baseline: 368 (FR=148, NFR=220)",
        "Sensitivity: 366 (FR=148, NFR=218)",
        "Provisional exclusions: 2 NFR",
        "",
        "MODEL PREFLIGHT",
        f"Architecture: {architecture}",
        "Label mapping: FR=0, NFR=1",
        f"Maximum sequence length: {MAX_LENGTH}",
        f"Tokenizer: {type(tokenizer).__name__}",
        "",
        "TOKENIZATION STATISTICS",
        json.dumps(
            token_statistics, indent=2
        ),
        "",
        "Normalized duplicate text occurrences:",
        str(duplicate_occurrences),
        "",
        "UNRESOLVED BLOCKERS",
        *blockers,
        "",
        "External test: NOT APPROVED",
        "Classifier inference: NOT ALLOWED",
        "Model training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPOPULATION INTEGRITY")
    print("Original baseline: 368 (FR=148, NFR=220)")
    print("Sensitivity: 366 (FR=148, NFR=218)")
    print("Exclusions: 2 NFR")
    print("Source checksums: PASS")
    print("Membership and text preservation: PASS")

    print("\nMODEL CONFIGURATION")
    print("Architecture:", architecture)
    print("Label mapping: FR=0, NFR=1")
    print("Tokenizer:", type(tokenizer).__name__)
    print("MAX_LENGTH:", MAX_LENGTH)
    print("Training source settings: PASS")
    print("Model inference performed: NO")

    print("\nTOKENIZATION AUDIT")
    print(
        "Baseline truncations:",
        truncated_total,
        "/ 368",
    )
    print(
        "Sensitivity truncations:",
        truncated_sensitivity,
        "/ 366",
    )
    print(
        "Normalized duplicate text occurrences:",
        duplicate_occurrences,
    )

    print("\nREMAINING LIMITATIONS")
    for number, blocker in enumerate(
        blockers, 1
    ):
        print(f"{number}. {blocker}")

    print("\nGENERATED FILES")
    print(OUT_ROWS)
    print(OUT_JSON)
    print(OUT_TXT)

    print("\nRESEARCH STATUS")
    print("Technical preflight: PASSED")
    print("Human semantic validation: NO")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")
    print("Frozen populations: UNCHANGED")

    print("\nScript 47 completed.")


if __name__ == "__main__":
    main()
