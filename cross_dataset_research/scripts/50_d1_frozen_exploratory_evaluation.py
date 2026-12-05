
#!/usr/bin/env python3
"""
SCRIPT 50: FROZEN DISTILBERT EXPLORATORY D1 EVALUATION

Authorized scope:
- P3 original: 368 D1 requirements
- P3 sensitivity: 366 D1 requirements
- One inference pass over 368 records
- Sensitivity metrics from the same predictions

Reproducibility:
- Validate authorization and frozen protocols
- Validate model artifact hashes
- Retrieve original D1 requirement texts
- Preserve frozen label mapping and MAX_LENGTH=96
- No training, threshold tuning or model updates
- No overwriting existing research outputs

Scientific status:
EXPLORATORY CROSS-SOURCE EVALUATION ONLY.
NOT an independently validated external test.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

CONFIGS = BASE / "configs"
TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

P32 = CONFIGS / "32_d1_external_protocol_v1.json"
P46 = CONFIGS / "46_d1_evaluation_governance_v1.json"
P48 = CONFIGS / "48_d1_evaluation_protocol_v1.json"
P49 = CONFIGS / "49_d1_exploratory_authorization_v1.json"

R47 = REPORTS / "47_d1_evaluation_readiness.json"

BASELINE = (
    TABLES / "46_d1_p3_baseline_with_review_flags.csv"
)

SENSITIVITY = (
    TABLES / "46_d1_p3_sensitivity_366.csv"
)

TOKEN_AUDIT = (
    TABLES / "47_d1_tokenization_readiness.csv"
)

SOURCE = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - After the Preprocessing.csv"
)

MODEL_DIR = (
    ROOT / "final_model/model/distilbert_seed42"
)

OUT_PREDICTIONS = (
    TABLES / "50_d1_p3_368_predictions.csv"
)

OUT_SENSITIVITY = (
    TABLES / "50_d1_p3_366_sensitivity_predictions.csv"
)

OUT_METRICS = (
    TABLES / "50_d1_population_metrics.csv"
)

OUT_CLASS = (
    TABLES / "50_d1_per_class_metrics.csv"
)

OUT_CONFUSION = (
    TABLES / "50_d1_confusion_matrices.csv"
)

OUT_REMOVED = (
    TABLES / "50_d1_provisional_exclusion_predictions.csv"
)

OUT_JSON = (
    REPORTS / "50_d1_frozen_exploratory_evaluation.json"
)

OUT_TXT = (
    REPORTS / "50_d1_frozen_exploratory_evaluation.txt"
)

LABELS = ["FR", "NFR"]
LABEL_TO_ID = {"FR": 0, "NFR": 1}
ID_TO_LABEL = {0: "FR", 1: "NFR"}

MAX_LENGTH = 96
BATCH_SIZE = 16

EXCLUDED_IDS = {
    "RQP0080402",
    "RQP0100496",
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_labels(frame, expected):
    counts = (
        frame["proposed_binary_label"]
        .value_counts()
        .to_dict()
    )

    require(
        counts == expected,
        f"Unexpected class distribution: {counts}",
    )


def validate_boolean_column(frame, column, expected_ids):
    require(
        column in frame.columns,
        f"Missing column: {column}",
    )

    flagged = set(
        frame.loc[
            frame[column].str.lower().eq("true"),
            "requirement_id",
        ]
    )

    require(
        flagged == expected_ids,
        f"Unexpected flags in {column}: {flagged}",
    )


def verify_protocols():
    p32 = load_json(P32)
    p46 = load_json(P46)
    p48 = load_json(P48)
    p49 = load_json(P49)
    r47 = load_json(R47)

    require(
        p32.get("name") == "D1_EXTERNAL_PROTOCOL_V1",
        "Unexpected Script 32 protocol",
    )

    require(
        p46.get("name") == "D1_EVALUATION_GOVERNANCE_V1",
        "Unexpected Script 46 governance",
    )

    require(
        p48.get("name") == "D1_EXTERNAL_EVALUATION_PLAN_V1",
        "Unexpected Script 48 evaluation plan",
    )

    require(
        p49.get("name") == "D1_EXPLORATORY_AUTHORIZATION_V1",
        "Unexpected Script 49 authorization",
    )

    require(
        p49.get("scope") == "EXPLORATORY_ONLY",
        "Invalid authorization scope",
    )

    require(
        p49.get("authorization_method") ==
        "EXPLICIT_CLI_FLAG_AUTHORIZE_EXPLORATORY",
        "Explicit authorization not recorded",
    )

    require(
        p49.get("exploratory_evaluation_authorized")
        is True,
        "Exploratory evaluation not authorized",
    )

    require(
        p49.get("classifier_inference_allowed") is True,
        "Classifier inference not authorized",
    )

    require(
        p49.get("external_test_approved") is False,
        "Unexpected external test approval",
    )

    require(
        p49.get("model_training_allowed") is False,
        "Training permission mismatch",
    )

    require(
        p49.get("threshold_tuning_allowed") is False,
        "Threshold tuning permission mismatch",
    )

    require(
        p49.get("dataset_membership_changes_allowed")
        is False,
        "Population mutation permission mismatch",
    )

    for name, data in [
        ("Script 32", p32),
        ("Script 46", p46),
        ("Script 48", p48),
    ]:
        require(
            data.get("classifier_inference_allowed")
            is False,
            f"{name} original governance changed",
        )

        require(
            data.get("external_test_approved") is False,
            f"{name} external test status changed",
        )

    require(
        p48.get("evaluation_status") ==
        "NOT_AUTHORIZED",
        "Frozen original plan was modified",
    )

    require(
        r47.get("status") ==
        "TECHNICAL_PREFLIGHT_PASSED_EVALUATION_NOT_APPROVED",
        "Readiness preflight status mismatch",
    )

    require(
        r47.get("classifier_inference_performed") is False,
        "Readiness record unexpectedly reports inference",
    )

    require(
        sha256(P48) == p49["parent_plan_sha256"],
        "Authorization parent plan checksum mismatch",
    )

    require(
        sha256(R47) == p49["parent_readiness_sha256"],
        "Readiness checksum mismatch",
    )

    require(
        sha256(BASELINE) == p49["baseline_sha256"],
        "Frozen baseline checksum mismatch",
    )

    require(
        sha256(SENSITIVITY) == p49["sensitivity_sha256"],
        "Frozen sensitivity checksum mismatch",
    )

    require(
        sha256(TOKEN_AUDIT) ==
        p49["tokenization_audit_sha256"],
        "Frozen tokenization audit checksum mismatch",
    )

    require(
        sha256(BASELINE) ==
        p48["populations"]["baseline"]["sha256"],
        "Script 48 baseline checksum mismatch",
    )

    require(
        sha256(SENSITIVITY) ==
        p48["populations"]["sensitivity"]["sha256"],
        "Script 48 sensitivity checksum mismatch",
    )

    require(
        set(p49["allowed_population_names"]) ==
        {"P3_ORIGINAL_368", "P3_SENSITIVITY_366"},
        "Unexpected authorized populations",
    )

    require(
        p49["inference_settings"] ==
        p48["planned_inference"],
        "Authorization inference settings changed",
    )

    settings = p49["inference_settings"]

    require(
        settings.get("max_length") == MAX_LENGTH,
        "Frozen max length mismatch",
    )

    require(
        settings.get("batch_size") == BATCH_SIZE,
        "Frozen batch size mismatch",
    )

    require(
        settings.get("class_decision_rule") ==
        "argmax_logits",
        "Prediction rule mismatch",
    )

    require(
        settings.get("padding") == "dynamic",
        "Dynamic padding setting mismatch",
    )

    require(
        settings.get("truncation") is True,
        "Truncation setting mismatch",
    )

    require(
        settings.get("gradient_calculation") is False,
        "Gradient policy mismatch",
    )

    require(
        settings.get("threshold_optimization") is False,
        "Threshold optimization not allowed",
    )

    require(
        settings.get("model_updates_allowed") is False,
        "Model update policy mismatch",
    )

    require(
        p48["frozen_model"]["label2id"] == LABEL_TO_ID,
        "Frozen label mapping mismatch",
    )

    require(
        Path(p48["frozen_model"]["path"]).resolve()
        == MODEL_DIR.resolve(),
        "Frozen model path mismatch",
    )

    require(
        p49["model_artifact_hashes"] ==
        p48["frozen_model"]["model_artifact_hashes"],
        "Frozen model inventories disagree",
    )

    require(
        p49["metrics"] == p48["planned_metrics"],
        "Planned metrics changed",
    )

    required_metrics = {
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
    }

    require(
        set(p49["metrics"]) == required_metrics,
        "Unexpected metric specification",
    )

    return p48, p49, r47


def verify_model_artifacts(p49, r47):
    require(
        MODEL_DIR.is_dir(),
        "Frozen model directory missing",
    )

    expected = p49["model_artifact_hashes"]

    actual_files = {
        path.name
        for path in MODEL_DIR.iterdir()
        if path.is_file()
    }

    require(
        actual_files == set(expected),
        "Model artifact inventory changed",
    )

    for filename, expected_hash in expected.items():
        actual_hash = sha256(MODEL_DIR / filename)

        require(
            actual_hash == expected_hash,
            f"Frozen model artifact changed: {filename}",
        )

    config = load_json(MODEL_DIR / "config.json")

    require(
        "DistilBertForSequenceClassification"
        in config.get("architectures", []),
        "Unexpected model architecture",
    )

    require(
        config.get("model_type") == "distilbert",
        "Unexpected model type",
    )

    require(
        {
            str(k).upper(): int(v)
            for k, v in config.get("label2id", {}).items()
        } == LABEL_TO_ID,
        "Model label2id mismatch",
    )

    require(
        {
            str(k): str(v).upper()
            for k, v in config.get("id2label", {}).items()
        } == {"0": "FR", "1": "NFR"},
        "Model id2label mismatch",
    )

    require(
        sha256(MODEL_DIR / "config.json") ==
        r47["model_config_sha256"],
        "Model config changed after readiness audit",
    )


def prepare_data():
    baseline = load_csv(BASELINE)
    sensitivity = load_csv(SENSITIVITY)
    token_audit = load_csv(TOKEN_AUDIT)

    require(len(baseline) == 368, "Baseline must have 368 rows")
    require(
        len(sensitivity) == 366,
        "Sensitivity must have 366 rows",
    )
    require(
        len(token_audit) == 368,
        "Token audit must have 368 rows",
    )

    for name, frame in [
        ("baseline", baseline),
        ("sensitivity", sensitivity),
        ("token audit", token_audit),
    ]:
        require(
            "requirement_id" in frame.columns,
            f"Missing requirement_id in {name}",
        )
        require(
            frame["requirement_id"].is_unique,
            f"Duplicate requirement IDs in {name}",
        )

    validate_labels(
        baseline, {"FR": 148, "NFR": 220}
    )
    validate_labels(
        sensitivity, {"FR": 148, "NFR": 218}
    )

    original_ids = set(baseline["requirement_id"])
    sensitivity_ids = set(sensitivity["requirement_id"])

    require(
        original_ids == set(token_audit["requirement_id"]),
        "Token audit candidate membership mismatch",
    )

    require(
        original_ids - sensitivity_ids == EXCLUDED_IDS,
        "Unexpected sensitivity exclusion IDs",
    )

    require(
        sensitivity_ids.issubset(original_ids),
        "Sensitivity includes records outside baseline",
    )

    validate_boolean_column(
        baseline,
        "sensitivity_exclusion",
        EXCLUDED_IDS,
    )

    require(
        token_audit["would_truncate_at_96"]
        .str.lower().eq("true").sum() == 0,
        "Script 47 found unexpectedly truncated inputs",
    )

    source = load_csv(SOURCE)

    required_source_columns = {
        "Requirement ID",
        "Requirement Text (Original Requirement)",
        "Datasets",
    }

    require(
        required_source_columns.issubset(source.columns),
        "Original dataset schema mismatch",
    )

    source = source.loc[
        source["Datasets"].eq("D1")
    ].copy()

    require(
        len(source) == 979,
        "Expected 979 original D1 records",
    )

    require(
        source["Requirement ID"].is_unique,
        "Duplicate D1 source IDs",
    )

    source_lookup = source.set_index("Requirement ID")

    require(
        original_ids.issubset(set(source_lookup.index)),
        "Some baseline records are absent from D1 source",
    )

    baseline = baseline.copy()

    baseline["requirement_text"] = (
        baseline["requirement_id"].map(
            source_lookup[
                "Requirement Text (Original Requirement)"
            ]
        )
    )

    require(
        baseline["requirement_text"].notna().all(),
        "Missing original D1 requirement text",
    )

    require(
        baseline["requirement_text"]
        .str.strip().ne("").all(),
        "Blank D1 requirement text",
    )

    original_labels = (
        baseline.set_index("requirement_id")[
            "proposed_binary_label"
        ]
    )

    sensitivity_labels = (
        sensitivity.set_index("requirement_id")[
            "proposed_binary_label"
        ]
    )

    require(
        original_labels.loc[
            sensitivity_labels.index
        ].equals(sensitivity_labels),
        "Sensitivity labels differ from baseline",
    )

    baseline["true_label_id"] = (
        baseline["proposed_binary_label"]
        .map(LABEL_TO_ID)
        .astype(int)
    )

    baseline["in_sensitivity"] = (
        baseline["requirement_id"].isin(
            sensitivity_ids
        )
    )

    require(
        int(baseline["in_sensitivity"].sum()) == 366,
        "Sensitivity membership mapping failed",
    )

    audit_lookup = token_audit.set_index(
        "requirement_id"
    )

    for row in baseline.itertuples(index=False):
        record = audit_lookup.loc[row.requirement_id]

        require(
            int(record["character_count"]) ==
            len(row.requirement_text),
            f"Source character count changed: "
            f"{row.requirement_id}",
        )

        require(
            int(record["word_count"]) ==
            len(row.requirement_text.split()),
            f"Source word count changed: "
            f"{row.requirement_id}",
        )

        require(
            int(record["label_id"]) ==
            int(row.true_label_id),
            f"Label mismatch in token audit: "
            f"{row.requirement_id}",
        )

    return baseline, sensitivity, token_audit


def build_metrics(frame, population_name):
    y_true = frame["true_label_id"].to_numpy(
        dtype=np.int64
    )
    y_pred = frame["predicted_label_id"].to_numpy(
        dtype=np.int64
    )

    require(
        len(y_true) == len(y_pred) and len(y_true) > 0,
        "Metrics received invalid predictions",
    )

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )
    )

    _, _, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[0, 1],
            average="weighted",
            zero_division=0,
        )
    )

    per_p, per_r, per_f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[0, 1],
            average=None,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    metrics = {
        "population": population_name,
        "records": int(len(frame)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
        "errors": int(
            (y_true != y_pred).sum()
        ),
    }

    per_class = []

    for index, name in enumerate(LABELS):
        per_class.append({
            "population": population_name,
            "class": name,
            "support": int(support[index]),
            "precision": float(per_p[index]),
            "recall": float(per_r[index]),
            "f1": float(per_f1[index]),
        })

    confusion_rows = []

    for true_id in (0, 1):
        for predicted_id in (0, 1):
            confusion_rows.append({
                "population": population_name,
                "true_class": ID_TO_LABEL[true_id],
                "predicted_class": ID_TO_LABEL[
                    predicted_id
                ],
                "count": int(
                    matrix[true_id, predicted_id]
                ),
            })

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABELS,
        digits=4,
        zero_division=0,
    )

    return metrics, per_class, confusion_rows, report


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 50")
    print("FROZEN DISTILBERT EXPLORATORY D1 EVALUATION")
    print("=" * 72)

    outputs = [
        OUT_PREDICTIONS,
        OUT_SENSITIVITY,
        OUT_METRICS,
        OUT_CLASS,
        OUT_CONFUSION,
        OUT_REMOVED,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    # ------------------------------------------------
    # 1. Authorization and integrity
    # ------------------------------------------------

    p48, p49, r47 = verify_protocols()
    verify_model_artifacts(p49, r47)

    baseline, sensitivity, token_audit = (
        prepare_data()
    )

    print("\nAUTHORIZATION")
    print("Explicit exploratory authorization: PASS")
    print("Frozen protocol integrity: PASS")
    print("Model artifact hashes: PASS")
    print("Population integrity: PASS")
    print("Original D1 text lookup: PASS")

    # ------------------------------------------------
    # 2. Load frozen tokenizer and model
    # ------------------------------------------------

    torch.manual_seed(42)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        use_fast=True,
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
        )
    )

    require(
        model.config.num_labels == 2,
        "Loaded model label count mismatch",
    )

    require(
        model.config.model_type == "distilbert",
        "Loaded model architecture mismatch",
    )

    require(
        {
            str(k).upper(): int(v)
            for k, v in model.config.label2id.items()
        } == LABEL_TO_ID,
        "Loaded model label mapping mismatch",
    )

    model = model.to(device)
    model.eval()

    print("\nMODEL")
    print("Device:", device)
    print("Tokenizer:", type(tokenizer).__name__)
    print("Model:", type(model).__name__)
    print("MAX_LENGTH:", MAX_LENGTH)
    print("Batch size:", BATCH_SIZE)
    print("Inference mode: NO GRADIENTS")

    # ------------------------------------------------
    # 3. Tokenize all baseline requirements
    # ------------------------------------------------

    text_list = baseline[
        "requirement_text"
    ].tolist()

    encoded = tokenizer(
        text_list,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
        add_special_tokens=True,
    )

    require(
        len(encoded["input_ids"]) == 368,
        "Tokenizer returned unexpected sample count",
    )

    audit_lookup = token_audit.set_index(
        "requirement_id"
    )

    for index, row in enumerate(
        baseline.itertuples(index=False)
    ):
        actual_tokens = len(
            encoded["input_ids"][index]
        )

        expected_tokens = int(
            audit_lookup.loc[
                row.requirement_id,
                "token_count_after_truncation",
            ]
        )

        require(
            actual_tokens == expected_tokens,
            f"Tokenization differs from Script 47: "
            f"{row.requirement_id}",
        )

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )

    # ------------------------------------------------
    # 4. Perform one frozen inference pass
    # ------------------------------------------------

    prediction_ids = []
    probabilities_fr = []
    probabilities_nfr = []

    print("\nRUNNING FROZEN INFERENCE")

    with torch.inference_mode():
        for start in range(0, 368, BATCH_SIZE):
            end = min(start + BATCH_SIZE, 368)

            batch_items = []

            for idx in range(start, end):
                item = {
                    key: encoded[key][idx]
                    for key in encoded.keys()
                }
                batch_items.append(item)

            batch = collator(batch_items)

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs_model = model(**batch)

            logits = outputs_model.logits

            probs = torch.softmax(
                logits, dim=-1
            )

            pred = torch.argmax(
                logits, dim=-1
            )

            prediction_ids.extend(
                pred.cpu().tolist()
            )

            probabilities_fr.extend(
                probs[:, 0].cpu().tolist()
            )

            probabilities_nfr.extend(
                probs[:, 1].cpu().tolist()
            )

            print(
                f"Processed {end}/368 requirements"
            )

    require(
        len(prediction_ids) == 368,
        "Incomplete classifier predictions",
    )

    require(
        set(prediction_ids).issubset({0, 1}),
        "Unexpected prediction classes",
    )

    # ------------------------------------------------
    # 5. Build frozen prediction record
    # ------------------------------------------------

    predictions = baseline.copy()

    predictions["predicted_label_id"] = (
        prediction_ids
    )

    predictions["predicted_label"] = [
        ID_TO_LABEL[value]
        for value in prediction_ids
    ]

    predictions["probability_fr"] = (
        probabilities_fr
    )

    predictions["probability_nfr"] = (
        probabilities_nfr
    )

    predictions["prediction_correct"] = (
        predictions["true_label_id"]
        == predictions["predicted_label_id"]
    )

    predictions["confidence"] = predictions[
        ["probability_fr", "probability_nfr"]
    ].max(axis=1)

    predictions["evaluation_scope"] = (
        "EXPLORATORY_ONLY"
    )

    predictions["independent_external_test"] = False
    predictions["human_labels_verified"] = False

    require(
        predictions["predicted_label_id"]
        .notna().all(),
        "Missing predictions",
    )

    require(
        np.allclose(
            predictions["probability_fr"].to_numpy(
                dtype=float
            )
            +
            predictions["probability_nfr"].to_numpy(
                dtype=float
            ),
            1.0,
            atol=1e-5,
        ),
        "Softmax probabilities do not sum to one",
    )

    sensitivity_predictions = predictions.loc[
        predictions["in_sensitivity"]
    ].copy()

    removed_predictions = predictions.loc[
        ~predictions["in_sensitivity"]
    ].copy()

    require(
        len(sensitivity_predictions) == 366,
        "Sensitivity prediction count mismatch",
    )

    require(
        len(removed_predictions) == 2,
        "Excluded prediction count mismatch",
    )

    require(
        set(removed_predictions["requirement_id"])
        == EXCLUDED_IDS,
        "Excluded predictions identify wrong records",
    )

    # No second inference pass.
    # Sensitivity uses the exact saved predictions
    # calculated for the original 368-record pool.

    # ------------------------------------------------
    # 6. Calculate fixed exploratory metrics
    # ------------------------------------------------

    evaluations = [
        ("P3_ORIGINAL_368", predictions),
        ("P3_SENSITIVITY_366", sensitivity_predictions),
    ]

    metrics_rows = []
    class_rows = []
    confusion_rows = []
    reports = {}

    for name, frame in evaluations:
        metrics, class_metrics, confusion, text_report = (
            build_metrics(frame, name)
        )

        metrics_rows.append(metrics)
        class_rows.extend(class_metrics)
        confusion_rows.extend(confusion)
        reports[name] = text_report

    metrics_df = pd.DataFrame(metrics_rows)
    class_df = pd.DataFrame(class_rows)
    confusion_df = pd.DataFrame(confusion_rows)

    require(
        len(metrics_df) == 2,
        "Expected two population metric sets",
    )

    require(
        len(class_df) == 4,
        "Expected four per-class metric rows",
    )

    require(
        len(confusion_df) == 8,
        "Expected eight confusion cells",
    )

    # ------------------------------------------------
    # 7. Paired-subset comparison
    # ------------------------------------------------

    original_m = metrics_rows[0]
    sensitivity_m = metrics_rows[1]

    comparisons = {}

    for metric in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ):
        comparisons[f"delta_{metric}"] = (
            sensitivity_m[metric]
            - original_m[metric]
        )

    comparisons["baseline_errors"] = (
        original_m["errors"]
    )

    comparisons["sensitivity_errors"] = (
        sensitivity_m["errors"]
    )

    comparisons["removed_record_count"] = 2

    comparisons["removed_correct_count"] = int(
        removed_predictions[
            "prediction_correct"
        ].sum()
    )

    comparisons["removed_error_count"] = int(
        (~removed_predictions[
            "prediction_correct"
        ]).sum()
    )

    require(
        original_m["errors"]
        - sensitivity_m["errors"]
        == comparisons["removed_error_count"],
        "Paired error counts do not reconcile",
    )

    # ------------------------------------------------
    # 8. Save new, versioned research outputs
    # ------------------------------------------------

    TABLES.mkdir(
        parents=True, exist_ok=True
    )
    REPORTS.mkdir(
        parents=True, exist_ok=True
    )

    predictions.to_csv(
        OUT_PREDICTIONS, index=False
    )

    sensitivity_predictions.to_csv(
        OUT_SENSITIVITY, index=False
    )

    removed_predictions.to_csv(
        OUT_REMOVED, index=False
    )

    metrics_df.to_csv(
        OUT_METRICS, index=False
    )

    class_df.to_csv(
        OUT_CLASS, index=False
    )

    confusion_df.to_csv(
        OUT_CONFUSION, index=False
    )

    output_hashes = {
        path.name: sha256(path)
        for path in [
            OUT_PREDICTIONS,
            OUT_SENSITIVITY,
            OUT_METRICS,
            OUT_CLASS,
            OUT_CONFUSION,
            OUT_REMOVED,
        ]
    }

    audit = {
        "script": (
            "50_d1_frozen_exploratory_evaluation"
        ),
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "authorization": (
            "D1_EXPLORATORY_AUTHORIZATION_V1"
        ),
        "authorization_sha256": sha256(P49),
        "frozen_protocol_sha256": sha256(P48),
        "readiness_sha256": sha256(R47),
        "source_dataset_sha256": sha256(SOURCE),
        "baseline_sha256": sha256(BASELINE),
        "sensitivity_sha256": sha256(SENSITIVITY),
        "tokenization_audit_sha256": sha256(
            TOKEN_AUDIT
        ),
        "model_artifact_sha256": p49[
            "model_artifact_hashes"
        ],
        "device": str(device),
        "tokenizer": type(tokenizer).__name__,
        "model_class": type(model).__name__,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "seed": 42,
        "prediction_rule": "argmax_logits",
        "dynamic_padding": True,
        "gradient_calculation": False,
        "threshold_optimization": False,
        "training": False,
        "inference_passes": 1,
        "inference_records": 368,
        "sensitivity_derived_from_same_predictions": True,
        "population_metrics": metrics_rows,
        "per_class_metrics": class_rows,
        "confusion_matrix_cells": confusion_rows,
        "subset_comparison": comparisons,
        "provisional_excluded_candidates": sorted(
            EXCLUDED_IDS
        ),
        "output_hashes": output_hashes,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "scientific_status": (
            "EXPLORATORY_CROSS_SOURCE_ONLY"
        ),
        "external_test_approved": False,
        "semantic_independence_verified": False,
        "human_labels_verified": False,
        "historical_checkpoint_identity_verified": False,
        "true_contamination_rate_established": False,
        "model_modified": False,
        "dataset_membership_modified": False,
        "limitations": p49["research_limitations"],
    }

    OUT_JSON.write_text(
        json.dumps(
            audit,
            indent=2,
            ensure_ascii=False,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 50: D1 EXPLORATORY EVALUATION",
        "=" * 72,
        "",
        "AUTHORIZATION: VERIFIED",
        "MODEL: FROZEN DISTILBERT",
        "MAX_LENGTH: 96",
        "BATCH SIZE: 16",
        "INFERENCE PASSES: 1",
        "MODEL TRAINING: NO",
        "",
        "POPULATION METRICS",
        metrics_df.to_string(index=False),
        "",
        "PER-CLASS METRICS",
        class_df.to_string(index=False),
        "",
        "CONFUSION MATRICES",
        confusion_df.to_string(index=False),
        "",
        "CLASSIFICATION REPORTS",
    ]

    for name, report in reports.items():
        lines.extend([
            "",
            name,
            report,
        ])

    lines.extend([
        "",
        "PAIRED SUBSET COMPARISON",
        json.dumps(
            comparisons, indent=2
        ),
        "",
        "PROVISIONAL EXCLUSION PREDICTIONS",
        removed_predictions[
            [
                "requirement_id",
                "proposed_binary_label",
                "predicted_label",
                "prediction_correct",
                "probability_fr",
                "probability_nfr",
            ]
        ].to_string(index=False),
        "",
        "SCIENTIFIC LIMITATIONS",
        *p49["research_limitations"],
        "",
        "Independent external test: NOT VERIFIED",
        "Semantic independence: NOT VERIFIED",
        "Original label ground truth: NOT VERIFIED",
        "Model training: NO",
    ])

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------
    # 9. Terminal summary
    # ------------------------------------------------

    print("\nPOPULATION METRICS")
    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nPER-CLASS METRICS")
    print(
        class_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nCONFUSION MATRICES")
    print(confusion_df.to_string(index=False))

    print("\nSENSITIVITY CHANGE")
    print(
        "Accuracy delta:",
        f"{comparisons['delta_accuracy']:+.6f}",
    )
    print(
        "Macro-F1 delta:",
        f"{comparisons['delta_macro_f1']:+.6f}",
    )
    print(
        "Removed records predicted correctly:",
        comparisons["removed_correct_count"],
        "/ 2",
    )

    print("\nGENERATED FILES")
    for path in [
        OUT_PREDICTIONS,
        OUT_SENSITIVITY,
        OUT_METRICS,
        OUT_CLASS,
        OUT_CONFUSION,
        OUT_REMOVED,
        OUT_JSON,
        OUT_TXT,
    ]:
        print(path)

    print("\nRESEARCH STATUS")
    print("Exploratory inference: COMPLETED")
    print("Inference passes: 1")
    print("Model training: NO")
    print("Model modification: NO")
    print("Original population modification: NO")
    print("Independent external test: NOT VERIFIED")

    print("\nScript 50 completed.")


if __name__ == "__main__":
    main()
