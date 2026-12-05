
#!/usr/bin/env python3
"""
SCRIPT 37: D1 RESIDUAL SEMANTIC-RISK REVIEW SAMPLING

Create a reproducible label-stratified random sample
from the 361 P3-retained, semantically unreviewed D1
requirements.

Sampling is fixed BEFORE classifier predictions.

No model loading, training, inference, semantic
annotations, or evaluation approval.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import random

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

PROTOCOL = CONFIGS / "32_d1_external_protocol_v1.json"
MANIFEST = TABLES / "32_d1_external_candidate_manifest.csv"
PREFLIGHT = REPORTS / "33_d1_model_input_preflight.json"
PREPROCESS = REPORTS / "36_preprocessing_verification.json"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

OUT_SAMPLE = TABLES / "37_d1_residual_review_sample.csv"
OUT_SUMMARY = TABLES / "37_d1_sampling_summary.csv"
OUT_CONFIG = CONFIGS / "37_d1_sampling_protocol_v1.json"
OUT_REPORT = REPORTS / "37_d1_sampling_report.txt"

SAMPLE_SIZE = 60
SEED = 42

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576), b""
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
        low_memory=False,
    )


def to_bool(value):
    token = str(value).strip().lower()

    if token == "true":
        return True
    if token == "false":
        return False

    raise ValueError(f"Invalid boolean: {value}")


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 37")
    print("D1 RESIDUAL SEMANTIC REVIEW SAMPLING")
    print("=" * 72)

    protocol = load_json(PROTOCOL)
    preflight = load_json(PREFLIGHT)
    preprocess = load_json(PREPROCESS)

    if protocol.get("name") != "D1_EXTERNAL_PROTOCOL_V1":
        raise ValueError("Unexpected protocol")

    if protocol.get("external_test_approved") is not False:
        raise ValueError("Evaluation approval changed")

    if protocol.get("classifier_inference_allowed") is not False:
        raise ValueError("Inference permission changed")

    if sha256(MANIFEST) != protocol.get(
        "candidate_manifest_sha256"
    ):
        raise ValueError("Frozen candidate manifest changed")

    if preflight.get("protocol_sha256") != sha256(PROTOCOL):
        raise ValueError("Script 33 protocol mismatch")

    if preprocess.get("protocol_sha256") != sha256(PROTOCOL):
        raise ValueError("Script 36 protocol mismatch")

    if preprocess.get(
        "historical_training_execution_verified"
    ) is not False:
        raise ValueError(
            "Unexpected historical execution verification state"
        )

    manifest = load_csv(MANIFEST)
    raw = load_csv(RAW)

    required_manifest = {
        "requirement_id",
        "proposed_binary_label",
        "candidate_risk",
        "p3_diagnostic_retained",
    }

    if required_manifest - set(manifest.columns):
        raise ValueError("Missing manifest columns")

    if not {
        ID, TEXT, "Datasets", "Class"
    }.issubset(raw.columns):
        raise ValueError("Missing original dataset columns")

    if len(manifest) != 368:
        raise ValueError("Frozen screening pool changed")

    if manifest["requirement_id"].duplicated().any():
        raise ValueError("Duplicate manifest identifiers")

    retained = manifest[
        "p3_diagnostic_retained"
    ].map(to_bool)

    if not retained.all():
        raise ValueError(
            "Manifest includes non-retained records"
        )

    # Only candidates that have never received
    # semantic pair-level assessment.
    unreviewed = manifest.loc[
        manifest["candidate_risk"].eq("NOT_REVIEWED")
    ].copy()

    if len(unreviewed) != 361:
        raise ValueError("Expected 361 unreviewed records")

    if not unreviewed["proposed_binary_label"].isin(
        ["FR", "NFR"]
    ).all():
        raise ValueError("Invalid proposed class labels")

    source = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1"),
        [ID, TEXT, "Class"],
    ].copy()

    if len(source) != 979:
        raise ValueError("Original D1 row count changed")

    if source[ID].duplicated().any():
        raise ValueError("Duplicate original D1 identifiers")

    source = source.rename(columns={
        ID: "requirement_id",
        TEXT: "requirement_text",
        "Class": "original_unified_class",
    })

    unreviewed = unreviewed.merge(
        source,
        on="requirement_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not unreviewed["_merge"].eq("both").all():
        raise ValueError("Some original D1 records missing")

    if unreviewed["requirement_text"].str.strip().eq("").any():
        raise ValueError("Empty requirement text")

    unreviewed = unreviewed.drop(columns=["_merge"])

    counts = (
        unreviewed["proposed_binary_label"]
        .value_counts()
        .to_dict()
    )

    # Proportional allocation with largest-remainder
    # rounding. This ensures exactly SAMPLE_SIZE rows.
    quotas = {
        label: SAMPLE_SIZE * counts.get(label, 0) / 361
        for label in ("FR", "NFR")
    }

    allocations = {
        label: int(quotas[label])
        for label in ("FR", "NFR")
    }

    remaining = SAMPLE_SIZE - sum(allocations.values())

    order = sorted(
        ("FR", "NFR"),
        key=lambda label: (
            -(quotas[label] - allocations[label]),
            label,
        ),
    )

    for label in order[:remaining]:
        allocations[label] += 1

    if sum(allocations.values()) != SAMPLE_SIZE:
        raise ValueError("Sampling allocation mismatch")

    rng = random.Random(SEED)
    sampled_ids = set()

    for label in ("FR", "NFR"):
        eligible_ids = sorted(
            unreviewed.loc[
                unreviewed["proposed_binary_label"].eq(label),
                "requirement_id",
            ].tolist()
        )

        if allocations[label] > len(eligible_ids):
            raise ValueError("Insufficient stratum population")

        sampled_ids.update(
            rng.sample(eligible_ids, allocations[label])
        )

    sample = unreviewed.loc[
        unreviewed["requirement_id"].isin(sampled_ids)
    ].copy()

    sample = sample.sort_values(
        "requirement_id"
    ).reset_index(drop=True)

    if len(sample) != SAMPLE_SIZE:
        raise ValueError("Sample size mismatch")

    if sample["requirement_id"].duplicated().any():
        raise ValueError("Duplicate sampled records")

    sampled_counts = (
        sample["proposed_binary_label"]
        .value_counts()
        .to_dict()
    )

    if sampled_counts != {
        label: number
        for label, number in allocations.items()
        if number > 0
    }:
        raise ValueError("Class allocation mismatch")

    # A review packet is not an approved test set.
    sample["sample_seed"] = SEED
    sample["sampling_method"] = (
        "LABEL_STRATIFIED_RANDOM"
    )
    sample["semantic_review_status"] = "PENDING"
    sample["semantic_independence_verified"] = False
    sample["external_test_approved"] = False

    sample_columns = [
        "requirement_id",
        "proposed_binary_label",
        "original_unified_class",
        "requirement_text",
        "sample_seed",
        "sampling_method",
        "semantic_review_status",
        "semantic_independence_verified",
        "external_test_approved",
    ]

    sample = sample[sample_columns]

    summary = pd.DataFrame([
        {
            "class": label,
            "unreviewed_population": counts.get(label, 0),
            "sample_size": allocations[label],
            "sampling_fraction": (
                allocations[label] / counts[label]
                if counts.get(label, 0) else 0
            ),
        }
        for label in ("FR", "NFR")
    ])

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)

    for path in (
        OUT_SAMPLE, OUT_SUMMARY,
        OUT_CONFIG, OUT_REPORT
    ):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    sample.to_csv(OUT_SAMPLE, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    configuration = {
        "protocol": "D1_RESIDUAL_REVIEW_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_protocol": "D1_EXTERNAL_PROTOCOL_V1",
        "population": "P3_RETAINED_NOT_REVIEWED",
        "population_size": 361,
        "sample_size": SAMPLE_SIZE,
        "sampling_method": "LABEL_STRATIFIED_RANDOM",
        "seed": SEED,
        "class_population": counts,
        "class_allocations": allocations,
        "manifest_sha256": sha256(MANIFEST),
        "original_dataset_sha256": sha256(RAW),
        "sample_sha256": sha256(OUT_SAMPLE),
        "review_plan": {
            "retrieval": (
                "Frozen D2 corpus, predefined nearest-neighbor "
                "methods and deterministic settings"
            ),
            "number_of_neighbors": 5,
            "semantic_categories": [
                "SAME_REQUIREMENT",
                "RELATED_MATERIAL_DIFFERENCE",
                "RELATED_DISTINCT_REQUIREMENT",
                "UNRELATED",
                "UNCERTAIN",
            ],
            "assessor_type": "TO_BE_DOCUMENTED",
            "review_before_model_predictions": True,
            "no_performance_driven_exclusion": True,
        },
        "sampling_limitations": [
            "Sampling is stratified by proposed FR/NFR label only.",
            "Original project clusters are not explicitly balanced.",
            "Retrieval misses can produce false-negative overlap.",
            "AI-only judgments cannot substitute for human validation.",
            "60 records provide limited precision for rare overlap.",
            "Sampling does not establish independence.",
        ],
        "annotation_completed": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
    }

    OUT_CONFIG.write_text(
        json.dumps(configuration, indent=2)
        + "\n",
        encoding="utf-8",
    )

    report = [
        "D1 RESIDUAL SEMANTIC REVIEW SAMPLING",
        "=" * 72,
        "",
        f"Unreviewed population: 361",
        f"Sample size: {SAMPLE_SIZE}",
        f"Random seed: {SEED}",
        "",
        "CLASS ALLOCATION",
        summary.to_string(index=False),
        "",
        "LIMITATIONS",
        *configuration["sampling_limitations"],
        "",
        "Semantic assessments: PENDING",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Model training: NO",
    ]

    OUT_REPORT.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nSAMPLING RESULTS")
    print("Unreviewed population:", len(unreviewed))
    print("Sample size:", len(sample))
    print("Seed:", SEED)
    print(summary.to_string(index=False))

    print("\nSAMPLE INTEGRITY")
    print("Unique IDs:", sample["requirement_id"].nunique())
    print("Sample SHA256:", sha256(OUT_SAMPLE))

    print("\nFILES GENERATED")
    for path in (
        OUT_SAMPLE, OUT_SUMMARY,
        OUT_CONFIG, OUT_REPORT
    ):
        print(path)

    print("\nRESEARCH STATUS")
    print("Sampling protocol: RECORDED")
    print("Semantic review: PENDING")
    print("Screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 37 completed.")


if __name__ == "__main__":
    main()
