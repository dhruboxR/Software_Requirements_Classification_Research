
#!/usr/bin/env python3
"""
SCRIPT 33: FROZEN MODEL AND INPUT PREFLIGHT

Read-only validation of:
- Script 32 protocol and candidate manifest
- Original D1 requirements and binary labels
- Frozen D2 split manifest
- Intended DistilBERT checkpoint artifacts

Does not approve external evaluation.
Does not load the classifier or run predictions.
"""

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
RESEARCH = ROOT / "cross_dataset_research"

TABLES = RESEARCH / "outputs/tables"
REPORTS = RESEARCH / "outputs/reports"
CONFIGS = RESEARCH / "configs"

PROTOCOL = CONFIGS / "32_d1_external_protocol_v1.json"
MANIFEST = TABLES / "32_d1_external_candidate_manifest.csv"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN_D2 = (
    ROOT
    / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

OUTPUT_JSON = REPORTS / "33_d1_model_input_preflight.json"
OUTPUT_TXT = REPORTS / "33_d1_model_input_preflight.txt"

# Map Script 32's logical checksum keys to their actual files.
FILES = {
    "semantic_flags": (
        TABLES / "29_d1_candidate_risk_flags.csv"
    ),
    "screening_status": (
        TABLES / "30_d1_screening_status.csv"
    ),
    "provenance": (
        TABLES / "31_d1_provenance_label_records.csv"
    ),
    "provenance_gates": (
        TABLES / "31_d1_evidence_gate_summary.csv"
    ),
    "provenance_issues": (
        TABLES / "31_d1_provenance_issues.csv"
    ),
    "screening_protocol": (
        CONFIGS / "30_d1_screening_protocol_v1.json"
    ),
    "frozen_d2_manifest": FROZEN_D2,
}

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def check_columns(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {sorted(missing)}"
        )


def parse_bool(value):
    text = str(value).strip().lower()

    if text == "true":
        return True

    if text == "false":
        return False

    raise ValueError(f"Invalid Boolean value: {value}")


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 33")
    print("FROZEN MODEL AND EVALUATION INPUT PREFLIGHT")
    print("=" * 72)

    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)

    with PROTOCOL.open(encoding="utf-8") as stream:
        protocol = json.load(stream)

    if protocol.get("name") != "D1_EXTERNAL_PROTOCOL_V1":
        raise ValueError("Unexpected protocol version")

    if protocol.get("external_test_approved") is not False:
        raise ValueError("Protocol approval state changed")

    if protocol.get("classifier_inference_allowed") is not False:
        raise ValueError("Protocol inference state changed")

    manifest = read_csv(MANIFEST)
    raw = read_csv(RAW)
    frozen = read_csv(FROZEN_D2)

    actual_manifest_hash = sha256(MANIFEST)

    if (
        actual_manifest_hash
        != protocol.get("candidate_manifest_sha256")
    ):
        raise ValueError(
            "Script 32 candidate manifest checksum mismatch"
        )

   # Verify Script 32 input checksums using their
    # registered logical names, not filesystem paths.

    checked_input_hashes = 0

    frozen_hashes = protocol.get("checksums_sha256", {})

    if set(frozen_hashes) != set(FILES):
        raise ValueError(
            "Frozen protocol input list differs from "
            "the registered input files.\n"
            f"Missing: {sorted(set(FILES) - set(frozen_hashes))}\n"
            f"Unexpected: {sorted(set(frozen_hashes) - set(FILES))}"
        )

    for source_name, expected_hash in frozen_hashes.items():

        path = FILES[source_name]

        if not path.is_file():
            raise FileNotFoundError(
                f"Frozen protocol input missing: {path}"
            )

        actual_hash = sha256(path)

        if actual_hash != expected_hash:
            raise ValueError(
                f"Frozen protocol input changed: {path}\n"
                f"Expected SHA256: {expected_hash}\n"
                f"Actual SHA256:   {actual_hash}"
            )

        checked_input_hashes += 1

    print(
        "Frozen protocol input checksums verified:",
        checked_input_hashes,
    )

    check_columns(
        manifest,
        [
            "requirement_id",
            "proposed_binary_label",
            "candidate_risk",
            "protocol_version",
            "external_test_approved",
        ],
        "Candidate manifest",
    )

    check_columns(
        raw,
        [ID, TEXT, "Datasets", "Class"],
        "Original unified dataset",
    )

    check_columns(
        frozen,
        [ID, TEXT, "split"],
        "Frozen D2 manifest",
    )

    if len(manifest) != 368:
        raise ValueError("Expected 368 candidate records")

    if manifest["requirement_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    if not manifest["proposed_binary_label"].isin(
        ["FR", "NFR"]
    ).all():
        raise ValueError("Invalid proposed binary labels")

    if manifest["protocol_version"].nunique() != 1:
        raise ValueError("Mixed protocol versions")

    if not manifest["protocol_version"].eq(
        "D1_EXTERNAL_PROTOCOL_V1"
    ).all():
        raise ValueError("Unexpected candidate protocol version")

    if manifest["external_test_approved"].map(
        parse_bool
    ).any():
        raise ValueError("Candidate unexpectedly approved")

    classes = Counter(
        manifest["proposed_binary_label"]
    )

    if dict(classes) != {"FR": 148, "NFR": 220}:
        raise ValueError(
            f"Unexpected candidate labels: {dict(classes)}"
        )

    risks = Counter(manifest["candidate_risk"])

    if dict(risks) != {
        "NOT_REVIEWED": 361,
        "UNRELATED": 7,
    }:
        raise ValueError(
            f"Unexpected candidate risks: {dict(risks)}"
        )

    # Match all candidates to the original D1 source.
    d1 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1")
    ].copy()

    if len(d1) != 979:
        raise ValueError("Original D1 size changed")

    if d1[ID].duplicated().any():
        raise ValueError("Original D1 has duplicate IDs")

    d1_index = d1.set_index(ID)

    missing_ids = (
        set(manifest["requirement_id"])
        - set(d1_index.index)
    )

    if missing_ids:
        raise ValueError(
            f"Missing original D1 IDs: {sorted(missing_ids)[:10]}"
        )

    blank_text_count = 0
    mapping_mismatch_count = 0

    for _, row in manifest.iterrows():
        cid = row["requirement_id"]
        source = d1_index.loc[cid]

        requirement_text = str(source[TEXT]).strip()
        original_label = str(source["Class"]).strip().upper()

        if not requirement_text:
            blank_text_count += 1

        proposed = (
            "FR" if original_label == "F" else "NFR"
        )

        if original_label not in {
            "F", "A", "FT", "L", "LF", "MN",
            "O", "PE", "PO", "SC", "SE", "US",
        }:
            mapping_mismatch_count += 1

        elif proposed != row["proposed_binary_label"]:
            mapping_mismatch_count += 1

    if blank_text_count:
        raise ValueError(
            f"Blank original requirements: {blank_text_count}"
        )

    if mapping_mismatch_count:
        raise ValueError(
            "Original unified class and proposed binary "
            f"mapping differ in {mapping_mismatch_count} records"
        )

    # Verify frozen D2 partition accounting.
    frozen["split"] = (
        frozen["split"].str.strip().str.lower()
    )

    expected_splits = {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }

    observed_splits = (
        frozen["split"].value_counts().to_dict()
    )

    if observed_splits != expected_splits:
        raise ValueError(
            f"Frozen D2 split counts changed: {observed_splits}"
        )

    if len(frozen) != 4833:
        raise ValueError("Frozen D2 manifest size changed")

    # Inspect model artifacts without loading them.
    model_relative = (
        protocol.get(
            "frozen_model_for_future_evaluation", {}
        ).get("checkpoint_relative_path")
    )

    if not model_relative:
        raise ValueError("Missing checkpoint path in protocol")

    model_path = ROOT / model_relative

    if not model_path.is_dir():
        model_status = "CHECKPOINT_PATH_NOT_FOUND"
        artifact_files = []
        model_metadata = {}
    else:
        artifact_files = sorted(
            path for path in model_path.rglob("*")
            if path.is_file()
        )

        config_path = model_path / "config.json"

        if config_path.is_file():
            with config_path.open(
                encoding="utf-8"
            ) as stream:
                model_metadata = json.load(stream)
        else:
            model_metadata = {}

        has_weights = any(
            path.name in {
                "model.safetensors",
                "pytorch_model.bin",
            }
            or path.name.endswith(".safetensors")
            for path in artifact_files
        )

        has_config = config_path.is_file()

        tokenizer_present = any(
            (model_path / name).is_file()
            for name in [
                "tokenizer.json",
                "vocab.txt",
                "spiece.model",
            ]
        )

        if has_weights and has_config and tokenizer_present:
            model_status = "ARTIFACT_FILES_PRESENT"
        else:
            model_status = "ARTIFACTS_INCOMPLETE_OR_EXTERNAL"

    checkpoint_files = [
        {
            "path": str(path.relative_to(model_path)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in artifact_files
    ]

    # Inspection does not prove that the checkpoint
    # matches the original trained D2 model.
    checkpoint_identity_verified = False

    report = {
        "script": "33_d1_model_input_preflight",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "protocol": "D1_EXTERNAL_PROTOCOL_V1",
        "protocol_sha256": sha256(PROTOCOL),
        "candidate_manifest_sha256": actual_manifest_hash,
        "frozen_input_hashes_verified": checked_input_hashes,
        "original_d1_rows": len(d1),
        "candidate_rows": len(manifest),
        "candidate_labels": dict(classes),
        "candidate_risks": dict(risks),
        "original_text_mapping_valid": True,
        "frozen_d2_splits": observed_splits,
        "model_path": str(model_path),
        "model_status": model_status,
        "model_architecture": model_metadata.get(
            "architectures", []
        ),
        "model_label2id": model_metadata.get(
            "label2id", {}
        ),
        "model_id2label": model_metadata.get(
            "id2label", {}
        ),
        "checkpoint_artifacts": checkpoint_files,
        "checkpoint_identity_verified":
            checkpoint_identity_verified,
        "all_labels_independently_verified": False,
        "semantic_independence_verified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    if OUTPUT_JSON.exists() or OUTPUT_TXT.exists():
        raise FileExistsError(
            "Script 33 outputs already exist"
        )

    OUTPUT_JSON.write_text(
        json.dumps(
            report, indent=2, ensure_ascii=False
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 33: FROZEN MODEL AND INPUT PREFLIGHT",
        "=" * 72,
        "",
        f"Protocol: {report['protocol']}",
        f"Verified protocol input hashes: {checked_input_hashes}",
        f"Original D1 records: {len(d1)}",
        f"Candidate requirements: {len(manifest)}",
        f"Candidate labels: {dict(classes)}",
        f"Candidate risks: {dict(risks)}",
        f"Frozen D2 splits: {observed_splits}",
        f"Model path: {model_path}",
        f"Model status: {model_status}",
        f"Checkpoint files: {len(checkpoint_files)}",
        "",
        "Checkpoint identity: NOT VERIFIED",
        "Semantic independence: NOT VERIFIED",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
    ]

    OUTPUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nINPUT VALIDATION")
    print("Original D1 records:", len(d1))
    print("Candidate requirements:", len(manifest))
    print("Candidate labels:", dict(classes))
    print("Candidate risks:", dict(risks))
    print("Protocol input hashes verified:", checked_input_hashes)
    print("Original text/label mapping: CONSISTENT")

    print("\nFROZEN D2")
    print("Partition counts:", observed_splits)

    print("\nMODEL ARTIFACTS")
    print("Checkpoint:", model_path)
    print("Status:", model_status)
    print("Files inspected:", len(checkpoint_files))
    print("Model label2id:", model_metadata.get("label2id", {}))
    print("Model id2label:", model_metadata.get("id2label", {}))

    print("\nOUTPUTS")
    print(OUTPUT_JSON)
    print(OUTPUT_TXT)

    print("\nRESEARCH STATUS")
    print("Input preflight: COMPLETED")
    print("Checkpoint identity: NOT VERIFIED")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Training: NO")

    print("\nScript 33 completed.")


if __name__ == "__main__":
    main()
