
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 34: FROZEN CHECKPOINT IDENTITY AUDIT

Read-only audit of:
- Script 32 protocol and Script 33 preflight
- DistilBERT model artifacts
- Architecture and class mapping
- Tokenizer and preprocessing metadata
- Available training configuration evidence
- Optional historical file-hash corroboration

No model loading, training, prediction or evaluation.
Does not approve the D1 external benchmark.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
RESEARCH = ROOT / "cross_dataset_research"

TABLES = RESEARCH / "outputs/tables"
REPORTS = RESEARCH / "outputs/reports"
CONFIGS = RESEARCH / "configs"

PROTOCOL = CONFIGS / "32_d1_external_protocol_v1.json"
PREFLIGHT = REPORTS / "33_d1_model_input_preflight.json"

OUT_JSON = REPORTS / "34_frozen_checkpoint_identity.json"
OUT_TXT = REPORTS / "34_frozen_checkpoint_identity.txt"
OUT_CSV = TABLES / "34_checkpoint_artifact_inventory.csv"

EXPECTED_LABEL2ID = {"FR": 0, "NFR": 1}
EXPECTED_ID2LABEL = {"0": "FR", "1": "NFR"}

# Limit searches to likely research evidence folders.
# Avoid scanning entire dataset repositories.
EVIDENCE_ROOTS = [
    ROOT / "final_model",
    ROOT / "deep_learning_research",
]

EVIDENCE_FILENAMES = {
    "training_args.bin",
    "training_args.json",
    "trainer_state.json",
    "training_config.json",
    "train_config.json",
    "experiment_config.json",
    "run_config.json",
    "config.yaml",
    "config.yml",
    "training_summary.json",
    "experiment_summary.json",
    "metrics.json",
    "eval_results.json",
    "all_results.json",
    "checkpoint_manifest.json",
    "checkpoint_hashes.json",
    "model_manifest.json",
}

HASH_FIELDS = {
    "sha256",
    "model_sha256",
    "weights_sha256",
    "checkpoint_sha256",
    "model_file_sha256",
    "config_sha256",
    "tokenizer_sha256",
}

MAX_EVIDENCE_FILES = 150
MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024
MAX_RECURSION_DEPTH = 6


def hash_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def relative(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def safe_json(path):
    if not path.is_file():
        return None

    if path.stat().st_size > MAX_TEXT_FILE_BYTES:
        return None

    try:
        return read_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def find_evidence_files():
    """
    Find training/evaluation records without reading
    large datasets or model weight files.
    """
    found = []
    visited = set()

    for root in EVIDENCE_ROOTS:
        if not root.is_dir():
            continue

        root = root.resolve()

        for current, dirs, files in __import__(
            "os"
        ).walk(root, followlinks=False):

            current_path = Path(current)

            depth = len(
                current_path.relative_to(root).parts
            )

            if depth >= MAX_RECURSION_DEPTH:
                dirs[:] = []

            # Avoid large or unrelated directories.
            dirs[:] = [
                name for name in dirs
                if name not in {
                    ".git",
                    ".venv",
                    "venv",
                    "__pycache__",
                    "node_modules",
                    "datasets",
                    "original_datasets",
                    "outputs",
                    "cache",
                }
            ]

            for name in files:
                if name not in EVIDENCE_FILENAMES:
                    continue

                path = current_path / name

                if path in visited:
                    continue

                visited.add(path)
                found.append(path)

                if len(found) >= MAX_EVIDENCE_FILES:
                    return sorted(found), True

    return sorted(found), False


def collect_fields(value, path=""):
    """
    Extract relevant metadata from JSON objects.

    Does not execute code or deserialize pickle files.
    """
    output = []

    interesting = {
        "seed",
        "data_seed",
        "max_length",
        "max_seq_length",
        "model_max_length",
        "padding",
        "truncation",
        "learning_rate",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "num_train_epochs",
        "evaluation_strategy",
        "eval_strategy",
        "model_name_or_path",
        "tokenizer_name",
        "label2id",
        "id2label",
    }

    if isinstance(value, dict):
        for key, item in value.items():
            next_path = (
                f"{path}.{key}" if path else str(key)
            )

            if key in interesting:
                if isinstance(
                    item, (str, int, float, bool, type(None))
                ):
                    output.append({
                        "field": next_path,
                        "value": item,
                    })
                elif isinstance(item, dict):
                    output.append({
                        "field": next_path,
                        "value": item,
                    })

            if isinstance(item, (dict, list)):
                output.extend(
                    collect_fields(item, next_path)
                )

    elif isinstance(value, list):
        for index, item in enumerate(value[:100]):
            if isinstance(item, (dict, list)):
                output.extend(
                    collect_fields(
                        item,
                        f"{path}[{index}]",
                    )
                )

    return output


def locate_hash_records(value, path=""):
    """
    Collect potential historical hashes from JSON.

    A recorded hash is compared only when its filename
    is unambiguous. Generic hashes without a target
    are not treated as historical verification.
    """
    records = []

    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else key

            if isinstance(item, str):
                is_sha = bool(
                    re.fullmatch(
                        r"[0-9a-fA-F]{64}", item
                    )
                )

                if is_sha and (
                    key.lower() in HASH_FIELDS
                    or key.lower().endswith("_sha256")
                    or key.lower().endswith(".safetensors")
                    or key.lower().endswith(".bin")
                ):
                    records.append({
                        "source_field": child,
                        "hash": item.lower(),
                    })

            elif isinstance(item, (dict, list)):
                records.extend(
                    locate_hash_records(item, child)
                )

    elif isinstance(value, list):
        for index, item in enumerate(value[:1000]):
            if isinstance(item, (dict, list)):
                records.extend(
                    locate_hash_records(
                        item, f"{path}[{index}]"
                    )
                )

    return records


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 34")
    print("FROZEN CHECKPOINT IDENTITY AUDIT")
    print("=" * 72)

    protocol = read_json(PROTOCOL)
    preflight = read_json(PREFLIGHT)

    if protocol.get("name") != "D1_EXTERNAL_PROTOCOL_V1":
        raise ValueError("Unexpected frozen protocol")

    if protocol.get("external_test_approved") is not False:
        raise ValueError("Evaluation approval state changed")

    if (
        protocol.get("classifier_inference_allowed")
        is not False
    ):
        raise ValueError("Inference approval state changed")

    if preflight.get("candidate_rows") != 368:
        raise ValueError("Script 33 candidate count changed")

    if preflight.get("protocol_sha256") != hash_file(
        PROTOCOL
    ):
        raise ValueError(
            "Protocol differs from Script 33 preflight"
        )

    model_relative = (
        protocol.get(
            "frozen_model_for_future_evaluation", {}
        ).get("checkpoint_relative_path")
    )

    if not model_relative:
        raise ValueError("Missing checkpoint path")

    model_path = (ROOT / model_relative).resolve()

    if not model_path.is_dir():
        raise FileNotFoundError(model_path)

    # ------------------------------------------------
    # 1. Inventory all files in the selected checkpoint
    # ------------------------------------------------

    artifact_paths = sorted(
        path for path in model_path.rglob("*")
        if path.is_file()
    )

    if not artifact_paths:
        raise ValueError("Checkpoint directory empty")

    inventory = []

    for path in artifact_paths:
        inventory.append({
            "artifact": str(
                path.relative_to(model_path)
            ),
            "size_bytes": path.stat().st_size,
            "sha256": hash_file(path),
        })

    artifact_df = pd.DataFrame(inventory)

    # Compare fingerprints recorded by Script 33.
    prior_artifacts = {
        row["path"]: row["sha256"]
        for row in preflight.get(
            "checkpoint_artifacts", []
        )
    }

    current_artifacts = {
        row["artifact"]: row["sha256"]
        for row in inventory
    }

    checkpoint_unchanged_since_preflight = (
        current_artifacts == prior_artifacts
    )

    if not checkpoint_unchanged_since_preflight:
        raise ValueError(
            "Checkpoint files differ from Script 33"
        )

    # ------------------------------------------------
    # 2. Inspect model and tokenizer configuration
    # ------------------------------------------------

    config_path = model_path / "config.json"
    config = read_json(config_path)

    model_type = config.get("model_type")
    architecture = config.get("architectures", [])

    if model_type != "distilbert":
        raise ValueError(
            f"Unexpected model_type: {model_type}"
        )

    label2id = config.get("label2id", {})
    id2label = {
        str(key): value
        for key, value in config.get(
            "id2label", {}
        ).items()
    }

    if label2id != EXPECTED_LABEL2ID:
        raise ValueError(
            f"Unexpected label2id: {label2id}"
        )

    if id2label != EXPECTED_ID2LABEL:
        raise ValueError(
            f"Unexpected id2label: {id2label}"
        )

    if config.get("num_labels", 2) != 2:
        raise ValueError(
            "Expected two classifier labels"
        )

    if architecture and not any(
        "SequenceClassification" in name
        for name in architecture
    ):
        raise ValueError(
            "Unexpected saved model architecture"
        )

    weight_files = [
        path for path in artifact_paths
        if (
            path.suffix == ".safetensors"
            or path.name == "pytorch_model.bin"
        )
    ]

    if not weight_files:
        raise ValueError("No model weights found")

    tokenizer_json = safe_json(
        model_path / "tokenizer_config.json"
    )

    special_tokens_json = safe_json(
        model_path / "special_tokens_map.json"
    )

    tokenizer_json = tokenizer_json or {}
    special_tokens_json = (
        special_tokens_json or {}
    )

    tokenizer_files = [
        path.name for path in artifact_paths
        if path.name in {
            "tokenizer.json",
            "vocab.txt",
            "spiece.model",
            "tokenizer_config.json",
            "special_tokens_map.json",
        }
    ]

    tokenizer_present = any(
        name in tokenizer_files
        for name in (
            "tokenizer.json",
            "vocab.txt",
            "spiece.model",
        )
    )

    if not tokenizer_present:
        raise ValueError(
            "No tokenizer vocabulary artifact found"
        )

    # ------------------------------------------------
    # 3. Recover available training evidence
    # ------------------------------------------------

    evidence_paths, search_truncated = (
        find_evidence_files()
    )

    evidence_rows = []
    potential_hashes = []

    for path in evidence_paths:
        row = {
            "file": relative(path),
            "size_bytes": path.stat().st_size,
            "sha256": hash_file(path),
            "metadata_fields": [],
        }

        if path.suffix.lower() == ".json":
            data = safe_json(path)

            if data is not None:
                row["metadata_fields"] = (
                    collect_fields(data)
                )

                for record in locate_hash_records(
                    data
                ):
                    record["evidence_file"] = relative(
                        path
                    )
                    potential_hashes.append(record)

        evidence_rows.append(row)

    # Only accept a historical match when a hash
    # is explicitly tied to an artifact filename.
    corroborated_hashes = []

    for record in potential_hashes:
        field = record["source_field"]
        expected_hash = record["hash"]

        matching_artifacts = [
            name for name in current_artifacts
            if name in field
        ]

        if len(matching_artifacts) == 1:
            name = matching_artifacts[0]

            corroborated_hashes.append({
                "artifact": name,
                "evidence_file": record[
                    "evidence_file"
                ],
                "expected_sha256": expected_hash,
                "actual_sha256": current_artifacts[
                    name
                ],
                "hash_matches": (
                    expected_hash
                    == current_artifacts[name]
                ),
            })

    # The model's current SHA-256 fingerprint and
    # its historical training identity are distinct.
    historical_checkpoint_identity_verified = False

    # Even matching historical hashes require
    # provenance review before promotion.
    historical_hash_correspondence_found = any(
        row["hash_matches"]
        for row in corroborated_hashes
    )

    # ------------------------------------------------
    # 4. Reproducibility readiness
    # ------------------------------------------------

    max_length = tokenizer_json.get(
        "model_max_length"
    )

    # Tokenizer model_max_length may be a very large
    # placeholder, not the training truncation length.
    usable_tokenizer_max_length = (
        isinstance(max_length, int)
        and 0 < max_length <= 100000
    )

    training_max_lengths = []

    for item in evidence_rows:
        for field in item["metadata_fields"]:
            if any(
                field["field"].endswith(
                    "." + name
                )
                or field["field"] == name
                for name in (
                    "max_length",
                    "max_seq_length",
                )
            ):
                training_max_lengths.append({
                    "file": item["file"],
                    "field": field["field"],
                    "value": field["value"],
                })

    sequence_length_recovered = bool(
        training_max_lengths
    )

    gaps = []

    if not historical_checkpoint_identity_verified:
        gaps.append(
            "Historical checkpoint identity not "
            "independently verified."
        )

    if not sequence_length_recovered:
        gaps.append(
            "Training sequence truncation length "
            "not recovered from inspected records."
        )

    if not evidence_rows:
        gaps.append(
            "No named training configuration evidence "
            "found in searched directories."
        )

    gaps.extend([
        "Full D1-D2 semantic independence unresolved.",
        "361 screened D1 records lack pair-level review.",
        "D1 external evaluation has not been approved.",
    ])

    # ------------------------------------------------
    # 5. Write new reports
    # ------------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    outputs = [OUT_CSV, OUT_JSON, OUT_TXT]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    report = {
        "script": "34_frozen_checkpoint_identity_audit",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_path": str(model_path),
        "protocol_sha256": hash_file(PROTOCOL),
        "preflight_sha256": hash_file(PREFLIGHT),
        "artifact_count": len(inventory),
        "checkpoint_artifacts": inventory,
        "checkpoint_unchanged_since_script33": True,
        "model_type": model_type,
        "architecture": architecture,
        "num_labels": 2,
        "label2id": label2id,
        "id2label": id2label,
        "tokenizer_files": sorted(tokenizer_files),
        "tokenizer_model_max_length": max_length,
        "tokenizer_max_length_usable":
            usable_tokenizer_max_length,
        "special_tokens_map": special_tokens_json,
        "training_evidence_files": evidence_rows,
        "training_evidence_search_truncated":
            search_truncated,
        "historical_hash_correspondence_found":
            historical_hash_correspondence_found,
        "historical_hash_comparisons":
            corroborated_hashes,
        "historical_checkpoint_identity_verified":
            historical_checkpoint_identity_verified,
        "training_sequence_length_evidence":
            training_max_lengths,
        "training_sequence_length_recovered":
            sequence_length_recovered,
        "technical_preflight_passed": True,
        "reproducibility_gaps": gaps,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
    }

    artifact_df.to_csv(
        OUT_CSV, index=False
    )

    OUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 34: FROZEN CHECKPOINT IDENTITY AUDIT",
        "=" * 72,
        "",
        "CHECKPOINT",
        f"Path: {model_path}",
        f"Artifact count: {len(inventory)}",
        "Unchanged from Script 33: YES",
        f"Model type: {model_type}",
        f"Architecture: {architecture}",
        f"Label mapping: {label2id}",
        "",
        "ARTIFACT INVENTORY",
        artifact_df.to_string(index=False),
        "",
        "TOKENIZER",
        f"Files: {tokenizer_files}",
        f"Model max length: {max_length}",
        "",
        "TRAINING EVIDENCE",
        f"Files discovered: {len(evidence_rows)}",
        f"Search truncated: {search_truncated}",
        f"Max-length records: {training_max_lengths}",
        "Historical checkpoint identity: NOT VERIFIED",
        "",
        "REPRODUCIBILITY GAPS",
        *gaps,
        "",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nCHECKPOINT VERIFICATION")
    print("Model path:", model_path)
    print("Model type:", model_type)
    print("Architecture:", architecture)
    print("Artifact files:", len(inventory))
    print("Unchanged since Script 33: YES")
    print("Label2id:", label2id)
    print("Id2label:", id2label)

    print("\nTOKENIZER")
    print("Tokenizer files:", sorted(tokenizer_files))
    print("Tokenizer model_max_length:", max_length)

    print("\nTRAINING EVIDENCE")
    print("Evidence files found:", len(evidence_rows))
    print("Evidence search truncated:", search_truncated)
    print(
        "Historical hash correspondence:",
        historical_hash_correspondence_found,
    )
    print(
        "Training max-length evidence:",
        training_max_lengths,
    )

    print("\nREPRODUCIBILITY GAPS")
    for gap in gaps:
        print("-", gap)

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Technical preflight: PASSED")
    print("Historical checkpoint identity: NOT VERIFIED")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 34 completed.")


if __name__ == "__main__":
    main()

