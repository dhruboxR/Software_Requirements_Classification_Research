
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 36: DISTILBERT PREPROCESSING VERIFICATION

Statically verify preprocessing evidence from:
- Original DistilBERT training script
- Final-model freezing script
- Final-model verification script
- Frozen checkpoint configuration
- Script 34 checkpoint fingerprints
- Script 32 frozen evaluation protocol

Does NOT:
- Load the model
- Execute tokenizer inference
- Generate predictions
- Train or evaluate
- Modify frozen inputs
- Approve external evaluation

Static source consistency is not proof that particular
code executed during the historical training run.
"""

from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import json
import re

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
RESEARCH = ROOT / "cross_dataset_research"

TABLES = RESEARCH / "outputs/tables"
REPORTS = RESEARCH / "outputs/reports"
CONFIGS = RESEARCH / "configs"

TRAIN = (
    ROOT
    / "deep_learning_research/scripts"
    / "05_distilbert_baseline.py"
)

FREEZE = (
    ROOT
    / "deep_learning_research/scripts"
    / "18_freeze_final_model.py"
)

VERIFY = (
    ROOT
    / "final_model/scripts"
    / "00_verify_final_model.py"
)

PROTOCOL = (
    CONFIGS / "32_d1_external_protocol_v1.json"
)

AUDIT34 = (
    REPORTS / "34_frozen_checkpoint_identity.json"
)

OUT_EVIDENCE = (
    TABLES / "36_preprocessing_source_evidence.csv"
)

OUT_GATES = (
    TABLES / "36_preprocessing_verification_gates.csv"
)

OUT_JSON = (
    REPORTS / "36_preprocessing_verification.json"
)

OUT_TXT = (
    REPORTS / "36_preprocessing_verification.txt"
)

EXPECTED = {
    "training_max_length": 96,
    "freeze_max_length": 96,
    "verification_max_length": 96,
    "text_column": (
        "Requirement Text (Original Requirement)"
    ),
    "seed": 42,
    "model_name": (
        "distilbert/distilbert-base-uncased"
    ),
    "label2id": {"FR": 0, "NFR": 1},
    "id2label": {"0": "FR", "1": "NFR"},
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def source_text(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return path.read_text(encoding="utf-8")


def assignment_values(tree):
    """
    Extract literal module-level assignments.

    Do not execute source files or evaluate arbitrary code.
    """
    values = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            ]
            expr = node.value

        elif isinstance(node, ast.AnnAssign):
            targets = (
                [node.target.id]
                if isinstance(node.target, ast.Name)
                else []
            )
            expr = node.value

        else:
            continue

        if expr is None:
            continue

        try:
            value = ast.literal_eval(expr)
        except (ValueError, TypeError, SyntaxError,
                RecursionError):
            continue

        for name in targets:
            values[name] = value

    return values


def keyword_evidence(path, source, tree):
    """
    Record relevant calls and source lines.

    These records support manual review, but are not
    themselves proof of historical execution.
    """
    lines = source.splitlines()
    rows = []

    patterns = {
        "tokenization": (
            r"tokenizer\s*\(|truncation\s*=|"
            r"max_length\s*=|padding\s*="
        ),
        "batch_collation": (
            r"DataCollatorWithPadding|"
            r"default_data_collator|"
            r"collate_fn|DataLoader\s*\("
        ),
        "text_processing": (
            r"TEXT_COL|Requirement Text|"
            r"clean_text|normalize|casefold|"
            r"\.lower\s*\(|\.strip\s*\("
        ),
        "model_export": (
            r"save_pretrained|from_pretrained|"
            r"distilbert_seed42"
        ),
        "label_mapping": (
            r"LABEL_MAP|label2id|id2label"
        ),
    }

    compiled = {
        name: re.compile(pattern, re.IGNORECASE)
        for name, pattern in patterns.items()
    }

    for number, line in enumerate(lines, start=1):
        categories = [
            name
            for name, regex in compiled.items()
            if regex.search(line)
        ]

        if not categories:
            continue

        rows.append({
            "file": str(path.relative_to(ROOT)),
            "line": number,
            "category": "|".join(categories),
            "evidence": line.strip()[:500],
            "source_sha256": sha256(path),
        })

    return rows


def check(name, passed, detail, gates):
    gates.append({
        "gate": name,
        "status": (
            "PASS" if passed else "UNRESOLVED"
        ),
        "detail": detail,
    })


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 36")
    print("DISTILBERT PREPROCESSING VERIFICATION")
    print("=" * 72)

    protocol = load_json(PROTOCOL)
    audit34 = load_json(AUDIT34)

    if protocol.get("name") != "D1_EXTERNAL_PROTOCOL_V1":
        raise ValueError("Unexpected protocol version")

    if protocol.get("external_test_approved") is not False:
        raise ValueError("External approval state changed")

    if (
        protocol.get("classifier_inference_allowed")
        is not False
    ):
        raise ValueError("Inference permission changed")

    if audit34.get("protocol_sha256") != sha256(
        PROTOCOL
    ):
        raise ValueError(
            "Protocol hash disagrees with Script 34"
        )

    model_relative = protocol[
        "frozen_model_for_future_evaluation"
    ]["checkpoint_relative_path"]

    checkpoint = ROOT / model_relative

    config_path = checkpoint / "config.json"
    tokenizer_path = (
        checkpoint / "tokenizer_config.json"
    )

    config = load_json(config_path)

    tokenizer_config = (
        load_json(tokenizer_path)
        if tokenizer_path.is_file()
        else {}
    )

    # Verify current checkpoint against Script 34.
    old_artifacts = audit34.get(
        "checkpoint_artifacts", []
    )

    if not old_artifacts:
        raise ValueError(
            "Script 34 artifact inventory missing"
        )

    current_files = sorted(
        p for p in checkpoint.rglob("*")
        if p.is_file()
    )

    current_names = {
        str(p.relative_to(checkpoint))
        for p in current_files
    }

    old_names = {
        row["artifact"]
        for row in old_artifacts
    }

    if current_names != old_names:
        raise ValueError(
            "Checkpoint artifact list changed"
        )

    for record in old_artifacts:
        path = checkpoint / record["artifact"]

        if sha256(path) != record["sha256"]:
            raise ValueError(
                f"Checkpoint artifact changed: {path}"
            )

    # ---------------------------------------------
    # 1. Parse the original Python source files
    # ---------------------------------------------

    sources = {
        "training": TRAIN,
        "freezing": FREEZE,
        "verification": VERIFY,
    }

    parsed = {}
    evidence_rows = []

    for name, path in sources.items():
        source = source_text(path)
        tree = ast.parse(source, filename=str(path))

        parsed[name] = {
            "path": str(path),
            "sha256": sha256(path),
            "assignments": assignment_values(tree),
        }

        evidence_rows.extend(
            keyword_evidence(path, source, tree)
        )

    train_values = parsed[
        "training"
    ]["assignments"]

    freeze_values = parsed[
        "freezing"
    ]["assignments"]

    verify_values = parsed[
        "verification"
    ]["assignments"]

    gates = []

    # ---------------------------------------------
    # 2. Verify static training settings
    # ---------------------------------------------

    check(
        "Training maximum length",
        train_values.get("MAX_LENGTH") == 96,
        f"MAX_LENGTH={train_values.get('MAX_LENGTH')}",
        gates,
    )

    check(
        "Freezing maximum length",
        freeze_values.get("MAX_LENGTH") == 96,
        f"MAX_LENGTH={freeze_values.get('MAX_LENGTH')}",
        gates,
    )

    check(
        "Final verification maximum length",
        verify_values.get("EXPECTED_MAX_LENGTH") == 96,
        "EXPECTED_MAX_LENGTH="
        f"{verify_values.get('EXPECTED_MAX_LENGTH')}",
        gates,
    )

    check(
        "Original input text column",
        train_values.get("TEXT_COL")
        == EXPECTED["text_column"],
        f"TEXT_COL={train_values.get('TEXT_COL')}",
        gates,
    )

    check(
        "Original training seed",
        train_values.get("SEED") == 42,
        f"SEED={train_values.get('SEED')}",
        gates,
    )

    check(
        "Original pretrained model name",
        train_values.get("MODEL_NAME")
        == EXPECTED["model_name"],
        "MODEL_NAME="
        f"{train_values.get('MODEL_NAME')}",
        gates,
    )

    # ---------------------------------------------
    # 3. Verify saved checkpoint configuration
    # ---------------------------------------------

    check(
        "Checkpoint architecture",
        config.get("model_type") == "distilbert"
        and "DistilBertForSequenceClassification"
        in config.get("architectures", []),
        str(config.get("architectures", [])),
        gates,
    )

    check(
        "Checkpoint FR/NFR label mapping",
        config.get("label2id")
        == EXPECTED["label2id"]
        and {
            str(key): value
            for key, value in config.get(
                "id2label", {}
            ).items()
        } == EXPECTED["id2label"],
        str(config.get("label2id", {})),
        gates,
    )

    check(
        "Checkpoint unchanged since Script 34",
        True,
        f"{len(current_files)} artifact hashes matched",
        gates,
    )

    # ---------------------------------------------
    # 4. Record tokenization and collator evidence
    # ---------------------------------------------

    evidence_df = pd.DataFrame(
        evidence_rows,
        columns=[
            "file",
            "line",
            "category",
            "evidence",
            "source_sha256",
        ],
    )

    training_evidence = evidence_df.loc[
        evidence_df["file"].eq(
            str(TRAIN.relative_to(ROOT))
        )
    ].copy()

    training_source = source_text(TRAIN)

    # Presence checks are evidence discovery only.
    # These do not establish that the relevant
    # statements are part of the executed code path.
    tokenization_evidence_found = bool(
        re.search(
            r"truncation\s*=\s*True",
            training_source,
        )
        and re.search(
            r"max_length\s*=\s*MAX_LENGTH",
            training_source,
        )
        and re.search(
            r"padding\s*=\s*False",
            training_source,
        )
    )

    collator_evidence_found = bool(
        re.search(
            r"DataCollatorWithPadding|"
            r"DataCollatorForTokenClassification|"
            r"padding\s*=\s*True|"
            r"collate_fn",
            training_source,
        )
    )

    # Do not promote textual matches into a
    # definitive training-history claim.
    check(
        "Training tokenization source evidence",
        tokenization_evidence_found,
        "Look for truncation=True, "
        "max_length=MAX_LENGTH, padding=False",
        gates,
    )

    check(
        "Batch-padding source evidence",
        collator_evidence_found,
        "Collation or batch-padding statements found; "
        "execution path requires confirmation",
        gates,
    )

    # Tokenizer's architectural maximum and
    # training truncation setting are separate.
    tokenizer_model_limit = tokenizer_config.get(
        "model_max_length"
    )

    check(
        "Tokenizer supports 96-token sequences",
        isinstance(tokenizer_model_limit, int)
        and tokenizer_model_limit >= 96,
        "Saved tokenizer model_max_length="
        f"{tokenizer_model_limit}",
        gates,
    )

    # ---------------------------------------------
    # 5. Summarize remaining uncertainties
    # ---------------------------------------------

    gate_df = pd.DataFrame(gates)

    unresolved = gate_df.loc[
        gate_df["status"].ne("PASS")
    ]["gate"].tolist()

    limitations = [
        "Static source inspection does not prove which "
        "script version executed in the historical run.",
        "Checkpoint historical identity remains "
        "independently unverified.",
        "Batch collator and all preprocessing code paths "
        "have not been dynamically reproduced.",
        "Any additional requirement-text cleaning "
        "must be checked against original training code.",
        "Full D1-D2 semantic independence is not verified.",
        "361 retained D1 records lack pair-level review.",
        "External evaluation remains unapproved.",
    ]

    # ---------------------------------------------
    # 6. Save reports
    # ---------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    outputs = [
        OUT_EVIDENCE,
        OUT_GATES,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    evidence_df.to_csv(
        OUT_EVIDENCE, index=False
    )

    gate_df.to_csv(
        OUT_GATES, index=False
    )

    report = {
        "script": "36_distilbert_preprocessing_verification",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "protocol": "D1_EXTERNAL_PROTOCOL_V1",
        "protocol_sha256": sha256(PROTOCOL),
        "script34_sha256": sha256(AUDIT34),
        "checkpoint_path": str(checkpoint),
        "checkpoint_artifact_hashes_matched": (
            len(current_files)
        ),
        "source_files": parsed,
        "training_preprocessing_candidate": {
            "text_column": EXPECTED["text_column"],
            "maximum_length": 96,
            "truncation": True,
            "per_sample_padding": False,
            "batch_padding": "DYNAMIC_PROPOSED",
            "seed": 42,
            "label2id": EXPECTED["label2id"],
        },
        "tokenizer_model_max_length": (
            tokenizer_model_limit
        ),
        "tokenization_evidence_found": (
            tokenization_evidence_found
        ),
        "collator_evidence_found": (
            collator_evidence_found
        ),
        "gate_summary": gates,
        "unresolved_gates": unresolved,
        "historical_training_execution_verified": False,
        "historical_checkpoint_identity_verified": False,
        "preprocessing_execution_equivalence_verified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": limitations,
    }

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
        "SCRIPT 36: DISTILBERT PREPROCESSING VERIFICATION",
        "=" * 72,
        "",
        "EVIDENCE GATES",
        gate_df.to_string(index=False),
        "",
        "TRAINING SOURCE EVIDENCE",
        training_evidence[
            ["line", "category", "evidence"]
        ].to_string(index=False),
        "",
        "UNRESOLVED GATES",
        *unresolved,
        "",
        "METHODOLOGICAL LIMITATIONS",
        *limitations,
        "",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPREPROCESSING VERIFICATION GATES")
    print(gate_df.to_string(index=False))

    print("\nSOURCE EVIDENCE")
    print("Source files inspected:", len(sources))
    print("Evidence lines recorded:", len(evidence_df))
    print("Checkpoint hashes matched:", len(current_files))

    print("\nRECOVERED CONFIGURATION")
    print("Text column:", train_values.get("TEXT_COL"))
    print("Training max length:", train_values.get("MAX_LENGTH"))
    print("Freeze max length:", freeze_values.get("MAX_LENGTH"))
    print(
        "Verification max length:",
        verify_values.get("EXPECTED_MAX_LENGTH"),
    )
    print("Training seed:", train_values.get("SEED"))
    print("Model:", train_values.get("MODEL_NAME"))
    print("Tokenizer model limit:", tokenizer_model_limit)

    print("\nUNRESOLVED GATES")
    if unresolved:
        for gate in unresolved:
            print("-", gate)
    else:
        print("No static consistency gates unresolved")

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Static preprocessing audit: COMPLETED")
    print("Historical execution verification: PENDING")
    print("Checkpoint historical identity: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Training: NO")

    print("\nScript 36 completed.")


if __name__ == "__main__":
    main()
