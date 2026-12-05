
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 35: TRAINING AND PREPROCESSING EVIDENCE RECOVERY

Search existing project code and research metadata for:
- DistilBERT training settings
- Tokenization and sequence length
- Text preprocessing
- Label mappings
- Saved checkpoint paths
- Evaluation/inference configuration

READ-ONLY evidence discovery.
No model loading, inference, training, or evaluation.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import os 
import json
import re

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
RESEARCH = ROOT / "cross_dataset_research"

TABLES = RESEARCH / "outputs/tables"
REPORTS = RESEARCH / "outputs/reports"

SCRIPT34 = (
    REPORTS / "34_frozen_checkpoint_identity.json"
)

OUT_MATCHES = (
    TABLES / "35_training_preprocessing_evidence.csv"
)

OUT_FILES = (
    TABLES / "35_evidence_file_inventory.csv"
)

OUT_JSON = (
    REPORTS / "35_training_preprocessing_recovery.json"
)

OUT_TXT = (
    REPORTS / "35_training_preprocessing_recovery.txt"
)

# Search the entire research workspace, excluding
# large datasets, model weights and generated reports.
ALLOWED_EXTENSIONS = {
    ".py", ".ipynb", ".json", ".yaml", ".yml",
    ".toml", ".md", ".txt", ".sh",
}

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".cache",
    "original datasets",
    "a unified multi-source dataset of software require",
    "dataset_exploration/outputs",
    "cross_dataset_research/outputs",
    "final_model/model",
}

MAX_FILE_BYTES = 3 * 1024 * 1024
MAX_MATCHES_PER_FILE = 75
MAX_FILES = 10000
MAX_MATCHES = 5000

PATTERNS = {
    "max_length": (
        r"\b(?:max_length|max_seq_length|"
        r"model_max_length|max_token_length)\b"
    ),
    "tokenizer": (
        r"\b(?:AutoTokenizer|DistilBertTokenizer"
        r"|tokenizer\s*\(|tokenizer\s*=)\b"
    ),
    "truncation": r"\btruncation\b",
    "padding": r"\bpadding\b",
    "text_column": (
        r"Requirement Text \(Original Requirement\)"
        r"|text_column|text_field|requirement_text"
    ),
    "preprocessing": (
        r"\b(?:normalize|normalization|clean_text"
        r"|preprocess|casefold|lowercase)\b"
    ),
    "label_mapping": (
        r"\b(?:label2id|id2label|label_mapping"
        r"|label_map|class_to_id)\b"
    ),
    "model": (
        r"DistilBertForSequenceClassification"
        r"|AutoModelForSequenceClassification"
        r"|distilbert_seed42|distilbert-base"
    ),
    "training": (
        r"\b(?:TrainingArguments|Trainer|train_test_split"
        r"|num_train_epochs|learning_rate|data_seed)\b"
    ),
    "evaluation": (
        r"\b(?:predict|inference|eval_dataset"
        r"|classification_report|macro_f1)\b"
    ),
    "checkpoint": (
        r"save_pretrained|from_pretrained"
        r"|checkpoint|model\.safetensors"
    ),
}

COMPILED = {
    name: re.compile(pattern, flags=re.IGNORECASE)
    for name, pattern in PATTERNS.items()
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def skipped(path):
    try:
        parts = path.relative_to(ROOT).parts
    except ValueError:
        return True

    lowercase_parts = [
        part.casefold() for part in parts
    ]

    if any(
        part in SKIP_DIRS
        for part in lowercase_parts
    ):
        return True

    relative = "/".join(lowercase_parts)

    if any(
        relative.startswith(prefix)
        for prefix in SKIP_DIRS
        if "/" in prefix
    ):
        return True

    return False



def iter_candidate_files():
    count = 0

    for current, dirs, files in os.walk(
        ROOT, followlinks=False
    ):
        directory = Path(current)

        dirs[:] = [
            name for name in dirs
            if not skipped(directory / name)
            and not name.startswith(".")
        ]

        for filename in files:
            path = directory / filename

            if skipped(path):
                continue

            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            if path.stat().st_size > MAX_FILE_BYTES:
                continue

            count += 1

            if count > MAX_FILES:
                raise RuntimeError(
                    "Search file limit reached."
                )

            yield path



def extract_lines(path):
    if path.suffix.lower() == ".ipynb":
        try:
            notebook = json.loads(
                path.read_text(encoding="utf-8")
            )

            lines = []

            for i, cell in enumerate(
                notebook.get("cells", [])
            ):
                if cell.get("cell_type") != "code":
                    continue

                source = cell.get("source", [])

                if isinstance(source, list):
                    source = "".join(source)

                for n, line in enumerate(
                    source.splitlines(), 1
                ):
                    lines.append(
                        (f"cell{i}:line{n}", line)
                    )

            return lines

        except (ValueError, UnicodeError):
            return []

    try:
        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )

    except OSError:
        return []

    return [
        (str(i), line)
        for i, line in enumerate(
            text.splitlines(), 1
        )
    ]


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 35")
    print("TRAINING AND PREPROCESSING EVIDENCE RECOVERY")
    print("=" * 72)

    if not SCRIPT34.is_file():
        raise FileNotFoundError(SCRIPT34)

    audit34 = json.loads(
        SCRIPT34.read_text(encoding="utf-8")
    )

    if not audit34.get(
        "checkpoint_unchanged_since_script33"
    ):
        raise ValueError(
            "Script 34 did not verify checkpoint integrity"
        )

    matches = []
    file_inventory = []

    scanned = 0
    matched_files = 0

    for path in iter_candidate_files():
        scanned += 1

        lines = extract_lines(path)
        file_matches = []

        for line_number, line in lines:
            categories = [
                name
                for name, pattern in COMPILED.items()
                if pattern.search(line)
            ]

            if not categories:
                continue

            file_matches.append({
                "file": str(path.relative_to(ROOT)),
                "line": line_number,
                "categories": "|".join(categories),
                "evidence": line.strip()[:650],
            })

            if len(file_matches) >= MAX_MATCHES_PER_FILE:
                break

        if not file_matches:
            continue

        matched_files += 1

        matches.extend(file_matches)

        file_inventory.append({
            "file": str(path.relative_to(ROOT)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "matches": len(file_matches),
            "categories": "|".join(sorted({
                category
                for row in file_matches
                for category in row["categories"].split("|")
            })),
        })

        if len(matches) > MAX_MATCHES:
            raise RuntimeError(
                "Evidence match limit reached. "
                "Reduce search scope."
            )

    match_columns = [
        "file", "line", "categories", "evidence"
    ]

    inventory_columns = [
        "file", "size_bytes", "sha256",
        "matches", "categories"
    ]

    match_df = pd.DataFrame(
        matches, columns=match_columns
    )

    file_df = pd.DataFrame(
        file_inventory,
        columns=inventory_columns
    )

    if not match_df.empty:
        match_df = match_df.sort_values(
            ["file", "line"]
        )

    if not file_df.empty:
        file_df = file_df.sort_values(
            "matches", ascending=False
        )

    # Discovery does not establish an authoritative
    # setting. Conflicting experiments may exist.
    categories = {
        name: sum(
            name in row["categories"].split("|")
            for row in matches
        )
        for name in PATTERNS
    }

    evidence_for_max_length = (
        match_df.loc[
            match_df["categories"].str.contains(
                "max_length", regex=False
            )
        ].copy()
        if not match_df.empty
        else pd.DataFrame(columns=match_columns)
    )

    metadata = {
        "script": "35_recover_training_preprocessing",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "script34_sha256": sha256(SCRIPT34),
        "files_scanned": scanned,
        "matched_files": matched_files,
        "matching_lines": len(match_df),
        "category_match_counts": categories,
        "max_length_evidence_lines": len(
            evidence_for_max_length
        ),
        "original_training_settings_verified": False,
        "original_preprocessing_verified": False,
        "checkpoint_training_identity_verified": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "limitations": [
            "Search is bounded by path and file-size filters.",
            "Matching code may belong to unrelated experiments.",
            "Code lines are evidence candidates, not "
            "proof of execution during the frozen run.",
            "Notebook outputs are not executed or inspected.",
            "Original preprocessing settings require "
            "manual provenance reconciliation.",
        ],
    }

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    outputs = [
        OUT_MATCHES,
        OUT_FILES,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output exists: {path}"
            )

    match_df.to_csv(
        OUT_MATCHES, index=False
    )

    file_df.to_csv(
        OUT_FILES, index=False
    )

    OUT_JSON.write_text(
        json.dumps(
            metadata, indent=2
        ) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "SCRIPT 35: TRAINING PREPROCESSING RECOVERY",
        "=" * 72,
        "",
        f"Files scanned: {scanned}",
        f"Files with matches: {matched_files}",
        f"Matching lines: {len(match_df)}",
        "",
        "CATEGORY MATCH COUNTS",
        json.dumps(categories, indent=2),
        "",
        "TOP MATCHED FILES",
        file_df.head(20).to_string(index=False),
        "",
        "MAX LENGTH EVIDENCE",
        evidence_for_max_length[
            ["file", "line", "evidence"]
        ].head(40).to_string(index=False),
        "",
        "RESEARCH STATUS",
        "Training settings: EVIDENCE DISCOVERY ONLY",
        "Preprocessing: NOT VERIFIED",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\nDISCOVERY SUMMARY")
    print("Files scanned:", scanned)
    print("Files with matches:", matched_files)
    print("Matching lines:", len(match_df))

    print("\nEVIDENCE CATEGORIES")
    for category, count in categories.items():
        print(f"{category}: {count}")

    print("\nTOP MATCHED FILES")
    print(file_df.head(15).to_string(index=False))

    print("\nMAXIMUM-LENGTH EVIDENCE")
    print(
        evidence_for_max_length[
            ["file", "line", "evidence"]
        ].head(20).to_string(index=False)
    )

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Training evidence: SEARCH COMPLETED")
    print("Configuration verification: PENDING")
    print("Classifier inference: NO")
    print("Model training: NO")
    print("External evaluation: NOT APPROVED")

    print("\nScript 35 completed.")


if __name__ == "__main__":
    main()
