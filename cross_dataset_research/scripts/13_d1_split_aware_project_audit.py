
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
Script 13: D1 Split-Aware Project Contamination Audit

Separates original PROMISE project overlap with:
- Frozen D2 training split
- Frozen D2 validation split
- Frozen D2 held-out test split
- D2 records outside the frozen manifest

This is a diagnostic audit only.
No data selection, relabeling, training or inference.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

DATA = (
    ROOT / "A Unified Multi-Source Dataset of Software Require"
)

COMBINED = DATA / (
    "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

REFERENCE = (
    ROOT / "dataset_exploration/outputs/tables"
    / "18_promise_parsed_reference.csv"
)

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

SCRIPT11 = (
    ROOT / "cross_dataset_research/outputs/tables"
    / "11_d1_candidate_screening_flags.csv"
)

SCRIPT12 = (
    ROOT / "cross_dataset_research/outputs/tables"
    / "12_d1_project_risk_flags.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_SPLITS = {
    "train": 3378,
    "validation": 728,
    "test": 727,
}


def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def normalize(value):
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).strip()

    pairs = {
        ("'", "'"),
        ('"', '"'),
        ("‘", "’"),
        ("“", "”"),
    }

    if len(text) >= 2:
        if (text[0], text[-1]) in pairs:
            text = text[1:-1].strip()

    return re.sub(r"\s+", " ", text).casefold()


def split_tokens(value):
    return {
        part.strip()
        for part in str(value).split("|")
        if part.strip()
    }


def signature(values):
    return "|".join(sorted(values))


def bool_value(value):
    token = str(value).strip().lower()

    if token == "true":
        return True

    if token == "false":
        return False

    raise ValueError(f"Invalid boolean value: {value}")


def require(frame, columns, name):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 13")
    print("D1 SPLIT-AWARE PROJECT CONTAMINATION AUDIT")
    print("=" * 72)

    raw = read(COMBINED)
    reference = read(REFERENCE)
    frozen = read(FROZEN)
    screen = read(SCRIPT11)
    projects = read(SCRIPT12)

    require(raw, [ID, TEXT, "Datasets"], "Combined")
    require(
        reference,
        ["normalized_text", "original_project_id"],
        "PROMISE reference",
    )
    require(frozen, [TEXT, "split"], "Frozen D2")
    require(
        screen,
        ["requirement_id", "preliminary_candidate"],
        "Script 11",
    )
    require(
        projects,
        [
            "requirement_id",
            "original_project_ids",
            "shared_project_detected",
        ],
        "Script 12",
    )

    d1 = raw.loc[
        raw["Datasets"].str.strip().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().eq("D2")
    ].copy()

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError("Unexpected source counts")

    if len(frozen) != sum(EXPECTED_SPLITS.values()):
        raise ValueError("Frozen manifest size differs")

    frozen = frozen.copy()
    frozen["_split"] = (
        frozen["split"].str.strip().str.lower()
    )

    if frozen["_split"].value_counts().to_dict() != EXPECTED_SPLITS:
        raise ValueError("Frozen split distribution changed")

    for name, frame, column in [
        ("D1", d1, ID),
        ("Script 11", screen, "requirement_id"),
        ("Script 12", projects, "requirement_id"),
    ]:
        keys = frame[column].str.strip()
        if keys.eq("").any() or keys.duplicated().any():
            raise ValueError(f"{name}: invalid identifiers")

    expected_ids = set(d1[ID])

    if (
        set(screen["requirement_id"]) != expected_ids
        or set(projects["requirement_id"]) != expected_ids
    ):
        raise ValueError("D1 record coverage mismatch")

    # --------------------------------------------------
    # Build original PROMISE project index
    # --------------------------------------------------

    ref_index = defaultdict(set)

    for _, row in reference.iterrows():
        key = normalize(row["normalized_text"])
        project = str(row["original_project_id"]).strip()

        if key and project:
            ref_index[key].add(project)

    def recover_projects(text):
        return ref_index.get(normalize(text), set())

    # --------------------------------------------------
    # Recover projects for each frozen partition
    # --------------------------------------------------

    frozen_project_sets = {}

    frozen_match_counts = {}

    for split in EXPECTED_SPLITS:
        subset = frozen.loc[
            frozen["_split"].eq(split)
        ]

        discovered = set()
        matched_rows = 0

        for value in subset[TEXT]:
            matches = recover_projects(value)

            if matches:
                matched_rows += 1
                discovered.update(matches)

        frozen_project_sets[split] = discovered
        frozen_match_counts[split] = matched_rows

    # --------------------------------------------------
    # D2 source-project reference
    # --------------------------------------------------

    d2_project_set = set()
    d2_matched_rows = 0

    for value in d2[TEXT]:
        matches = recover_projects(value)

        if matches:
            d2_matched_rows += 1
            d2_project_set.update(matches)

    frozen_texts = {
        normalize(value) for value in frozen[TEXT]
    }

    # Membership here is text-based, not a unique row-ID
    # linkage. D2 records with duplicate text can remain
    # ambiguous about their exact manifest membership.
    other_d2_project_set = set()
    other_d2_matched_rows = 0

    for value in d2[TEXT]:
        if normalize(value) in frozen_texts:
            continue

        matches = recover_projects(value)

        if matches:
            other_d2_matched_rows += 1
            other_d2_project_set.update(matches)

    # --------------------------------------------------
    # Join D1 screening and prior project evidence
    # --------------------------------------------------

    screened = screen[
        ["requirement_id", "preliminary_candidate"]
    ].copy()

    previous = projects[
        [
            "requirement_id",
            "original_project_ids",
            "shared_project_detected",
        ]
    ].copy()

    d1 = d1.merge(
        screened,
        left_on=ID,
        right_on="requirement_id",
        validate="one_to_one",
    ).merge(
        previous,
        on="requirement_id",
        validate="one_to_one",
    )

    d1["candidate"] = (
        d1["preliminary_candidate"].map(bool_value)
    )

    d1["original_projects_recomputed"] = (
        d1[TEXT].map(
            lambda t: signature(recover_projects(t))
        )
    )

    if not (
        d1["original_projects_recomputed"]
        == d1["original_project_ids"]
    ).all():
        raise ValueError(
            "Source project recovery disagrees with Script 12"
        )

    for split in EXPECTED_SPLITS:
        d1[f"project_overlap_{split}"] = (
            d1["original_project_ids"].map(
                lambda value: bool(
                    split_tokens(value)
                    & frozen_project_sets[split]
                )
            )
        )

    d1["project_overlap_other_d2"] = (
        d1["original_project_ids"].map(
            lambda value: bool(
                split_tokens(value) & other_d2_project_set
            )
        )
    )

    d1["project_overlap_any_d2"] = (
        d1["original_project_ids"].map(
            lambda value: bool(
                split_tokens(value) & d2_project_set
            )
        )
    )

    prior_flag = (
        d1["shared_project_detected"].map(bool_value)
    )

    if not (
        prior_flag == d1["project_overlap_any_d2"]
    ).all():
        raise ValueError(
            "Any-D2 project overlap disagrees with Script 12"
        )

    candidates = d1.loc[d1["candidate"]].copy()

    if len(candidates) != 787:
        raise ValueError("Preliminary candidate count changed")

    candidates["overlap_model_development"] = (
        candidates["project_overlap_train"]
        | candidates["project_overlap_validation"]
    )

    candidates["no_detected_split_project_overlap"] = ~(
        candidates["project_overlap_train"]
        | candidates["project_overlap_validation"]
        | candidates["project_overlap_test"]
    )

    def risk_status(row):
        if row["project_overlap_train"]:
            return "SHARES_FROZEN_TRAIN_PROJECT"
        if row["project_overlap_validation"]:
            return "SHARES_FROZEN_VALIDATION_PROJECT"
        if row["project_overlap_test"]:
            return "SHARES_FROZEN_TEST_PROJECT_ONLY"
        if row["project_overlap_other_d2"]:
            return "SHARES_OTHER_D2_PROJECT_ONLY"
        return "NO_SHARED_D2_PROJECT_DETECTED"

    candidates["risk_status"] = candidates.apply(
        risk_status, axis=1
    )

    status = (
        candidates.groupby("risk_status")
        .size()
        .reset_index(name="records")
        .sort_values("records", ascending=False)
    )

    overlap_summary = pd.DataFrame([
        {
            "split": split,
            "frozen_rows": EXPECTED_SPLITS[split],
            "frozen_rows_matching_promise": frozen_match_counts[split],
            "distinct_original_promise_projects": len(
                frozen_project_sets[split]
            ),
            "d1_candidates_sharing_project": int(
                candidates[f"project_overlap_{split}"].sum()
            ),
        }
        for split in EXPECTED_SPLITS
    ])

    record_flags = candidates[
        [
            ID,
            "original_project_ids",
            "project_overlap_train",
            "project_overlap_validation",
            "project_overlap_test",
            "project_overlap_other_d2",
            "project_overlap_any_d2",
            "overlap_model_development",
            "no_detected_split_project_overlap",
            "risk_status",
        ]
    ].rename(columns={ID: "requirement_id"}).copy()

    record_flags["independence_approved"] = False
    record_flags["external_test_approved"] = False

    results = {
        "preliminary_candidates": len(candidates),
        "d2_records_matched_to_promise": d2_matched_rows,
        "distinct_projects_any_d2": len(d2_project_set),
        "candidates_sharing_frozen_train_project": int(
            candidates["project_overlap_train"].sum()
        ),
        "candidates_sharing_frozen_validation_project": int(
            candidates["project_overlap_validation"].sum()
        ),
        "candidates_sharing_frozen_test_project": int(
            candidates["project_overlap_test"].sum()
        ),
        "candidates_sharing_model_development_project": int(
            candidates["overlap_model_development"].sum()
        ),
        "candidates_sharing_any_d2_project": int(
            candidates["project_overlap_any_d2"].sum()
        ),
        "candidates_without_detected_shared_d2_project": int(
            (~candidates["project_overlap_any_d2"]).sum()
        ),
        "other_d2_rows_matching_promise_by_text_screen": (
            other_d2_matched_rows
        ),
        "project_independence_approved": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    paths = {
        "status": TABLES / "13_d1_split_project_risk_summary.csv",
        "coverage": TABLES / "13_d2_split_promise_coverage.csv",
        "records": TABLES / "13_d1_split_project_risk_flags.csv",
        "metadata": REPORTS / "13_d1_split_project_audit.json",
        "report": REPORTS / "13_d1_split_project_audit_report.txt",
    }

    status.to_csv(paths["status"], index=False)
    overlap_summary.to_csv(paths["coverage"], index=False)
    record_flags.to_csv(paths["records"], index=False)

    metadata = {
        "script": "13_d1_split_aware_project_audit",
        "input_sha256": {
            str(path): sha256(path)
            for path in [
                COMBINED, REFERENCE, FROZEN,
                SCRIPT11, SCRIPT12
            ]
        },
        "results": results,
        "limitations": [
            "Original projects are recovered by text matching.",
            "Some frozen requirements lack PROMISE provenance.",
            "Multiple splits may share a source project.",
            "Risk-status groups use precedence and are exclusive.",
            "Other-D2 membership uses text comparison, not row IDs.",
            "No detected overlap does not prove independence.",
            "No FR/NFR label mapping or external evaluation is approved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    paths["report"].write_text(
        "\n".join([
            "SCRIPT 13: D1 SPLIT-AWARE PROJECT AUDIT",
            "=" * 72,
            "",
            "CANDIDATE PROJECT RISK",
            status.to_string(index=False),
            "",
            "FROZEN SPLIT COVERAGE",
            overlap_summary.to_string(index=False),
            "",
            "OVERALL RESULTS",
            json.dumps(results, indent=2),
            "",
            "LIMITATIONS",
            *metadata["limitations"],
        ]) + "\n",
        encoding="utf-8",
    )

    print("\nCANDIDATE PROJECT RISK")
    print(status.to_string(index=False))

    print("\nFROZEN D2 SPLIT COVERAGE")
    print(overlap_summary.to_string(index=False))

    print("\nOVERALL RESULTS")
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nRESEARCH STATUS")
    print("Split-aware project screening: COMPLETED")
    print("Project independence: NOT APPROVED")
    print("FR/NFR mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nScript 13 completed.")


if __name__ == "__main__":
    main()
