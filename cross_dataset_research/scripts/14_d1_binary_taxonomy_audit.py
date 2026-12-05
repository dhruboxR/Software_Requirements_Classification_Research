
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 14: D1 BINARY TAXONOMY AND CANDIDATE AUDIT

Uses published PROMISE category conventions:
F -> FR
Other 11 PROMISE classes -> NFR

This is a proposed category-level interpretation,
not an independently verified record-level annotation.

Inputs are read-only.
No evaluation manifest, training, or inference.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

SCREEN = (
    TABLES / "11_d1_candidate_screening_flags.csv"
)
PROJECT = (
    TABLES / "12_d1_project_risk_flags.csv"
)
SPLIT = (
    TABLES / "13_d1_split_project_risk_flags.csv"
)

CATEGORY_NAMES = {
    "F": "Functional",
    "A": "Availability",
    "FT": "Fault tolerance",
    "L": "Legal",
    "LF": "Look and feel",
    "MN": "Maintainability",
    "O": "Operational",
    "PE": "Performance",
    "PO": "Portability",
    "SC": "Scalability",
    "SE": "Security",
    "US": "Usability",
}

EXPECTED_TOTAL = 979
EXPECTED_SCREENED = 787
EXPECTED_NO_SHARED_D2 = 476


def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def file_hash(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def boolean(value):
    value = str(value).strip().casefold()

    if value == "true":
        return True

    if value == "false":
        return False

    raise ValueError(
        f"Invalid boolean value: {value}"
    )


def check_ids(frame, column, name):
    values = frame[column].str.strip()

    if values.eq("").any() or values.duplicated().any():
        raise ValueError(
            f"{name}: invalid record identifiers"
        )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 14")
    print("D1 BINARY TAXONOMY AND CANDIDATE AUDIT")
    print("=" * 72)

    screen = read(SCREEN)
    project = read(PROJECT)
    split = read(SPLIT)

    required_screen = {
        "requirement_id",
        "unified_label",
        "original_labels",
        "label_status",
        "preliminary_candidate",
    }

    required_project = {
        "requirement_id",
        "shared_project_detected",
    }

    required_split = {
        "requirement_id",
        "project_overlap_train",
        "project_overlap_validation",
        "project_overlap_test",
        "project_overlap_other_d2",
        "project_overlap_any_d2",
        "risk_status",
    }

    for name, frame, required in [
        ("Script 11", screen, required_screen),
        ("Script 12", project, required_project),
        ("Script 13", split, required_split),
    ]:
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name}: missing columns {sorted(missing)}"
            )

        check_ids(frame, "requirement_id", name)

    if len(screen) != EXPECTED_TOTAL:
        raise ValueError("Unexpected D1 size")

    if set(screen["requirement_id"]) != set(
        project["requirement_id"]
    ):
        raise ValueError("Script 12 ID coverage mismatch")

    df = screen.merge(
        project[
            [
                "requirement_id",
                "shared_project_detected",
            ]
        ],
        on="requirement_id",
        validate="one_to_one",
    )

    if len(split) != EXPECTED_SCREENED:
        raise ValueError(
            "Script 13 candidate count changed"
        )

    screened_ids = set(
        df.loc[
            df["preliminary_candidate"].map(boolean),
            "requirement_id",
        ]
    )

    if screened_ids != set(split["requirement_id"]):
        raise ValueError(
            "Script 13 does not cover exactly "
            "the Script 11 candidates"
        )

    df = df.merge(
        split,
        on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    df["is_candidate"] = (
        df["preliminary_candidate"].map(boolean)
    )

    df["shared_project_any_d2"] = (
        df["shared_project_detected"].map(boolean)
    )

    # Verify that the project overlap flags agree
    # between the previous audit stages.
    candidate = df.loc[df["is_candidate"]].copy()

    if not all(
        boolean(a) == boolean(b)
        for a, b in zip(
            candidate["shared_project_detected"],
            candidate["project_overlap_any_d2"],
        )
    ):
        raise ValueError(
            "Scripts 12 and 13 disagree on project overlap"
        )

    # Proposed taxonomy interpretation only.
    def map_category(row):
        if not row["is_candidate"]:
            return "NOT_SCREENED_IN"

        code = str(row["original_labels"]).strip()

        if code not in CATEGORY_NAMES:
            return "UNRECOGNIZED_CATEGORY"

        return "FR" if code == "F" else "NFR"

    df["proposed_binary_label"] = df.apply(
        map_category, axis=1
    )

    df["no_detected_shared_d2_project"] = (
        df["is_candidate"]
        & ~df["shared_project_any_d2"]
    )

    candidates = df.loc[
        df["is_candidate"]
    ].copy()

    lower_risk = df.loc[
        df["no_detected_shared_d2_project"]
    ].copy()

    if len(candidates) != EXPECTED_SCREENED:
        raise ValueError("Screened count changed")

    if len(lower_risk) != EXPECTED_NO_SHARED_D2:
        raise ValueError("Project screening count changed")

    if candidates["proposed_binary_label"].isin(
        {"UNRECOGNIZED_CATEGORY"}
    ).any():
        raise ValueError(
            "An eligible candidate has an unknown category"
        )

    # All screened records should have agreed original
    # source annotations from Script 11.
    if not candidates["label_status"].eq(
        "ORIGINAL_LABEL_AGREES"
    ).all():
        raise ValueError(
            "Candidates contain unresolved label disagreements"
        )

    # Per-category distribution.
    category_rows = []

    for code, name in CATEGORY_NAMES.items():
        category_rows.append({
            "original_code": code,
            "category_name": name,
            "proposed_binary_label": (
                "FR" if code == "F" else "NFR"
            ),
            "preliminary_candidates": int(
                candidates["original_labels"].eq(code).sum()
            ),
            "no_detected_shared_d2_project": int(
                lower_risk["original_labels"].eq(code).sum()
            ),
        })

    categories = pd.DataFrame(category_rows)

    # Proposed binary balance.
    balance = pd.DataFrame([
        {
            "pool": pool_name,
            "proposed_label": label,
            "records": int(
                frame["proposed_binary_label"].eq(label).sum()
            ),
            "pool_size": len(frame),
        }
        for pool_name, frame in [
            ("PRELIMINARY", candidates),
            ("NO_DETECTED_SHARED_D2_PROJECT", lower_risk),
        ]
        for label in ["FR", "NFR"]
    ])

    balance["percentage"] = (
        balance["records"]
        / balance["pool_size"]
        * 100
    ).round(4)

    if (
        balance.groupby("pool")["records"].sum().to_dict()
        != {
            "PRELIMINARY": EXPECTED_SCREENED,
            "NO_DETECTED_SHARED_D2_PROJECT": (
                EXPECTED_NO_SHARED_D2
            ),
        }
    ):
        raise ValueError("Binary balance does not reconcile")

    # Record-level research flags, without requirement text.
    flags = df[
        [
            "requirement_id",
            "unified_label",
            "original_labels",
            "label_status",
            "is_candidate",
            "shared_project_any_d2",
            "no_detected_shared_d2_project",
            "proposed_binary_label",
        ]
    ].copy()

    flags["binary_annotation_verified"] = False
    flags["semantic_independence_verified"] = False
    flags["external_test_approved"] = False

    # Full category review dictionary.
    dictionary = pd.DataFrame([
        {
            "original_code": code,
            "category_name": name,
            "published_taxonomy_group": (
                "Functional"
                if code == "F"
                else "Non-functional"
            ),
            "proposed_binary_label": (
                "FR" if code == "F" else "NFR"
            ),
            "individual_requirements_verified": False,
            "approval_status": "REQUIRES_FINAL_PROTOCOL",
        }
        for code, name in CATEGORY_NAMES.items()
    ])

    results = {
        "original_d1_records": len(df),
        "preliminary_candidates": len(candidates),
        "candidates_without_detected_d2_project_overlap": (
            len(lower_risk)
        ),
        "fr_nfr_category_convention_documented": True,
        "individual_binary_annotations_verified": False,
        "semantic_independence_verified": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    paths = {
        "dictionary": (
            TABLES / "14_promise_category_dictionary.csv"
        ),
        "categories": (
            TABLES / "14_d1_candidate_category_balance.csv"
        ),
        "balance": (
            TABLES / "14_d1_proposed_binary_balance.csv"
        ),
        "flags": (
            TABLES / "14_d1_binary_taxonomy_flags.csv"
        ),
        "metadata": (
            REPORTS / "14_d1_binary_taxonomy.json"
        ),
        "report": (
            REPORTS / "14_d1_binary_taxonomy_report.txt"
        ),
    }

    dictionary.to_csv(
        paths["dictionary"], index=False
    )
    categories.to_csv(
        paths["categories"], index=False
    )
    balance.to_csv(
        paths["balance"], index=False
    )
    flags.to_csv(
        paths["flags"], index=False
    )

    metadata = {
        "script": "14_d1_binary_taxonomy_audit",
        "input_sha256": {
            str(path): file_hash(path)
            for path in [SCREEN, PROJECT, SPLIT]
        },
        "taxonomy_references": [
            "https://github.com/quality-attributes/datasets",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC8535052/",
        ],
        "results": results,
        "limitations": [
            "PROMISE category codes have a documented "
            "binary interpretation.",
            "Record-level labels are not independently adjudicated.",
            "Project non-overlap is only a detected-risk criterion.",
            "Near-duplicate and semantic overlap remain unaudited.",
            "No external evaluation set is approved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "D1 BINARY TAXONOMY AUDIT",
        "=" * 72,
        "",
        "CATEGORY DISTRIBUTION",
        categories.to_string(index=False),
        "",
        "PROPOSED BINARY BALANCE",
        balance.to_string(index=False),
        "",
        "RESEARCH STATUS",
        json.dumps(results, indent=2),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nPROMISE CATEGORY DISTRIBUTION")
    print(categories.to_string(index=False))

    print("\nPROPOSED FR/NFR BALANCE")
    print(balance.to_string(index=False))

    print("\nRESEARCH STATUS")
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nScript 14 completed.")


if __name__ == "__main__":
    main()
