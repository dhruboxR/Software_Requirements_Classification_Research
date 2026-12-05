
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 12: D1 PROJECT-LEVEL INDEPENDENCE AUDIT

Investigates shared original PROMISE project provenance
between preliminary D1 candidates and D2 records.

Uses original PROMISE reference matching.

No changes to datasets, frozen splits, or models.
No automatic exclusion or approval of external tests.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
DATA = ROOT / "A Unified Multi-Source Dataset of Software Require"

COMBINED = DATA / (
    "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

REFERENCE = (
    ROOT / "dataset_exploration/outputs/tables"
    / "18_promise_parsed_reference.csv"
)

SCRIPT10 = (
    ROOT / "cross_dataset_research/outputs/tables"
    / "10_d1_provenance_review.csv"
)

SCRIPT11 = (
    ROOT / "cross_dataset_research/outputs/tables"
    / "11_d1_candidate_screening_flags.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_D1 = 979
EXPECTED_D2 = 4993
EXPECTED_CANDIDATES = 787


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def normalize(text):
    value = unicodedata.normalize(
        "NFKC", str(text)
    ).strip()

    quote_pairs = {
        ("'", "'"),
        ('"', '"'),
        ("‘", "’"),
        ("“", "”"),
    }

    if len(value) >= 2:
        if (value[0], value[-1]) in quote_pairs:
            value = value[1:-1].strip()

    return re.sub(r"\s+", " ", value).casefold()


def tokens(value):
    return {
        token.strip()
        for token in str(value).split("|")
        if token.strip()
    }


def signature(values):
    return "|".join(sorted(values))


def as_bool(value):
    v = str(value).strip().casefold()

    if v == "true":
        return True

    if v == "false":
        return False

    raise ValueError(f"Unexpected boolean value: {value}")


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 12")
    print("D1 PROJECT-LEVEL INDEPENDENCE AUDIT")
    print("=" * 72)

    raw = load(COMBINED)
    original = load(REFERENCE)
    audit10 = load(SCRIPT10)
    audit11 = load(SCRIPT11)

    require(
        raw, [ID, TEXT, "Datasets", "Project ID"],
        "Combined dataset"
    )
    require(
        original,
        ["normalized_text", "original_project_id"],
        "PROMISE reference"
    )
    require(
        audit10,
        ["requirement_id", "original_project_ids"],
        "Script 10"
    )
    require(
        audit11,
        ["requirement_id", "preliminary_candidate"],
        "Script 11"
    )

    d1 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].copy()

    if len(d1) != EXPECTED_D1 or len(d2) != EXPECTED_D2:
        raise ValueError("Original source sizes have changed")

    for name, df, column in [
        ("D1", d1, ID),
        ("Script 10", audit10, "requirement_id"),
        ("Script 11", audit11, "requirement_id"),
    ]:
        ids = df[column].str.strip()

        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError(
                f"{name}: missing or duplicate IDs"
            )

    if (
        set(d1[ID]) != set(audit10["requirement_id"])
        or set(d1[ID]) != set(audit11["requirement_id"])
    ):
        raise ValueError(
            "D1 record identifiers do not reconcile"
        )

    # ----------------------------------------------------
    # Reconstruct original PROMISE project membership
    # ----------------------------------------------------

    original["_norm"] = (
        original["normalized_text"].map(normalize)
    )

    project_index = defaultdict(set)

    for _, row in original.iterrows():
        if row["_norm"]:
            project = str(
                row["original_project_id"]
            ).strip()

            if project:
                project_index[row["_norm"]].add(project)

    # ----------------------------------------------------
    # Identify PROMISE source projects represented in D2
    # ----------------------------------------------------

    d2["_norm"] = d2[TEXT].map(normalize)

    d2["promise_projects"] = d2["_norm"].map(
        lambda key: signature(
            project_index.get(key, set())
        )
    )

    d2["promise_reference_match"] = (
        d2["promise_projects"].ne("")
    )

    d2_project_rows = defaultdict(set)

    for _, row in d2.iterrows():
        for project in tokens(row["promise_projects"]):
            d2_project_rows[project].add(row[ID])

    d2_project_set = set(d2_project_rows)

    # ----------------------------------------------------
    # Join D1 screening and original provenance
    # ----------------------------------------------------

    a10 = audit10[
        ["requirement_id", "original_project_ids"]
    ].copy()

    a11 = audit11[
        ["requirement_id", "preliminary_candidate"]
    ].copy()

    d1 = d1.merge(
        a10,
        left_on=ID,
        right_on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    d1 = d1.merge(
        a11,
        on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    d1["is_candidate"] = (
        d1["preliminary_candidate"].map(as_bool)
    )

    if int(d1["is_candidate"].sum()) != EXPECTED_CANDIDATES:
        raise ValueError("Script 11 candidate count changed")

    d1["_norm"] = d1[TEXT].map(normalize)

    d1["recomputed_original_projects"] = (
        d1["_norm"].map(
            lambda key: signature(
                project_index.get(key, set())
            )
        )
    )

    if not (
        d1["recomputed_original_projects"]
        == d1["original_project_ids"]
    ).all():
        raise ValueError(
            "Reconstructed source project IDs disagree "
            "with Script 10"
        )

    d1["source_project_count"] = (
        d1["original_project_ids"].map(
            lambda v: len(tokens(v))
        )
    )

    d1["shared_promise_projects_with_d2"] = (
        d1["original_project_ids"].map(
            lambda v: signature(
                tokens(v) & d2_project_set
            )
        )
    )

    d1["shared_project_detected"] = (
        d1["shared_promise_projects_with_d2"].ne("")
    )

    d1["ambiguous_original_project"] = (
        d1["source_project_count"].gt(1)
    )

    d1["project_provenance_unresolved"] = (
        d1["source_project_count"].eq(0)
    )

    # These are risk flags, not final exclusions.
    d1["project_independence_approved"] = False
    d1["external_evaluation_approved"] = False

    # ----------------------------------------------------
    # Original project-to-unified D1 project crosswalk
    # ----------------------------------------------------

    project_rows = []

    for project_id, group in d1.groupby("Project ID"):
        source_projects = set()

        for value in group["original_project_ids"]:
            source_projects.update(tokens(value))

        project_rows.append({
            "unified_d1_project_id": project_id,
            "records": len(group),
            "preliminary_candidates": int(
                group["is_candidate"].sum()
            ),
            "distinct_original_projects": len(source_projects),
            "original_project_ids": signature(source_projects),
            "records_with_unresolved_provenance": int(
                group["project_provenance_unresolved"].sum()
            ),
            "records_with_ambiguous_provenance": int(
                group["ambiguous_original_project"].sum()
            ),
            "candidates_sharing_promise_project_with_d2": int(
                (
                    group["is_candidate"]
                    & group["shared_project_detected"]
                ).sum()
            ),
        })

    crosswalk = pd.DataFrame(project_rows).sort_values(
        "unified_d1_project_id"
    )

    # ----------------------------------------------------
    # Candidate-level risk summary
    # ----------------------------------------------------

    candidates = d1.loc[d1["is_candidate"]].copy()

    candidates["review_status"] = "NO_SHARED_PROJECT_DETECTED"

    candidates.loc[
        candidates["shared_project_detected"],
        "review_status",
    ] = "SHARED_PROMISE_PROJECT_WITH_D2"

    candidates.loc[
        candidates["ambiguous_original_project"]
        & ~candidates["shared_project_detected"],
        "review_status",
    ] = "AMBIGUOUS_ORIGINAL_PROJECT"

    candidates.loc[
        candidates["project_provenance_unresolved"],
        "review_status",
    ] = "ORIGINAL_PROJECT_UNRESOLVED"

    summary = (
        candidates.groupby("review_status")
        .size()
        .reset_index(name="records")
        .sort_values("records", ascending=False)
    )

    record_flags = d1[
        [
            ID,
            "Project ID",
            "is_candidate",
            "original_project_ids",
            "source_project_count",
            "shared_promise_projects_with_d2",
            "shared_project_detected",
            "ambiguous_original_project",
            "project_provenance_unresolved",
            "project_independence_approved",
            "external_evaluation_approved",
        ]
    ].rename(columns={
        ID: "requirement_id",
        "Project ID": "unified_d1_project_id",
    })

    d2_source_projects = pd.DataFrame(
        [
            {
                "original_promise_project_id": project,
                "d2_records_matching_this_project": len(ids),
            }
            for project, ids in sorted(d2_project_rows.items())
        ],
        columns=[
            "original_promise_project_id",
            "d2_records_matching_this_project",
        ]
    )

    results = {
        "d1_records": int(len(d1)),
        "preliminary_candidates": int(len(candidates)),
        "d2_records": int(len(d2)),
        "d2_records_matching_promise_reference": int(
            d2["promise_reference_match"].sum()
        ),
        "distinct_promise_projects_observed_in_d2": int(
            len(d2_project_set)
        ),
        "candidates_with_shared_promise_project": int(
            candidates["shared_project_detected"].sum()
        ),
        "candidates_with_ambiguous_source_project": int(
            candidates["ambiguous_original_project"].sum()
        ),
        "candidates_without_source_project_match": int(
            candidates["project_provenance_unresolved"].sum()
        ),
        "candidates_without_detected_shared_project": int(
            (~candidates["shared_project_detected"]).sum()
        ),
        "project_independence_verified": False,
        "fr_nfr_mapping_approved": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    paths = {
        "summary": TABLES / "12_d1_project_risk_summary.csv",
        "crosswalk": TABLES / "12_d1_project_crosswalk.csv",
        "flags": TABLES / "12_d1_project_risk_flags.csv",
        "d2": TABLES / "12_d2_promise_project_coverage.csv",
        "metadata": REPORTS / "12_d1_project_independence.json",
        "report": REPORTS / "12_d1_project_independence_report.txt",
    }

    summary.to_csv(paths["summary"], index=False)
    crosswalk.to_csv(paths["crosswalk"], index=False)
    record_flags.to_csv(paths["flags"], index=False)
    d2_source_projects.to_csv(paths["d2"], index=False)

    metadata = {
        "script": "12_d1_project_independence",
        "input_sha256": {
            "combined": digest(COMBINED),
            "original_promise_reference": digest(REFERENCE),
            "script10": digest(SCRIPT10),
            "script11": digest(SCRIPT11),
        },
        "results": results,
        "limitations": [
            "Only projects recovered through PROMISE text matching "
            "can be compared.",
            "No detected shared project does not prove independence.",
            "Source project identifiers may need further verification.",
            "Semantic near-duplicates have not been evaluated.",
            "No external test set is approved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "CROSS-DATASET RESEARCH - SCRIPT 12",
        "D1 PROJECT-LEVEL INDEPENDENCE AUDIT",
        "=" * 72,
        "",
        "CANDIDATE RISK SUMMARY",
        summary.to_string(index=False),
        "",
        "METRICS",
        json.dumps(results, indent=2),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
        "",
        "No training or inference performed.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nCANDIDATE PROJECT RISK SUMMARY")
    print(summary.to_string(index=False))

    print("\nOVERALL RESULTS")
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Source-project relationships: SCREENED")
    print("Project independence: NOT APPROVED")
    print("FR/NFR mapping: NOT APPROVED")
    print("External evaluation: NOT STARTED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 12 completed.")


if __name__ == "__main__":
    main()
