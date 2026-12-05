
#!/usr/bin/env python3
"""
SCRIPT 30: D1 EXTERNAL EVALUATION READINESS

Document frozen evidence and screening policy.

Primary diagnostic screening scenario:
P3: Exclude any assessed SAME, MATERIAL, or RELATED
requirement pair.

Not an approved external benchmark.
No model training, inference, or test-set modification.
"""

from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"
CONFIGS = ROOT / "cross_dataset_research/configs"

FLAGS = TABLES / "29_d1_candidate_risk_flags.csv"
PAIRS = TABLES / "29_d1_all_pair_assessments.csv"
SENSITIVITY = TABLES / "29_d1_policy_sensitivity.csv"

INPUTS = [FLAGS, PAIRS, SENSITIVITY]

POLICY_COLUMN = (
    "diagnostic_excluded_P3_EXCLUDE_ALL_RELATED"
)


def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path, dtype="string", keep_default_na=False
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def to_bool(value):
    value = str(value).strip().lower()

    if value == "true":
        return True
    if value == "false":
        return False

    raise ValueError(f"Invalid boolean value: {value}")


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 30")
    print("D1 EXTERNAL EVALUATION READINESS AUDIT")
    print("=" * 72)

    flags = read(FLAGS)
    pairs = read(PAIRS)
    sensitivity = read(SENSITIVITY)

    required = {
        "requirement_id",
        "proposed_binary_label",
        "candidate_risk",
        "reviewed",
        POLICY_COLUMN,
    }

    if required - set(flags.columns):
        raise ValueError("Missing Script 29 flag columns")

    if len(flags) != 476 or len(pairs) != 191:
        raise ValueError("Unexpected audit sizes")

    if flags["requirement_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    risks = {
        "SAME_REQUIREMENT": 47,
        "RELATED_MATERIAL_DIFFERENCE": 50,
        "RELATED_DISTINCT_REQUIREMENT": 11,
        "UNRELATED": 7,
        "NOT_REVIEWED": 361,
    }

    if flags["candidate_risk"].value_counts().to_dict() != risks:
        raise ValueError("Candidate risk counts changed")

    flags = flags.copy()

    flags["_excluded"] = flags[
        POLICY_COLUMN
    ].map(to_bool)

    flags["_reviewed"] = flags["reviewed"].map(to_bool)

    expected_excluded = flags["candidate_risk"].isin([
        "SAME_REQUIREMENT",
        "RELATED_MATERIAL_DIFFERENCE",
        "RELATED_DISTINCT_REQUIREMENT",
    ])

    # Compare actual Boolean values explicitly.
    mismatch = (
        flags["_excluded"].to_numpy(dtype=bool)
        != expected_excluded.to_numpy(dtype=bool)
    )

    if mismatch.any():
        differences = flags.loc[
            mismatch,
            [
                "requirement_id",
                "candidate_risk",
                POLICY_COLUMN,
            ],
        ]

        print("\nP3 POLICY FLAG MISMATCHES")
        print(differences.to_string(index=False))

        raise ValueError(
            f"P3 policy mismatch in {int(mismatch.sum())} records"
        )

    excluded = flags["_excluded"]
    retained = ~excluded

    if (
        int(excluded.sum()) != 108
        or int(retained.sum()) != 368
        or int((retained & ~flags["_reviewed"]).sum()) != 361
    ):
        raise ValueError("Policy accounting mismatch")

    selected_policy = sensitivity.loc[
        sensitivity["policy"].eq(
            "P3_EXCLUDE_ALL_RELATED"
        )
    ]

    if len(selected_policy) != 1:
        raise ValueError("Missing primary screening scenario")

    if (
        int(selected_policy.iloc[0]["excluded"]) != 108
        or int(selected_policy.iloc[0]["retained"]) != 368
    ):
        raise ValueError("Sensitivity summary disagreement")

    retained_classes = (
        flags.loc[retained, "proposed_binary_label"]
        .value_counts().to_dict()
    )

    if retained_classes != {"FR": 148, "NFR": 220}:
        raise ValueError("Retained class counts changed")

    gates = [
        {
            "gate": "Original D1 provenance screening",
            "status": "COMPLETED_WITH_LIMITATIONS",
            "detail": "PROMISE text matching and project audit",
        },
        {
            "gate": "Frozen D2 separation",
            "status": "SCREENED_NOT_PROVEN",
            "detail": "Detected project overlap screened; "
                      "full provenance unresolved",
        },
        {
            "gate": "Exact text overlap",
            "status": "COMPLETED",
            "detail": "Earlier normalized-text screening",
        },
        {
            "gate": "Lexical and embedding retrieval",
            "status": "COMPLETED",
            "detail": "Two exploratory retrieval methods",
        },
        {
            "gate": "AI-assisted semantic assessment",
            "status": "PARTIAL",
            "detail": "115 unique candidates; "
                      "191 pairs; no human validation",
        },
        {
            "gate": "Unreviewed candidates",
            "status": "UNRESOLVED",
            "detail": "361 retained candidates not assessed",
        },
        {
            "gate": "Binary label taxonomy",
            "status": "PROVISIONAL",
            "detail": "PROMISE categories mapped to FR/NFR; "
                      "semantic correctness not adjudicated",
        },
        {
            "gate": "Full semantic independence",
            "status": "NOT_VERIFIED",
            "detail": "Top-k retrieval cannot prove absence "
                      "of equivalent requirements",
        },
        {
            "gate": "External evaluation protocol",
            "status": "NOT_APPROVED",
            "detail": "No external classifier inference",
        },
    ]

    readiness = pd.DataFrame(gates)

    configuration = {
        "protocol": "D1_SCREENING_PROTOCOL_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "type": "DIAGNOSTIC_SCREENING_ONLY",
        "primary_scenario": "P3_EXCLUDE_ALL_RELATED",
        "starting_candidates": 476,
        "excluded": 108,
        "retained": 368,
        "retained_fr": 148,
        "retained_nfr": 220,
        "reviewed_candidates": 115,
        "assessed_pairs": 191,
        "unreviewed_retained": 361,
        "retained_independence_verified": False,
        "all_labels_adjudicated": False,
        "external_test_approved": False,
        "classifier_inference_allowed": False,
        "model_selection_on_external_data_allowed": False,
        "input_sha256": {
            str(path): sha256(path) for path in INPUTS
        },
        "limitations": [
            "AI semantic assessments are provisional.",
            "No independent human review was conducted.",
            "Original project independence is not proven.",
            "The 361 unreviewed candidates remain unresolved.",
            "Only retrieved nearest neighbors were assessed.",
            "P3 produces a screening pool, not a test set.",
        ],
    }

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)

    paths = {
        "gates": TABLES / "30_d1_readiness_gates.csv",
        "candidate_status":
            TABLES / "30_d1_screening_status.csv",
        "config":
            CONFIGS / "30_d1_screening_protocol_v1.json",
        "report":
            REPORTS / "30_d1_evaluation_readiness.txt",
    }

    for path in paths.values():
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    status = flags[
        [
            "requirement_id",
            "proposed_binary_label",
            "candidate_risk",
        ]
    ].copy()

    status["p3_screened_out"] = excluded
    status["p3_diagnostic_retained"] = retained
    status["reviewed"] = flags["_reviewed"]
    status["independence_verified"] = False
    status["external_test_approved"] = False

    readiness.to_csv(paths["gates"], index=False)
    status.to_csv(paths["candidate_status"], index=False)

    paths["config"].write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )

    report = [
        "D1 EXTERNAL EVALUATION READINESS",
        "=" * 72,
        "",
        "SCREENING COUNTS",
        f"Starting pool: 476",
        f"P3 excluded: {int(excluded.sum())}",
        f"P3 diagnostic retained: {int(retained.sum())}",
        f"Retained FR: {retained_classes['FR']}",
        f"Retained NFR: {retained_classes['NFR']}",
        "Unreviewed retained: 361",
        "",
        "READINESS GATES",
        readiness.to_string(index=False),
        "",
        "CONCLUSION",
        "Screening protocol recorded.",
        "External evaluation NOT APPROVED.",
        "Semantic independence NOT VERIFIED.",
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nPRIMARY SCREENING SCENARIO")
    print("Starting pool:", len(flags))
    print("Screened out:", int(excluded.sum()))
    print("Diagnostic retained:", int(retained.sum()))
    print("Retained FR:", retained_classes["FR"])
    print("Retained NFR:", retained_classes["NFR"])
    print("Unreviewed retained: 361")

    print("\nREADINESS GATES")
    print(readiness.to_string(index=False))

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Screening protocol: RECORDED")
    print("External test set: NOT APPROVED")
    print("Classifier training: NO")
    print("Classifier inference: NO")

    print("\nScript 30 completed.")


if __name__ == "__main__":
    main()

