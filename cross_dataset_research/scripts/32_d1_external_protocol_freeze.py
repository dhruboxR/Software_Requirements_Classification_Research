
#!/usr/bin/env python3
"""
SCRIPT 32: D1 EXTERNAL EVALUATION PROTOCOL FREEZE

Freeze screening evidence, intended evaluation methods,
and unresolved methodological limitations.

This does not approve the external test set and
does not run the frozen DistilBERT classifier.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
RESEARCH = ROOT / "cross_dataset_research"
TABLES = RESEARCH / "outputs/tables"
REPORTS = RESEARCH / "outputs/reports"
CONFIGS = RESEARCH / "configs"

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
    "frozen_d2_manifest": (
        ROOT
        / "dataset_exploration/outputs/validated"
        / "54_d2_v11_frozen_split_manifest.csv"
    ),
}

OUT_MANIFEST = (
    TABLES / "32_d1_external_candidate_manifest.csv"
)
OUT_CONFIG = (
    CONFIGS / "32_d1_external_protocol_v1.json"
)
OUT_REPORT = (
    REPORTS / "32_d1_external_protocol_freeze.txt"
)

ALLOWED_RISKS = {
    "SAME_REQUIREMENT",
    "RELATED_MATERIAL_DIFFERENCE",
    "RELATED_DISTINCT_REQUIREMENT",
    "UNRELATED",
    "NOT_REVIEWED",
}


def read_csv(path):
    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def require_columns(df, columns, source):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(
            f"{source}: missing columns {sorted(missing)}"
        )


def boolean(value):
    token = str(value).strip().lower()
    if token == "true":
        return True
    if token == "false":
        return False
    raise ValueError(f"Invalid boolean: {value}")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 32")
    print("D1 EXTERNAL EVALUATION PROTOCOL FREEZE")
    print("=" * 72)

    for name, path in FILES.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name}: {path}"
            )

    flags = read_csv(FILES["semantic_flags"])
    status = read_csv(FILES["screening_status"])
    provenance = read_csv(FILES["provenance"])
    gates = read_csv(FILES["provenance_gates"])
    issues = read_csv(FILES["provenance_issues"])

    require_columns(
        flags,
        [
            "requirement_id",
            "proposed_binary_label",
            "candidate_risk",
        ],
        "Script 29",
    )
    require_columns(
        status,
        [
            "requirement_id",
            "proposed_binary_label",
            "candidate_risk",
            "p3_screened_out",
            "p3_diagnostic_retained",
            "reviewed",
            "external_test_approved",
        ],
        "Script 30",
    )
    require_columns(
        provenance,
        [
            "requirement_id",
            "proposed_binary_label",
            "audit_issue_count",
            "audit_issues",
        ],
        "Script 31",
    )
    require_columns(
        gates,
        ["gate", "records_passed", "records_total"],
        "Script 31 gates",
    )

    if len(flags) != 476 or len(status) != 476:
        raise ValueError(
            "Expected 476 preliminary candidates"
        )

    if len(provenance) != 368:
        raise ValueError(
            "Expected 368 P3-retained records"
        )

    for name, df in [
        ("flags", flags),
        ("status", status),
        ("provenance", provenance),
    ]:
        if (
            df["requirement_id"].eq("").any()
            or df["requirement_id"].duplicated().any()
        ):
            raise ValueError(
                f"Invalid IDs in {name}"
            )

    if set(flags["requirement_id"]) != set(
        status["requirement_id"]
    ):
        raise ValueError(
            "Scripts 29 and 30 have different candidates"
        )

    if not set(flags["candidate_risk"]).issubset(
        ALLOWED_RISKS
    ):
        raise ValueError("Unexpected semantic risk")

    if len(gates) != 6:
        raise ValueError(
            "Expected six provenance reconciliation gates"
        )

    passed = pd.to_numeric(
        gates["records_passed"],
        errors="raise",
    )
    totals = pd.to_numeric(
        gates["records_total"],
        errors="raise",
    )

    if not (
        (passed == 368).all()
        and (totals == 368).all()
    ):
        raise ValueError(
            "Source-evidence reconciliation incomplete"
        )

    issue_counts = pd.to_numeric(
        provenance["audit_issue_count"],
        errors="raise",
    )

    if issue_counts.ne(0).any() or len(issues) != 0:
        raise ValueError(
            "Unresolved provenance reconciliation issues"
        )

    manifest = status.copy()

    for column in (
        "p3_screened_out",
        "p3_diagnostic_retained",
        "reviewed",
        "external_test_approved",
    ):
        manifest[column] = manifest[column].map(
            boolean
        )

    if manifest["external_test_approved"].any():
        raise ValueError(
            "External evaluation unexpectedly approved"
        )

    exclude_risks = {
        "SAME_REQUIREMENT",
        "RELATED_MATERIAL_DIFFERENCE",
        "RELATED_DISTINCT_REQUIREMENT",
    }

    expected_exclusion = (
        manifest["candidate_risk"].isin(
            exclude_risks
        )
    )

    if not (
        manifest["p3_screened_out"].tolist()
        == expected_exclusion.tolist()
    ):
        raise ValueError(
            "P3 exclusion flags disagree with risk"
        )

    if not (
        manifest["p3_diagnostic_retained"].tolist()
        == (~expected_exclusion).tolist()
    ):
        raise ValueError(
            "P3 retention flags disagree with risk"
        )

    expected_reviewed = (
        manifest["candidate_risk"]
        .ne("NOT_REVIEWED")
    )

    if not (
        manifest["reviewed"].tolist()
        == expected_reviewed.tolist()
    ):
        raise ValueError(
            "Review flags disagree with risk"
        )

    retained = manifest.loc[
        manifest["p3_diagnostic_retained"]
    ].copy()

    if len(retained) != 368:
        raise ValueError(
            "P3 retention count changed"
        )

    if set(retained["requirement_id"]) != set(
        provenance["requirement_id"]
    ):
        raise ValueError(
            "Script 31 provenance coverage differs"
        )

    evidence = provenance[
        [
            "requirement_id",
            "proposed_binary_label",
            "audit_issue_count",
        ]
    ].rename(columns={
        "proposed_binary_label": "provenance_label"
    })

    retained = retained.merge(
        evidence,
        on="requirement_id",
        how="left",
        validate="one_to_one",
    )

    if not (
        retained["proposed_binary_label"]
        == retained["provenance_label"]
    ).all():
        raise ValueError(
            "Label mismatch between screening and provenance"
        )

    classes = (
        retained["proposed_binary_label"]
        .value_counts().to_dict()
    )

    if classes != {"FR": 148, "NFR": 220}:
        raise ValueError(
            f"Unexpected class distribution: {classes}"
        )

    risk_counts = (
        retained["candidate_risk"]
        .value_counts().to_dict()
    )

    if risk_counts != {
        "NOT_REVIEWED": 361,
        "UNRELATED": 7,
    }:
        raise ValueError(
            f"Unexpected retained risk counts: {risk_counts}"
        )

    # Candidate status is descriptive only.
    # No requirement is approved for model inference.
    retained["protocol_version"] = (
        "D1_EXTERNAL_PROTOCOL_V1"
    )
    retained["candidate_status"] = (
        "DIAGNOSTIC_ONLY"
    )
    retained["semantic_independence_verified"] = False
    retained["project_independence_verified"] = False
    retained["binary_ground_truth_verified"] = False
    retained["external_test_approved"] = False

    with FILES["screening_protocol"].open(
        encoding="utf-8"
    ) as f:
        previous_config = json.load(f)

    if (
        previous_config.get("primary_scenario")
        != "P3_EXCLUDE_ALL_RELATED"
    ):
        raise ValueError(
            "Script 30 screening policy changed"
        )

    protocol = {
        "name": "D1_EXTERNAL_PROTOCOL_V1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "SCREENING_EVIDENCE_FROZEN",
        "evaluation_approval": False,
        "dataset": {
            "original_source": "PROMISE_exp",
            "unified_source_group": "D1",
            "preliminary_candidates": 476,
            "diagnostic_excluded": 108,
            "diagnostic_retained": 368,
            "retained_fr": 148,
            "retained_nfr": 220,
            "unreviewed_retained": 361,
            "reviewed_unrelated_retained": 7,
        },
        "primary_screening": {
            "name": "P3_EXCLUDE_ALL_RELATED",
            "exclude": [
                "SAME_REQUIREMENT",
                "RELATED_MATERIAL_DIFFERENCE",
                "RELATED_DISTINCT_REQUIREMENT",
            ],
            "interpretation": (
                "Conservative screening based on "
                "observed retrieval and AI assessments"
            ),
            "independence_proven": False,
        },
        "frozen_model_for_future_evaluation": {
            "architecture": "DistilBERT",
            "checkpoint_relative_path": (
                "final_model/model/distilbert_seed42"
            ),
            "train_or_finetune": False,
            "model_selection_on_d1": False,
            "threshold_tuning_on_d1": False,
            "checkpoint_mutation": False,
            "checkpoint_hash_pending": True,
        },
        "planned_metrics": [
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "per_class_precision",
            "per_class_recall",
            "per_class_f1",
            "confusion_matrix",
            "95_percent_confidence_intervals",
        ],
        "planned_evaluation_rules": {
            "single_frozen_checkpoint": True,
            "fixed_FR_NFR_label_mapping_required": True,
            "no_external_data_model_selection": True,
            "no_external_data_threshold_selection": True,
            "report_all_predefined_subsets": True,
            "report_source_provenance_limitations": True,
            "report_semantic_screening_limitations": True,
            "run_only_after_separate_approval": True,
        },
        "unresolved_issues": [
            "361 retained candidates lack semantic pair review",
            "Full D1-D2 semantic independence is not verified",
            "Original project provenance recovery is incomplete",
            "PROMISE category mapping is not independent "
            "binary-label ground truth",
            "One provisional portability equivalence exists",
            "No independent human semantic adjudication",
            "Model checkpoint identity must be verified "
            "before eventual inference",
        ],
        "checksums_sha256": {
            name: sha256(path)
            for name, path in FILES.items()
        },
        "candidate_manifest_sha256": None,
        "classifier_inference_allowed": False,
        "external_test_approved": False,
    }

    TABLES.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    outputs = [
        OUT_MANIFEST,
        OUT_CONFIG,
        OUT_REPORT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Existing output: {path}"
            )

    retained.to_csv(
        OUT_MANIFEST,
        index=False,
    )

    protocol["candidate_manifest_sha256"] = (
        sha256(OUT_MANIFEST)
    )

    OUT_CONFIG.write_text(
        json.dumps(
            protocol,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    report = [
        "SCRIPT 32: D1 EXTERNAL PROTOCOL FREEZE",
        "=" * 72,
        "",
        "PROTOCOL: D1_EXTERNAL_PROTOCOL_V1",
        "STATUS: SCREENING_EVIDENCE_FROZEN",
        "",
        "Starting pool: 476",
        "P3 excluded: 108",
        "P3 retained: 368",
        "Retained FR: 148",
        "Retained NFR: 220",
        "Semantically unreviewed: 361",
        "Reviewed with no related neighbor identified: 7",
        "",
        "PROVENANCE",
        "All six reconciliation gates passed.",
        "Recorded provenance issues: 0",
        "",
        "LIMITATIONS",
        *protocol["unresolved_issues"],
        "",
        "External test set: NOT APPROVED",
        "Classifier inference: NOT ALLOWED",
        "Classifier training: NO",
        "",
        f"Manifest SHA256: {sha256(OUT_MANIFEST)}",
    ]

    OUT_REPORT.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nPROTOCOL SUMMARY")
    print("Protocol: D1_EXTERNAL_PROTOCOL_V1")
    print("Preliminary candidates: 476")
    print("P3 excluded: 108")
    print("Diagnostic retained: 368")
    print("Proposed FR: 148")
    print("Proposed NFR: 220")
    print("Not semantically reviewed: 361")
    print("Reviewed unrelated: 7")
    print("Provenance reconciliation issues: 0")

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Screening evidence: FROZEN")
    print("External evaluation: NOT APPROVED")
    print("Full independence: NOT VERIFIED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 32 completed.")


if __name__ == "__main__":
    main()
