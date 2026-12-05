
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 31: FINAL D1 PROVENANCE AND LABEL AUDIT

Audits the 368 P3-retained D1 requirements.

Evidence:
  11: D1 original-source label screening
  12: D1 original-project risk
  13: Split-aware project audit
  14: Proposed binary category mapping
  29: Consolidated semantic-risk flags
  30: Recorded diagnostic screening protocol

This is an evidence-consolidation audit.
It does NOT certify dataset independence or labels.

No model training, inference, relabeling or evaluation.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"

TABLES = BASE / "tables"
REPORTS = BASE / "reports"

INPUTS = {
    "screening_11": TABLES / "11_d1_candidate_screening_flags.csv",
    "project_12": TABLES / "12_d1_project_risk_flags.csv",
    "project_13": TABLES / "13_d1_split_project_risk_flags.csv",
    "taxonomy_14": TABLES / "14_d1_binary_taxonomy_flags.csv",
    "semantic_29": TABLES / "29_d1_candidate_risk_flags.csv",
    "readiness_30": TABLES / "30_d1_screening_status.csv",
}

PROMISE_CODES = {
    "F": ("FR", "Functional"),
    "A": ("NFR", "Availability"),
    "FT": ("NFR", "Fault Tolerance"),
    "L": ("NFR", "Legal"),
    "LF": ("NFR", "Look and Feel"),
    "MN": ("NFR", "Maintainability"),
    "O": ("NFR", "Operational"),
    "PE": ("NFR", "Performance"),
    "PO": ("NFR", "Portability"),
    "SC": ("NFR", "Scalability"),
    "SE": ("NFR", "Security"),
    "US": ("NFR", "Usability"),
}

EXPECTED_D1 = 979
EXPECTED_PRELIMINARY = 476
EXPECTED_RETAINED = 368

OUTPUT_RECORDS = (
    TABLES / "31_d1_provenance_label_records.csv"
)
OUTPUT_CATEGORIES = (
    TABLES / "31_d1_category_summary.csv"
)
OUTPUT_GATES = (
    TABLES / "31_d1_evidence_gate_summary.csv"
)
OUTPUT_ISSUES = (
    TABLES / "31_d1_provenance_issues.csv"
)
OUTPUT_METADATA = (
    REPORTS / "31_d1_provenance_label_audit.json"
)
OUTPUT_REPORT = (
    REPORTS / "31_d1_provenance_label_audit.txt"
)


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
    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(block)
    return h.hexdigest()


def require(df, columns, name):
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {sorted(missing)}"
        )


def bool_value(value):
    token = str(value).strip().casefold()

    if token == "true":
        return True

    if token == "false":
        return False

    raise ValueError(
        f"Unexpected Boolean value: {value!r}"
    )


def clean_id(df, name):
    require(df, ["requirement_id"], name)

    result = df.copy()
    result["requirement_id"] = (
        result["requirement_id"].str.strip()
    )

    if (
        result["requirement_id"].eq("").any()
        or result["requirement_id"].duplicated().any()
    ):
        raise ValueError(
            f"Missing or duplicate identifiers in {name}"
        )

    return result


def extract_promise_codes(value):
    """
    Accept formats such as:
      F
      ['F']
      F|SE

    Treat unfamiliar formats as unresolved rather
    than silently assigning a category.
    """
    text = str(value).strip().upper()

    if not text:
        return []

    tokens = re.findall(r"\b[A-Z]{1,3}\b", text)

    codes = [
        token for token in tokens
        if token in PROMISE_CODES
    ]

    return sorted(set(codes))


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 31")
    print("FINAL D1 SOURCE-PROVENANCE AND LABEL AUDIT")
    print("=" * 72)

    data = {
        name: clean_id(load(path), name)
        for name, path in INPUTS.items()
    }

    s11 = data["screening_11"]
    s12 = data["project_12"]
    s13 = data["project_13"]
    s14 = data["taxonomy_14"]
    s29 = data["semantic_29"]
    s30 = data["readiness_30"]

    require(
        s11,
        [
            "unified_label",
            "original_labels",
            "preliminary_candidate",
        ],
        "Script 11",
    )

    require(
        s12,
        [
            "original_project_ids",
            "shared_project_detected",
            "ambiguous_original_project",
            "project_provenance_unresolved",
        ],
        "Script 12",
    )

    require(
        s13,
        [
            "risk_status",
            "project_overlap_train",
            "project_overlap_validation",
            "project_overlap_test",
            "project_overlap_any_d2",
        ],
        "Script 13",
    )

    require(
        s14,
        [
            "unified_label",
            "original_labels",
            "proposed_binary_label",
            "no_detected_shared_d2_project",
        ],
        "Script 14",
    )

    require(
        s29,
        [
            "proposed_binary_label",
            "candidate_risk",
            "reviewed",
        ],
        "Script 29",
    )

    require(
        s30,
        [
            "proposed_binary_label",
            "candidate_risk",
            "p3_screened_out",
            "p3_diagnostic_retained",
        ],
        "Script 30",
    )

    if len(s11) != EXPECTED_D1:
        raise ValueError("Script 11 D1 count changed")

    if len(s14) != EXPECTED_D1:
        raise ValueError("Script 14 D1 count changed")

    # Script 12 covers the full D1 source (979 records).
    # Script 13 covers the earlier screened pool (787 records).
    if len(s12) != 979:
        raise ValueError(
            f"Script 12 expected 979 records, found {len(s12)}"
        )

    if len(s13) != 787:
        raise ValueError(
            f"Script 13 expected 787 records, found {len(s13)}"
        )

    if len(s29) != EXPECTED_PRELIMINARY:
        raise ValueError(
            "Script 29 preliminary count changed"
        )

    if len(s30) != EXPECTED_PRELIMINARY:
        raise ValueError(
            "Script 30 preliminary count changed"
        )

    if set(s29["requirement_id"]) != set(
        s30["requirement_id"]
    ):
        raise ValueError(
            "Scripts 29 and 30 disagree on candidate IDs"
        )

    retained = s30.loc[
        s30["p3_diagnostic_retained"].map(
            bool_value
        )
    ].copy()

    # Every retained D1 requirement must have source evidence
    # in all four earlier audit stages.

    retained_ids = set(retained["requirement_id"])

    for name, source in [
        ("Script 11", s11),
        ("Script 12", s12),
        ("Script 13", s13),
        ("Script 14", s14),
    ]:
        missing_ids = retained_ids - set(
            source["requirement_id"]
        )

        if missing_ids:
            raise ValueError(
                f"{name} lacks evidence for "
                f"{len(missing_ids)} retained requirements: "
                f"{sorted(missing_ids)[:10]}"
            )

    print(
        "Retained candidate provenance coverage:",
        len(retained_ids),
        "/",
        EXPECTED_RETAINED,
    )

    if len(retained) != EXPECTED_RETAINED:
        raise ValueError(
            f"Expected 368 retained, found {len(retained)}"
        )

    if retained["p3_screened_out"].map(
        bool_value
    ).any():
        raise ValueError(
            "Retained records have P3 exclusion flag"
        )

    # --------------------------------------------------
    # 1. Join evidence by unique requirement ID
    # --------------------------------------------------

    base = retained[
        [
            "requirement_id",
            "proposed_binary_label",
            "candidate_risk",
        ]
    ].copy()

    for source, columns, rename in [
        (
            s11,
            [
                "requirement_id",
                "unified_label",
                "original_labels",
                "preliminary_candidate",
            ],
            {
                "unified_label": "s11_unified_label",
                "original_labels": "s11_original_labels",
            },
        ),
        (
            s12,
            [
                "requirement_id",
                "original_project_ids",
                "shared_project_detected",
                "ambiguous_original_project",
                "project_provenance_unresolved",
            ],
            {},
        ),
        (
            s13,
            [
                "requirement_id",
                "risk_status",
                "project_overlap_train",
                "project_overlap_validation",
                "project_overlap_test",
                "project_overlap_any_d2",
            ],
            {},
        ),
        (
            s14,
            [
                "requirement_id",
                "unified_label",
                "original_labels",
                "proposed_binary_label",
                "no_detected_shared_d2_project",
            ],
            {
                "unified_label": "s14_unified_label",
                "original_labels": "s14_original_labels",
                "proposed_binary_label": "s14_binary_label",
            },
        ),
        (
            s29,
            [
                "requirement_id",
                "proposed_binary_label",
                "candidate_risk",
            ],
            {
                "proposed_binary_label": "s29_binary_label",
                "candidate_risk": "s29_risk",
            },
        ),
    ]:
        base = base.merge(
            source[columns].rename(columns=rename),
            on="requirement_id",
            how="left",
            validate="one_to_one",
        )

    if len(base) != EXPECTED_RETAINED:
        raise ValueError("Join changed record count")

    # Missing joined data must not be silently accepted.
    essential_columns = [
        "s11_unified_label",
        "s11_original_labels",
        "original_project_ids",
        "risk_status",
        "s14_unified_label",
        "s14_original_labels",
        "s14_binary_label",
        "s29_binary_label",
        "s29_risk",
    ]

    for column in essential_columns:
        if base[column].isna().any():
            raise ValueError(
                f"Missing joined evidence in {column}"
            )

    # --------------------------------------------------
    # 2. Reconcile category and label evidence
    # --------------------------------------------------

    rows = []

    for _, row in base.iterrows():
        unified = str(
            row["s14_unified_label"]
        ).strip().upper()

        original = extract_promise_codes(
            row["s14_original_labels"]
        )

        original11 = extract_promise_codes(
            row["s11_original_labels"]
        )

        original_sources_agree = (
            original == original11
        )

        original_single = len(original) == 1

        original_code = (
            original[0] if original_single else ""
        )

        original_binary = (
            PROMISE_CODES[original_code][0]
            if original_code in PROMISE_CODES
            else "UNRESOLVED"
        )

        original_category = (
            PROMISE_CODES[original_code][1]
            if original_code in PROMISE_CODES
            else "UNRESOLVED"
        )

        unified_consistent = (
            unified
            == str(
                row["s11_unified_label"]
            ).strip().upper()
        )

        mapped_consistent = (
            original_single
            and unified == original_code
            and original_binary
            == str(row["proposed_binary_label"])
        )

        preliminary_pass = bool_value(
            row["preliminary_candidate"]
        )

        project_shared = bool_value(
            row["shared_project_detected"]
        )

        project_ambiguous = bool_value(
            row["ambiguous_original_project"]
        )

        project_unresolved = bool_value(
            row["project_provenance_unresolved"]
        )

        split_train = bool_value(
            row["project_overlap_train"]
        )

        split_validation = bool_value(
            row["project_overlap_validation"]
        )

        split_test = bool_value(
            row["project_overlap_test"]
        )

        split_any = bool_value(
            row["project_overlap_any_d2"]
        )

        project_screen_pass = (
            not project_shared
            and not project_ambiguous
            and not project_unresolved
            and not split_any
            and bool_value(
                row["no_detected_shared_d2_project"]
            )
        )

        risk_consistent = (
            row["candidate_risk"]
            == row["s29_risk"]
        )

        binary_consistent = (
            row["proposed_binary_label"]
            == row["s14_binary_label"]
            == row["s29_binary_label"]
        )

        issues = []

        if not preliminary_pass:
            issues.append(
                "PRELIMINARY_SCREEN_NOT_PASSED"
            )

        if not original_single:
            issues.append(
                "ORIGINAL_LABEL_NOT_SINGLE"
            )

        if not original_sources_agree:
            issues.append(
                "SOURCE_LABEL_EVIDENCE_CONFLICT"
            )

        if not mapped_consistent:
            issues.append(
                "ORIGINAL_UNIFIED_LABEL_MISMATCH"
            )

        if not unified_consistent:
            issues.append(
                "UNIFIED_LABEL_SOURCE_MISMATCH"
            )

        if not binary_consistent:
            issues.append(
                "BINARY_MAPPING_MISMATCH"
            )

        if not project_screen_pass:
            issues.append(
                "PROJECT_SCREENING_INCONSISTENCY"
            )

        if not risk_consistent:
            issues.append(
                "SEMANTIC_RISK_MISMATCH"
            )

        # This check is intentionally a text field.
        # A nonempty original project ID is evidence
        # of traceability, not independence.
        project_ids = str(
            row["original_project_ids"]
        ).strip()

        if not project_ids:
            issues.append(
                "ORIGINAL_PROJECT_ID_MISSING"
            )

        rows.append({
            "requirement_id": row["requirement_id"],
            "original_promise_code": original_code,
            "original_category": original_category,
            "original_binary_mapping": original_binary,
            "unified_label": unified,
            "proposed_binary_label": row[
                "proposed_binary_label"
            ],
            "original_project_ids": project_ids,
            "original_label_single": original_single,
            "source_label_evidence_agrees":
                original_sources_agree,
            "original_unified_mapping_consistent":
                mapped_consistent,
            "binary_sources_consistent":
                binary_consistent,
            "unified_sources_consistent":
                unified_consistent,
            "original_project_shared_detected":
                project_shared,
            "original_project_ambiguous":
                project_ambiguous,
            "project_provenance_unresolved":
                project_unresolved,
            "frozen_train_project_overlap_detected":
                split_train,
            "frozen_validation_project_overlap_detected":
                split_validation,
            "frozen_test_project_overlap_detected":
                split_test,
            "any_d2_project_overlap_detected":
                split_any,
            "project_screening_consistent":
                project_screen_pass,
            "split_project_risk_status": row[
                "risk_status"
            ],
            "candidate_semantic_risk": row[
                "candidate_risk"
            ],
            "semantic_risk_consistent":
                risk_consistent,
            "audit_issue_count": len(issues),
            "audit_issues": "|".join(issues),
            "source_independence_verified": False,
            "semantic_independence_verified": False,
            "binary_annotation_verified": False,
            "external_test_approved": False,
        })

    result = pd.DataFrame(rows)

    if result["requirement_id"].duplicated().any():
        raise ValueError(
            "Duplicate IDs in final evidence table"
        )

    # --------------------------------------------------
    # 3. Summarize source categories
    # --------------------------------------------------

    categories = (
        result.groupby(
            [
                "original_promise_code",
                "original_category",
                "proposed_binary_label",
            ],
            dropna=False,
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
        .sort_values(
            ["proposed_binary_label", "records"],
            ascending=[True, False],
        )
    )

    if int(categories["records"].sum()) != 368:
        raise ValueError("Category accounting failed")

    issues = result.loc[
        result["audit_issue_count"].gt(0)
    ].copy()

    gates = pd.DataFrame([
        {
            "gate": "Prior candidate-screening reconciliation",
            "records_passed": int(
                (result["audit_issues"]
                 .str.contains(
                     "PRELIMINARY_SCREEN_NOT_PASSED"
                 ) == False).sum()
            ),
            "records_total": len(result),
        },
        {
            "gate": "Original source-label agreement",
            "records_passed": int(
                result["source_label_evidence_agrees"].sum()
            ),
            "records_total": len(result),
        },
        {
            "gate": "Original-to-unified code consistency",
            "records_passed": int(
                result[
                    "original_unified_mapping_consistent"
                ].sum()
            ),
            "records_total": len(result),
        },
        {
            "gate": "Proposed binary-label reconciliation",
            "records_passed": int(
                result["binary_sources_consistent"].sum()
            ),
            "records_total": len(result),
        },
        {
            "gate": "Detected project-overlap screening",
            "records_passed": int(
                result["project_screening_consistent"].sum()
            ),
            "records_total": len(result),
        },
        {
            "gate": "Semantic-risk flag reconciliation",
            "records_passed": int(
                result["semantic_risk_consistent"].sum()
            ),
            "records_total": len(result),
        },
    ])

    # --------------------------------------------------
    # 4. Save outputs without overwriting previous work
    # --------------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    paths = [
        OUTPUT_RECORDS,
        OUTPUT_CATEGORIES,
        OUTPUT_GATES,
        OUTPUT_ISSUES,
        OUTPUT_METADATA,
        OUTPUT_REPORT,
    ]

    for path in paths:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    result.to_csv(
        OUTPUT_RECORDS, index=False
    )

    categories.to_csv(
        OUTPUT_CATEGORIES, index=False
    )

    gates.to_csv(
        OUTPUT_GATES, index=False
    )

    issues.to_csv(
        OUTPUT_ISSUES, index=False
    )

    metadata = {
        "script": "31_d1_final_provenance_label_audit",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "inputs_sha256": {
            name: {
                "path": str(path),
                "sha256": digest(path),
            }
            for name, path in INPUTS.items()
        },
        "starting_d1_records": EXPECTED_D1,
        "preliminary_candidates": EXPECTED_PRELIMINARY,
        "p3_retained": len(result),
        "audit_issue_records": len(issues),
        "proposed_fr": int(
            result["proposed_binary_label"]
            .eq("FR").sum()
        ),
        "proposed_nfr": int(
            result["proposed_binary_label"]
            .eq("NFR").sum()
        ),
        "original_project_ids_derived_from":
            "prior PROMISE text-based source audit",
        "full_source_project_independence_verified":
            False,
        "original_binary_ground_truth_verified":
            False,
        "semantic_independence_verified":
            False,
        "external_test_approved":
            False,
        "classifier_training":
            False,
        "classifier_inference":
            False,
        "limitations": [
            "Consolidates previous source audit evidence.",
            "Does not independently reparse original PROMISE.",
            "Source project IDs derive from prior text matches.",
            "D2 source-project recovery coverage is incomplete.",
            "No detected overlap does not prove independence.",
            "Original category agreement does not validate binary semantics.",
            "361 P3-retained candidates lack semantic pair review.",
            "No independent human annotations were performed.",
        ],
    }

    OUTPUT_METADATA.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "SCRIPT 31: FINAL D1 PROVENANCE AND LABEL AUDIT",
        "=" * 72,
        "",
        "CATEGORY DISTRIBUTION",
        categories.to_string(index=False),
        "",
        "EVIDENCE RECONCILIATION",
        gates.to_string(index=False),
        "",
        "AUDIT SUMMARY",
        f"P3 retained: {len(result)}",
        f"Proposed FR: {metadata['proposed_fr']}",
        f"Proposed NFR: {metadata['proposed_nfr']}",
        f"Records with reconciliation issues: {len(issues)}",
        "",
        "LIMITATIONS",
        *metadata["limitations"],
        "",
        "External evaluation: NOT APPROVED",
        "Model training: NO",
        "Classifier inference: NO",
    ]

    OUTPUT_REPORT.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nORIGINAL PROMISE CATEGORY DISTRIBUTION")
    print(categories.to_string(index=False))

    print("\nEVIDENCE RECONCILIATION")
    print(gates.to_string(index=False))

    print("\nAUDIT SUMMARY")
    print("P3 retained:", len(result))
    print("Proposed FR:", metadata["proposed_fr"])
    print("Proposed NFR:", metadata["proposed_nfr"])
    print("Records with audit issues:", len(issues))

    if not issues.empty:
        print("\nRECONCILIATION ISSUES")
        print(
            issues[
                [
                    "requirement_id",
                    "audit_issues",
                ]
            ].head(30).to_string(index=False)
        )

    print("\nFILES GENERATED")
    for path in paths:
        print(path)

    print("\nRESEARCH STATUS")
    print("Source evidence: RECONCILED")
    print("Binary labels: PROVISIONAL")
    print("Project independence: NOT VERIFIED")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classifier inference: NO")

    print("\nScript 31 completed.")


if __name__ == "__main__":
    main()
