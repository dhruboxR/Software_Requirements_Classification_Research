
#!/usr/bin/env python3
"""
SCRIPT 61: FINAL D1 EXPLORATORY RESEARCH CLOSURE

Purpose:
1. Validate final research evidence.
2. Verify the frozen model and evaluation inputs.
3. Inventory and hash existing research artifacts.
4. Create a final phase closure report.
5. Record unresolved scientific limitations.
6. Prepare transition to research_improvement.

No inference, model training, relabeling, deletion,
or modification of existing research artifacts.

Closure means the exploratory phase is documented,
not that independent external validation is complete.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import csv
import math


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

CONFIGS = BASE / "configs"
REPORTS = BASE / "outputs/reports"
TABLES = BASE / "outputs/tables"

MODEL = ROOT / "final_model/model/distilbert_seed42"

MANIFEST = (
    TABLES / "61_d1_final_artifact_manifest.csv"
)
REPORT_JSON = (
    REPORTS / "61_d1_research_phase_closure.json"
)
REPORT_TXT = (
    REPORTS / "61_d1_research_phase_closure.txt"
)

P49 = CONFIGS / "49_d1_exploratory_authorization_v1.json"
P60 = CONFIGS / "60_d1_research_design_v1.json"

R50 = REPORTS / "50_d1_frozen_exploratory_evaluation.json"
R55 = REPORTS / "55_d1_ai_semantic_assessment.json"
R56 = REPORTS / "56_d1_sampling_weighted_semantic_audit.json"
R57 = REPORTS / "57_d1_ai_review_consistency.json"
R58 = REPORTS / "58_d1_sampling_uncertainty.json"
R59 = REPORTS / "59_d1_research_evidence_synthesis.json"

PREDICTIONS = TABLES / "50_d1_p3_368_predictions.csv"
SENSITIVITY = TABLES / "50_d1_p3_366_sensitivity_predictions.csv"
ASSESSMENTS = TABLES / "55_d1_ai_semantic_assessments.csv"


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close_to(actual, expected, tolerance=1e-6):
    return math.isclose(
        float(actual),
        float(expected),
        rel_tol=0,
        abs_tol=tolerance,
    )


def metric(rows, population):
    matches = [
        row for row in rows
        if row["population"] == population
    ]

    require(
        len(matches) == 1,
        f"Metric population missing: {population}",
    )

    return matches[0]


def interval(rows, name):
    matches = [
        row for row in rows
        if row["measure"] == name
    ]

    require(
        len(matches) == 1,
        f"Missing uncertainty measure: {name}",
    )

    return matches[0]


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 61")
    print("FINAL EXPLORATORY RESEARCH PHASE CLOSURE")
    print("=" * 72)

    # Do not overwrite previous closure records.
    outputs = [
        MANIFEST,
        REPORT_JSON,
        REPORT_TXT,
    ]

    for path in outputs:
        require(
            not path.exists(),
            f"Closure output already exists: {path}",
        )

    required = [
        P49, P60,
        R50, R55, R56, R57, R58, R59,
        PREDICTIONS, SENSITIVITY, ASSESSMENTS,
    ]

    for path in required:
        require(
            path.is_file(),
            f"Required artifact missing: {path}",
        )

    authorization = read_json(P49)
    design = read_json(P60)
    m50 = read_json(R50)
    m55 = read_json(R55)
    m56 = read_json(R56)
    m57 = read_json(R57)
    m58 = read_json(R58)
    m59 = read_json(R59)

    print("\nRESEARCH EVIDENCE VALIDATION")

    # ------------------------------------------
    # 1. Research authorization and design
    # ------------------------------------------

    require(
        authorization.get(
            "exploratory_evaluation_authorized"
        ) is True,
        "Exploratory authorization missing",
    )

    require(
        authorization.get("external_test_approved")
        is False,
        "External test approval unexpectedly changed",
    )

    require(
        design.get("design_type")
        == "POST_ANALYSIS_EXPLORATORY",
        "Research design type mismatch",
    )

    require(
        design.get("prospectively_preregistered")
        is False,
        "Unexpected preregistration claim",
    )

    require(
        design["governance"]["research_design_frozen"]
        is True,
        "Research design not frozen",
    )

    require(
        design["source_hashes"]["evaluation50"]
        == sha256(R50),
        "Script 60 evaluation evidence changed",
    )

    require(
        design["source_hashes"]["synthesis59"]
        == sha256(R59),
        "Script 60 synthesis evidence changed",
    )

    print("Authorization and design: PASS")

    # ------------------------------------------
    # 2. Frozen classifier evaluation
    # ------------------------------------------

    require(
        m50["scientific_status"]
        == "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected evaluation scientific scope",
    )

    require(
        m50["inference_passes"] == 1,
        "Unexpected inference pass count",
    )

    require(
        m50["inference_records"] == 368,
        "Unexpected inference record count",
    )

    require(
        m50["training"] is False,
        "Training status mismatch",
    )

    require(
        m50["external_test_approved"] is False,
        "Unexpected independent-test approval",
    )

    require(
        sha256(PREDICTIONS)
        == m50["output_hashes"][PREDICTIONS.name],
        "Frozen predictions changed",
    )

    require(
        sha256(SENSITIVITY)
        == m50["output_hashes"][SENSITIVITY.name],
        "Sensitivity predictions changed",
    )

    baseline = metric(
        m50["population_metrics"],
        "P3_ORIGINAL_368",
    )

    sensitivity = metric(
        m50["population_metrics"],
        "P3_SENSITIVITY_366",
    )

    require(
        baseline["records"] == 368
        and baseline["correct_predictions"] == 304
        and baseline["errors"] == 64,
        "Frozen baseline metrics changed",
    )

    require(
        sensitivity["records"] == 366
        and sensitivity["correct_predictions"] == 302
        and sensitivity["errors"] == 64,
        "Sensitivity metrics changed",
    )

    require(
        close_to(
            baseline["accuracy"],
            304 / 368,
            1e-10,
        ),
        "Baseline accuracy mismatch",
    )

    print("Frozen classifier evaluation: PASS")

    # ------------------------------------------
    # 3. AI assessment and sampling audit
    # ------------------------------------------

    require(
        m55["assessment_count"] == 144,
        "AI assessment record count changed",
    )

    require(
        sha256(ASSESSMENTS)
        == m55["assessment_sha256"],
        "AI assessment artifact changed",
    )

    require(
        m55["human_review_completed"] is False,
        "Unexpected human review claim",
    )

    require(
        m56["review_sample_size"] == 144,
        "Weighted sample count mismatch",
    )

    require(
        close_to(
            m56["sampling_weights_sum"],
            368,
        ),
        "Sampling weights no longer total 368",
    )

    require(
        m56["verified_ground_truth"] is False,
        "Unexpected verified ground truth",
    )

    require(
        m57["requirements_compared"] == 64,
        "Internal consistency sample changed",
    )

    require(
        m57["strict_reversal_count"] == 0,
        "Strict reversal result changed",
    )

    require(
        m58["intervals_conditional_on_ai_assessments"]
        is True,
        "Sampling interval interpretation changed",
    )

    require(
        m58["semantic_judgment_uncertainty_estimated"]
        is False,
        "Unexpected AI judgment uncertainty claim",
    )

    mixed = interval(
        m58["intervals"], "AI_MIXED"
    )

    binary_difference = interval(
        m58["intervals"],
        "AI_DIFFERS_ORIGINAL_BINARY",
    )

    require(
        close_to(
            mixed["estimated_percentage"],
            23.544,
            0.01,
        ),
        "Weighted mixed estimate mismatch",
    )

    require(
        close_to(
            binary_difference["estimated_percentage"],
            9.080,
            0.01,
        ),
        "Weighted label disagreement mismatch",
    )

    print("AI semantic audit: PASS")
    print("Sampling uncertainty: PASS")

    # ------------------------------------------
    # 4. Research synthesis
    # ------------------------------------------

    require(
        m59["research_status"]
        == "EXPLORATORY_EVIDENCE_SYNTHESIS",
        "Synthesis status mismatch",
    )

    for num, path in [
        ("50", R50),
        ("56", R56),
        ("57", R57),
        ("58", R58),
    ]:
        require(
            m59["source_report_sha256"][num]
            == sha256(path),
            f"Script {num} synthesis link mismatch",
        )

    print("Research synthesis: PASS")

    # ------------------------------------------
    # 5. Frozen model integrity
    # ------------------------------------------

    expected_model_hashes = authorization[
        "model_artifact_hashes"
    ]

    actual_model_files = {
        path.name
        for path in MODEL.iterdir()
        if path.is_file()
    }

    require(
        actual_model_files == set(
            expected_model_hashes
        ),
        "Frozen model file inventory changed",
    )

    for filename, expected_hash in (
        expected_model_hashes.items()
    ):
        require(
            sha256(MODEL / filename) == expected_hash,
            f"Frozen model changed: {filename}",
        )

    print("Frozen model artifact integrity: PASS")

    # ------------------------------------------
    # 6. Inventory the entire research folder
    # ------------------------------------------

    excluded_paths = {
        path.resolve()
        for path in outputs
    }

    artifact_rows = []

    for path in sorted(BASE.rglob("*")):
        if not path.is_file():
            continue

        if path.resolve() in excluded_paths:
            continue

        # Avoid generated Python cache artifacts.
        if "__pycache__" in path.parts:
            continue

        relative = path.relative_to(BASE)

        artifact_rows.append({
            "relative_path": str(relative),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

    require(
        len(artifact_rows) > 0,
        "No research artifacts found",
    )

    # ------------------------------------------
    # 7. Final scientific limitations
    # ------------------------------------------

    limitations = [
        "The D1 evaluation is exploratory, not "
        "an independently approved external test.",
        "Complete semantic independence between "
        "D1 and D2 has not been demonstrated.",
        "The original D1 labels have not received "
        "independent ground-truth validation.",
        "The GPT-6 semantic assessments are "
        "provisional single-AI judgments.",
        "Sampling intervals exclude uncertainty "
        "from AI semantic classification.",
        "MIXED labels cannot be substituted "
        "directly into the frozen binary evaluation.",
        "The historical model-checkpoint training "
        "identity remains independently unverified.",
        "The D1 versus D2 performance comparison "
        "is descriptive rather than causal.",
        "New models require independent evaluation "
        "data and prespecified comparison protocols.",
    ]

    closure = {
        "name": "D1_EXPLORATORY_PHASE_CLOSURE_V1",
        "closed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "phase": "CROSS_DATASET_RESEARCH",
        "closure_status": "EXPLORATORY_PHASE_DOCUMENTED",
        "workspace": str(BASE),
        "next_workspace": str(
            ROOT / "research_improvement"
        ),
        "scripts_completed_through": 60,
        "closure_script": 61,
        "research_title": design["working_title"],
        "frozen_d1_baseline": baseline,
        "frozen_d1_sensitivity": sensitivity,
        "historical_d2_macro_f1_approx": 0.8804,
        "semantic_review": {
            "ai_reviewed": 144,
            "weighted_mixed_estimate": mixed,
            "weighted_binary_difference_estimate":
                binary_difference,
            "strict_ai_preference_reversals": 0,
            "human_validated": False,
        },
        "artifacts": {
            "inventory_count": len(artifact_rows),
            "manifest_file": str(MANIFEST),
            "model_hashes": expected_model_hashes,
        },
        "unresolved_limitations": limitations,
        "source_report_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in required
        },
        "scientific_conclusions": [
            "Frozen DistilBERT achieved 82.61 percent "
            "accuracy on screened D1 labels.",
            "Exploratory D1 macro-F1 was approximately "
            "82.33 percent.",
            "Two provisional overlap exclusions did "
            "not remove any apparent classification errors.",
            "Sampling-weighted AI-assessed MIXED "
            "prevalence was approximately 23.54 percent.",
            "These semantic estimates are not "
            "independently validated ground truth.",
        ],
        "next_phase_priorities": [
            "Audit model and data provenance.",
            "Develop controlled baseline comparisons.",
            "Define and freeze a stronger validation protocol.",
            "Evaluate replication on additional sources.",
            "Investigate ambiguity-aware classification.",
            "Perform repeated-seed and ablation studies.",
            "Prepare a reproducible research manuscript.",
        ],
        "classifier_inference_performed": False,
        "classifier_training_performed": False,
        "original_labels_modified": False,
        "model_artifacts_modified": False,
        "external_test_approved": False,
    }

    # ------------------------------------------
    # 8. Write closure outputs
    # ------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "relative_path",
                "size_bytes",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(artifact_rows)

    closure["artifacts"]["manifest_sha256"] = (
        sha256(MANIFEST)
    )

    REPORT_JSON.write_text(
        json.dumps(
            closure,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 61: FINAL RESEARCH PHASE CLOSURE",
        "=" * 72,
        "",
        "PHASE: CROSS_DATASET_RESEARCH",
        "STATUS: EXPLORATORY PHASE DOCUMENTED",
        "",
        "FINAL EXPLORATORY RESULTS",
        f"D1 accuracy: {baseline['accuracy'] * 100:.2f}%",
        f"D1 macro-F1: {baseline['macro_f1'] * 100:.2f}%",
        f"Sensitivity macro-F1: "
        f"{sensitivity['macro_f1'] * 100:.2f}%",
        f"AI MIXED estimate: "
        f"{mixed['estimated_percentage']:.2f}%",
        f"AI binary difference estimate: "
        f"{binary_difference['estimated_percentage']:.2f}%",
        "",
        f"Inventoried artifacts: {len(artifact_rows)}",
        "Model integrity: PASS",
        "Historical artifacts: UNCHANGED",
        "",
        "UNRESOLVED SCIENTIFIC LIMITATIONS",
        *[f"- {item}" for item in limitations],
        "",
        "NEXT RESEARCH WORKSPACE",
        str(ROOT / "research_improvement"),
        "",
        "Classifier inference: NO",
        "Model training: NO",
        "External test independently approved: NO",
        "",
        "Script 61 completed.",
    ]

    REPORT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------
    # 9. Terminal summary
    # ------------------------------------------

    print("\nFINAL RESEARCH RESULTS")
    print(
        f"D1 accuracy: "
        f"{baseline['accuracy'] * 100:.2f}%"
    )
    print(
        f"D1 macro-F1: "
        f"{baseline['macro_f1'] * 100:.2f}%"
    )
    print(
        f"AI MIXED estimate: "
        f"{mixed['estimated_percentage']:.2f}%"
    )
    print(
        f"AI binary difference estimate: "
        f"{binary_difference['estimated_percentage']:.2f}%"
    )

    print("\nARTIFACT ARCHIVE")
    print("Inventoried files:", len(artifact_rows))
    print("Checksums: SHA-256")
    print("Model integrity: PASS")
    print("Existing research files modified: NO")

    print("\nGENERATED FILES")
    for path in outputs:
        print(path)

    print("\nFINAL PHASE STATUS")
    print("Cross-dataset exploratory phase: CLOSED")
    print("Independent external validation: INCOMPLETE")
    print("Next workspace: research_improvement")
    print("Model training: NO")
    print("Classifier inference: NO")

    print("\nScript 61 completed.")


if __name__ == "__main__":
    main()

