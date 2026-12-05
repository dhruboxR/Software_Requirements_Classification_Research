
#!/usr/bin/env python3
"""
SCRIPT 56: SAMPLING-WEIGHTED D1 SEMANTIC AUDIT

Joins:
- Script 50 frozen classifier predictions
- Script 54 restricted sampling key
- Script 55 provisional GPT-6 assessments

Sampling design:
- All 64 model-label disagreements included
- 34 of 129 FR agreements sampled
- 46 of 175 NFR agreements sampled

Produces descriptive and sampling-weighted analyses.

AI assessments are NOT verified ground truth.
No classifier inference, training, relabeling,
threshold adjustment or corrected accuracy.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

PRED = TABLES / "50_d1_p3_368_predictions.csv"
META50 = REPORTS / "50_d1_frozen_exploratory_evaluation.json"

KEY = TABLES / "54_d1_restricted_combined_review_key.csv"
META54 = REPORTS / "54_d1_agreement_sampling.json"

AI = TABLES / "55_d1_ai_semantic_assessments.csv"
META55 = REPORTS / "55_d1_ai_semantic_assessment.json"

OUT_JOINED = TABLES / "56_d1_semantic_audit_joined.csv"
OUT_STRATA = TABLES / "56_d1_semantic_audit_by_stratum.csv"
OUT_LABELS = TABLES / "56_d1_ai_label_distribution.csv"
OUT_COMPARE = TABLES / "56_d1_semantic_comparison.csv"
OUT_WEIGHTED = TABLES / "56_d1_weighted_population_estimates.csv"

OUT_JSON = REPORTS / "56_d1_sampling_weighted_semantic_audit.json"
OUT_TXT = REPORTS / "56_d1_sampling_weighted_semantic_audit.txt"

AI_LABELS = ("FR", "NFR", "MIXED", "UNCERTAIN")
EXPECTED_AGREEMENTS = {"FR": (129, 34), "NFR": (175, 46)}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path):
    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 56")
    print("SAMPLING-WEIGHTED AI SEMANTIC AUDIT")
    print("=" * 72)

    outputs = [
        OUT_JOINED, OUT_STRATA, OUT_LABELS,
        OUT_COMPARE, OUT_WEIGHTED, OUT_JSON, OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    meta50 = load_json(META50)
    meta54 = load_json(META54)
    meta55 = load_json(META55)

    require(
        sha256(PRED) ==
        meta50["output_hashes"][PRED.name],
        "Frozen predictions checksum mismatch",
    )

    require(
        sha256(KEY) ==
        meta54["outputs_sha256"][KEY.name],
        "Restricted sampling key checksum mismatch",
    )

    require(
        sha256(AI) == meta55["assessment_sha256"],
        "AI assessment checksum mismatch",
    )

    require(
        meta55["source_sha256"] ==
        meta54["outputs_sha256"][
            "54_d1_combined_blinded_reviewer_A.csv"
        ],
        "AI assessments do not match the review packet",
    )

    require(
        meta54["source_predictions_sha256"] ==
        sha256(PRED),
        "Sampling metadata references different predictions",
    )

    require(
        meta55["assessment_count"] == 144,
        "Expected 144 AI assessments",
    )

    require(
        meta55["human_review_completed"] is False,
        "Unexpected human validation status",
    )

    require(
        meta55["original_labels_modified"] is False,
        "Original label modification reported",
    )

    require(
        meta55["model_predictions_modified"] is False,
        "Model prediction modification reported",
    )

    require(
        meta50["scientific_status"] ==
        "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected scientific status",
    )

    pred = load_csv(PRED)
    key = load_csv(KEY)
    ai = load_csv(AI)

    require(len(pred) == 368, "Expected 368 predictions")
    require(len(key) == 144, "Expected 144 sampled records")
    require(len(ai) == 144, "Expected 144 AI assessments")

    for name, frame, column in [
        ("predictions", pred, "requirement_id"),
        ("sampling key", key, "requirement_id"),
        ("review IDs", key, "review_item_id"),
        ("AI labels", ai, "review_item_id"),
    ]:
        require(
            frame[column].is_unique,
            f"Duplicate {column} in {name}",
        )

    required_key = {
        "review_item_id",
        "requirement_id",
        "requirement_text",
        "proposed_binary_label",
        "predicted_label",
        "review_stratum",
        "selection_probability",
        "sampling_weight",
    }

    require(
        required_key.issubset(key.columns),
        "Restricted key schema mismatch",
    )

    require(
        {"review_item_id", "requirement_text",
         "ai_label", "ai_confidence", "ai_rationale"}
        .issubset(ai.columns),
        "AI assessment schema mismatch",
    )

    require(
        set(key["review_item_id"]) ==
        set(ai["review_item_id"]),
        "Missing or extra AI assessments",
    )

    require(
        set(key["requirement_id"]).issubset(
            set(pred["requirement_id"])
        ),
        "Sampling key includes unknown requirements",
    )

    # Protect the original source texts.
    joined = key.merge(
        ai[
            [
                "review_item_id",
                "requirement_text",
                "ai_label",
                "ai_confidence",
                "ai_rationale",
            ]
        ],
        on="review_item_id",
        how="left",
        validate="one_to_one",
        suffixes=("_key", "_ai"),
    )

    require(
        joined["requirement_text_key"].equals(
            joined["requirement_text_ai"]
        ),
        "AI review text differs from restricted key",
    )

    joined = joined.drop(columns=["requirement_text_ai"])
    joined = joined.rename(
        columns={"requirement_text_key": "requirement_text"}
    )

    pred_lookup = pred[
        [
            "requirement_id",
            "requirement_text",
            "proposed_binary_label",
            "predicted_label",
            "prediction_correct",
        ]
    ]

    joined = joined.merge(
        pred_lookup,
        on="requirement_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_frozen"),
    )

    require(
        joined["requirement_text"].equals(
            joined["requirement_text_frozen"]
        ),
        "Original requirement texts changed",
    )

    require(
        joined["proposed_binary_label"].equals(
            joined["proposed_binary_label_frozen"]
        ),
        "Original FR/NFR labels changed",
    )

    require(
        joined["predicted_label"].equals(
            joined["predicted_label_frozen"]
        ),
        "Frozen classifier predictions changed",
    )

    joined = joined.drop(
        columns=[
            "requirement_text_frozen",
            "proposed_binary_label_frozen",
            "predicted_label_frozen",
        ]
    )

    require(
        joined["ai_label"].isin(AI_LABELS).all(),
        "Unexpected AI semantic label",
    )

    joined["sampling_weight"] = pd.to_numeric(
        joined["sampling_weight"], errors="raise"
    )

    joined["selection_probability"] = pd.to_numeric(
        joined["selection_probability"], errors="raise"
    )

    require(
        np.isfinite(
            joined["sampling_weight"].to_numpy()
        ).all(),
        "Nonfinite sampling weights",
    )

    require(
        joined["sampling_weight"].gt(0).all(),
        "Invalid sampling weights",
    )

    require(
        np.allclose(
            joined["sampling_weight"]
            * joined["selection_probability"],
            1.0,
            rtol=1e-9,
            atol=1e-9,
        ),
        "Weights and inclusion probabilities disagree",
    )

    joined["prediction_correct_bool"] = (
        joined["prediction_correct"]
        .str.lower()
        .map({"true": True, "false": False})
    )

    require(
        joined["prediction_correct_bool"].notna().all(),
        "Invalid correctness flag",
    )

    joined["stratum_expected"] = np.where(
        joined["prediction_correct_bool"],
        "AGREEMENT",
        "DISAGREEMENT",
    )

    require(
        joined["review_stratum"].equals(
            joined["stratum_expected"].astype("string")
        ),
        "Sampling stratum does not match frozen predictions",
    )

    # Check all population and sample strata.
    require(
        len(joined.loc[
            joined["review_stratum"] == "DISAGREEMENT"
        ]) == 64,
        "Expected all 64 disagreement cases",
    )

    require(
        len(joined.loc[
            joined["review_stratum"] == "AGREEMENT"
        ]) == 80,
        "Expected 80 sampled agreement cases",
    )

    for label, (population, sample_size) in (
        EXPECTED_AGREEMENTS.items()
    ):
        subset = joined.loc[
            (joined["review_stratum"] == "AGREEMENT")
            & (joined["proposed_binary_label"] == label)
        ]

        require(
            len(subset) == sample_size,
            f"Unexpected {label} agreement sample size",
        )

        require(
            np.allclose(
                subset["sampling_weight"].to_numpy(),
                population / sample_size,
            ),
            f"Unexpected {label} sampling weights",
        )

    require(
        np.allclose(
            joined.loc[
                joined["review_stratum"] == "DISAGREEMENT",
                "sampling_weight",
            ].to_numpy(),
            1.0,
        ),
        "Disagreement census weights must be one",
    )

    require(
        np.isclose(
            joined["sampling_weight"].sum(),
            368.0,
        ),
        "Sampling weights must total 368",
    )

    # Compare AI decisions with the frozen original
    # and model labels. MIXED/UNCERTAIN are not forced
    # into the binary taxonomy.
    joined["ai_binary"] = joined["ai_label"].isin(
        ["FR", "NFR"]
    )

    joined["ai_matches_original"] = (
        joined["ai_binary"]
        & (
            joined["ai_label"] ==
            joined["proposed_binary_label"]
        )
    )

    joined["ai_matches_model"] = (
        joined["ai_binary"]
        & (
            joined["ai_label"] ==
            joined["predicted_label"]
        )
    )

    joined["ai_differs_original_binary"] = (
        joined["ai_binary"]
        & (
            joined["ai_label"] !=
            joined["proposed_binary_label"]
        )
    )

    joined["ai_mixed_or_uncertain"] = (
        ~joined["ai_binary"]
    )

    def weighted_total(frame, condition):
        return float(
            frame.loc[condition, "sampling_weight"].sum()
        )

    # Descriptive observed sample summaries.
    label_rows = []

    for label in AI_LABELS:
        subset = joined.loc[joined["ai_label"] == label]

        label_rows.append({
            "ai_label": label,
            "observed_count": int(len(subset)),
            "observed_sample_pct": (
                100.0 * len(subset) / 144
            ),
            "estimated_population_count": float(
                subset["sampling_weight"].sum()
            ),
            "estimated_population_pct": (
                100.0 *
                subset["sampling_weight"].sum() / 368
            ),
        })

    label_df = pd.DataFrame(label_rows)

    # Direction and class-specific sampling strata.
    strata_rows = []

    groups = [
        ("DISAGREEMENT", "FR"),
        ("DISAGREEMENT", "NFR"),
        ("AGREEMENT", "FR"),
        ("AGREEMENT", "NFR"),
    ]

    for stratum, original_label in groups:
        subset = joined.loc[
            (joined["review_stratum"] == stratum)
            & (
                joined["proposed_binary_label"] ==
                original_label
            )
        ]

        estimated_population = float(
            subset["sampling_weight"].sum()
        )

        row = {
            "review_stratum": stratum,
            "original_label": original_label,
            "sample_n": int(len(subset)),
            "represented_population": estimated_population,
        }

        for label in AI_LABELS:
            row[f"ai_{label}_observed"] = int(
                (subset["ai_label"] == label).sum()
            )

            row[f"ai_{label}_weighted"] = float(
                subset.loc[
                    subset["ai_label"] == label,
                    "sampling_weight",
                ].sum()
            )

        strata_rows.append(row)

    strata_df = pd.DataFrame(strata_rows)

    # All comparison categories are interpreted
    # as AI judgments, not established truth.
    comparison_definitions = {
        "AI_MATCHES_ORIGINAL_BINARY": "ai_matches_original",
        "AI_DIFFERS_ORIGINAL_BINARY": "ai_differs_original_binary",
        "AI_MATCHES_MODEL_BINARY": "ai_matches_model",
        "AI_MIXED_OR_UNCERTAIN": "ai_mixed_or_uncertain",
    }

    comparison_rows = []

    for name, column in comparison_definitions.items():
        mask = joined[column].astype(bool)

        comparison_rows.append({
            "category": name,
            "observed_count": int(mask.sum()),
            "observed_sample_pct": (
                100.0 * mask.mean()
            ),
            "estimated_population_count": (
                weighted_total(joined, mask)
            ),
            "estimated_population_pct": (
                100.0 * weighted_total(joined, mask) / 368
            ),
        })

    comparison_df = pd.DataFrame(comparison_rows)

    weighted = {
        "population_size": 368,
        "sample_size": 144,
        "sampling_design": (
            "DISAGREEMENT_CENSUS_PLUS_STRATIFIED_AGREEMENT_SAMPLE"
        ),
        "weighted_ai_FR_count": weighted_total(
            joined, joined["ai_label"] == "FR"
        ),
        "weighted_ai_NFR_count": weighted_total(
            joined, joined["ai_label"] == "NFR"
        ),
        "weighted_ai_MIXED_count": weighted_total(
            joined, joined["ai_label"] == "MIXED"
        ),
        "weighted_ai_UNCERTAIN_count": weighted_total(
            joined, joined["ai_label"] == "UNCERTAIN"
        ),
        "weighted_ai_binary_differs_original": weighted_total(
            joined,
            joined["ai_differs_original_binary"],
        ),
        "weighted_ai_matches_original": weighted_total(
            joined, joined["ai_matches_original"],
        ),
        "weighted_ai_mixed_or_uncertain": weighted_total(
            joined, joined["ai_mixed_or_uncertain"],
        ),
    }

    require(
        np.isclose(
            sum(
                weighted[f"weighted_ai_{label}_count"]
                for label in AI_LABELS
            ),
            368,
        ),
        "Weighted label totals do not reconcile",
    )

    weighted_rows = [
        {
            "measure": name,
            "estimated_count": value,
            "estimated_pct_of_368": (
                100.0 * value / 368
                if isinstance(value, (float, int))
                else None
            ),
        }
        for name, value in weighted.items()
        if name.startswith("weighted_")
    ]

    weighted_df = pd.DataFrame(weighted_rows)

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    joined.to_csv(OUT_JOINED, index=False)
    strata_df.to_csv(OUT_STRATA, index=False)
    label_df.to_csv(OUT_LABELS, index=False)
    comparison_df.to_csv(OUT_COMPARE, index=False)
    weighted_df.to_csv(OUT_WEIGHTED, index=False)

    output_hashes = {
        path.name: sha256(path)
        for path in (
            OUT_JOINED,
            OUT_STRATA,
            OUT_LABELS,
            OUT_COMPARE,
            OUT_WEIGHTED,
        )
    }

    report = {
        "script": "56_d1_sampling_weighted_semantic_audit",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "frozen_predictions_sha256": sha256(PRED),
        "sampling_key_sha256": sha256(KEY),
        "ai_assessments_sha256": sha256(AI),
        "population_size": 368,
        "review_sample_size": 144,
        "disagreement_census": 64,
        "sampled_agreements": 80,
        "sampling_weights_sum": float(
            joined["sampling_weight"].sum()
        ),
        "observed_ai_labels": {
            label: int(
                (joined["ai_label"] == label).sum()
            )
            for label in AI_LABELS
        },
        "weighted_estimates": weighted,
        "output_hashes": output_hashes,
        "assessment_type": "SINGLE_AI_PROVISIONAL",
        "sampling_weighting_used": True,
        "design_based_uncertainty_intervals_computed": False,
        "independent_human_validation": False,
        "verified_ground_truth": False,
        "corrected_accuracy_computed": False,
        "corrected_macro_f1_computed": False,
        "frozen_classifier_metrics_modified": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "scientific_status": (
            "EXPLORATORY_AI_SEMANTIC_AUDIT"
        ),
        "limitations": [
            "Weighted results describe provisional AI judgments.",
            "They are not verified label error rates.",
            "The sampling design is stratified by model-label agreement and original class.",
            "MIXED and UNCERTAIN are not mapped to FR or NFR.",
            "No design-based uncertainty intervals are provided.",
            "Reviewer IDs disclosed sampling group membership.",
            "The auditor was not independent of earlier AI review.",
            "No human reference standard was established.",
            "No replacement model accuracy is justified.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            report, indent=2, ensure_ascii=False
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 56: WEIGHTED SEMANTIC AUDIT",
        "=" * 72,
        "",
        "SAMPLE DESIGN",
        "Population: 368",
        "Review sample: 144",
        "Disagreement census: 64",
        "Agreement sample: 80",
        "Weighted population total: 368",
        "",
        "OBSERVED VS WEIGHTED AI LABEL DISTRIBUTION",
        label_df.to_string(index=False),
        "",
        "STRATUM-LEVEL SUMMARY",
        strata_df.to_string(index=False),
        "",
        "AI-ORIGINAL-MODEL COMPARISONS",
        comparison_df.to_string(index=False),
        "",
        "INTERPRETATION",
        "These are exploratory AI judgment estimates.",
        "They are not verified ground truth.",
        "Do not interpret them as corrected accuracy.",
        "",
        "Human validation: NO",
        "Original frozen metrics modified: NO",
        "Classifier inference: NO",
        "Model training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nSAMPLING INTEGRITY")
    print("Frozen predictions: PASS")
    print("Restricted key: PASS")
    print("AI assessment coverage: 144 / 144")
    print("Sampling weights total: 368")
    print("Original labels and predictions: UNCHANGED")

    print("\nAI LABEL DISTRIBUTION")
    print(
        label_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nAI / ORIGINAL / MODEL COMPARISON")
    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nSTRATUM SUMMARY")
    print(
        strata_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nGENERATED FILES")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Sampling-weighted analysis: COMPLETE")
    print("Independent label validation: NO")
    print("Verified contamination or label errors: NO")
    print("Revised classifier performance: NO")
    print("Classifier inference: NO")
    print("Model training: NO")
    print("\nScript 56 completed.")


if __name__ == "__main__":
    main()
