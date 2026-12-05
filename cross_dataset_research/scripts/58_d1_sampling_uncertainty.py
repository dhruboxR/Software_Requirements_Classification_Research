
#!/usr/bin/env python3
"""
SCRIPT 58: D1 SAMPLING UNCERTAINTY AND RESEARCH SUMMARY

Calculates approximate design-based 95% intervals
for provisional AI semantic assessment proportions.

Design:
- Census of 19 FR-to-NFR disagreements
- Census of 45 NFR-to-FR disagreements
- SRS without replacement: 34 of 129 FR agreements
- SRS without replacement: 46 of 175 NFR agreements

Intervals reflect sampling variation conditional on
the recorded AI assessments, NOT AI labeling uncertainty,
verified ground truth, or a population error rate.

No classifier inference, training, relabeling,
or corrected performance calculations.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math

import numpy as np
import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

JOINED = TABLES / "56_d1_semantic_audit_joined.csv"
META56 = REPORTS / "56_d1_sampling_weighted_semantic_audit.json"

META54 = REPORTS / "54_d1_agreement_sampling.json"
META55 = REPORTS / "55_d1_ai_semantic_assessment.json"
META57 = REPORTS / "57_d1_ai_review_consistency.json"
META50 = REPORTS / "50_d1_frozen_exploratory_evaluation.json"

OUT_INTERVALS = TABLES / "58_d1_semantic_sampling_intervals.csv"
OUT_STRATA = TABLES / "58_d1_design_variance_by_stratum.csv"
OUT_JSON = REPORTS / "58_d1_sampling_uncertainty.json"
OUT_TXT = REPORTS / "58_d1_sampling_uncertainty.txt"

POPULATION = 368
Z = 1.96

STRATA = {
    ("DISAGREEMENT", "FR"): (19, 19),
    ("DISAGREEMENT", "NFR"): (45, 45),
    ("AGREEMENT", "FR"): (129, 34),
    ("AGREEMENT", "NFR"): (175, 46),
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_prior_artifacts():
    m50 = load_json(META50)
    m54 = load_json(META54)
    m55 = load_json(META55)
    m56 = load_json(META56)
    m57 = load_json(META57)

    require(
        sha256(JOINED) ==
        m56["output_hashes"][JOINED.name],
        "Script 56 joined table checksum mismatch",
    )

    require(
        m56["population_size"] == POPULATION,
        "Population size mismatch",
    )

    require(
        m56["review_sample_size"] == 144,
        "Review sample size mismatch",
    )

    require(
        m54["combined_review_items"] == 144,
        "Script 54 review count mismatch",
    )

    require(
        m55["assessment_count"] == 144,
        "Script 55 assessment count mismatch",
    )

    require(
        m57["requirements_compared"] == 64,
        "Script 57 comparison count mismatch",
    )

    require(
        m57["strict_reversal_count"] == 0,
        "Script 57 reversal count changed",
    )

    require(
        m50["scientific_status"] ==
        "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected evaluation scientific status",
    )

    require(
        m55["human_review_completed"] is False,
        "Unexpected human validation status",
    )

    require(
        m56["verified_ground_truth"] is False,
        "Unexpected ground truth verification",
    )

    require(
        m56["corrected_accuracy_computed"] is False,
        "Prior audit recalculated accuracy",
    )

    require(
        m56["corrected_macro_f1_computed"] is False,
        "Prior audit recalculated macro-F1",
    )

    require(
        m57["inter_rater_reliability_estimated"] is False,
        "Unexpected independent-rater reliability claim",
    )

    return m50, m54, m55, m56, m57


def prepare_data():
    df = pd.read_csv(
        JOINED,
        dtype={"requirement_id": "string"},
        keep_default_na=False,
    )

    required = {
        "requirement_id",
        "review_item_id",
        "review_stratum",
        "proposed_binary_label",
        "predicted_label",
        "ai_label",
        "sampling_weight",
        "selection_probability",
    }

    require(
        required.issubset(df.columns),
        "Missing Script 56 columns",
    )

    require(
        len(df) == 144,
        "Expected 144 review records",
    )

    require(
        df["requirement_id"].is_unique,
        "Duplicate requirement IDs",
    )

    require(
        df["review_item_id"].is_unique,
        "Duplicate review item IDs",
    )

    require(
        df["ai_label"].isin(
            ["FR", "NFR", "MIXED", "UNCERTAIN"]
        ).all(),
        "Unexpected AI class",
    )

    require(
        df["proposed_binary_label"].isin(
            ["FR", "NFR"]
        ).all(),
        "Unexpected original class",
    )

    require(
        df["predicted_label"].isin(
            ["FR", "NFR"]
        ).all(),
        "Unexpected model class",
    )

    df["sampling_weight"] = pd.to_numeric(
        df["sampling_weight"],
        errors="raise",
    )

    df["selection_probability"] = pd.to_numeric(
        df["selection_probability"],
        errors="raise",
    )

    require(
        np.isfinite(
            df["sampling_weight"].to_numpy()
        ).all(),
        "Nonfinite sampling weights",
    )

    require(
        np.isclose(
            df["sampling_weight"].sum(),
            POPULATION,
            atol=1e-8,
        ),
        "Sampling weights do not total 368",
    )

    require(
        np.allclose(
            df["sampling_weight"]
            * df["selection_probability"],
            1.0,
            rtol=1e-9,
            atol=1e-9,
        ),
        "Sampling probability and weight mismatch",
    )

    for (stratum, label), (N, n) in STRATA.items():
        group = df.loc[
            df["review_stratum"].eq(stratum)
            & df["proposed_binary_label"].eq(label)
        ]

        require(
            len(group) == n,
            f"Incorrect sample size: {stratum}/{label}",
        )

        require(
            np.allclose(
                group["sampling_weight"],
                N / n,
                rtol=1e-9,
                atol=1e-9,
            ),
            f"Incorrect weight: {stratum}/{label}",
        )

        if stratum == "DISAGREEMENT":
            require(
                group["predicted_label"].ne(label).all(),
                "Disagreement stratum contains an agreement",
            )
        else:
            require(
                group["predicted_label"].eq(label).all(),
                "Agreement stratum contains a disagreement",
            )

    return df


def construct_indicators(df):
    original = df["proposed_binary_label"]
    model = df["predicted_label"]
    ai = df["ai_label"]

    binary = ai.isin(["FR", "NFR"])

    return {
        "AI_FR": ai.eq("FR"),
        "AI_NFR": ai.eq("NFR"),
        "AI_MIXED": ai.eq("MIXED"),
        "AI_UNCERTAIN": ai.eq("UNCERTAIN"),
        "AI_MATCHES_ORIGINAL_BINARY":
            binary & ai.eq(original),
        "AI_DIFFERS_ORIGINAL_BINARY":
            binary & ai.ne(original),
        "AI_MATCHES_MODEL_BINARY":
            binary & ai.eq(model),
        "AI_MIXED_OR_UNCERTAIN":
            ai.isin(["MIXED", "UNCERTAIN"]),
    }


def compute_interval(df, indicator, name):
    """
    Stratified total estimator:
        T_hat = sum_h N_h * ybar_h

    Stratified variance estimator:
        V_hat(T_hat) =
          sum_h N_h^2 (1 - n_h/N_h) s_h^2 / n_h

    For census strata, variance contribution = 0.

    Normal approximation intervals are clipped to
    [0,1]. These are conditional design intervals.
    """

    frame = df.copy()
    frame["indicator"] = np.asarray(
        indicator,
        dtype=float,
    )

    estimated_count = 0.0
    variance_count = 0.0
    details = []

    for (stratum, label), (N, n) in STRATA.items():
        group = frame.loc[
            frame["review_stratum"].eq(stratum)
            & frame["proposed_binary_label"].eq(label)
        ]

        y = group["indicator"].to_numpy(
            dtype=float
        )

        sample_mean = float(y.mean())
        estimated_stratum_total = N * sample_mean

        if N == n:
            sample_variance = 0.0
            variance_contribution = 0.0
        else:
            require(
                n >= 2,
                "Variance requires at least two samples",
            )

            sample_variance = float(
                np.var(y, ddof=1)
            )

            variance_contribution = (
                (N ** 2)
                * (1.0 - n / N)
                * sample_variance
                / n
            )

        estimated_count += estimated_stratum_total
        variance_count += variance_contribution

        details.append({
            "measure": name,
            "stratum": stratum,
            "original_label": label,
            "population_N": N,
            "sample_n": n,
            "sample_indicator_count": int(y.sum()),
            "sample_indicator_rate": sample_mean,
            "estimated_stratum_count":
                estimated_stratum_total,
            "sample_variance": sample_variance,
            "variance_contribution":
                variance_contribution,
        })

    estimated_proportion = (
        estimated_count / POPULATION
    )

    standard_error = (
        math.sqrt(variance_count) / POPULATION
    )

    lower = max(
        0.0,
        estimated_proportion - Z * standard_error,
    )

    upper = min(
        1.0,
        estimated_proportion + Z * standard_error,
    )

    result = {
        "measure": name,
        "observed_sample_count": int(
            frame["indicator"].sum()
        ),
        "estimated_population_count":
            estimated_count,
        "estimated_proportion":
            estimated_proportion,
        "estimated_percentage":
            100 * estimated_proportion,
        "design_standard_error_percentage_points":
            100 * standard_error,
        "approx_95_lower_percentage":
            100 * lower,
        "approx_95_upper_percentage":
            100 * upper,
        "interval_type":
            "CONDITIONAL_DESIGN_BASED_NORMAL_APPROX",
    }

    return result, details


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 58")
    print("SAMPLING UNCERTAINTY AND RESEARCH SUMMARY")
    print("=" * 72)

    outputs = [
        OUT_INTERVALS,
        OUT_STRATA,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    m50, m54, m55, m56, m57 = check_prior_artifacts()
    df = prepare_data()

    print("\nSOURCE INTEGRITY")
    print("Script 56 assessment table: PASS")
    print("Script 54 sampling design: PASS")
    print("Script 57 consistency status: PASS")
    print("Sampling weights total: 368")
    print("Assessment sample: 144")

    indicators = construct_indicators(df)

    interval_rows = []
    stratum_rows = []

    for name, values in indicators.items():
        result, details = compute_interval(
            df, values, name
        )

        interval_rows.append(result)
        stratum_rows.extend(details)

    intervals = pd.DataFrame(interval_rows)
    strata = pd.DataFrame(stratum_rows)

    require(
        np.isclose(
            intervals.loc[
                intervals["measure"].isin(
                    [
                        "AI_FR",
                        "AI_NFR",
                        "AI_MIXED",
                        "AI_UNCERTAIN",
                    ]
                ),
                "estimated_population_count",
            ].sum(),
            POPULATION,
        ),
        "Weighted AI class totals do not reconcile",
    )

    for measure, expected_key in (
        ("AI_FR", "weighted_ai_FR_count"),
        ("AI_NFR", "weighted_ai_NFR_count"),
        ("AI_MIXED", "weighted_ai_MIXED_count"),
        ("AI_UNCERTAIN", "weighted_ai_UNCERTAIN_count"),
        (
            "AI_DIFFERS_ORIGINAL_BINARY",
            "weighted_ai_binary_differs_original",
        ),
        (
            "AI_MATCHES_ORIGINAL_BINARY",
            "weighted_ai_matches_original",
        ),
        (
            "AI_MIXED_OR_UNCERTAIN",
            "weighted_ai_mixed_or_uncertain",
        ),
    ):
        actual = float(
            intervals.loc[
                intervals["measure"].eq(measure),
                "estimated_population_count",
            ].iloc[0]
        )

        expected = float(
            m56["weighted_estimates"][expected_key]
        )

        require(
            np.isclose(
                actual, expected,
                rtol=1e-9,
                atol=1e-7,
            ),
            f"Script 56 estimate mismatch: {measure}",
        )

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    intervals.to_csv(OUT_INTERVALS, index=False)
    strata.to_csv(OUT_STRATA, index=False)

    report = {
        "script": "58_d1_sampling_uncertainty",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_joined_sha256": sha256(JOINED),
        "input_metadata_sha256": {
            "script50": sha256(META50),
            "script54": sha256(META54),
            "script55": sha256(META55),
            "script56": sha256(META56),
            "script57": sha256(META57),
        },
        "population": POPULATION,
        "reviewed_sample": 144,
        "strata": [
            {
                "review_stratum": stratum,
                "original_label": label,
                "population": N,
                "sample": n,
            }
            for (stratum, label), (N, n)
            in STRATA.items()
        ],
        "interval_method": (
            "STRATIFIED_SRSWOR_FINITE_POPULATION_CORRECTION"
        ),
        "normal_critical_value": Z,
        "intervals": interval_rows,
        "script57_strict_reversals": 0,
        "frozen_d1_original_accuracy": (
            304 / 368
        ),
        "frozen_d1_original_macro_f1": (
            0.823326
        ),
        "historical_d2_accuracy_approx": 0.8927,
        "historical_d2_macro_f1_approx": 0.8804,
        "intervals_conditional_on_ai_assessments": True,
        "semantic_judgment_uncertainty_estimated": False,
        "verified_ground_truth": False,
        "human_validation": False,
        "corrected_classifier_metrics_computed": False,
        "classifier_inference": False,
        "classifier_training": False,
        "original_labels_modified": False,
        "model_predictions_modified": False,
        "external_test_approved": False,
        "output_hashes": {
            OUT_INTERVALS.name: sha256(OUT_INTERVALS),
            OUT_STRATA.name: sha256(OUT_STRATA),
        },
        "limitations": [
            "Intervals reflect only agreement-stratum sampling.",
            "The 64 disagreement cases were a census.",
            "Sampling is without replacement.",
            "Normal intervals may be imperfect for rare events.",
            "Fixed AI judgments are not verified ground truth.",
            "Systematic AI classification errors are not included.",
            "The auditor was not independent of earlier AI reviews.",
            "Cross-source comparisons are descriptive, not causal.",
            "No revised model accuracy or macro-F1 is justified.",
            "Historical checkpoint training identity remains unverified.",
            "Independent external test validity is not established.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            report, indent=2, ensure_ascii=False
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 58: D1 SAMPLING UNCERTAINTY",
        "=" * 72,
        "",
        "POPULATION: 368",
        "AI-ASSESSMENT SAMPLE: 144",
        "DISAGREEMENT CENSUS: 64",
        "AGREEMENT SAMPLE: 80",
        "",
        "DESIGN-BASED APPROXIMATE 95% INTERVALS",
        intervals.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        ),
        "",
        "SCIENTIFIC INTERPRETATION",
        "The intervals are conditional on provisional AI labels.",
        "They do not quantify AI assessor error.",
        "They are not verified label error-rate intervals.",
        "",
        "FROZEN MODEL EVALUATION",
        "Original D1 accuracy: 82.61%",
        "Original D1 macro-F1: 82.33%",
        "Historical D2 accuracy: approximately 89.27%",
        "Historical D2 macro-F1: approximately 88.04%",
        "",
        "SCRIPT 57 CONSISTENCY",
        "Strict binary reversals: 0",
        "Independent inter-rater validation: NO",
        "",
        "REMAINING LIMITATIONS",
        *report["limitations"],
        "",
        "Model predictions modified: NO",
        "Original labels modified: NO",
        "Further classifier inference: NO",
        "Model training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nSAMPLING-BASED ESTIMATES")
    display = intervals[
        [
            "measure",
            "estimated_percentage",
            "design_standard_error_percentage_points",
            "approx_95_lower_percentage",
            "approx_95_upper_percentage",
        ]
    ]

    print(
        display.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nGENERATED FILES")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Sampling uncertainty: ESTIMATED")
    print("AI judgment uncertainty: NOT ESTIMATED")
    print("Verified label corrections: NO")
    print("Corrected model performance: NO")
    print("Frozen datasets and checkpoint: UNCHANGED")
    print("Classifier inference: NO")
    print("Training: NO")

    print("\nScript 58 completed.")


if __name__ == "__main__":
    main()
