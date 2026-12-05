
#!/usr/bin/env python3
"""
SCRIPT 52: QUALITATIVE REVIEW OF D1 DISAGREEMENTS

Records 64 provisional GPT-6 assessments.

Reviews whether the original or predicted FR/NFR
label is more defensible, and identifies requirement
themes and possible causes of disagreement.

No:
- Classifier inference or training
- Changes to original labels
- Changes to model predictions
- Metric recomputation using AI-adjusted labels
- Claims of human adjudication or verified ground truth
"""

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

SOURCE = TABLES / "51_d1_error_review_packet.csv"
SOURCE_META = REPORTS / "51_d1_error_diagnostics.json"
EVALUATION_META = REPORTS / "50_d1_frozen_exploratory_evaluation.json"

OUT_ASSESSMENTS = (
    TABLES / "52_d1_qualitative_error_assessments.csv"
)
OUT_SUMMARY = (
    TABLES / "52_d1_qualitative_review_summary.csv"
)
OUT_THEMES = (
    TABLES / "52_d1_error_theme_summary.csv"
)
OUT_ADJUDICATION = (
    TABLES / "52_d1_human_adjudication_packet.csv"
)
OUT_JSON = (
    REPORTS / "52_d1_qualitative_error_review.json"
)
OUT_TXT = (
    REPORTS / "52_d1_qualitative_error_review.txt"
)

DECISIONS = {
    "M": "MODEL_MORE_DEFENSIBLE",
    "O": "ORIGINAL_MORE_DEFENSIBLE",
    "B": "BOTH_DEFENSIBLE",
    "?": "INSUFFICIENT_CONTEXT",
}

# One annotation per requirement:
# ID | decision | theme | explanation
#
# These are provisional assessments of the supplied
# requirement statements, not verified ground truth.
#
# Requirement themes are descriptive, not newly
# assigned FR/NFR classes.

ANNOTATIONS = """
RQP0070370|M|USABILITY|Windows XP look and feel and intuitive GUI design are primarily usability and interface quality constraints.
RQP0260685|O|DATA_MANAGEMENT|Maintaining laboratory schedules and equipment documentation describes system data management capabilities.
RQP0410825|M|USABILITY|Font readability is a visual accessibility and usability quality requirement.
RQP0070369|O|PRODUCT_MANAGEMENT|Allowing a product to belong to multiple submenus specifies a concrete functional capability.
RQP0210670|B|REGISTRATION|Self-service describes an interaction style while supporting student registration describes functional scope.
RQP0080460|O|SUBSCRIPTION|Supporting manager-configured trial periods is a functional subscription management capability.
RQP0080462|B|DATA_RETENTION|Storing customer records is functional while retention after cancellation imposes a data lifecycle constraint.
RQP0310722|B|ADMINISTRATION|Administrative control describes an access or interface constraint but also identifies where functions are performed.
RQP0320734|O|DATA_ENTRY|Providing an optional context field describes the required structure of a data entry function.
RQP0080464|B|ACCESS_CONTROL|Free access to all streamed movies combines an access entitlement with a pricing restriction.
RQP0100521|O|GAME_STATE|Maintaining offensive or defensive player status specifies game state management behavior.
RQP0410817|B|AUTHENTICATION|Requiring a valid login is an authentication restriction expressed as a functional access precondition.
RQP0320747|O|DATA_DISPLAY|Making information viewable through the website describes an information display capability.
RQP0320752|B|ACCESS_CONTROL|Login-gated medical data viewing and editing combines supported operations with a security restriction.
RQP0410826|M|USABILITY|Icons clearly communicating their functions is an interface comprehensibility quality.
RQP0160634|O|SEARCH|Regular expression support describes a concrete search capability.
RQP0410821|O|TEXT_EDITING|Backspace and reset provide explicit functionality to correct typing errors.
RQP0320748|O|DATA_EDITING|Making information updatable specifies a system editing capability.
RQP0380801|O|ORDER_FULFILLMENT|Allocating and delivering selected products describes fulfillment behavior rather than a quality target.
RQP0140604|M|GAME_ACTION|Requesting confirmation before dropping or trading a player specifies an observable interaction behavior.
RQP0250680|M|MAP_NAVIGATION|Allowing map scrolling is a specific navigation function.
RQP0250683|M|NAVIGATION|Providing a way back to the startup screen is a concrete navigation function.
RQP0140602|B|NAVIGATION|One-click access to specified pages combines a navigation feature with a measurable interaction limit.
RQP0140603|B|DATA_DISPLAY|Showing player statistics is functional while at least twenty-five per page is a display capacity constraint.
RQP0250682|M|MAP_NAVIGATION|A pause and resume button controlling map interaction specifies functionality.
RQP0310720|B|AUDIT_LOGGING|Recording transaction IP addresses is a concrete logging operation motivated by auditing and security.
RQP0100491|M|GAME_DISPLAY|Displaying ship-type images in a grid is observable game presentation behavior.
RQP0250679|M|USER_INTERFACE|Displaying campus map and building information in tabs specifies an interface feature.
RQP0080428|B|AUTHORIZATION|Activating a prepaid card is functional while limiting this action to administrators is an authorization policy.
RQP0350765|M|DATA_MANAGEMENT|Managing information received from database and catalogue describes system data handling functionality.
RQP0140597|B|AUTHORIZATION|Changing league settings is functional while commissioner-only permission is an access control rule.
RQP0130591|M|DATA_EXPORT|Exporting reports in spreadsheet formats using buttons is a concrete functional export capability.
RQP0140598|B|NAVIGATION|A navigation menu is functional while consistent placement and page indexing can be assessed as interface design constraints.
RQP0250681|B|USABILITY|Showing selectable map areas is a feature but recognizable visual cues are also a usability requirement.
RQP0100490|M|GAME_DISPLAY|Displaying grids in a periscope view specifies game presentation behavior.
RQP0320740|B|SESSION_SECURITY|Automatic logout on exit specifies behavior supporting session security.
RQP0080422|M|HELP_SUPPORT|Providing a website help section is a concrete content and assistance feature.
RQP0100494|M|GAME_AUDIO|Playing a hit sound when a shot strikes a target is an event-triggered game function.
RQP0080426|M|STREAMING_ACCESS|Allowing movie streams only after purchase and during two days is a functional access rule.
RQP0080442|O|TECHNOLOGY_CONSTRAINT|Requiring Flash for home-page animation specifies an implementation technology constraint.
RQP0100493|M|GAME_AUDIO|Playing a miss sound when a shot misses is an event-triggered game function.
RQP0080434|M|NOTIFICATION|Notifying customers about policy changes specifies an observable notification function.
RQP0180645|O|DEPLOYMENT|Requiring web-based access is a delivery platform and deployment constraint.
RQP0070353|B|RECOVERY|Automatic backup and on-demand restoration are functional operations serving recoverability.
RQP0140599|O|UI_CONSISTENCY|Consistent placement of action items and navigation buttons is primarily interface consistency.
RQP0080414|B|INTEGRATION|Calling the CyberSource API processes payments functionally while specifying a required external integration.
RQP0160625|O|INTERFACE_CONSTRAINT|Requiring the pine command for program invocation specifies an interface and invocation constraint.
RQP0080392|B|DATA_RETENTION|Retaining buying preferences describes data persistence and an information management capability.
RQP0450953|B|AUTHENTICATION|Requiring one password per user is a credential policy implemented through login functionality.
RQP0140596|B|AUTHENTICATION|Username and password authentication combines a security requirement with a specified access mechanism.
RQP0120559|M|REPORTING|Providing portals and administrator transaction reporting with KPIs describes concrete analysis functionality.
RQP0080425|B|STREAMING_ACCESS|Movie purchasing is a function while restricting it to registered customers is an access policy.
RQP0320733|M|DELIVERY_DATA|Storing the destination for a doughnut delivery describes a data recording capability.
RQP0160630|O|INTERFACE_CONSTRAINT|A text-based interface imposes a presentation constraint on available mail listings.
RQP0080432|B|DATA_INTEGRITY|Running weekly verification scripts specifies an operation and a periodic data integrity control.
RQP0310718|B|AUTHENTICATION|Requiring credentials for every transaction is a functional authentication rule and security restriction.
RQP0200665|B|AUTHENTICATION|Logging in under restricted access policy combines authentication functionality and access controls.
RQP0100492|M|GAME_AUDIO|Playing ship-at-sea audio when a player fires is a game event response.
RQP0140600|B|MESSAGE_BOARD|Showing recent messages is a feature while five items and one hundred fifty characters are quantitative display limits.
RQP0140609|O|DATA_ARCHITECTURE|Using a secondary database for historical statistics specifies a storage architecture constraint.
RQP0080423|O|SERVICE_AVAILABILITY|Staff telephone support from seven to seven on weekdays specifies an operational service-hours constraint.
RQP0080416|O|TECHNOLOGY_CONSTRAINT|Windows Media Player version nine is a specified streaming technology constraint.
RQP0080429|B|AUTHORIZATION|Sales information access is functional while limiting it to authorized personnel is a security rule.
RQP0320739|M|DATA_EDITING|Changing and updating server information describes a concrete data modification capability.
"""


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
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


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 52")
    print("QUALITATIVE CLASSIFICATION ERROR REVIEW")
    print("=" * 72)

    outputs = [
        OUT_ASSESSMENTS,
        OUT_SUMMARY,
        OUT_THEMES,
        OUT_ADJUDICATION,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    meta = load_json(SOURCE_META)
    evaluation = load_json(EVALUATION_META)

    require(
        sha256(SOURCE) == meta["outputs_sha256"][SOURCE.name],
        "Script 51 review packet checksum mismatch",
    )

    require(
        meta.get("apparent_errors") == 64,
        "Script 51 error count mismatch",
    )

    require(
        meta.get("review_packet_status") == "PENDING",
        "Unexpected original packet status",
    )

    require(
        meta.get("human_label_validation") is False,
        "Unexpected human validation status",
    )

    require(
        evaluation.get("scientific_status")
        == "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected evaluation scientific status",
    )

    require(
        meta.get("source_evaluation_report_sha256")
        == sha256(EVALUATION_META),
        "Parent evaluation report hash mismatch",
    )

    df = pd.read_csv(
        SOURCE,
        dtype={"requirement_id": "string"},
        keep_default_na=False,
    )

    required = {
        "requirement_id",
        "requirement_text",
        "proposed_binary_label",
        "predicted_label",
        "error_direction",
        "confidence",
        "probability_fr",
        "probability_nfr",
        "in_sensitivity",
        "label_review_decision",
        "independent_human_reviewed",
        "original_label_modified",
    }

    require(
        required.issubset(df.columns),
        f"Missing input columns: {sorted(required-set(df.columns))}",
    )

    require(len(df) == 64, "Expected 64 disagreements")
    require(
        df["requirement_id"].nunique() == 64,
        "Expected 64 distinct requirement IDs",
    )

    require(
        df["label_review_decision"].eq("PENDING").all(),
        "Original packet was already annotated",
    )

    require(
        df["proposed_binary_label"].isin(
            ["FR", "NFR"]
        ).all(),
        "Unexpected original class labels",
    )

    require(
        df["predicted_label"].isin(["FR", "NFR"]).all(),
        "Unexpected prediction classes",
    )

    require(
        df["proposed_binary_label"].ne(
            df["predicted_label"]
        ).all(),
        "Packet includes matching predictions",
    )

    require(
        df["error_direction"].eq(
            df["proposed_binary_label"]
            + "_TO_"
            + df["predicted_label"]
        ).all(),
        "Error direction mismatch",
    )

    require(
        df["independent_human_reviewed"]
        .astype(str).str.lower().eq("false").all(),
        "Unexpected prior human review",
    )

    require(
        df["original_label_modified"]
        .astype(str).str.lower().eq("false").all(),
        "Original label modification detected",
    )

    require(
        df["requirement_text"].astype(str)
        .str.strip().ne("").all(),
        "Blank requirement texts",
    )

    directions = df["error_direction"].value_counts().to_dict()

    require(
        directions == {
            "NFR_TO_FR": 45,
            "FR_TO_NFR": 19,
        },
        "Original disagreement direction totals changed",
    )

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        require(
            len(parts) == 4,
            f"Malformed annotation: {line}",
        )

        rid, code, theme, explanation = parts

        require(
            code in DECISIONS,
            f"Unknown decision code: {rid}",
        )

        require(
            theme.strip() != "",
            f"Missing theme: {rid}",
        )

        require(
            explanation.strip() != "",
            f"Missing explanation: {rid}",
        )

        require(
            rid not in annotations,
            f"Duplicate annotation: {rid}",
        )

        annotations[rid] = {
            "decision": DECISIONS[code],
            "theme": theme,
            "explanation": explanation,
        }

    expected_ids = set(df["requirement_id"])

    require(
        set(annotations) == expected_ids,
        "Annotation IDs do not match the packet.\n"
        f"Missing: {sorted(expected_ids - set(annotations))}\n"
        f"Extra: {sorted(set(annotations) - expected_ids)}",
    )

    # Preserve original labels and predictions.
    reviewed = df.copy()

    reviewed["label_review_decision"] = [
        annotations[rid]["decision"]
        for rid in reviewed["requirement_id"]
    ]

    reviewed["error_category"] = [
        annotations[rid]["theme"]
        for rid in reviewed["requirement_id"]
    ]

    reviewed["review_explanation"] = [
        annotations[rid]["explanation"]
        for rid in reviewed["requirement_id"]
    ]

    reviewed["ai_assessor"] = "GPT-6"
    reviewed["review_status"] = "AI_ASSESSED_PROVISIONAL"
    reviewed["independent_human_reviewed"] = False
    reviewed["original_label_modified"] = False

    reviewed["requires_human_adjudication"] = True

    reviewed["high_confidence_disagreement"] = (
        pd.to_numeric(
            reviewed["confidence"],
            errors="raise",
        ) >= 0.90
    )

    require(
        int(
            reviewed["high_confidence_disagreement"].sum()
        ) == 48,
        "High-confidence disagreement count mismatch",
    )

    summary = (
        reviewed.groupby(
            ["error_direction", "label_review_decision"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "requirements"})
    )

    themes = (
        reviewed.groupby(
            ["error_direction", "error_category"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "requirements"})
        .sort_values(
            ["requirements", "error_category"],
            ascending=[False, True],
        )
    )

    require(
        int(summary["requirements"].sum()) == 64,
        "Decision summary does not reconcile",
    )

    require(
        int(themes["requirements"].sum()) == 64,
        "Theme summary does not reconcile",
    )

    # Provide the full review with original evidence.
    # Human reviewers must not be given AI decisions
    # as verified ground truth.
    adjudication = reviewed[
        [
            "requirement_id",
            "requirement_text",
            "proposed_binary_label",
            "predicted_label",
            "confidence",
            "error_direction",
            "label_review_decision",
            "error_category",
            "review_explanation",
        ]
    ].copy()

    adjudication["human_final_label"] = ""
    adjudication["human_review_explanation"] = ""
    adjudication["human_reviewer_id"] = ""
    adjudication["human_review_status"] = "PENDING"
    adjudication["human_disagreement_with_ai"] = ""

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    reviewed.to_csv(OUT_ASSESSMENTS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    themes.to_csv(OUT_THEMES, index=False)
    adjudication.to_csv(OUT_ADJUDICATION, index=False)

    counts = Counter(
        reviewed["label_review_decision"]
    )

    metadata = {
        "script": "52_d1_qualitative_error_review",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_packet_sha256": sha256(SOURCE),
        "source_metadata_sha256": sha256(SOURCE_META),
        "reviewed_requirements": 64,
        "original_disagreement_directions": directions,
        "provisional_decision_counts": {
            value: counts.get(value, 0)
            for value in DECISIONS.values()
        },
        "high_confidence_disagreements": 48,
        "assessment_type": "SINGLE_AI_ASSESSOR",
        "assessor": "GPT-6",
        "human_adjudication_completed": False,
        "all_decisions_provisional": True,
        "original_labels_modified": False,
        "model_predictions_modified": False,
        "classification_metrics_recomputed": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "outputs_sha256": {
            path.name: sha256(path)
            for path in [
                OUT_ASSESSMENTS,
                OUT_SUMMARY,
                OUT_THEMES,
                OUT_ADJUDICATION,
            ]
        },
        "limitations": [
            "AI annotations are not human ground truth.",
            "Only model-label disagreements were reviewed.",
            "Correctly predicted requirements may also have incorrect labels.",
            "FR/NFR decisions depend on the classification taxonomy.",
            "Mixed requirements may require decomposition.",
            "Prediction confidence does not establish correctness.",
            "No adjusted performance score is justified.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 52: QUALITATIVE ERROR REVIEW",
        "=" * 72,
        "",
        "REVIEW COVERAGE",
        "Apparent model-label disagreements: 64",
        "High-confidence disagreements: 48",
        "",
        "PROVISIONAL LABEL ASSESSMENTS",
        json.dumps(
            metadata["provisional_decision_counts"],
            indent=2,
        ),
        "",
        "DIRECTION-LEVEL SUMMARY",
        summary.to_string(index=False),
        "",
        "REQUIREMENT THEMES",
        themes.to_string(index=False),
        "",
        "Independent human adjudication: PENDING",
        "Original dataset labels: UNCHANGED",
        "Model predictions: UNCHANGED",
        "Evaluation metrics: UNCHANGED",
        "Classifier inference: NO",
        "Model training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPROVISIONAL REVIEW DECISIONS")

    for name in DECISIONS.values():
        print(f"{name}: {counts.get(name, 0)}")

    print("\nDIRECTION-LEVEL SUMMARY")
    print(summary.to_string(index=False))

    print("\nMOST FREQUENT REQUIREMENT THEMES")
    print(themes.head(15).to_string(index=False))

    print("\nGENERATED FILES")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("AI qualitative review: COMPLETE")
    print("Independent human adjudication: PENDING")
    print("Frozen labels and predictions: UNCHANGED")
    print("Metrics recomputed: NO")
    print("Further classifier inference: NO")
    print("Model training: NO")
    print("Independent external test: NOT VERIFIED")

    print("\nScript 52 completed.")


if __name__ == "__main__":
    main()
