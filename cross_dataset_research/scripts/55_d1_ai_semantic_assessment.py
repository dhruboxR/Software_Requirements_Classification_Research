
#!/usr/bin/env python3
"""
SCRIPT 55: GPT-6 SEMANTIC ASSESSMENT OF 144 D1 REQUIREMENTS

Records one provisional AI assessment for each requirement
in the Script 54 Reviewer A packet.

Labels:
FR, NFR, MIXED, UNCERTAIN

This is not human adjudication, independent inter-rater
validation, or a correction of the original dataset.

No model inference, training, prediction modification,
dataset relabeling, or metric adjustment is performed.
"""

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"

SOURCE = (
    TABLES / "54_d1_combined_blinded_reviewer_A.csv"
)
SOURCE_META = (
    REPORTS / "54_d1_agreement_sampling.json"
)

OUT_ASSESSMENTS = (
    TABLES / "55_d1_ai_semantic_assessments.csv"
)
OUT_SUMMARY = (
    TABLES / "55_d1_ai_semantic_label_summary.csv"
)
OUT_JSON = (
    REPORTS / "55_d1_ai_semantic_assessment.json"
)
OUT_TXT = (
    REPORTS / "55_d1_ai_semantic_assessment.txt"
)

# Format:
# review number | label | confidence | explanation
#
# Assessment is based on requirement text and the
# Script 53 operational FR/NFR codebook.
#
# No original labels or model predictions are used
# to define the labels below.

ANNOTATIONS = """
001|MIXED|MEDIUM|Viewing statistics is functional; the minimum number per page is a display capacity constraint.
002|FR|HIGH|Records transaction IP addresses as an audit logging operation.
003|MIXED|MEDIUM|Administration of system functions involves interface placement and control capabilities.
004|MIXED|HIGH|Page navigation is functional; the one-click limit constrains interaction effort.
005|MIXED|MEDIUM|Processes payments using a specified external API.
006|MIXED|MEDIUM|Selectable map regions are functional; visual clarity concerns usability.
007|FR|HIGH|Prompts users for confirmation before a player action.
008|NFR|HIGH|Requires a secondary database storage architecture.
009|NFR|HIGH|Constrains invocation to a specified shell command.
010|MIXED|MEDIUM|Movie access is functional; free access establishes an entitlement condition.
011|FR|HIGH|Plays a sound when a shot misses.
012|FR|HIGH|Allocates and delivers the requested product.
013|NFR|MEDIUM|Specifies web as the access platform.
014|MIXED|MEDIUM|Exports reports through buttons using mandatory file formats.
015|FR|HIGH|Provides reset and backspace editing operations.
016|FR|HIGH|Provides navigation back to the startup screen.
017|FR|HIGH|Provides an online help section.
018|FR|HIGH|Notifies customers of policy changes.
019|FR|MEDIUM|Manages data received from database and catalogue sources.
020|FR|HIGH|Lets users scroll a campus map.
021|MIXED|MEDIUM|Requires login to access the system, imposing an authentication restriction.
022|FR|HIGH|Provides transaction reporting and KPI analysis functions.
023|NFR|HIGH|Requires a specific animation implementation technology.
024|NFR|MEDIUM|Constrains the number of passwords per user.
025|FR|HIGH|Supports products appearing in multiple submenus.
026|MIXED|MEDIUM|Allows configuration changes subject to a role restriction.
027|FR|HIGH|Provides pause and resume navigation controls.
028|MIXED|MEDIUM|Transactions require valid credentials under a security policy.
029|MIXED|MEDIUM|Student registration functionality uses a self-service interaction design.
030|FR|HIGH|Plays ship audio in response to a shot.
031|MIXED|MEDIUM|Runs integrity verification with a weekly schedule.
032|MIXED|MEDIUM|Provides authentication with credential requirements.
033|FR|HIGH|Maintains the player state for each turn.
034|NFR|HIGH|Specifies interface look and feel and intuitiveness.
035|NFR|HIGH|Defines staff support availability and service hours.
036|MIXED|MEDIUM|Permits card activation but restricts it to administrators.
037|NFR|HIGH|Constrains consistent locations for interface elements.
038|FR|HIGH|Displays ship images in the game grid.
039|FR|MEDIUM|Stores delivery location information.
040|FR|HIGH|Provides website viewing of stored information.
041|MIXED|MEDIUM|Logs out on exit as a security-related behavior.
042|NFR|MEDIUM|Requires a text-based presentation interface.
043|MIXED|MEDIUM|Restricts streaming using purchase state and viewing duration.
044|MIXED|MEDIUM|Provides navigation menus with a prescribed page hierarchy layout.
045|MIXED|HIGH|Displays recent messages with count and character limits.
046|MIXED|MEDIUM|Viewing and editing functions require authenticated access.
047|MIXED|MEDIUM|Purchasing is functional but restricted to registered customers.
048|MIXED|MEDIUM|Access to sales records is subject to an authorization policy.
049|NFR|HIGH|Font size must support readability.
050|FR|HIGH|Presents map and building information in tabbed views.
051|FR|HIGH|Produces hit sound effects when shots land.
052|FR|HIGH|Supports configuring and administering trial subscriptions.
053|FR|MEDIUM|Displays the game grid from a periscope viewpoint.
054|NFR|MEDIUM|Requires login to comply with a restricted access policy.
055|FR|HIGH|Automatically backs up and restores data on request.
056|MIXED|MEDIUM|Stores customer data with retention after cancellation.
057|NFR|HIGH|Mandates a specific media encoding and playback technology.
058|FR|HIGH|Provides an optional context field for recorded information.
059|FR|HIGH|Supports changing and updating information on the server.
060|FR|HIGH|Supports regular expression searches.
061|FR|HIGH|Allows website information updates.
062|FR|MEDIUM|Retains customer preference and purchase data.
063|FR|HIGH|Maintains laboratory schedules and equipment documentation.
064|NFR|HIGH|Requires icons to clearly communicate their purposes.
065|NFR|HIGH|Sets minimum concurrent user capacity at six.
066|NFR|HIGH|Constrains the system to existing hardware.
067|FR|HIGH|Generates inventory adjustment documents on request.
068|FR|HIGH|Supports entering, storing and modifying product formulas.
069|FR|HIGH|Supports managing product menus for POS terminals.
070|FR|HIGH|Builds product menus using accounting-system product lists.
071|MIXED|HIGH|Allows prepaid-card status lookup with a five-second limit.
072|MIXED|HIGH|Specifies customer login with a five-second response limit.
073|MIXED|HIGH|Supports account cancellation and deactivation within two minutes.
074|MIXED|HIGH|Adds and removes movies with a five-minute time limit.
075|NFR|HIGH|Specifies visual appeal and desired color aesthetics.
076|NFR|HIGH|Sets a measurable availability target of 99.5 percent.
077|NFR|HIGH|Requires operation during streaming-server failure.
078|NFR|MEDIUM|Imposes a one-day promotional update turnaround constraint.
079|NFR|MEDIUM|Constrains data integrity when incorrect input occurs.
080|NFR|HIGH|Requires stored card information to be encrypted.
081|NFR|MEDIUM|Specifies inclusive suitability for a broad audience.
082|MIXED|MEDIUM|Provides purchased movie streaming subject to platform and duration constraints.
083|FR|HIGH|Allows customers to submit movie reviews.
084|MIXED|HIGH|Updates a movie list weekly and limits displayed items to four.
085|NFR|HIGH|Specifies performance time and percentile constraints.
086|NFR|HIGH|Requires lead assignment within a three-minute lifecycle.
087|NFR|HIGH|Specifies defect report availability around the clock.
088|FR|HIGH|Transfers scored lead data to an enterprise system.
089|FR|MEDIUM|Routes high-score leads through ARA processing.
090|FR|HIGH|Provides a parameter-maintenance interface.
091|FR|MEDIUM|Verifies authentication and rights before updates.
092|FR|HIGH|Receives representative lists from an enterprise system.
093|FR|HIGH|Plays a sinking ship sound on a game event.
094|MIXED|MEDIUM|Prevents identity disclosure through an information access restriction.
095|FR|HIGH|Removes inactive players after twenty-four hours.
096|FR|HIGH|Displays an offensive grid after game initiation.
097|MIXED|MEDIUM|Prevents players from seeing opponents grids as a privacy restriction.
098|FR|HIGH|Prevents placement of overlapping ships.
099|FR|HIGH|Lets the offensive player select a shot each turn.
100|FR|HIGH|Marks sunk ships in the defensive grid.
101|FR|HIGH|Displays the type of ship sunk.
102|FR|HIGH|Ends the game when the final opposing ship is sunk.
103|NFR|HIGH|Specifies usability and a two-minute task completion target.
104|MIXED|MEDIUM|Permits slot advertising while restricting it to supervisors.
105|NFR|HIGH|Sets interface simplicity with a beta-test satisfaction measure.
106|MIXED|MEDIUM|Provides monitoring functions with a prediction and support goal.
107|NFR|HIGH|Specifies availability percentages although the two targets conflict.
108|MIXED|HIGH|Processes transactions with a minimum annual volume capacity.
109|NFR|MEDIUM|Sets feature release and maintenance delivery cadence.
110|NFR|MEDIUM|Requires portability and future platform adaptability.
111|NFR|HIGH|Requires compliance with visual branding standards.
112|NFR|HIGH|Mandates nomenclature consistency with existing systems.
113|NFR|HIGH|Specifies learnability with a ninety percent retention target.
114|FR|HIGH|Provides connections to additional WCS databases.
115|MIXED|MEDIUM|Supports international data and access subject to approval restrictions.
116|MIXED|MEDIUM|Provides authentication and restricts access to authorized staff.
117|NFR|MEDIUM|Prohibits automatic login and credential cookies.
118|NFR|HIGH|Defines scheduled formula maintenance and verification deadlines.
119|MIXED|MEDIUM|Restricts system access to roles assigned through an external identity service.
120|FR|HIGH|Displays and attaches timestamps to messages.
121|FR|HIGH|Reschedules meetings to resolve conflicts.
122|FR|HIGH|Includes agendas in meeting proposals.
123|NFR|MEDIUM|Requires quick access without a measurable threshold.
124|NFR|MEDIUM|Constrains calculation correctness against user-selected rules.
125|NFR|HIGH|Limits query response time to seven seconds.
126|FR|HIGH|Allows viewing questions and their answers.
127|FR|HIGH|Allows logged-in users to ask questions.
128|FR|HIGH|Provides administrator post approval before publication.
129|FR|HIGH|Allows customers to select toppings.
130|FR|HIGH|Captures customer names.
131|FR|HIGH|Stores customer email addresses.
132|FR|HIGH|Prompts customers for pickup dates.
133|FR|HIGH|Provides drill-down medical-record viewing after login.
134|MIXED|MEDIUM|Performs inactivity logout with a one-hour security threshold.
135|MIXED|MEDIUM|Performs backups on a daily schedule.
136|NFR|HIGH|Requires branding consistency and appealing visual design.
137|MIXED|MEDIUM|Defines user access functions with privacy and authentication restrictions.
138|FR|HIGH|Prompts for desired delivery time.
139|FR|HIGH|Alerts clinicians after failed login.
140|FR|HIGH|Provides a return-to-list action for incorrect patient selection.
141|FR|MEDIUM|Displays each entry in full.
142|NFR|HIGH|Specifies service behavior under high load by throttling.
143|NFR|HIGH|Sets minimum mean time between failures.
144|NFR|HIGH|Requires confidentiality through secure server infrastructure.
"""


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 55")
    print("GPT-6 SEMANTIC REQUIREMENT ASSESSMENT")
    print("=" * 72)

    outputs = [
        OUT_ASSESSMENTS,
        OUT_SUMMARY,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    meta = json.loads(
        SOURCE_META.read_text(encoding="utf-8")
    )

    require(
        sha256(SOURCE) ==
        meta["outputs_sha256"][SOURCE.name],
        "Frozen blinded packet checksum mismatch",
    )

    require(
        meta["combined_review_items"] == 144,
        "Expected 144 review items",
    )

    source = pd.read_csv(
        SOURCE,
        dtype="string",
        keep_default_na=False,
    )

    require(
        len(source) == 144,
        "Expected 144 requirement rows",
    )

    require(
        source["review_item_id"].is_unique,
        "Duplicate review item IDs",
    )

    require(
        source["human_label"].eq("").all(),
        "Human review packet already contains labels",
    )

    # Parse the complete set of AI assessments.
    records = []
    seen = set()

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        require(
            len(parts) == 4,
            f"Malformed annotation: {line}",
        )

        number, label, confidence, explanation = parts
        review_id = f"D1R-{int(number):03d}"

        require(
            review_id not in seen,
            f"Duplicate annotation: {review_id}",
        )

        require(
            label in {"FR", "NFR", "MIXED", "UNCERTAIN"},
            f"Invalid label: {review_id}",
        )

        require(
            confidence in {"HIGH", "MEDIUM", "LOW"},
            f"Invalid confidence: {review_id}",
        )

        require(
            bool(explanation.strip()),
            f"Missing explanation: {review_id}",
        )

        seen.add(review_id)

        records.append({
            "review_item_id": review_id,
            "ai_label": label,
            "ai_confidence": confidence,
            "ai_rationale": explanation,
        })

    annotations = pd.DataFrame(records)

    require(
        len(annotations) == 144,
        "Expected 144 AI assessments",
    )

    require(
        set(annotations["review_item_id"]) ==
        set(source["review_item_id"]),
        "Annotation and packet membership mismatch",
    )

    # Attach assessments without changing source data.
    reviewed = source[
        ["review_item_id", "requirement_text"]
    ].merge(
        annotations,
        on="review_item_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    require(
        reviewed["ai_label"].notna().all(),
        "Missing AI labels",
    )

    require(
        reviewed["ai_rationale"].notna().all(),
        "Missing AI explanations",
    )

    reviewed["assessor"] = "GPT-6"
    reviewed["assessment_status"] = "AI_PROVISIONAL"
    reviewed["human_reviewed"] = False
    reviewed["verified_ground_truth"] = False

    counts = Counter(reviewed["ai_label"])

    summary = pd.DataFrame([
        {
            "ai_label": label,
            "count": counts.get(label, 0),
            "percentage": (
                100 * counts.get(label, 0) / 144
            ),
        }
        for label in ("FR", "NFR", "MIXED", "UNCERTAIN")
    ])

    require(
        int(summary["count"].sum()) == 144,
        "Class totals do not reconcile",
    )

    require(
        dict(counts) == {
            "FR": 63,
            "NFR": 42,
            "MIXED": 39,
        },
        f"Unexpected annotation counts: {counts}",
    )

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    reviewed.to_csv(OUT_ASSESSMENTS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    report = {
        "script": "55_d1_ai_semantic_assessment",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_sha256": sha256(SOURCE),
        "source_protocol_sha256": sha256(SOURCE_META),
        "assessment_count": len(reviewed),
        "ai_assessor": "GPT-6",
        "assessment_method": (
            "SINGLE_AI_SEMANTIC_ASSESSMENT"
        ),
        "assessment_labels": {
            label: int(counts.get(label, 0))
            for label in (
                "FR", "NFR", "MIXED", "UNCERTAIN"
            )
        },
        "all_requirements_assessed": True,
        "human_review_completed": False,
        "independent_validation_completed": False,
        "original_labels_modified": False,
        "model_predictions_modified": False,
        "metric_recalculation_performed": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "assessment_sha256": sha256(OUT_ASSESSMENTS),
        "summary_sha256": sha256(OUT_SUMMARY),
        "limitations": [
            "All labels are provisional AI judgments.",
            "One AI reviewer is not an independent human reviewer.",
            "MIXED is outside the frozen binary model taxonomy.",
            "The packet includes all disagreements and sampled agreements.",
            "Sampling weights are needed for population estimates.",
            "Original performance metrics must remain unchanged.",
            "Existing review IDs encode sampling membership.",
            "No verified ground truth has been established.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 55: GPT-6 SEMANTIC REVIEW",
        "=" * 72,
        "",
        "PROVISIONAL AI LABEL DISTRIBUTION",
        summary.to_string(index=False),
        "",
        "Assessment coverage: 144 / 144",
        "AI assessor: GPT-6",
        "Verified ground truth: NO",
        "Independent human validation: NO",
        "Original labels modified: NO",
        "Model predictions modified: NO",
        "Performance metrics recomputed: NO",
        "Classifier inference: NO",
        "Model training: NO",
        "",
        "Assessment file:",
        str(OUT_ASSESSMENTS),
        "",
        "SCIENTIFIC LIMITATIONS",
        *report["limitations"],
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nAI SEMANTIC ASSESSMENT")
    print("Requirements reviewed:", len(reviewed))
    print(summary.to_string(index=False))

    print("\nINTEGRITY")
    print("Source checksum: PASS")
    print("Annotation coverage: PASS")
    print("Independent human labels: NO")
    print("Original labels modified: NO")
    print("Model predictions modified: NO")
    print("Metrics recomputed: NO")

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("AI semantic assessment: COMPLETED")
    print("Independent label validation: NOT COMPLETED")
    print("Further classifier inference: NO")
    print("Model training: NO")

    print("\nScript 55 completed.")


if __name__ == "__main__":
    main()
