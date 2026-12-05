
#!/usr/bin/env python3
"""
SCRIPT 43: D1 RESIDUAL BATCH 03 AI ASSESSMENT

Assess 60 D1-D2 pairs across 15 D1 requirements,
with D2 neighbor ranks 2 through 5.

Judgments are AI-only and provisional.

No classifier inference, training, modifications to
the frozen screening baseline, or test approval.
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

BATCH = TABLES / "40_d1_residual_review_batch_03.csv"
META = REPORTS / "40_d1_residual_alternative_packets.json"

OUT_CSV = TABLES / "43_d1_batch03_ai_assessments.csv"
OUT_SUMMARY = TABLES / "43_d1_batch03_summary.csv"
OUT_CANDIDATES = TABLES / "43_d1_batch03_candidate_risks.csv"
OUT_JSON = REPORTS / "43_d1_batch03_assessment.json"
OUT_TXT = REPORTS / "43_d1_batch03_assessment.txt"

CODES = {
    "S": "SAME_REQUIREMENT",
    "M": "RELATED_MATERIAL_DIFFERENCE",
    "D": "RELATED_DISTINCT_REQUIREMENT",
    "U": "UNRELATED",
    "?": "UNCERTAIN",
}

PRIORITY = [
    "SAME_REQUIREMENT",
    "UNCERTAIN",
    "RELATED_MATERIAL_DIFFERENCE",
    "RELATED_DISTINCT_REQUIREMENT",
    "UNRELATED",
]

# candidate_id | neighbor_rank | code | explanation
ANNOTATIONS = """
RQP0100531|2|U|Marking a sunk ship on an offensive grid differs from converting a musical score.
RQP0100531|3|U|Marking a sunk ship differs from delineating musical score measures.
RQP0100531|4|U|Marking a sunk ship differs from testing shipping orders.
RQP0100531|5|U|Marking a sunk ship differs from selling financial stocks.
RQP0100532|2|U|Defining a shot after a hit differs from delineating musical measures.
RQP0100532|3|D|Both involve games but player matching differs from defining a shot after a hit.
RQP0100532|4|U|Defining a shot differs from protection against system damage.
RQP0100532|5|U|Defining a game shot differs from compliance with security standards.
RQP0100533|2|U|Switching players after a missed shot differs from preserving preferences after failure.
RQP0100533|3|U|Miss-based player role changes differ from system damage protection.
RQP0100533|4|U|Changing player roles after misses differs from error messages.
RQP0100533|5|D|Both involve games but player matching differs from changing offensive and defensive status after a missed shot.
RQP0110542|2|D|Completing entire user tasks within two minutes differs from a five-second basic-operation response.
RQP0110542|3|D|User task completion within two minutes differs from two-second execution of basic operations.
RQP0110542|4|D|Completing tasks within two minutes differs from two-second interaction response time.
RQP0110542|5|M|Both concern efficient interaction but D2 lacks the two-minute task completion and user role conditions.
RQP0110543|2|M|Both concern ease of learning but D2 omits the ten-minute learning bound and specific user groups.
RQP0110543|3|M|Both concern learnability but D2 does not specify callers supervisors or ten minutes.
RQP0110543|4|M|Both concern learnability but D2 omits the ten-minute quantitative requirement.
RQP0110543|5|D|Learnability within ten minutes differs from two-second response to routine inputs.
RQP0110550|2|U|Supervisor-only advertising of empty slots differs from supermarket service hours.
RQP0110550|3|U|Role-restricted slot advertising differs from business-hour uptime.
RQP0110550|4|D|Both restrict actions by role but selling products after administrator permission differs from supervisors advertising empty slots.
RQP0110550|5|D|Viewing schedules differs from supervisor-only advertising of available slots.
RQP0110551|2|D|Viewing a schedule differs from supervisor-only entering caller schedules and advertising time slots.
RQP0110551|3|U|Supervisor schedule permissions differ from business-hour availability.
RQP0110551|4|U|Limiting free users daily calls differs from restricting schedule entry to supervisors.
RQP0110551|5|D|Scheduling meetings differs from restricting supervisor entry of caller schedules.
RQP0120564|2|M|Both concern extensibility but D2 omits transparent addition of resources and the one-day interruption bound.
RQP0120564|3|D|Fast updates differ from adding resources transparently with limited service interruption.
RQP0120564|4|D|Notifying users of data-package changes differs from dynamic resource addition.
RQP0120564|5|M|Both concern scalability but D2 omits transparent resource additions and limits on disruption.
RQP0120575|2|M|Both include encryption and integrity or tamper protection but D2 lacks the WS-Security requirement.
RQP0120575|3|M|Both require encryption but D2 specifies stored privacy-sensitive data without WS-Security or integrity checking.
RQP0120575|4|M|General data security lacks D1 encryption WS-Security and integrity constraints.
RQP0120575|5|M|Both require encryption but D2 omits WS-Security and integrity checking.
RQP0140597|2|M|Both restrict actions to authorized users but D2 does not specify commissioner-only league setting changes.
RQP0140597|3|D|Roster access differs from exclusive commissioner authorization to change league settings.
RQP0140597|4|D|Admin-only profile administration differs from commissioner-only league setting changes.
RQP0140597|5|D|Dispute system updates differ from league settings restricted to commissioners.
RQP0140601|2|M|Both address usability for new users but D2 sets a different activity and ninety-minute criterion instead of navigation in thirty seconds.
RQP0140601|3|D|Generic web navigation differs from thirty-second league and team page navigation.
RQP0140601|4|U|Starting a two-player game differs from navigating league pages in thirty seconds.
RQP0140601|5|D|Signing up for an account differs from navigation speed through league and team pages.
RQP0140607|2|U|A user being familiar with web servers differs from the application running on a web application server.
RQP0140607|3|M|Both concern web application implementation but D2 specifies browser-facing technologies and platforms without explicitly requiring an application server.
RQP0140607|4|D|Access from browsers and hardware differs from deploying an application on a web application server.
RQP0140607|5|D|Server responsibility for website maintenance differs from requiring the application to run on a web application server.
RQP0140610|2|U|Assigning hearing dates differs from the application update maintenance window.
RQP0140610|3|U|Scheduling sports matches differs from Wednesday system update timing.
RQP0140610|4|D|Sending notifications about updates differs from scheduling application updates within a specified window.
RQP0140610|5|U|Updating an application record status differs from scheduling software updates.
RQP0150617|2|D|Integrating an impact analysis system differs from synchronizing budget entities before the budget starts.
RQP0150617|3|D|Transferring money between accounts differs from synchronizing account and organizational master data.
RQP0150617|4|D|Balance transfers differ from loading organizational and financial entities before budgeting.
RQP0150617|5|D|Generating reports differs from synchronizing complete financial entity records prior to budgeting.
RQP0150622|2|D|Setting performance expectations differs from requiring budget completion by ninety-eight percent of trained users.
RQP0150622|3|U|Concurrent user capacity differs from trained users completing budgets on time.
RQP0150622|4|U|Concurrent capacity after launch differs from successful budget completion after training.
RQP0150622|5|U|Service availability targets differ from the proportion of users completing budgets after training.
"""

EXPECTED_COUNTS = {
    "SAME_REQUIREMENT": 0,
    "RELATED_MATERIAL_DIFFERENCE": 13,
    "RELATED_DISTINCT_REQUIREMENT": 25,
    "UNRELATED": 22,
    "UNCERTAIN": 0,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 43")
    print("D1 RESIDUAL BATCH 03 AI ASSESSMENT")
    print("=" * 72)

    metadata = read_json(META)

    if sha256(BATCH) != metadata["batch_sha256"]["3"]:
        raise ValueError("Batch 03 checksum mismatch")

    df = pd.read_csv(
        BATCH,
        dtype="string",
        keep_default_na=False,
    )

    required = {
        "candidate_id",
        "neighbor_rank",
        "reference_id",
        "reference_frozen_splits",
        "candidate_requirement",
        "reference_requirement",
        "proposed_label",
        "review_batch",
        "review_status",
        "assessment_status",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 60:
        raise ValueError("Expected 60 pairs")

    if df["candidate_id"].nunique() != 15:
        raise ValueError("Expected 15 D1 candidates")

    if not df["review_batch"].eq("3").all():
        raise ValueError("Wrong batch number")

    if not df["review_status"].eq("PENDING").all():
        raise ValueError("Review status has changed")

    if not df["assessment_status"].eq("PENDING").all():
        raise ValueError("Pair already assessed")

    keys = [
        (row["candidate_id"], int(row["neighbor_rank"]))
        for _, row in df.iterrows()
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate candidate-rank keys")

    for cid, group in df.groupby("candidate_id"):
        ranks = set(group["neighbor_rank"].astype(int))
        if ranks != {2, 3, 4, 5}:
            raise ValueError(
                f"Incomplete ranks for {cid}: {ranks}"
            )

        if group["candidate_requirement"].nunique() != 1:
            raise ValueError(
                f"Candidate text inconsistency: {cid}"
            )

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        if len(parts) != 4:
            raise ValueError(
                f"Malformed annotation: {line}"
            )

        cid, rank_text, code, explanation = parts
        key = (cid, int(rank_text))

        if code not in CODES:
            raise ValueError(
                f"Invalid relationship code: {code}"
            )

        if key in annotations:
            raise ValueError(
                f"Duplicate annotation: {key}"
            )

        if not explanation.strip():
            raise ValueError(
                f"Empty explanation for {key}"
            )

        annotations[key] = (
            CODES[code],
            explanation,
        )

    if set(annotations) != set(keys):
        raise ValueError(
            "Annotation membership mismatch.\n"
            f"Missing: {sorted(set(keys) - set(annotations))}\n"
            f"Extra: {sorted(set(annotations) - set(keys))}"
        )

    df["new_ai_relationship"] = [
        annotations[key][0] for key in keys
    ]

    df["new_ai_explanation"] = [
        annotations[key][1] for key in keys
    ]

    df["review_status"] = "AI_ASSESSED"
    df["ai_assessor"] = "GPT-6"
    df["assessor_type"] = "SINGLE_AI_ASSESSOR"
    df["independent_human_reviewed"] = False
    df["semantic_independence_verified"] = False
    df["external_test_approved"] = False

    counts = Counter(df["new_ai_relationship"])

    actual_counts = {
        name: counts.get(name, 0)
        for name in EXPECTED_COUNTS
    }

    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Unexpected review counts: {actual_counts}"
        )

    summary = (
        df.groupby(
            ["proposed_label", "new_ai_relationship"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "pairs"})
    )

    candidates = []

    for cid, group in df.groupby("candidate_id"):
        relations = set(group["new_ai_relationship"])

        highest = next(
            category for category in PRIORITY
            if category in relations
        )

        candidates.append({
            "candidate_id": cid,
            "proposed_label": group["proposed_label"].iloc[0],
            "pairs_reviewed": len(group),
            "highest_observed_risk": highest,
            "same_requirement_pairs": int(
                group["new_ai_relationship"].eq(
                    "SAME_REQUIREMENT"
                ).sum()
            ),
            "independent_human_reviewed": False,
        })

    candidate_df = pd.DataFrame(candidates)

    if len(candidate_df) != 15:
        raise ValueError("Candidate summary mismatch")

    risk_counts = Counter(
        candidate_df["highest_observed_risk"]
    )

    outputs = [
        OUT_CSV,
        OUT_SUMMARY,
        OUT_CANDIDATES,
        OUT_JSON,
        OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUT_CSV, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    candidate_df.to_csv(OUT_CANDIDATES, index=False)

    report = {
        "script": "43_d1_residual_batch03_assessment",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_batch_sha256": sha256(BATCH),
        "assessment_sha256": sha256(OUT_CSV),
        "candidate_risks_sha256": sha256(
            OUT_CANDIDATES
        ),
        "assessed_pairs": 60,
        "distinct_d1_candidates": 15,
        "neighbor_ranks": [2, 3, 4, 5],
        "relationship_counts": actual_counts,
        "candidate_highest_risk_counts": dict(
            risk_counts
        ),
        "provisional_equivalent_pairs": [],
        "assessor": "GPT-6",
        "assessor_type": "SINGLE_AI_ASSESSOR",
        "independent_human_reviewed": False,
        "semantic_ground_truth_verified": False,
        "semantic_independence_verified": False,
        "top_five_review_completed_for_sample": False,
        "population_contamination_estimate": None,
        "frozen_368_record_manifest_modified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "Single AI assessor without human validation.",
            "No rank-2-through-5 equivalence detected "
            "in Batch 03; this is not proof of independence.",
            "Batch 04 remains unassessed.",
            "Top-five retrieval can miss semantic equivalents.",
            "Candidate-level population inference is deferred.",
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
        "SCRIPT 43: BATCH 03 SEMANTIC ASSESSMENT",
        "=" * 72,
        "",
        "PAIR RELATIONSHIPS",
        json.dumps(actual_counts, indent=2),
        "",
        "CLASS-LEVEL SUMMARY",
        summary.to_string(index=False),
        "",
        "CANDIDATE-LEVEL RISK",
        json.dumps(dict(risk_counts), indent=2),
        "",
        "Human validation: NOT PERFORMED",
        "Batch 04: PENDING",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPAIR RELATIONSHIP COUNTS")
    for category in CODES.values():
        print(
            f"{category}: {counts.get(category, 0)}"
        )

    print("\nCLASS-LEVEL SUMMARY")
    print(summary.to_string(index=False))

    print("\nHIGHEST RISK PER D1 CANDIDATE")
    for category in PRIORITY:
        print(
            f"{category}: {risk_counts.get(category, 0)}"
        )

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Batch 03 AI assessment: COMPLETE")
    print("Human validation: NOT PERFORMED")
    print("Batch 04: PENDING")
    print("Frozen screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 43 completed.")


if __name__ == "__main__":
    main()
