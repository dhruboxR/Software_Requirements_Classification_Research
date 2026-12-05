
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 42: D1 RESIDUAL BATCH 02 AI ASSESSMENT

Reviews 60 D1-D2 pairs:
- 15 sampled D1 candidates
- Neighbor ranks 2 through 5
- Single AI assessor, provisional judgments

No classifier inference, training, screening
population modifications, or test approval.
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

BATCH = (
    TABLES / "40_d1_residual_review_batch_02.csv"
)

BATCH_META = (
    REPORTS / "40_d1_residual_alternative_packets.json"
)

OUT_CSV = (
    TABLES / "42_d1_batch02_ai_assessments.csv"
)

OUT_SUMMARY = (
    TABLES / "42_d1_batch02_summary.csv"
)

OUT_CANDIDATES = (
    TABLES / "42_d1_batch02_candidate_risks.csv"
)

OUT_JSON = (
    REPORTS / "42_d1_batch02_assessment.json"
)

OUT_TXT = (
    REPORTS / "42_d1_batch02_assessment.txt"
)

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

# candidate_id | rank | relationship | explanation
#
# These annotations apply exclusively to the
# specific candidate-rank pair in Batch 02.

ANNOTATIONS = """
RQP0080456|2|D|Viewing trailers of upcoming films differs from automatically updating the home page every Friday with four newly added movies.
RQP0080456|3|U|Updating video likes and dislikes differs from refreshing a website movie listing.
RQP0080456|4|U|Finding nearby cinemas differs from updating the latest movies on the website.
RQP0080456|5|D|Displaying personalized home-page videos differs from a scheduled listing of four newly added movies.
RQP0080457|2|M|Both permit users to update information but D2 omits billing and contact fields and the My Account location.
RQP0080457|3|M|Both permit information updates but D2 lacks the specified billing and contact fields and interface location.
RQP0080457|4|M|Both permit editing personal or payment information but their field coverage and specified interface differ.
RQP0080457|5|D|Redirecting to a merchant to provide bank details differs from editing billing and contact information in My Account.
RQP0080459|2|D|Downloading videos to watch later differs from purchase-authorized streaming within a two-day window.
RQP0080459|3|U|Locating cinemas differs from controlling purchased movie streaming access.
RQP0080459|4|M|Both involve watching video but D2 omits purchase authorization and the two-day streaming limit.
RQP0080459|5|D|Downloading a video differs from streaming a purchased movie during a restricted period.
RQP0080460|2|D|Charging examination application fees differs from configuring free trial periods.
RQP0080460|3|M|Both concern free access but permanent no-charge access differs from configurable temporary trials.
RQP0080460|4|M|Free-of-charge use differs from manager-configured trial periods with parameters.
RQP0080460|5|U|Generating account statements differs from supporting configurable free trials.
RQP0080462|2|M|Both store customer data but D2 does not require retention after account cancellation.
RQP0080462|3|M|Both concern persisted customer information but D2 does not specify retention after cancellation.
RQP0080462|4|M|Both concern customer data storage but D2 emphasizes confidentiality rather than post-cancellation retention.
RQP0080462|5|M|Account deletion and database updates do not specify retaining all customer records following cancellation.
RQP0090468|2|D|A three-minute lead assignment lifecycle differs from two-second general data processing.
RQP0090468|3|D|Lead assignment timing differs from five-second peak-load task processing.
RQP0090468|4|D|Three-minute lead assignment differs from response time to user actions.
RQP0090468|5|D|A deadline for assigning leads differs from a general throughput capacity of fifty tasks per second.
RQP0090478|2|U|Creating a score differs from routing high-scoring sales leads through automatic representative assignment.
RQP0090478|3|U|Converting a musical score differs from processing high-scoring leads.
RQP0090478|4|D|Capturing sales leads differs from routing leads according to their scores.
RQP0090478|5|U|Selecting musical clefs differs from score-based lead processing.
RQP0100495|2|U|Counting whales in audio files differs from playing a sinking-ship sound effect.
RQP0100495|3|D|Controlling game sound differs from triggering a particular sound when a ship sinks.
RQP0100495|4|U|Delivery notification differs from a Battleship sound effect.
RQP0100495|5|U|Processing shipping test orders differs from playing sinking-ship audio.
RQP0100496|2|S|Available twenty-four hours daily and seven days weekly is equivalent to availability 24/7.
RQP0100496|3|M|Availability on weekdays or unspecified days does not require continuous seven-day availability.
RQP0100496|4|S|A site available to users 24/7 expresses the same continuous availability requirement.
RQP0100496|5|S|Maintaining availability 24/7 matches the specified twenty-four-hour seven-day schedule.
RQP0100497|2|M|Both concern concurrency but many simultaneous games differs from 10000 concurrent users within two years.
RQP0100497|3|M|Both concern capacity but simultaneous games and a limit of 1500 simultaneous users are not equivalent.
RQP0100497|4|M|Both concern multiplayer concurrency but D2 specifies Mahjong ten tables and forty players rather than a general large game count.
RQP0100497|5|M|Handling many simultaneous users differs from handling many simultaneous game sessions.
RQP0100512|2|D|Browsing previous games differs from showing an offensive grid at game start.
RQP0100512|3|D|Ending a game differs from displaying an offensive grid on initiation.
RQP0100512|4|D|Displaying team statistics differs from displaying the offensive grid to each player.
RQP0100512|5|U|Converting a score to playable format differs from showing a Battleship offensive grid.
RQP0100515|2|U|Assigning container location differs from horizontally placing ships on a game grid.
RQP0100515|3|U|An upward player movement differs from positioning ships horizontally.
RQP0100515|4|U|An upward movement mechanic differs from placing ships horizontally.
RQP0100515|5|U|Swiping between products differs from positioning Battleship ships.
RQP0100517|2|U|Assigning a container location differs from placing ships diagonally on a grid.
RQP0100517|3|U|A vertical movement mechanic differs from diagonal ship placement.
RQP0100517|4|U|An upward game movement differs from positioning ships diagonally.
RQP0100517|5|U|Navigating shopping products differs from positioning ships diagonally.
RQP0100519|2|D|Checking rosters differs from establishing each player's first-turn status after ship placement.
RQP0100519|3|D|Matching players differs from assigning their first-turn statuses after placing ships.
RQP0100519|4|U|Shipment notification differs from initial Battleship turn status.
RQP0100519|5|U|Tracking an order differs from determining first-turn game status.
RQP0100522|2|U|Notifying sellers of product delivery differs from notifying players of their turn status.
RQP0100522|3|U|Notifying sellers about customer feedback differs from game-turn status notification.
RQP0100522|4|D|Matching game participants differs from notifying each participant of status at the start of a turn.
RQP0100522|5|U|Shipment initiation notification differs from notifying players of turn status.
"""

EXPECTED_SAME_PAIRS = {
    ("RQP0100496", 2): ("RQP0482072", "test"),
    ("RQP0100496", 4): ("RQP0494672", "train"),
    ("RQP0100496", 5): ("RQP0481428", "train"),
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 42")
    print("D1 RESIDUAL BATCH 02 AI ASSESSMENT")
    print("=" * 72)

    metadata = load_json(BATCH_META)

    if sha256(BATCH) != metadata["batch_sha256"]["2"]:
        raise ValueError(
            "Batch 02 SHA-256 differs from Script 40"
        )

    df = pd.read_csv(
        BATCH,
        dtype="string",
        keep_default_na=False,
    )

    if len(df) != 60:
        raise ValueError("Expected exactly 60 pairs")

    if df["candidate_id"].nunique() != 15:
        raise ValueError("Expected 15 D1 candidates")

    if not df["review_batch"].eq("2").all():
        raise ValueError("Unexpected review batch")

    if not df["review_status"].eq("PENDING").all():
        raise ValueError("Review status was modified")

    if not df["assessment_status"].eq("PENDING").all():
        raise ValueError(
            "Original assessment status was modified"
        )

    required = {
        "candidate_id",
        "neighbor_rank",
        "reference_id",
        "reference_frozen_splits",
        "candidate_requirement",
        "reference_requirement",
        "proposed_label",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    keys = [
        (
            str(row["candidate_id"]),
            int(row["neighbor_rank"]),
        )
        for _, row in df.iterrows()
    ]

    if len(set(keys)) != 60:
        raise ValueError(
            "Duplicate candidate-neighbor combinations"
        )

    for candidate, group in df.groupby("candidate_id"):
        if set(group["neighbor_rank"].astype(int)) != {
            2, 3, 4, 5
        }:
            raise ValueError(
                f"Incomplete neighbors: {candidate}"
            )

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        if len(parts) != 4:
            raise ValueError(
                f"Malformed annotation: {line}"
            )

        candidate, rank_text, code, explanation = parts

        if code not in CODES:
            raise ValueError(
                f"Unknown relationship code: {code}"
            )

        key = (candidate, int(rank_text))

        if key in annotations:
            raise ValueError(
                f"Duplicate annotation: {key}"
            )

        if not explanation.strip():
            raise ValueError(
                f"Empty explanation: {key}"
            )

        annotations[key] = {
            "relationship": CODES[code],
            "explanation": explanation,
        }

    if set(keys) != set(annotations):
        raise ValueError(
            "Annotation keys do not match Batch 02.\n"
            f"Missing: {sorted(set(keys) - set(annotations))}\n"
            f"Extra: {sorted(set(annotations) - set(keys))}"
        )

    df["new_ai_relationship"] = [
        annotations[key]["relationship"]
        for key in keys
    ]

    df["new_ai_explanation"] = [
        annotations[key]["explanation"]
        for key in keys
    ]

    df["review_status"] = "AI_ASSESSED"
    df["ai_assessor"] = "GPT-6"
    df["assessor_type"] = "SINGLE_AI_ASSESSOR"

    df["independent_human_reviewed"] = False
    df["semantic_independence_verified"] = False
    df["external_test_approved"] = False

    same_rows = df.loc[
        df["new_ai_relationship"].eq(
            "SAME_REQUIREMENT"
        )
    ]

    actual_same = {
        (
            row["candidate_id"],
            int(row["neighbor_rank"]),
        ): (
            row["reference_id"],
            row["reference_frozen_splits"],
        )
        for _, row in same_rows.iterrows()
    }

    if actual_same != EXPECTED_SAME_PAIRS:
        raise ValueError(
            "Expected equivalent pairs or frozen "
            "split assignments do not match"
        )

    counts = Counter(
        df["new_ai_relationship"]
    )

    summary = (
        df.groupby(
            [
                "proposed_label",
                "new_ai_relationship",
            ],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "pairs"})
    )

    if int(summary["pairs"].sum()) != 60:
        raise ValueError(
            "Pair-level summary does not reconcile"
        )

    candidate_rows = []

    for candidate, group in df.groupby("candidate_id"):
        relationships = set(
            group["new_ai_relationship"]
        )

        highest = next(
            name
            for name in PRIORITY
            if name in relationships
        )

        candidate_rows.append({
            "candidate_id": candidate,
            "proposed_label": group[
                "proposed_label"
            ].iloc[0],
            "pairs_reviewed": len(group),
            "highest_observed_risk": highest,
            "same_requirement_pairs": int(
                group["new_ai_relationship"].eq(
                    "SAME_REQUIREMENT"
                ).sum()
            ),
            "human_verified": False,
        })

    candidates = pd.DataFrame(candidate_rows)

    if len(candidates) != 15:
        raise ValueError(
            "Candidate-level result size mismatch"
        )

    candidate_risk_counts = Counter(
        candidates["highest_observed_risk"]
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
    candidates.to_csv(OUT_CANDIDATES, index=False)

    equivalent_pairs = [
        {
            "candidate_id": row["candidate_id"],
            "reference_id": row["reference_id"],
            "neighbor_rank": int(row["neighbor_rank"]),
            "reference_frozen_splits":
                row["reference_frozen_splits"],
            "provisional": True,
        }
        for _, row in same_rows.iterrows()
    ]

    report = {
        "script": "42_d1_residual_batch02_assessment",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_batch_sha256": sha256(BATCH),
        "assessments_sha256": sha256(OUT_CSV),
        "candidate_risks_sha256": sha256(OUT_CANDIDATES),
        "assessed_pairs": 60,
        "unique_candidates": 15,
        "neighbor_ranks": [2, 3, 4, 5],
        "pair_relationship_counts": dict(counts),
        "candidate_highest_risk_counts": dict(
            candidate_risk_counts
        ),
        "provisional_equivalent_pairs": equivalent_pairs,
        "distinct_equivalent_d1_candidates": (
            same_rows["candidate_id"].nunique()
        ),
        "assessor": "GPT-6",
        "review_type": "AI_ONLY",
        "human_reviewed": False,
        "semantic_independence_verified": False,
        "population_contamination_estimate": None,
        "frozen_368_record_manifest_modified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "Single AI assessor without human validation.",
            "Three equivalent pairs concern one D1 candidate.",
            "Batches 03 and 04 remain unassessed.",
            "Top-five retrieval cannot establish complete "
            "semantic independence from D2.",
            "No classifier-based filtering was performed.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 42: BATCH 02 AI SEMANTIC ASSESSMENT",
        "=" * 72,
        "",
        "PAIR RELATIONSHIPS",
        json.dumps(dict(counts), indent=2),
        "",
        "CLASS SUMMARY",
        summary.to_string(index=False),
        "",
        "CANDIDATE RISK SUMMARY",
        json.dumps(
            dict(candidate_risk_counts), indent=2
        ),
        "",
        "PROVISIONAL EQUIVALENT PAIRS",
        json.dumps(equivalent_pairs, indent=2),
        "",
        "Human verification: NOT PERFORMED",
        "Remaining review batches: 03 and 04",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPAIR RELATIONSHIP COUNTS")

    for name in CODES.values():
        print(f"{name}: {counts.get(name, 0)}")

    print("\nCLASS-LEVEL SUMMARY")
    print(summary.to_string(index=False))

    print("\nHIGHEST RISK PER D1 CANDIDATE")

    for name in PRIORITY:
        print(
            f"{name}: "
            f"{candidate_risk_counts.get(name, 0)}"
        )

    print("\nPROVISIONAL EQUIVALENT PAIRS")

    for row in equivalent_pairs:
        print(
            row["candidate_id"],
            "->",
            row["reference_id"],
            "rank",
            row["neighbor_rank"],
            "split",
            row["reference_frozen_splits"],
        )

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Batch 02 assessment: COMPLETE")
    print("Human verification: NOT PERFORMED")
    print("Remaining review batches: 03, 04")
    print("Frozen screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 42 completed.")


if __name__ == "__main__":
    main()
