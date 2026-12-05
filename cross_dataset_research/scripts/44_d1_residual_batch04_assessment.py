
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 44: FINAL RESIDUAL SEMANTIC REVIEW BATCH

Record provisional AI-only assessments of 60
D1-D2 pairs from Batch 04, ranks 2 through 5.

No classifier loading, prediction, training,
exclusion, or external test approval.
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

BATCH = TABLES / "40_d1_residual_review_batch_04.csv"
META = REPORTS / "40_d1_residual_alternative_packets.json"

OUT_CSV = TABLES / "44_d1_batch04_ai_assessments.csv"
OUT_SUMMARY = TABLES / "44_d1_batch04_summary.csv"
OUT_CANDIDATES = TABLES / "44_d1_batch04_candidate_risks.csv"
OUT_JSON = REPORTS / "44_d1_batch04_assessment.json"
OUT_TXT = REPORTS / "44_d1_batch04_assessment.txt"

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

# candidate_id | rank | code | explanation
ANNOTATIONS = """
RQP0160625|2|U|Launching the program with the pine command differs from running the system in debug mode.
RQP0160625|3|U|Launching a program from the shell differs from automatically reporting detected system errors.
RQP0160625|4|U|A specific program invocation command differs from displaying dialogue boxes about errors.
RQP0160625|5|U|Launching a program with a command differs from displaying error messages and corrective actions.
RQP0170636|2|D|Prompting a user to enter a monetary amount differs from displaying a payment amount after searching.
RQP0170636|3|D|Requesting an amount from the user differs from collecting and recording a dispensed amount.
RQP0170636|4|D|Prompting for a monetary amount differs from dispensing money after a successful transaction.
RQP0170636|5|D|Requesting a monetary amount differs from checking an account balance before a transaction.
RQP0180647|2|D|Summarizing participant availability and scheduling conflicts differs from viewing information about initiated meetings.
RQP0180647|3|D|A general meeting scheduling and chat tool differs from summarizing participants availability and conflicts.
RQP0180647|4|D|Negotiating a meeting date differs from presenting a scan of available slots and schedule conflicts.
RQP0180647|5|D|Viewing pending meetings differs from providing a participant availability and conflict summary.
RQP0180649|2|M|General meeting scheduling does not include suggesting a virtual meeting when no physical location is feasible.
RQP0180649|3|D|Displaying meetings in chronological order differs from conditionally recommending virtual meetings.
RQP0180649|4|D|Allowing users to specify custom locations differs from suggesting a virtual meeting when no location is feasible.
RQP0180649|5|D|Viewing pending meetings differs from proposing a virtual meeting when no physical location is available.
RQP0220671|2|D|Importing data from spreadsheet and other formats differs from matching application forms to Excel hardcopies.
RQP0220671|3|D|Defining input field data types differs from replicating the appearance of existing hardcopy forms.
RQP0220671|4|D|Opening legacy Excel spreadsheets differs from designing forms to match hardcopy counterparts.
RQP0220671|5|D|Data entry validation rules differ from visual correspondence with provided Excel hardcopy forms.
RQP0250683|2|D|Redirecting users to a main screen after login differs from providing a way to return to the startup screen.
RQP0250683|3|D|Skipping a splash screen differs from returning to the startup screen.
RQP0250683|4|U|Administrator restart after failure differs from navigating back to the startup screen.
RQP0250683|5|D|Loading the main page after logout differs from a general function to return to the startup screen.
RQP0320725|2|M|Choosing from available products relates to selecting a topping but does not explicitly provide topping selection.
RQP0320725|3|D|Selecting a restaurant differs from selecting a preferred food topping.
RQP0320725|4|D|Fast recipe searching and recommendations differ from choosing a topping.
RQP0320725|5|D|Personalizing meal plans for allergies and dietary choices differs from selecting a particular topping.
RQP0320733|2|D|Negotiating a meeting location differs from recording a doughnut delivery destination.
RQP0320733|3|U|Sending a request to a central transaction system differs from storing a delivery location.
RQP0320733|4|D|Resolving a meeting location conflict differs from retaining a doughnut delivery destination.
RQP0320733|5|M|Selecting a destination on a map relates to delivery location handling but does not explicitly require storing the doughnut destination.
RQP0320738|2|D|Restricting database modifications to authorized updates differs from synchronizing only changed parts with a server.
RQP0320738|3|M|General data updating lacks the requirement to transfer or update only changed parts during server connection.
RQP0320738|4|D|Rebuilding all cached data at startup differs from updating only changed components when connecting to a server.
RQP0320738|5|D|Uploading item versions while retaining earlier versions differs from updating changed parts only.
RQP0350770|2|M|Guest registration and role choice overlap access management but omit the specified permissions privacy and authentication rules.
RQP0350770|3|M|Requiring ID and password overlaps authentication but does not capture the guest exception and complete role permissions.
RQP0350770|4|M|Defining access roles and permissions overlaps part of the requirement but omits the specified privacy and authentication conditions.
RQP0350770|5|M|Per-user access privileges overlap role-based security but omit the full access and password rules.
RQP0350771|2|M|Protection against malicious interference overlaps system security but does not capture the full human and system corruption risk.
RQP0350771|3|M|High data security and integrity overlap corruption prevention but the exact protected scope and obligation differ.
RQP0350771|4|M|Robust security measures overlap corruption prevention but do not specifically require minimizing human and system corruption.
RQP0350771|5|D|Broad protection against failures and harms differs from minimizing system and human corruption through security.
RQP0410826|2|D|Showing descriptions for visualizations differs from making each icon clearly represent its function.
RQP0410826|3|D|Customizing interface icons and colors differs from requiring icons to communicate represented features clearly.
RQP0410826|4|M|Consistent notification symbols and colors relate to clear icon meaning but do not cover all feature icons.
RQP0410826|5|D|Changing icons in interfaces differs from requiring each icon to illustrate its corresponding function.
RQP0410829|2|U|Displaying category item counts differs from displaying every entry in full.
RQP0410829|3|M|Showing complete property details overlaps full-entry presentation but applies to a narrower specified information type.
RQP0410829|4|D|Providing a detail-entry form differs from displaying existing entries in full.
RQP0410829|5|M|Showing all submitted form data overlaps complete display but does not cover every unspecified entry.
RQP0410831|2|D|Viewing and printing prescriptions or invoices differs from adding or deleting notations in a patient file.
RQP0410831|3|D|Maintaining patient medication and dosage records differs from adding and deleting physician notes.
RQP0410831|4|U|Editing a doctor's professional details differs from editing a notation in a patient's file.
RQP0410831|5|D|Uploading prescription images differs from adding and deleting textual notations in patient records.
RQP0460963|2|D|Sending emails within one second differs from completing an order within ninety seconds.
RQP0460963|3|M|Providing online checkout relates to placing orders but omits the ninety-second completion limit.
RQP0460963|4|D|One-second customer and vendor email delivery differs from the user order-placement time limit.
RQP0460963|5|U|Calling a seller or buyer to arrange an appointment differs from placing an order within ninety seconds.
"""


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 44")
    print("FINAL RESIDUAL BATCH 04 AI ASSESSMENT")
    print("=" * 72)

    meta = read_json(META)

    if sha256(BATCH) != meta["batch_sha256"]["4"]:
        raise ValueError("Batch 04 checksum mismatch")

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
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError("Expected 60 review pairs")

    if df["candidate_id"].nunique() != 15:
        raise ValueError("Expected 15 D1 candidates")

    if not df["review_batch"].eq("4").all():
        raise ValueError("Unexpected review batch")

    if not df["review_status"].eq("PENDING").all():
        raise ValueError("Review status changed")

    if not df["assessment_status"].eq("PENDING").all():
        raise ValueError(
            "Original assessment status changed"
        )

    keys = [
        (
            row["candidate_id"],
            int(row["neighbor_rank"]),
        )
        for _, row in df.iterrows()
    ]

    if len(set(keys)) != 60:
        raise ValueError("Duplicate candidate-rank keys")

    for cid, group in df.groupby("candidate_id"):
        if set(
            group["neighbor_rank"].astype(int)
        ) != {2, 3, 4, 5}:
            raise ValueError(
                f"Missing neighbor ranks for {cid}"
            )

        if group["candidate_requirement"].nunique() != 1:
            raise ValueError(
                f"Inconsistent candidate text for {cid}"
            )

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        if len(parts) != 4:
            raise ValueError(
                f"Malformed annotation: {line}"
            )

        cid, rank_text, code, explanation = parts

        if code not in CODES:
            raise ValueError(
                f"Unknown category: {code}"
            )

        key = (cid, int(rank_text))

        if key in annotations:
            raise ValueError(
                f"Duplicate annotation: {key}"
            )

        if not explanation.strip():
            raise ValueError(
                f"Empty explanation: {key}"
            )

        annotations[key] = (
            CODES[code], explanation
        )

    if set(keys) != set(annotations):
        raise ValueError(
            "Annotation membership mismatch.\n"
            f"Missing: {sorted(set(keys)-set(annotations))}\n"
            f"Extra: {sorted(set(annotations)-set(keys))}"
        )

    df["new_ai_relationship"] = [
        annotations[key][0]
        for key in keys
    ]

    df["new_ai_explanation"] = [
        annotations[key][1]
        for key in keys
    ]

    df["review_status"] = "AI_ASSESSED"
    df["ai_assessor"] = "GPT-6"
    df["assessor_type"] = "SINGLE_AI_ASSESSOR"

    df["independent_human_reviewed"] = False
    df["semantic_independence_verified"] = False
    df["external_test_approved"] = False

    counts = Counter(
        df["new_ai_relationship"]
    )

    if counts.get("SAME_REQUIREMENT", 0) != 0:
        raise ValueError(
            "Unexpected equivalent pair in Batch 04"
        )

    if counts.get("UNCERTAIN", 0) != 0:
        raise ValueError(
            "Unexpected uncertain pair in Batch 04"
        )

    summary = (
        df.groupby(
            ["proposed_label", "new_ai_relationship"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "pairs"})
    )

    if int(summary["pairs"].sum()) != 60:
        raise ValueError("Pair counts do not reconcile")

    candidate_rows = []

    for cid, group in df.groupby("candidate_id"):
        observed = set(group["new_ai_relationship"])

        highest = next(
            category for category in PRIORITY
            if category in observed
        )

        candidate_rows.append({
            "candidate_id": cid,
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
            "independent_human_reviewed": False,
        })

    candidates = pd.DataFrame(candidate_rows)

    if len(candidates) != 15:
        raise ValueError("Candidate coverage mismatch")

    candidate_counts = Counter(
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

    report = {
        "script": "44_d1_residual_batch04_assessment",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_batch_sha256": sha256(BATCH),
        "assessments_sha256": sha256(OUT_CSV),
        "candidate_risks_sha256": sha256(
            OUT_CANDIDATES
        ),
        "assessed_pairs": 60,
        "distinct_d1_candidates": 15,
        "neighbor_ranks": [2, 3, 4, 5],
        "pair_relationship_counts": {
            name: counts.get(name, 0)
            for name in CODES.values()
        },
        "candidate_highest_risk_counts": dict(
            candidate_counts
        ),
        "provisional_equivalent_pairs": [],
        "assessor": "GPT-6",
        "assessment_type": "AI_ONLY",
        "independent_human_reviewed": False,
        "semantic_ground_truth_verified": False,
        "semantic_independence_verified": False,
        "frozen_screening_baseline_modified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "Single AI assessor without human validation.",
            "Top-five retrieval may miss equivalent pairs.",
            "No pair is proven semantically independent.",
            "Final consolidation is still required.",
            "No classifier-based filtering was performed.",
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
        "SCRIPT 44: FINAL BATCH 04 SEMANTIC ASSESSMENT",
        "=" * 72,
        "",
        "PAIR RELATIONSHIP COUNTS",
        json.dumps(
            report["pair_relationship_counts"],
            indent=2,
        ),
        "",
        "CLASS-LEVEL SUMMARY",
        summary.to_string(index=False),
        "",
        "CANDIDATE-LEVEL RISK",
        json.dumps(
            dict(candidate_counts), indent=2
        ),
        "",
        "Human verification: NOT PERFORMED",
        "Top-five review: READY FOR CONSOLIDATION",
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
        print(
            f"{name}: {counts.get(name, 0)}"
        )

    print("\nCLASS-LEVEL SUMMARY")
    print(summary.to_string(index=False))

    print("\nHIGHEST RISK PER D1 CANDIDATE")

    for name in PRIORITY:
        print(
            f"{name}: {candidate_counts.get(name, 0)}"
        )

    print("\nFILES GENERATED")

    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Batch 04 AI assessment: COMPLETE")
    print("All 300 planned pairs: READY FOR CONSOLIDATION")
    print("Human validation: NOT PERFORMED")
    print("Frozen screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 44 completed.")


if __name__ == "__main__":
    main()
