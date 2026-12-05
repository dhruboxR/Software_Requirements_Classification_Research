
#!/usr/bin/env python3
"""
SCRIPT 25: AI-assisted semantic assessment of D1-D2 pairs.

61 closest-neighbor pairs from Script 24.
Single AI assessor (GPT-6), not independent human review.

S = SAME_REQUIREMENT
M = RELATED_MATERIAL_DIFFERENCE
D = RELATED_DISTINCT_REQUIREMENT
U = UNRELATED

No automatic exclusions, relabeling, training, inference,
or external evaluation approval.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

INPUT = TABLES / "24_d1_embedding_review_packet.csv"
OUTPUT = TABLES / "25_d1_ai_embedding_assessments.csv"
SUMMARY = TABLES / "25_d1_ai_assessment_summary.csv"
METADATA = REPORTS / "25_d1_ai_semantic_assessment.json"
REPORT = REPORTS / "25_d1_ai_semantic_assessment.txt"

DECISIONS = {
    "S": "SAME_REQUIREMENT",
    "M": "RELATED_MATERIAL_DIFFERENCE",
    "D": "RELATED_DISTINCT_REQUIREMENT",
    "U": "UNRELATED",
}

# Fields:
# candidate ID | decision | explanation
#
# Assessments compare the candidate with its closest
# embedding-retrieved D2 neighbor only.

ANNOTATIONS = """
RQP0070354|M|D1 requires password and permission changes to propagate across subsystems; D2 only states password-based security.
RQP0070355|D|Granular access rights to each subsystem differ from unrestricted administrator privileges.
RQP0080396|M|D1 sets a maximum of 5 seconds across interfaces; D2 specifies under 5 seconds for basic operations.
RQP0080401|S|Both require continuous website availability throughout the year.
RQP0080408|S|Both specify support for 1000 simultaneous users; maximum-capacity wording is a minor nuance.
RQP0100501|M|D1 specifies English Spanish French and language selection; D2 leaves available languages unspecified.
RQP0100537|S|Both permit a player to end an ongoing game at any time.
RQP0110546|M|D1 uses 3 seconds for 90 percent on a 112k link; D2 uses under 1 second with internet exceptions.
RQP0110547|M|D1 specifies every day midnight to 6PM; D2 specifies weekdays with an unspecified annual count.
RQP0150613|M|D1 stipulates 400MB and 98 percent workstation compliance; D2 specifies 80GB.
RQP0160633|S|Both provide textual searching of email messages using search terms.
RQP0170638|D|Verifying sufficient account funds differs from dispensing money after a successful transaction.
RQP0180643|M|D1 requires cancellation triggered by an important participant leaving; D2 provides initiator-controlled cancellation.
RQP0190656|M|D1 specifies navigable menus and understandable buttons; D2 sets broader interface usability.
RQP0240675|S|Both require the application to connect to GPS.
RQP0240677|S|Both require testing environments for application functionalities.
RQP0240678|S|Both require portability between iOS and Android.
RQP0280698|M|D1 covers major browsers; D2 restricts the claim to specified legacy browsers.
RQP0290702|S|Both require a secure database.
RQP0300707|S|Both provide password recovery after a user forgets a password.
RQP0300716|S|Both require intuitive use for first-time users.
RQP0310721|S|Both require encrypted database storage of user passwords.
RQP0320741|S|Both require valid login identification and password.
RQP0320745|S|Both allow users to log in.
RQP0320746|M|D1 allows logout generally; D2 specifies clicking the logout button.
RQP0320755|S|Both express continuously available website access; D1 uses informal wording.
RQP0340762|S|Both tie system reliability to an up-to-date database backup.
RQP0340763|M|D1 expressly supports Windows and Linux; D2 only says different platforms.
RQP0370781|S|Both specify unique login credentials and SHA-2 password hashing in storage.
RQP0380786|S|Both set read-only access except specified personal or other information.
RQP0380790|S|Both require viewing employee details and controlling overall site operations.
RQP0380792|S|Both permit new users to register by creating an identifier.
RQP0380793|S|Both provide browsing and comparing products before purchase.
RQP0380796|S|Both require customers to log out after product purchases.
RQP0380798|M|D1 assigns approval to administrator and request to vendors; D2 frames contacting vendors and granting permission as a user action.
RQP0400816|S|Both require a simple easy-to-use system.
RQP0450952|M|D1 requires registration from any page; D2 specifies registration fields but not page availability.
RQP0450954|M|D1 explicitly protects online payments and logins using SSL; D2 protects confidential-information transactions generally.
RQP0460958|M|D1 plans optional scaling to 500 users via hardware; D2 requires capacity for 10000 users.
RQP0460961|S|Both require a user-friendly interface.
RQP0460965|D|Portability across operating environments differs from USB drive portability.
RQP0120567|M|D1 specifies recovery transactions and routing around failures; D2 only stipulates general fault tolerance.
RQP0130583|M|D1 specifies one-click generation and export; D2 requires easy access and export to common formats.
RQP0160627|M|D1 provides generic send and receive operations; D2 specifically handles messaging.
RQP0160631|D|On-demand interactive screen help differs from documentation of screen functionality.
RQP0170640|D|Debiting an account after withdrawal differs from offering withdrawal transactions.
RQP0180642|D|Marking an important meeting participant differs from scheduling a meeting.
RQP0350769|M|D1 stresses web standards and broad browser compatibility; D2 explicitly adds operating system compatibility.
RQP0380803|M|D1 leaves actor unspecified and sets minimum-stock threshold; D2 identifies sales managers and describes stocks as low.
RQP0380805|M|D1 does not name who manages inventory; D2 restricts the capability to purchase managers.
RQP0400813|S|Both require encryption of passwords stored in a database.
RQP0070368|U|Persisted ordering of nested product menus differs from continuously displaying an ordering menu.
RQP0080386|D|Modern clean concise visual design differs from findability and ease of navigation.
RQP0100514|U|Positioning five ships on a game grid differs from checking rosters.
RQP0120561|M|D1 specifies multithreading and load balancing; D2 specifies scalable concurrent-user capacity without implementation.
RQP0150614|M|D1 lists precise legacy software prerequisites and workstation coverage; D2 specifies general browser and OS compatibility.
RQP0150621|M|D1 specifies 800x600 plus 95 percent coverage; D2 specifies 1024x576 minimum.
RQP0160629|D|Receive-only operation differs from a request-response transaction requiring outbound sending.
RQP0320727|M|D1 specifies choosing doughnuts; D2 specifies comparing and choosing general products.
RQP0400815|M|D1 warns ECA users of system malfunction; D2 displays general error messages to customers.
RQP0410832|U|Displaying prescriptions chronologically differs from creating distributor medicine purchase orders.
"""


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 25")
    print("AI-ASSISTED EMBEDDING SEMANTIC ASSESSMENT")
    print("=" * 72)

    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(
        INPUT,
        dtype="string",
        keep_default_na=False,
    )

    required = {
        "candidate_id",
        "sample_group",
        "candidate_requirement",
        "reference_id",
        "reference_requirement",
        "score",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 61:
        raise ValueError("Expected 61 review pairs")

    if (
        df["candidate_id"].duplicated().any()
        or df["candidate_id"].eq("").any()
    ):
        raise ValueError("Invalid candidate identifiers")

    expected_groups = {
        "EMBEDDING_GE_075": 41,
        "EMBEDDING_NEAR_CONTROL": 10,
        "EMBEDDING_RANDOM_CONTROL": 10,
    }

    if df["sample_group"].value_counts().to_dict() != expected_groups:
        raise ValueError("Sampling groups changed")

    if (
        df["candidate_requirement"].str.strip().eq("").any()
        or df["reference_requirement"].str.strip().eq("").any()
    ):
        raise ValueError("Missing requirement text")

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        candidate_id, code, explanation = (
            line.strip().split("|", 2)
        )

        if candidate_id in annotations:
            raise ValueError(
                f"Duplicate annotation: {candidate_id}"
            )

        if code not in DECISIONS:
            raise ValueError(f"Invalid decision: {code}")

        annotations[candidate_id] = (
            DECISIONS[code],
            explanation,
        )

    ids = set(df["candidate_id"])

    if ids != set(annotations):
        raise ValueError(
            "Assessment IDs do not match the review packet.\n"
            f"Missing: {sorted(ids - set(annotations))}\n"
            f"Extra: {sorted(set(annotations) - ids)}"
        )

    result = df.copy()

    result["ai_semantic_relationship"] = (
        result["candidate_id"].map(
            lambda cid: annotations[cid][0]
        )
    )

    result["ai_assessment_explanation"] = (
        result["candidate_id"].map(
            lambda cid: annotations[cid][1]
        )
    )

    result["assessment_status"] = "AI_ASSESSED"
    result["assessor_type"] = "SINGLE_AI_ASSESSOR"
    result["assessor_model"] = "GPT-6"
    result["assessment_basis"] = "CLOSEST_EMBEDDING_NEIGHBOR"

    result["independent_human_reviewed"] = False
    result["semantic_ground_truth_verified"] = False
    result["independence_verified"] = False
    result["external_test_approved"] = False

    counts = Counter(
        result["ai_semantic_relationship"]
    )

    expected_counts = {
        "SAME_REQUIREMENT": 24,
        "RELATED_MATERIAL_DIFFERENCE": 26,
        "RELATED_DISTINCT_REQUIREMENT": 8,
        "UNRELATED": 3,
    }

    if dict(counts) != expected_counts:
        raise ValueError(
            f"Assessment count mismatch: {dict(counts)}"
        )

    summary = (
        result.groupby(
            ["sample_group", "ai_semantic_relationship"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
    )

    if int(summary["records"].sum()) != 61:
        raise ValueError("Summary does not reconcile")

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    for path in (OUTPUT, SUMMARY, METADATA, REPORT):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    result.to_csv(OUTPUT, index=False)
    summary.to_csv(SUMMARY, index=False)

    metadata = {
        "script": "25_d1_embedding_semantic_assessment",
        "input_sha256": sha256(INPUT),
        "assessment_type": "single_ai_assessor",
        "assessor_model": "GPT-6",
        "reviewed_pairs": 61,
        "assessment_counts": dict(counts),
        "review_scope": "closest_embedding_neighbor_only",
        "independent_human_review": False,
        "human_adjudication": False,
        "inter_reviewer_agreement_applicable": False,
        "semantic_ground_truth_verified": False,
        "independence_verified": False,
        "automatic_exclusions": 0,
        "external_evaluation_approved": False,
        "classifier_training": False,
        "classifier_inference": False,
        "limitations": [
            "Single AI-assisted semantic assessment.",
            "Assessment is not fully blinded.",
            "Only the closest D2 neighbor was assessed.",
            "Other D2 neighbors may also overlap.",
            "These counts are not population prevalence estimates.",
            "No external test set has been approved.",
        ],
    }

    METADATA.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "SCRIPT 25: AI-ASSISTED SEMANTIC ASSESSMENT",
        "=" * 72,
        "",
        "GROUP SUMMARY",
        summary.to_string(index=False),
        "",
        "OVERALL ASSESSMENT COUNTS",
        json.dumps(dict(counts), indent=2),
        "",
        "METHODOLOGICAL LIMITATIONS",
        *metadata["limitations"],
    ]

    REPORT.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\nASSESSMENT SUMMARY")
    print(summary.to_string(index=False))

    print("\nOVERALL COUNTS")
    for decision, count in expected_counts.items():
        print(f"{decision}: {count}")

    print("\nFILES GENERATED")
    for path in (OUTPUT, SUMMARY, METADATA, REPORT):
        print(path)

    print("\nRESEARCH STATUS")
    print("Second AI semantic assessment: RECORDED")
    print("Human verification: NONE")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classifier inference: NO")

    print("\nScript 25 completed.")


if __name__ == "__main__":
    main()
