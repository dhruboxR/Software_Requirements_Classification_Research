
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 20: AI-ASSISTED SEMANTIC ASSESSMENT

Records 54 assessments of D1-D2 requirement pairs.

Assessment source: ChatGPT (GPT-6), single AI assessor.
Evidence: Requirement pair texts provided by researcher.

NOT independent human annotation.
NOT inter-reviewer adjudication.
NOT verified semantic ground truth.

No automatic exclusions, FR/NFR relabeling,
model training, or model inference.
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

INPUT = TABLES / "18_d1_semantic_review_worksheet.csv"

OUTPUT = TABLES / "20_d1_ai_semantic_assessments.csv"
SUMMARY = TABLES / "20_d1_ai_assessment_summary.csv"
REPORT = REPORTS / "20_d1_ai_semantic_assessment.txt"
METADATA = REPORTS / "20_d1_ai_semantic_assessment.json"

# S: Same underlying requirement
# M: Related, material difference
# D: Related, distinct requirement
# U: Unrelated

DECISIONS = {
    "S": "SAME_REQUIREMENT",
    "M": "RELATED_MATERIAL_DIFFERENCE",
    "D": "RELATED_DISTINCT_REQUIREMENT",
    "U": "UNRELATED",
}

# Each entry: requirement_id | decision_code | explanation
# Based on comparison of the closest D2 pair only.

ANNOTATIONS = """
RQP0340756|S|Same SSL protection requirement for confidential customer transactions.
RQP0340757|S|Same automatic customer logout requirement after inactivity.
RQP0340758|S|Same prohibition on password-containing browser cookies.
RQP0340759|S|Same restriction of backend access to authenticated administrators.
RQP0340760|S|Same encryption requirement for sensitive data over insecure connections.
RQP0340761|S|Same redundant database storage and automatic switchover requirement.
RQP0370780|S|Same supermarket network stability and reliability requirement.
RQP0370782|S|Same supermarket opening-to-closing availability requirement.
RQP0380783|M|Objects differ: general items versus books; actor wording also differs.
RQP0380784|S|Same requirement to avoid harm to human users during system use.
RQP0380788|M|Database-record management is shared but the authorized actor is unspecified in D1.
RQP0380794|S|Same purchase capability using a valid credit card.
RQP0380799|M|D2 assigns consultation to shop owners; D1 does not identify the actor.
RQP0460957|M|Different concurrent-user limits: 100 versus 350; application context also differs.
RQP0380809|M|D2 explicitly assigns customer support to care representatives; D1 leaves actor unspecified.
RQP0380789|S|Same vendor approval process after product quality testing.
RQP0380795|S|Same feedback capability for the 24x7 customer care service.
RQP0380808|M|D2 identifies accounts managers as the consulting actors; D1 is unspecified.
RQP0380806|M|D2 specifically authorizes accounts managers to track and update payments.
RQP0380804|M|D2 assigns permission seeking to purchase managers; D1 does not specify actor.
RQP0380797|S|Same ability to browse the site without registration.
RQP0380800|M|D2 adds editing personal details plus payment and service information.
RQP0300706|M|Registration target and context differ: tech support system versus website ID.
RQP0100510|M|Player selection is shared but matching trigger and initiation behavior differ.
RQP0410830|U|Note display chronology differs from starting a round using text entry.
RQP0320728|U|Collecting a customer name differs from providing full customer functionality.
RQP0070372|D|Both involve inventory adjustments but triggering events and objects differ.
RQP0180652|D|Notifying meeting participants differs from scheduling meetings.
RQP0100529|U|Marking a sunk ship differs from product selection in search results.
RQP0100528|U|Notifying players of a sunk ship differs from product-search notifications.
RQP0300711|U|Posting answers differs from consulting a provided answer key.
RQP0080447|U|Displaying movie details differs from searching websites.
RQP0090474|U|Submitting a billing validation record differs from response-time-limited card validation.
RQP0320754|D|Requiring unique account numbers differs from providing a login screen.
RQP0080394|S|Same usability requirement for understandable symbols and words.
RQP0380791|S|Same requirement for a valid login ID to access the site.
RQP0380785|S|Same requirement to use a secured database.
RQP0380787|S|Same role-based access constraints for different user types.
RQP0160624|M|Supported platforms differ: Unix and Windows versus specified Windows versions.
RQP0370779|S|Same high-performance network and connectivity requirement.
RQP0290700|S|Same maximum five-second response time for viewing information.
RQP0290701|M|D2 includes high volumes of users as well as items; D1 only specifies data items.
RQP0290704|S|Same handling of errors to prevent data loss and prolonged downtime.
RQP0080435|S|Same policy-governed confidentiality protection for private information.
RQP0240674|S|Same requirement for an internet connection to operate.
RQP0110548|M|Availability windows differ: daily specified hours versus weekdays.
RQP0100499|D|Identity protection differs from selecting and matching players.
RQP0140611|U|Release timing at NFL season start differs from session authentication.
RQP0290703|M|D1 permits unauthorized read-only access; D2 restricts unauthorized access.
RQP0080413|U|Specific browser compatibility differs from interface customization.
RQP0120558|U|Error tracking and resolution differs from product-category administration.
RQP0120571|D|Uninterrupted operation during upgrades differs from resource addition capability.
RQP0130587|M|D1 specifies conditional 95 percent availability; D2 uses an unspecified availability level.
RQP0350767|U|Integration with IT services differs from redirecting after registration.
"""


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 20")
    print("AI-ASSISTED D1 SEMANTIC ASSESSMENT")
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
        "closest_d2_requirement",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 54:
        raise ValueError("Expected exactly 54 pairs")

    if df["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 2)

        if len(parts) != 3:
            raise ValueError(f"Invalid annotation: {line}")

        candidate_id, code, explanation = parts

        if candidate_id in annotations:
            raise ValueError(
                f"Duplicate annotation: {candidate_id}"
            )

        if code not in DECISIONS:
            raise ValueError(f"Unknown decision: {code}")

        annotations[candidate_id] = {
            "decision": DECISIONS[code],
            "explanation": explanation,
        }

    actual_ids = set(df["candidate_id"])
    annotated_ids = set(annotations)

    if actual_ids != annotated_ids:
        raise ValueError(
            "Annotation identifiers differ from worksheet.\n"
            f"Missing: {sorted(actual_ids - annotated_ids)}\n"
            f"Extra: {sorted(annotated_ids - actual_ids)}"
        )

    # Preserve the source worksheet fields without
    # claiming human reviews or human adjudication.
    result = df.copy()

    result["ai_semantic_relationship"] = (
        result["candidate_id"].map(
            lambda cid: annotations[cid]["decision"]
        )
    )

    result["ai_assessment_explanation"] = (
        result["candidate_id"].map(
            lambda cid: annotations[cid]["explanation"]
        )
    )

    result["assessor_type"] = "SINGLE_AI_ASSESSMENT"
    result["assessor_model"] = "GPT-6"
    result["assessment_basis"] = "CLOSEST_D2_TEXT_PAIR"

    result["independent_human_reviewed"] = False
    result["human_adjudicated"] = False
    result["semantic_ground_truth_verified"] = False
    result["external_test_approved"] = False

    # Aggregate by sample group and assessment.
    summary = (
        result.groupby(
            ["sample_group", "ai_semantic_relationship"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
        .sort_values(
            ["sample_group", "ai_semantic_relationship"]
        )
    )

    counts = Counter(
        result["ai_semantic_relationship"]
    )

    expected_counts = {
        "SAME_REQUIREMENT": 22,
        "RELATED_MATERIAL_DIFFERENCE": 16,
        "RELATED_DISTINCT_REQUIREMENT": 5,
        "UNRELATED": 11,
    }

    if dict(counts) != expected_counts:
        raise ValueError(
            f"Unexpected assessment counts: {dict(counts)}"
        )

    if int(summary["records"].sum()) != 54:
        raise ValueError("Summary accounting mismatch")

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    for path in [OUTPUT, SUMMARY, REPORT, METADATA]:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    result.to_csv(OUTPUT, index=False)
    summary.to_csv(SUMMARY, index=False)

    metadata = {
        "script": "20_d1_ai_semantic_assessment",
        "input_sha256": sha256(INPUT),
        "assessment_source": "GPT-6",
        "assessment_type": "single_ai_assessor",
        "pairs": 54,
        "decisions": dict(counts),
        "independent_human_assessments": 0,
        "inter_reviewer_agreement_applicable": False,
        "human_adjudication_completed": False,
        "assessed_scope": "closest D2 pair per D1 candidate",
        "semantic_ground_truth_verified": False,
        "automatic_exclusions": 0,
        "external_evaluation_approved": False,
        "training_performed": False,
        "inference_performed": False,
    }

    METADATA.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "SCRIPT 20: AI-ASSISTED SEMANTIC ASSESSMENT",
        "=" * 72,
        "",
        "ASSESSMENT SUMMARY",
        summary.to_string(index=False),
        "",
        "OVERALL COUNTS",
        json.dumps(dict(counts), indent=2),
        "",
        "METHODOLOGICAL LIMITATIONS",
        "- One AI assessor evaluated the requirement pairs.",
        "- No independent human reviewers participated.",
        "- Cohen's kappa is not applicable.",
        "- These are not independently verified ground truth.",
        "- Only the closest D2 neighbor was assessed.",
        "- Similarity and class fields were available in context.",
        "- No automatic evaluation exclusions were made.",
        "- No model predictions were examined.",
        "- External evaluation remains unapproved.",
    ]

    REPORT.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nASSESSMENT SUMMARY")
    print(summary.to_string(index=False))

    print("\nOVERALL RESULTS")
    for decision, count in counts.items():
        print(f"{decision}: {count}")

    print("\nFILES GENERATED")
    for path in [OUTPUT, SUMMARY, METADATA, REPORT]:
        print(path)

    print("\nRESEARCH STATUS")
    print("AI-assisted semantic review: RECORDED")
    print("Independent human review: NONE")
    print("Semantic ground truth: NOT VERIFIED")
    print("Automatic exclusions: NONE")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Inference: NO")

    print("\nScript 20 completed.")


if __name__ == "__main__":
    main()
