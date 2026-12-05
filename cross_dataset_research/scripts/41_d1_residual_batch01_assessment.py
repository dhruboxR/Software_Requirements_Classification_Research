
#!/usr/bin/env python3
"""
SCRIPT 41: D1 RESIDUAL SEMANTIC ASSESSMENT, BATCH 01

60 AI-only judgments, covering 15 D1 candidates and
their D2 neighbors ranked 2 through 5.

Read-only inputs, new outputs only.
No classifier predictions, training, exclusion,
or approval of external evaluation.

Single-assessor provisional classifications.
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

BATCH = TABLES / "40_d1_residual_review_batch_01.csv"
BATCH_META = REPORTS / "40_d1_residual_alternative_packets.json"

OUT_CSV = TABLES / "41_d1_batch01_ai_assessments.csv"
OUT_SUMMARY = TABLES / "41_d1_batch01_summary.csv"
OUT_JSON = REPORTS / "41_d1_batch01_assessment.json"
OUT_TXT = REPORTS / "41_d1_batch01_assessment.txt"

CODES = {
    "S": "SAME_REQUIREMENT",
    "M": "RELATED_MATERIAL_DIFFERENCE",
    "D": "RELATED_DISTINCT_REQUIREMENT",
    "U": "UNRELATED",
    "?": "UNCERTAIN",
}

# candidate_id | neighbor_rank | code | explanation
#
# Decisions relate only to the supplied paired texts.
# The ID and rank are checked against the frozen packet.
# A class agreement is not evidence of equivalence.

ANNOTATIONS = """
RQP0070351|2|M|Both require simultaneous users but the D1 minimum of six is not specified by D2.
RQP0070351|3|M|Both concern simultaneous users but D2 does not state the minimum capacity of six.
RQP0070351|4|M|Both concern concurrent capacity but D2 specifies 1500 users rather than a minimum of six.
RQP0070351|5|M|Both concern concurrent capacity but D2 specifies 10000 users rather than a minimum of six.
RQP0070364|2|U|Automatic entry of substitute formula ingredients differs from accepting a newly arrived product ID and quantity.
RQP0070364|3|U|Automatic substitute ingredient entry differs from adjusting returned medicine stock.
RQP0070364|4|U|Entering substitute ingredients differs from compliance with interface guidelines.
RQP0070364|5|U|Substitute ingredient entry differs from checking and updating inventory product records.
RQP0070365|2|U|Maintaining substitute ingredients in order differs from medicine stock and expiry tracking.
RQP0070365|3|U|Preserving ingredient order differs from updating medicine quantities after sales.
RQP0070365|4|D|Preserving ordered formula ingredients and validating ingested data integrity are separate data-management requirements.
RQP0070365|5|U|Preserving ingredient order differs from accepting incoming inventory products.
RQP0070366|2|D|Managing POS product menus differs from displaying selected product information.
RQP0070366|3|U|An unclear action from a main menu does not specify managing POS product menus.
RQP0070366|4|D|Maintaining POS product menus differs from presenting a familiar website navigation menu.
RQP0070366|5|U|Managing POS product menus differs from campus navigation.
RQP0080378|2|D|Account cancellation and permanent login disablement differ from logout after inactivity.
RQP0080378|3|D|Account cancellation differs from ending an inactive login session.
RQP0080378|4|D|Disabling a cancelled customer account differs from logging out inactive customers.
RQP0080378|5|D|Account cancellation differs from inactivity-based security logout.
RQP0080388|2|D|Limiting registration to four pages differs from requiring unique login credentials.
RQP0080388|3|M|Both concern account creation but D2 lacks the four-page navigation limit.
RQP0080388|4|D|A four-page account creation limit differs from permitting one account per user.
RQP0080388|5|M|Both concern account registration but D2 lacks the four-page limit.
RQP0080391|2|D|Surveying comfort with prepaid cards differs from validating stored credit cards.
RQP0080391|3|D|Measuring prepaid-card usability differs from collecting and validating payment details.
RQP0080391|4|D|Prepaid-card comfort survey differs from verifying credit cards after login.
RQP0080391|5|D|A survey-based prepaid-card acceptance target differs from credit-card purchasing.
RQP0080392|2|D|Retaining customer buying preferences differs from maintaining seller product lists.
RQP0080392|3|D|Storing buying preferences differs from browsing and comparing products.
RQP0080392|4|D|Retaining customer preferences differs from choosing products to buy.
RQP0080392|5|D|Retaining buying preferences differs from entering information for customer support.
RQP0080395|2|D|Standard web interaction conventions differ from HTML conformance and browser compatibility.
RQP0080395|3|D|Standard user interaction conventions differ from XHTML and CSS code compliance.
RQP0080395|4|U|The website using standard conventions differs from a user's familiarity with a web-server environment.
RQP0080395|5|M|A standard navigation menu is narrower than generally following standard Internet interaction conventions.
RQP0080402|2|S|Both require exactly 99.5 percent availability or uptime.
RQP0080402|3|M|Both set availability targets but 99.5 percent and 99.99 percent differ.
RQP0080402|4|M|Both set availability targets but 99.5 percent and 99.99 percent differ.
RQP0080402|5|M|Both set uptime targets but 99.5 percent and 99.9 percent differ.
RQP0080411|2|M|Both concern site access but all electronic devices differs from browser access to every website aspect.
RQP0080411|3|M|Both concern browser accessibility but D2 limits the claim to modern browsers and core functions.
RQP0080411|4|D|Browsing and interacting with web pages differs from requiring all site functions to be Internet browser accessible.
RQP0080411|5|M|Browser interoperability is closely related but does not explicitly require browser access to every website aspect over the Internet.
RQP0080412|2|D|Reusing current website hardware differs from compatibility with numerous browser and operating-system configurations.
RQP0080412|3|D|Reusing current hardware differs from HTML conformance and support for different browsers.
RQP0080412|4|M|Both concern hardware compatibility but D2 does not require reuse of the existing website hardware.
RQP0080412|5|D|General platform adaptability differs from a requirement to reuse existing website hardware.
RQP0080428|2|U|Administrator-only prepaid-card activation differs from accepting sponsorship card payments.
RQP0080428|3|U|Administrator-only card activation differs from providing charge-free application access.
RQP0080428|4|U|Prepaid-card activation permissions differ from validating an ID card for system access.
RQP0080428|5|U|Card activation permissions differ from charge-free application access.
RQP0080441|2|U|Appealing to African users differs from listing event sponsors.
RQP0080441|3|U|Appealing to African users differs from assigning advertisement creation duties.
RQP0080441|4|U|Appealing to African users differs from providing a complaints dialog.
RQP0080441|5|D|Broad regional audience appeal and general accessibility are distinct user inclusion requirements.
RQP0080445|2|D|PEAR PHP coding standards differ from general web security measures.
RQP0080445|3|D|Specific PHP PEAR compliance differs from generic established-standard compliance.
RQP0080445|4|D|Running PHP on a web server differs from compliance with PEAR coding standards.
RQP0080445|5|U|PHP PEAR coding standards differ from user compliance with legal and privacy regulations.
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
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 41")
    print("D1 RESIDUAL BATCH 01 AI ASSESSMENT")
    print("=" * 72)

    for path in (
        BATCH, BATCH_META
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    meta = read_json(BATCH_META)

    expected_hash = meta["batch_sha256"]["1"]
    if sha256(BATCH) != expected_hash:
        raise ValueError(
            "Batch 01 SHA-256 differs from Script 40"
        )

    df = pd.read_csv(
        BATCH,
        dtype="string",
        keep_default_na=False,
    )

    if len(df) != 60:
        raise ValueError("Expected exactly 60 pairs")

    if df["candidate_id"].nunique() != 15:
        raise ValueError("Expected 15 candidates")

    if not df["review_batch"].eq("1").all():
        raise ValueError("Unexpected batch number")

    if not df["review_status"].eq("PENDING").all():
        raise ValueError("Review status changed")

    keys = []

    for _, row in df.iterrows():
        key = (
            row["candidate_id"],
            int(row["neighbor_rank"]),
        )
        keys.append(key)

    if len(set(keys)) != 60:
        raise ValueError("Duplicate candidate-rank pairs")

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
                f"Duplicate annotation key: {key}"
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
            "Annotations do not match the packet.\n"
            f"Missing: {sorted(set(keys) - set(annotations))}\n"
            f"Extra: {sorted(set(annotations) - set(keys))}"
        )

    for cid, group in df.groupby("candidate_id"):
        ranks = set(
            group["neighbor_rank"].astype(int)
        )

        if ranks != {2, 3, 4, 5}:
            raise ValueError(
                f"Incomplete ranks for {cid}: {ranks}"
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

    counts = Counter(
        df["new_ai_relationship"]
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
        raise ValueError("Summary count mismatch")

    same = df.loc[
        df["new_ai_relationship"].eq(
            "SAME_REQUIREMENT"
        )
    ]

    if len(same) != 1:
        raise ValueError(
            "Expected one provisional equivalent pair"
        )

    equivalent = same.iloc[0]

    if (
        equivalent["candidate_id"] != "RQP0080402"
        or equivalent["reference_id"] != "RQP0481392"
        or int(equivalent["neighbor_rank"]) != 2
        or equivalent["reference_frozen_splits"] != "train"
    ):
        raise ValueError(
            "Equivalent-pair evidence does not match source"
        )

    candidate_summary = []

    priority = [
        "SAME_REQUIREMENT",
        "UNCERTAIN",
        "RELATED_MATERIAL_DIFFERENCE",
        "RELATED_DISTINCT_REQUIREMENT",
        "UNRELATED",
    ]

    for cid, group in df.groupby("candidate_id"):
        relationships = set(
            group["new_ai_relationship"]
        )

        highest = next(
            name for name in priority
            if name in relationships
        )

        candidate_summary.append({
            "candidate_id": cid,
            "highest_observed_risk": highest,
        })

    candidate_counts = Counter(
        row["highest_observed_risk"]
        for row in candidate_summary
    )

    outputs = [
        OUT_CSV, OUT_SUMMARY, OUT_JSON, OUT_TXT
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

    result = {
        "script": "41_d1_residual_batch01_assessment",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "parent_packet_sha256": sha256(BATCH),
        "assessment_sha256": sha256(OUT_CSV),
        "pair_count": 60,
        "distinct_d1_candidates": 15,
        "reviewed_neighbor_ranks": [2, 3, 4, 5],
        "pair_relationship_counts": dict(counts),
        "candidate_highest_risk_counts": dict(
            candidate_counts
        ),
        "provisional_same_requirement_pairs": [
            {
                "candidate_id": "RQP0080402",
                "reference_id": "RQP0481392",
                "reference_frozen_split": "train",
                "neighbor_rank": 2,
                "review_status": "AI_ONLY_NOT_HUMAN_VERIFIED",
            }
        ],
        "assessment_type": "single AI assessor",
        "independent_human_verified": False,
        "all_sample_neighbors_reviewed": False,
        "candidate_independence_verified": False,
        "population_contamination_estimate": None,
        "frozen_screening_baseline_modified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "Provisional AI-only annotations.",
            "Pair similarity does not establish dataset provenance.",
            "Additional review batches remain unfinished.",
            "Top-five retrieval may miss equivalent requirements.",
            "No classifier-based inclusion decisions have occurred.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            result, indent=2, ensure_ascii=False
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 41: BATCH 01 SEMANTIC ASSESSMENT",
        "=" * 72,
        "",
        "PAIR RELATIONSHIPS",
        json.dumps(dict(counts), indent=2),
        "",
        "CLASS SUMMARY",
        summary.to_string(index=False),
        "",
        "HIGHEST RISK PER D1 CANDIDATE",
        json.dumps(
            dict(candidate_counts), indent=2
        ),
        "",
        "PROVISIONAL EQUIVALENT",
        "D1: RQP0080402",
        "D2: RQP0481392",
        "Frozen split: TRAIN",
        "Availability requirement: 99.5%",
        "",
        "Human verification: NOT PERFORMED",
        "Remaining batches: 02, 03, 04",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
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

    print("\nHIGHEST RISK PER CANDIDATE")
    for name in priority:
        print(
            f"{name}: "
            f"{candidate_counts.get(name, 0)}"
        )

    print("\nPROVISIONAL EQUIVALENT PAIR")
    print("D1:", equivalent["candidate_id"])
    print("D2:", equivalent["reference_id"])
    print(
        "Frozen D2 split:",
        equivalent["reference_frozen_splits"],
    )
    print("Neighbor rank:", equivalent["neighbor_rank"])

    print("\nGENERATED FILES")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Batch 01 AI assessment: COMPLETE")
    print("Human verification: NOT PERFORMED")
    print("Remaining batches: 02, 03, 04")
    print("Frozen 368-record screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 41 completed.")


if __name__ == "__main__":
    main()
