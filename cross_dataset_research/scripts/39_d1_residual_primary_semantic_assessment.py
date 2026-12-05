
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 39: RESIDUAL PRIMARY-NEIGHBOR SEMANTIC ASSESSMENT

Records 60 single-assessor AI judgments comparing
each sampled D1 requirement to its rank-1 D2 neighbor.

These are provisional, not human-verified labels.

IMPORTANT:
- Ranks 2-5 have NOT been assessed.
- No candidate is declared semantically independent.
- No population contamination rate is established.
- No classifier inference, training, or test approval.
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
CONFIGS = BASE / "configs"

INPUT = (
    TABLES / "38_d1_residual_primary_review_packet.csv"
)
RETRIEVAL = (
    REPORTS / "38_d1_residual_retrieval.json"
)
SAMPLE_CONFIG = (
    CONFIGS / "37_d1_sampling_protocol_v1.json"
)
SAMPLE = (
    TABLES / "37_d1_residual_review_sample.csv"
)

OUT_ASSESSMENTS = (
    TABLES / "39_d1_primary_ai_assessments.csv"
)
OUT_SUMMARY = (
    TABLES / "39_d1_primary_assessment_summary.csv"
)
OUT_METADATA = (
    REPORTS / "39_d1_primary_assessment.json"
)
OUT_REPORT = (
    REPORTS / "39_d1_primary_assessment.txt"
)

DECISIONS = {
    "S": "SAME_REQUIREMENT",
    "M": "RELATED_MATERIAL_DIFFERENCE",
    "D": "RELATED_DISTINCT_REQUIREMENT",
    "U": "UNRELATED",
    "?": "UNCERTAIN",
}

# Fields:
# D1 candidate ID | D2 reference ID | code | explanation
#
# Each decision applies ONLY to the explicitly
# identified rank-1 pair.

ANNOTATIONS = """
RQP0070351|RQP0481059|M|Both concern concurrent-user capacity but D1 requires at least six users while D2 gives no numerical capacity.
RQP0070364|RQP0482907|U|Automatically entering substitute formula ingredients differs from entering a product ID and replacement price.
RQP0070365|RQP0482727|U|Preserving the order of substitute ingredients differs from updating returned-medicine inventory quantities.
RQP0070366|RQP0483276|U|Managing POS product menus differs from navigating campus points of interest.
RQP0080378|RQP0483740|D|Cancelling an account and disabling login differs from automatically ending an inactive session.
RQP0080388|RQP0495713|M|Both concern creating accounts but D1 limits navigation to four pages while D2 specifies registration fields.
RQP0080391|RQP0481964|D|Measuring customer comfort with prepaid cards differs from processing a product purchase using a credit card.
RQP0080392|RQP0495028|M|Both retain preferences but D1 includes buying information generally while D2 specifies preservation during failures.
RQP0080395|RQP0495734|M|Both concern conventional usable web interfaces but standard Internet conventions are broader than consistent terminology.
RQP0080402|RQP0482600|M|Both specify uptime but D1 requires 99.5 percent while D2 requires 95 percent.
RQP0080411|RQP0482447|M|Both require browser access but D1 covers all website aspects via the Internet while D2 adds continuous availability and low-speed access.
RQP0080412|RQP0482779|U|Reusing existing website hardware differs from support for particular legacy browsers.
RQP0080428|RQP0494370|U|Restricting prepaid-card activation to administrators differs from customer credit-card purchasing.
RQP0080441|RQP0495721|U|Appealing to a broad African audience differs from providing rewards for website usage.
RQP0080445|RQP0482776|D|Both concern technical standards but PEAR PHP conventions differ from XHTML and CSS compliance.
RQP0080456|RQP0495438|M|Both concern latest-movie listings but D1 requires automatic Friday updates and four movies while D2 only specifies a user viewing option.
RQP0080457|RQP0481962|M|Both allow editing customer profile and payment-related data but their specified fields and interface scope differ.
RQP0080459|RQP0494563|D|Purchase-limited two-day movie streaming differs from booking a movie.
RQP0080460|RQP0494672|U|Configurable free trial periods differ from continuous website availability.
RQP0080462|RQP0495332|D|Retaining customer records after account cancellation differs from granting a user general database-management capabilities.
RQP0090468|RQP0482744|D|A three-minute lead-assignment lifecycle differs from unspecified timing for system cloning.
RQP0090478|RQP0482564|U|Routing highly scored leads through ARA differs from delineating measures within a score.
RQP0100495|RQP0482883|U|Playing a sinking-ship sound differs from optional sound and name greeting at a card terminal.
RQP0100496|RQP0481425|M|Both state 24-hour availability but D1 explicitly specifies seven days per week and D2 does not.
RQP0100497|RQP0494870|M|Both address concurrency but D1 specifies many simultaneous games and D2 specifies 1000 simultaneous users.
RQP0100512|RQP0482148|D|Displaying an offensive grid differs from matching multiplayer game participants.
RQP0100515|RQP0494710|U|Horizontally positioning game ships differs from swiping between shopping products.
RQP0100517|RQP0483601|U|Diagonally positioning ships differs from assigning container locations.
RQP0100519|RQP0482141|D|Setting initial player turn status differs from enforcing a five-second multiplayer state-update limit.
RQP0100522|RQP0482022|U|Notifying game players of turn status differs from notifying sellers about deliveries.
RQP0100531|RQP0481420|U|Marking a ship as sunk differs from protecting a system against damage.
RQP0100532|RQP0482571|U|Defining the next Battleship shot differs from converting a score to a playable format.
RQP0100533|RQP0482544|D|Switching the player to defense after a missed shot differs from allowing gameplay to continue after a software error.
RQP0110542|RQP0482730|D|Completing tasks within two minutes differs from responses arriving within two seconds.
RQP0110543|RQP0481044|M|Both set system learning-time requirements but D1 specifies ten minutes and D2 specifies two to four hours.
RQP0110550|RQP0482829|U|Restricting advertising of empty slots to supervisors differs from hourly office-system synchronization.
RQP0110551|RQP0482829|U|Restricting caller schedule entry to supervisors differs from hourly office-system synchronization.
RQP0120564|RQP0483368|M|Both allow adding resources but D1 also requires dynamic changes and bounds service interruption.
RQP0120575|RQP0483755|M|Both require data security but D1 specifies encryption WS-Security and integrity checking.
RQP0140597|RQP0494758|D|Restricting league-setting changes to commissioners differs from allowing game creators to change participant ability levels.
RQP0140601|RQP0495049|D|Navigating league and team pages within thirty seconds differs from completing matchmaking within three minutes.
RQP0140607|RQP0481046|M|Both specify a web application deployment but D1 requires an application server and D2 adds platform and browser constraints.
RQP0140610|RQP0494128|D|A precise Wednesday maintenance window differs from a general rule for maintenance outside working hours.
RQP0150617|RQP0481950|U|Synchronizing organizational and financial entities before budgeting differs from recording client billing and freight charges.
RQP0150622|RQP0482593|M|Both address user training and usability but D1 requires 98 percent budget completion after one week of training and D2 specifies all users after one day.
RQP0160625|RQP0481443|D|Starting a program with a specific shell command differs from offering a general command-line interface.
RQP0170636|RQP0494832|D|Prompting for a monetary amount differs from initiating a money request to a recipient with additional transaction fields.
RQP0180647|RQP0481509|D|Summarizing participant availability and scheduling conflicts differs from providing general meeting scheduling.
RQP0180649|RQP0481633|D|Suggesting a virtual meeting when no location is feasible differs from providing scheduling and live chat for customers.
RQP0220671|RQP0482452|D|Matching application forms to Excel hardcopies differs from accepting data types inside Microsoft Excel.
RQP0250683|RQP0483012|D|Returning to the startup screen differs from showing an initial screen when no software is installed.
RQP0320725|RQP0495949|D|Choosing a doughnut topping differs from selecting a restaurant.
RQP0320733|RQP0483219|D|Storing a doughnut delivery location differs from requesting rail travel origin and destination stations.
RQP0320738|RQP0482863|U|Synchronizing only changed parts with a server differs from editing a dish in a list.
RQP0350770|RQP0483416|U|Detailed role permissions authentication and private data access differ from general customer friendliness.
RQP0350771|RQP0483316|M|Both concern system security but D1 emphasizes minimizing human and system corruption while D2 broadly requires data security.
RQP0410826|RQP0494211|D|Icons representing their functions differ from general visual support for lists maps and agendas.
RQP0410829|RQP0482934|M|D1 requires entries displayed in full while D2 uses article teasers linking to full content.
RQP0410831|RQP0482702|D|Adding and deleting physician or pharmacist notes in a patient file differs from managing medicine reference information.
RQP0460963|RQP0494624|D|Completing an order within ninety seconds differs from confirming an order for later purchase.
"""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1048576), b""
        ):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(
        path, dtype="string", keep_default_na=False
    )


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 39")
    print("RESIDUAL PRIMARY-NEIGHBOR AI ASSESSMENT")
    print("=" * 72)

    retrieval = load_json(RETRIEVAL)
    sampling = load_json(SAMPLE_CONFIG)
    packet = load_csv(INPUT)
    sample = load_csv(SAMPLE)

    if retrieval.get("primary_packet_sha256") != sha256(INPUT):
        raise ValueError(
            "Script 38 primary review packet has changed"
        )

    if sampling.get("sample_sha256") != sha256(SAMPLE):
        raise ValueError(
            "Script 37 review sample has changed"
        )

    if retrieval.get("sample_sha256") != sha256(SAMPLE):
        raise ValueError(
            "Retrieval and sampling inputs disagree"
        )

    if len(packet) != 60 or len(sample) != 60:
        raise ValueError("Expected 60 records in each file")

    required = {
        "candidate_id", "reference_id", "neighbor_rank",
        "candidate_requirement", "reference_requirement",
        "proposed_label", "retrieval_method",
        "assessment_status",
    }

    missing = required - set(packet.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if packet["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs")

    ranks = pd.to_numeric(
        packet["neighbor_rank"], errors="raise"
    )

    if not ranks.eq(1).all():
        raise ValueError("Packet contains non-primary neighbors")

    if not packet["assessment_status"].eq("PENDING").all():
        raise ValueError("Prior assessment status changed")

    if set(packet["candidate_id"]) != set(
        sample["requirement_id"]
    ):
        raise ValueError("Sample and review packet IDs differ")

    sample_lookup = sample.set_index("requirement_id")

    for _, row in packet.iterrows():
        cid = row["candidate_id"]

        if (
            row["candidate_requirement"]
            != sample_lookup.loc[cid, "requirement_text"]
        ):
            raise ValueError(
                f"Candidate text does not match sample: {cid}"
            )

        if (
            row["proposed_label"]
            != sample_lookup.loc[cid, "proposed_binary_label"]
        ):
            raise ValueError(
                f"Candidate label mismatch: {cid}"
            )

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        if len(parts) != 4:
            raise ValueError(f"Invalid annotation: {line}")

        cid, rid, code, explanation = parts
        key = (cid, rid)

        if key in annotations:
            raise ValueError(f"Duplicate annotation: {key}")

        if code not in DECISIONS:
            raise ValueError(f"Unknown decision code: {code}")

        if not explanation.strip():
            raise ValueError(f"Empty explanation: {key}")

        annotations[key] = (
            DECISIONS[code], explanation
        )

    keys = list(zip(
        packet["candidate_id"],
        packet["reference_id"],
    ))

    if set(keys) != set(annotations):
        raise ValueError(
            "Annotation keys do not match the review packet.\n"
            f"Missing: {sorted(set(keys) - set(annotations))}\n"
            f"Extra: {sorted(set(annotations) - set(keys))}"
        )

    result = packet.copy()

    result["ai_semantic_relationship"] = [
        annotations[key][0] for key in keys
    ]

    result["ai_assessment_explanation"] = [
        annotations[key][1] for key in keys
    ]

    result["assessment_status"] = "AI_ASSESSED"
    result["assessor_type"] = "SINGLE_AI_ASSESSOR"
    result["assessor_model"] = "GPT-6"
    result["review_scope"] = "RANK_ONE_ONLY"

    result["independent_human_reviewed"] = False
    result["semantic_ground_truth_verified"] = False
    result["semantic_independence_verified"] = False
    result["external_test_approved"] = False

    counts = Counter(
        result["ai_semantic_relationship"]
    )

    expected = {
        "RELATED_MATERIAL_DIFFERENCE": 17,
        "RELATED_DISTINCT_REQUIREMENT": 24,
        "UNRELATED": 19,
    }

    if dict(counts) != expected:
        raise ValueError(
            f"Unexpected decisions: {dict(counts)}"
        )

    summary = (
        result.groupby(
            ["proposed_label", "ai_semantic_relationship"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "pairs"})
    )

    if int(summary["pairs"].sum()) != 60:
        raise ValueError("Assessment summary does not reconcile")

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    outputs = [
        OUT_ASSESSMENTS,
        OUT_SUMMARY,
        OUT_METADATA,
        OUT_REPORT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    result.to_csv(OUT_ASSESSMENTS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    metadata = {
        "script": "39_d1_residual_primary_semantic_assessment",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_sha256": sha256(INPUT),
        "sample_sha256": sha256(SAMPLE),
        "assessments_sha256": sha256(OUT_ASSESSMENTS),
        "sampled_candidates": 60,
        "assessed_pairs": 60,
        "retrieved_neighbors_per_candidate": 5,
        "assessed_neighbors_per_candidate": 1,
        "relationship_counts": dict(counts),
        "assessor": "single AI-assisted assessment",
        "human_review": False,
        "semantic_ground_truth_verified": False,
        "ranks_2_through_5_assessed": False,
        "candidate_independence_verified": False,
        "population_contamination_rate_estimated": False,
        "original_368_candidate_manifest_modified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "One retrieved D2 neighbor assessed per sampled D1.",
            "Ranks 2-5 remain unassessed.",
            "Retrieval may miss semantically equivalent pairs.",
            "AI judgments are provisional and not human-verified.",
            "No population-level contamination estimate is justified.",
            "No exclusion or test eligibility decisions made.",
        ],
    }

    OUT_METADATA.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 39: PRIMARY-NEIGHBOR AI ASSESSMENT",
        "=" * 72,
        "",
        "OVERALL RELATIONSHIPS",
        json.dumps(dict(counts), indent=2),
        "",
        "CLASS-LEVEL SUMMARY",
        summary.to_string(index=False),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
        "",
        "Semantic independence: NOT VERIFIED",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
        "Training: NO",
    ]

    OUT_REPORT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nASSESSMENT COUNTS")
    for name in DECISIONS.values():
        print(f"{name}: {counts.get(name, 0)}")

    print("\nCLASS-LEVEL SUMMARY")
    print(summary.to_string(index=False))

    print("\nFILES GENERATED")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Rank-1 AI assessment: RECORDED")
    print("Ranks 2-5: NOT ASSESSED")
    print("Human verification: NONE")
    print("Population contamination estimate: NOT ESTABLISHED")
    print("Original screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Training: NO")
    print("\nScript 39 completed.")


if __name__ == "__main__":
    main()
