
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 28: ALTERNATIVE-NEIGHBOR AI ASSESSMENT

Assess 76 D1-D2 pairs produced by Script 27.

Single AI-assisted assessment; no independent human
verification. The original semantic-review decisions
remain unchanged.

No automatic exclusions, relabeling, classifier
inference, training, or external-test approval.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

INPUT = TABLES / "27_d1_alternative_neighbor_review.csv"
PREVIOUS = TABLES / "26_d1_combined_reviewed_pairs.csv"

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

OUTPUT = TABLES / "28_d1_alternative_ai_assessments.csv"
SUMMARY = TABLES / "28_d1_alternative_assessment_summary.csv"
CANDIDATES = TABLES / "28_d1_candidate_equivalence_update.csv"
METADATA = REPORTS / "28_d1_alternative_assessment.json"
REPORT = REPORTS / "28_d1_alternative_assessment_report.txt"

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

DECISIONS = {
    "S": "SAME_REQUIREMENT",
    "M": "RELATED_MATERIAL_DIFFERENCE",
    "D": "RELATED_DISTINCT_REQUIREMENT",
    "U": "UNRELATED",
}

# candidate_id | neighbor_rank | decision | explanation

ANNOTATIONS = """
RQP0410830|2|U|Note chronology differs from bank-account confirmation.
RQP0410830|3|U|Note chronology differs from password-creation confirmation.
RQP0320728|2|U|Capturing customer name differs from general application functionality.
RQP0320728|3|U|Capturing customer name differs from encryption of customer data.
RQP0070372|2|D|Generating an inventory-adjustment document differs from directly updating medicine stock.
RQP0070372|3|D|Creating a daily adjustment document differs from conditional inventory database updates.
RQP0180652|2|M|Initial notification of potential participant differs from updates about modified meetings.
RQP0180652|3|D|Notifying potential participant differs from viewing pending meetings.
RQP0100529|2|U|Marking a sunk ship differs from saving property search results.
RQP0100529|3|U|Marking a sunk ship differs from a no-results search message.
RQP0100528|2|U|Notifying players of a sunk ship differs from shopping product selection.
RQP0100528|3|U|Notifying players of a sunk ship differs from product search failure.
RQP0300711|2|U|Posting answers differs from updating a shopping cart.
RQP0300711|3|M|Both submit answers; D2 additionally shows results and does not specify login.
RQP0080447|2|U|Movie details display differs from administrative employee management.
RQP0080447|3|U|Movie details display differs from navigating an email screen.
RQP0090474|2|U|Submitting a vendor credit-validation record differs from card validation speed.
RQP0090474|3|U|Submitting a billing record differs from portability of enterprise web services.
RQP0320754|2|D|Unique account number differs from distinct username and password credentials.
RQP0320754|3|D|Requirement for unique account numbers differs from account activity reports.
RQP0100499|2|U|Player anonymity differs from product price input.
RQP0100499|3|U|Player anonymity differs from product stock input.
RQP0140611|2|U|Software release scheduling differs from recording dividend releases.
RQP0140611|3|U|Software release timing differs from item embargo display.
RQP0080413|2|M|Both require browser compatibility but supported browser versions and lists differ.
RQP0080413|3|D|Specific legacy browser compatibility differs from access through a browser interface.
RQP0120558|2|M|Error logs are related but D1 also specifies administrator resolution and 99 percent success.
RQP0120558|3|D|General error tracking and resolution differs from network-transaction error blocking.
RQP0120571|2|D|Uninterrupted power differs from uninterrupted operation during upgrades or resource additions.
RQP0120571|3|U|Continuing through software upgrades differs from username validation.
RQP0350767|2|D|Service and portal integration differs from showing successful registration confirmation.
RQP0350767|3|D|Portal integration differs from administrator portal login.
RQP0070355|2|M|Role-based access levels overlap but D1 requires independently assignable subsystem rights.
RQP0070355|3|M|General user privileges do not specify independent per-subsystem assignments.
RQP0070355|4|M|General user privileges do not specify independent per-subsystem assignments.
RQP0070355|5|M|Role-based enforcement lacks D1 independent subsystem assignment granularity.
RQP0170638|2|D|Checking balance availability differs from validating sufficient funds before payout.
RQP0170638|3|D|Validating user information differs from checking available account funds.
RQP0170638|4|D|Updating account after dispensing differs from validating funds beforehand.
RQP0170638|5|U|Confirming a deposit receipt differs from validating funds for withdrawal.
RQP0460965|2|D|Portability by USB drive differs from portability across operating environments.
RQP0460965|3|M|Portability across environments is shared; D2 specifies Windows 8 and Mac OS X.
RQP0460965|4|M|Cross-platform support is shared; D2 specifies operating systems and device types.
RQP0460965|5|S|Both express general ability to run on different operating platforms; portability interpretation is provisional.
RQP0160631|2|M|A general help guide lacks on-demand explanation for each screen item.
RQP0160631|3|D|Readable screen text differs from on-demand contextual help.
RQP0160631|4|M|Accessible help documents do not specify per-item on-demand tips.
RQP0160631|5|M|General documentation and help systems do not guarantee on-demand per-screen assistance.
RQP0170640|2|D|Withdrawal limit validation differs from debiting the account after withdrawal.
RQP0170640|3|D|Initiating withdrawal differs from posting a debit to the account.
RQP0170640|4|D|Dispensing cash differs from updating user account balance.
RQP0170640|5|D|Transfers between accounts differ from recording a withdrawal debit.
RQP0180642|2|U|Viewing pending meetings differs from marking an important participant.
RQP0180642|3|D|Viewing meeting details differs from selecting an important participant.
RQP0180642|4|U|Sorting meetings by time differs from marking a participant important.
RQP0180642|5|D|Negotiating a meeting date differs from flagging a participant important.
RQP0070368|2|U|Continuous display of an order-taking menu differs from persisting nested menu order.
RQP0070368|3|D|Master menu navigation differs from persisting submenu and product ordering.
RQP0070368|4|U|Garbled main menu text provides no equivalent nested ordering functionality.
RQP0070368|5|D|Rearranging frontend hierarchy differs from storing ordered menu and product nesting.
RQP0080386|2|M|Attractive understandable interface overlaps with design quality but differs from modern clean concise aesthetic.
RQP0080386|3|D|Low-effort usability differs from clean concise modern appearance.
RQP0080386|4|D|Consistent visual design differs from explicitly modern clean concise appearance.
RQP0080386|5|D|Ability to customize graphics differs from requiring a modern concise design.
RQP0100514|2|D|Multiplayer synchronization speed differs from ship placement.
RQP0100514|3|U|Supporting Mahjong matches differs from placing five Battleship ships.
RQP0100514|4|U|Always-on availability differs from game-start ship placement.
RQP0100514|5|D|Choosing single or multiplayer mode differs from positioning ships.
RQP0160629|2|U|Worker-operation restrictions differ from a receive-only transaction.
RQP0160629|3|M|Send-and-receive messaging includes an outbound operation unlike receive-only.
RQP0160629|4|D|Maintaining a connection differs from supporting receive-only operations.
RQP0160629|5|U|Balance transfer processing differs from receive-only operations.
RQP0410832|2|D|Inventory and expiration tracking differs from chronology of issued prescriptions.
RQP0410832|3|D|Recording patient medication dosages differs from displaying chronological prescriptions.
RQP0410832|4|D|Processing prescriptions differs from displaying ordered prescription history.
RQP0410832|5|D|Prescription validation differs from displaying a chronological list.
"""


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def normalize(value):
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()
    return re.sub(r"\s+", " ", text).strip()


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 28")
    print("ALTERNATIVE-NEIGHBOR AI SEMANTIC ASSESSMENT")
    print("=" * 72)

    for path in (INPUT, PREVIOUS, FROZEN):
        if not path.is_file():
            raise FileNotFoundError(path)

    packet = pd.read_csv(
        INPUT, dtype="string", keep_default_na=False
    )

    previous = pd.read_csv(
        PREVIOUS, dtype="string", keep_default_na=False
    )

    frozen = pd.read_csv(
        FROZEN, dtype="string", keep_default_na=False
    )

    required_packet = {
        "candidate_id",
        "neighbor_rank",
        "d2_reference_id",
        "candidate_requirement",
        "d2_requirement",
        "retrieval_method",
        "previous_relationship",
    }

    if required_packet - set(packet.columns):
        raise ValueError("Missing Script 27 columns")

    required_previous = {
        "candidate_id",
        "ai_semantic_relationship",
        "d2_reference_id",
    }

    if required_previous - set(previous.columns):
        raise ValueError("Missing Script 26 columns")

    if not {ID, TEXT, "split"}.issubset(frozen.columns):
        raise ValueError("Missing frozen manifest columns")

    if len(packet) != 76 or len(previous) != 115:
        raise ValueError("Unexpected input record counts")

    if packet["candidate_id"].nunique() != 27:
        raise ValueError("Expected 27 distinct D1 candidates")

    packet["neighbor_rank"] = pd.to_numeric(
        packet["neighbor_rank"], errors="raise"
    ).astype(int)

    if packet[
        ["candidate_id", "neighbor_rank"]
    ].duplicated().any():
        raise ValueError("Duplicate candidate-rank pairs")

    expected_ranks = {
        "TFIDF": {2, 3},
        "EMBEDDING": {2, 3, 4, 5},
    }

    for cid, group in packet.groupby("candidate_id"):
        methods = set(group["retrieval_method"])

        if len(methods) != 1:
            raise ValueError(f"Mixed retrieval methods: {cid}")

        method = next(iter(methods))

        if method not in expected_ranks:
            raise ValueError(f"Unknown retrieval method: {method}")

        if set(group["neighbor_rank"]) != expected_ranks[method]:
            raise ValueError(f"Incomplete neighbor ranks: {cid}")

    annotations = {}

    for line in ANNOTATIONS.strip().splitlines():
        parts = line.strip().split("|", 3)

        if len(parts) != 4:
            raise ValueError(f"Invalid annotation: {line}")

        cid, rank, code, explanation = parts
        key = (cid, int(rank))

        if key in annotations:
            raise ValueError(f"Duplicate annotation: {key}")

        if code not in DECISIONS:
            raise ValueError(f"Invalid decision code: {code}")

        annotations[key] = (
            DECISIONS[code], explanation
        )

    observed_keys = set(zip(
        packet["candidate_id"], packet["neighbor_rank"]
    ))

    if observed_keys != set(annotations):
        raise ValueError(
            "Annotation keys do not match review packet.\n"
            f"Missing: {sorted(observed_keys - set(annotations))}\n"
            f"Extra: {sorted(set(annotations) - observed_keys)}"
        )

    result = packet.copy()

    keys = list(zip(
        result["candidate_id"], result["neighbor_rank"]
    ))

    result["new_ai_relationship"] = [
        annotations[key][0] for key in keys
    ]

    result["new_ai_explanation"] = [
        annotations[key][1] for key in keys
    ]

    result["review_status"] = "AI_ASSESSED"
    result["assessor_type"] = "SINGLE_AI_ASSESSOR"
    result["independent_human_reviewed"] = False
    result["semantic_ground_truth_verified"] = False
    result["external_test_approved"] = False

    counts = Counter(result["new_ai_relationship"])

    expected_counts = {
        "SAME_REQUIREMENT": 1,
        "RELATED_MATERIAL_DIFFERENCE": 15,
        "RELATED_DISTINCT_REQUIREMENT": 33,
        "UNRELATED": 27,
    }

    if dict(counts) != expected_counts:
        raise ValueError(
            f"Unexpected assessment counts: {dict(counts)}"
        )

    previous_ids = set(previous["candidate_id"])

    if not set(result["candidate_id"]).issubset(previous_ids):
        raise ValueError("Candidate absent from Script 26")

    previous_index = previous.set_index("candidate_id")

    for cid, group in result.groupby("candidate_id"):
        old = previous_index.loc[cid]

        if old["ai_semantic_relationship"] not in {
            "RELATED_DISTINCT_REQUIREMENT", "UNRELATED"
        }:
            raise ValueError(f"Unexpected previous decision: {cid}")

        if not all(
            group["previous_relationship"]
            == old["ai_semantic_relationship"]
        ):
            raise ValueError(f"Previous decision mismatch: {cid}")

        if old["d2_reference_id"] in set(
            group["d2_reference_id"]
        ):
            raise ValueError(
                f"Primary neighbor repeated for {cid}"
            )

    # Frozen membership uses requirement ID AND
    # normalized original text.
    frozen["_key"] = list(zip(
        frozen[ID].astype(str).str.strip(),
        frozen[TEXT].map(normalize),
    ))

    frozen_splits = {}

    for _, row in frozen.iterrows():
        frozen_splits.setdefault(
            row["_key"], set()
        ).add(str(row["split"]).strip().lower())

    result["frozen_d2_splits"] = [
        "|".join(sorted(frozen_splits.get(
            (
                str(row["d2_reference_id"]).strip(),
                normalize(row["d2_requirement"]),
            ),
            set(),
        )))
        for _, row in result.iterrows()
    ]

    # Distinguish pair counts from unique D1 counts.
    new_equivalent = result.loc[
        result["new_ai_relationship"].eq("SAME_REQUIREMENT")
    ].copy()

    old_equivalent_ids = set(
        previous.loc[
            previous["ai_semantic_relationship"].eq(
                "SAME_REQUIREMENT"
            ),
            "candidate_id"
        ]
    )

    newly_identified_ids = (
        set(new_equivalent["candidate_id"])
        - old_equivalent_ids
    )

    combined_equivalent_ids = (
        old_equivalent_ids
        | set(new_equivalent["candidate_id"])
    )

    if len(old_equivalent_ids) != 46:
        raise ValueError("Script 26 equivalence count changed")

    if len(newly_identified_ids) != 1:
        raise ValueError("Expected one newly identified candidate")

    if len(combined_equivalent_ids) != 47:
        raise ValueError("Combined equivalence count mismatch")

    candidate_updates = (
        result.groupby("candidate_id", as_index=False)
        .agg(
            additional_pairs=("neighbor_rank", "size"),
            any_alternative_equivalent=(
                "new_ai_relationship",
                lambda s: s.eq("SAME_REQUIREMENT").any()
            ),
        )
    )

    candidate_updates["previous_equivalent"] = (
        candidate_updates["candidate_id"].isin(
            old_equivalent_ids
        )
    )

    candidate_updates["combined_equivalent"] = (
        candidate_updates["candidate_id"].isin(
            combined_equivalent_ids
        )
    )

    candidate_updates["independence_verified"] = False
    candidate_updates["external_test_approved"] = False

    summary = (
        result.groupby(
            ["retrieval_method", "new_ai_relationship"],
            as_index=False
        )
        .size()
        .rename(columns={"size": "pairs"})
    )

    if int(summary["pairs"].sum()) != 76:
        raise ValueError("Summary accounting mismatch")

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    for path in (
        OUTPUT, SUMMARY, CANDIDATES, METADATA, REPORT
    ):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    result.to_csv(OUTPUT, index=False)
    summary.to_csv(SUMMARY, index=False)
    candidate_updates.to_csv(
        CANDIDATES, index=False
    )

    metadata = {
        "script": "28_d1_alternative_neighbor_assessment",
        "inputs_sha256": {
            str(path): sha256(path)
            for path in (INPUT, PREVIOUS, FROZEN)
        },
        "alternative_pairs": 76,
        "unique_candidates_reviewed": 27,
        "assessment_counts": dict(counts),
        "primary_equivalent_candidates": 46,
        "new_equivalent_candidates": len(newly_identified_ids),
        "combined_equivalent_candidates": 47,
        "new_equivalent_ids": sorted(newly_identified_ids),
        "review_scope": (
            "TFIDF neighbors 2-3 and embedding neighbors 2-5"
        ),
        "assessor": "single AI-assisted assessment",
        "human_verification": False,
        "all_d2_neighbors_reviewed": False,
        "semantic_ground_truth_verified": False,
        "automatic_exclusions": 0,
        "external_test_approved": False,
        "classifier_training": False,
        "classifier_inference": False,
    }

    METADATA.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 28: ALTERNATIVE-NEIGHBOR ASSESSMENT",
        "=" * 72,
        "",
        summary.to_string(index=False),
        "",
        "NEW EQUIVALENT MATCHES",
        new_equivalent[
            [
                "candidate_id",
                "neighbor_rank",
                "d2_reference_id",
                "frozen_d2_splits",
                "new_ai_explanation",
            ]
        ].to_string(index=False),
        "",
        f"Original equivalent candidates: {len(old_equivalent_ids)}",
        f"New equivalent candidates: {len(newly_identified_ids)}",
        f"Combined equivalent candidates: {len(combined_equivalent_ids)}",
        "",
        "AI-assisted judgments are provisional.",
        "External evaluation remains unapproved.",
    ]

    REPORT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\nALTERNATIVE PAIR ASSESSMENT SUMMARY")
    print(summary.to_string(index=False))

    print("\nNEW EQUIVALENT MATCHES")
    print(new_equivalent[
        [
            "candidate_id",
            "neighbor_rank",
            "d2_reference_id",
            "frozen_d2_splits",
        ]
    ].to_string(index=False))

    print("\nCUMULATIVE EQUIVALENCE COUNTS")
    print("Previously identified:", len(old_equivalent_ids))
    print("Newly identified:", len(newly_identified_ids))
    print("Combined unique D1 candidates:", len(combined_equivalent_ids))

    print("\nFILES GENERATED")
    for path in (
        OUTPUT, SUMMARY, CANDIDATES, METADATA, REPORT
    ):
        print(path)

    print("\nRESEARCH STATUS")
    print("Alternative-neighbor AI assessment: RECORDED")
    print("Human verification: NONE")
    print("Semantic independence: NOT VERIFIED")
    print("Automatic exclusions: NONE")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classifier inference: NO")

    print("\nScript 28 completed.")


if __name__ == "__main__":
    main()
