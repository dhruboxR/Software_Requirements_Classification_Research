
#!/usr/bin/env python3
"""
SCRIPT 54: STRATIFIED AGREEMENT SAMPLE AND
COMBINED BLINDED HUMAN REVIEW PACKETS

Population:
- 368 original D1 P3 requirements
- 64 model-label disagreements: complete review
- 304 model-label agreements: sample 80

Agreement sample:
- FR: 34 from 129
- NFR: 46 from 175
- Deterministic stratified random sampling

Outputs:
- 80-row agreement sample metadata
- Combined 144-item packets for Reviewer A and B
- Restricted research key
- Sampling and integrity reports

No inference, training, relabeling or metric adjustment.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

PREDICTIONS = TABLES / "50_d1_p3_368_predictions.csv"
META50 = REPORTS / "50_d1_frozen_exploratory_evaluation.json"

PACKET_A53 = TABLES / "53_d1_blinded_reviewer_A.csv"
PACKET_B53 = TABLES / "53_d1_blinded_reviewer_B.csv"
KEY53 = TABLES / "53_d1_restricted_review_key.csv"
META53 = REPORTS / "53_d1_blinded_review_preparation.json"
CODEBOOK53 = CONFIGS / "53_d1_review_codebook_v1.json"

OUT_SAMPLE = TABLES / "54_d1_agreement_sample_80.csv"
OUT_A = TABLES / "54_d1_combined_blinded_reviewer_A.csv"
OUT_B = TABLES / "54_d1_combined_blinded_reviewer_B.csv"
OUT_KEY = TABLES / "54_d1_restricted_combined_review_key.csv"

OUT_JSON = REPORTS / "54_d1_agreement_sampling.json"
OUT_TXT = REPORTS / "54_d1_agreement_sampling.txt"

SEED = 54
SAMPLE_COUNTS = {"FR": 34, "NFR": 46}

REVIEW_COLUMNS = [
    "review_item_id",
    "requirement_text",
    "human_label",
    "human_rationale",
    "human_confidence",
    "reviewer_id",
    "review_status",
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):
    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 54")
    print("AGREEMENT SAMPLING AND BLINDED REVIEW")
    print("=" * 72)

    outputs = [
        OUT_SAMPLE, OUT_A, OUT_B,
        OUT_KEY, OUT_JSON, OUT_TXT,
    ]

    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    meta50 = read_json(META50)
    meta53 = read_json(META53)

    require(
        sha256(PREDICTIONS) ==
        meta50["output_hashes"][PREDICTIONS.name],
        "Script 50 prediction checksum mismatch",
    )

    for path in (
        PACKET_A53, PACKET_B53,
        KEY53, CODEBOOK53,
    ):
        require(
            sha256(path) ==
            meta53["outputs_sha256"][path.name],
            f"Script 53 artifact modified: {path.name}",
        )

    require(
        meta50["scientific_status"] ==
        "EXPLORATORY_CROSS_SOURCE_ONLY",
        "Unexpected scientific status",
    )

    require(
        meta50["training"] is False,
        "Training status mismatch",
    )

    require(
        meta53["human_review_performed"] is False,
        "Unexpected original human review status",
    )

    predictions = read_csv(PREDICTIONS)
    a53 = read_csv(PACKET_A53)
    b53 = read_csv(PACKET_B53)
    key53 = read_csv(KEY53)

    require(
        len(predictions) == 368,
        "Expected 368 baseline predictions",
    )

    require(
        predictions["requirement_id"].is_unique,
        "Duplicate baseline requirement IDs",
    )

    require(
        len(a53) == len(b53) == len(key53) == 64,
        "Script 53 must contain 64 cases",
    )

    require(
        list(a53.columns) == REVIEW_COLUMNS,
        "Unexpected Reviewer A schema",
    )

    require(
        list(b53.columns) == REVIEW_COLUMNS,
        "Unexpected Reviewer B schema",
    )

    require(
        key53["requirement_id"].is_unique,
        "Duplicate restricted key IDs",
    )

    require(
        key53["review_item_id"].is_unique,
        "Duplicate restricted review IDs",
    )

    require(
        set(a53["review_item_id"]) ==
        set(b53["review_item_id"]) ==
        set(key53["review_item_id"]),
        "Script 53 reviewer membership mismatch",
    )

    for packet in (a53, b53):
        require(
            packet["human_label"].eq("").all(),
            "Existing reviewer packet contains annotations",
        )

        require(
            packet["review_status"].eq("PENDING").all(),
            "Existing reviewer packet has changed status",
        )

        text_lookup = key53.set_index(
            "review_item_id"
        )["requirement_text"]

        require(
            packet["review_item_id"]
            .map(text_lookup)
            .equals(packet["requirement_text"]),
            "Existing review text mismatch",
        )

    correctness = predictions["prediction_correct"].str.lower()

    require(
        correctness.isin(["true", "false"]).all(),
        "Invalid prediction correctness values",
    )

    agreements = predictions.loc[
        correctness.eq("true")
    ].copy()

    disagreements = predictions.loc[
        correctness.eq("false")
    ].copy()

    require(
        len(agreements) == 304,
        "Expected 304 model-label agreements",
    )

    require(
        len(disagreements) == 64,
        "Expected 64 model-label disagreements",
    )

    require(
        agreements["proposed_binary_label"]
        .value_counts().to_dict()
        == {"FR": 129, "NFR": 175},
        "Unexpected agreement class counts",
    )

    require(
        set(key53["requirement_id"]) ==
        set(disagreements["requirement_id"]),
        "Script 53 does not cover all disagreements",
    )

    require(
        agreements["proposed_binary_label"]
        .eq(agreements["predicted_label"]).all(),
        "Agreement labels inconsistent",
    )

    require(
        disagreements["proposed_binary_label"]
        .ne(disagreements["predicted_label"]).all(),
        "Disagreement labels inconsistent",
    )

    # Stratified random sampling without replacement.
    samples = []

    for label in ("FR", "NFR"):
        group = agreements.loc[
            agreements["proposed_binary_label"].eq(label)
        ].sort_values(
            "requirement_id"
        ).reset_index(drop=True)

        count = SAMPLE_COUNTS[label]

        require(
            len(group) >= count,
            f"Insufficient agreement records: {label}",
        )

        rng = np.random.default_rng(
            SEED + (0 if label == "FR" else 1)
        )

        chosen = rng.choice(
            len(group),
            size=count,
            replace=False,
        )

        selected = group.iloc[
            sorted(chosen)
        ].copy()

        selected["sampling_stratum"] = label
        selected["stratum_population"] = len(group)
        selected["stratum_sample"] = count
        selected["selection_probability"] = (
            count / len(group)
        )
        selected["sampling_weight"] = (
            len(group) / count
        )

        samples.append(selected)

    sample = pd.concat(
        samples, ignore_index=True
    ).sort_values(
        "requirement_id"
    ).reset_index(drop=True)

    require(
        len(sample) == 80,
        "Expected 80 sampled agreements",
    )

    require(
        sample["requirement_id"].is_unique,
        "Duplicate sampled IDs",
    )

    require(
        not (
            set(sample["requirement_id"])
            & set(key53["requirement_id"])
        ),
        "Agreement sample overlaps disagreement review",
    )

    # Assign neutral, non-overlapping item IDs.
    sample["review_item_id"] = [
        f"D1R-{i:03d}"
        for i in range(65, 145)
    ]

    # Restricted key combines both strata.
    old_key = key53.copy()
    old_key["review_stratum"] = "DISAGREEMENT"
    old_key["selection_probability"] = 1.0
    old_key["sampling_weight"] = 1.0

    new_key = sample[
        [
            "review_item_id",
            "requirement_id",
            "requirement_text",
            "proposed_binary_label",
            "predicted_label",
            "confidence",
            "selection_probability",
            "sampling_weight",
        ]
    ].copy()

    new_key["error_direction"] = "AGREEMENT"
    new_key["review_stratum"] = "AGREEMENT"

    keep = [
        "review_item_id",
        "requirement_id",
        "requirement_text",
        "proposed_binary_label",
        "predicted_label",
        "error_direction",
        "confidence",
        "review_stratum",
        "selection_probability",
        "sampling_weight",
    ]

    restricted_key = pd.concat(
        [
            old_key.reindex(columns=keep),
            new_key.reindex(columns=keep),
        ],
        ignore_index=True,
    )

    require(
        len(restricted_key) == 144,
        "Combined restricted key must have 144 rows",
    )

    require(
        restricted_key["review_item_id"].is_unique,
        "Duplicate combined review identifiers",
    )

    require(
        restricted_key["requirement_id"].is_unique,
        "Duplicate combined requirement identifiers",
    )

    # Combine the existing 64 blinded cases with
    # the new 80 agreements. Reviewers receive only
    # requirement text, neutral ID, and answer fields.
    def make_combined_packet(reviewer, old_packet, seed):
        new_packet = pd.DataFrame({
            "review_item_id": sample["review_item_id"],
            "requirement_text": sample["requirement_text"],
            "human_label": "",
            "human_rationale": "",
            "human_confidence": "",
            "reviewer_id": reviewer,
            "review_status": "PENDING",
        })

        combined = pd.concat(
            [
                old_packet[REVIEW_COLUMNS],
                new_packet[REVIEW_COLUMNS],
            ],
            ignore_index=True,
        )

        return combined.sample(
            frac=1,
            random_state=seed,
        ).reset_index(drop=True)

    reviewer_a = make_combined_packet(
        "A", a53, 5401
    )

    reviewer_b = make_combined_packet(
        "B", b53, 5402
    )

    require(
        len(reviewer_a) == len(reviewer_b) == 144,
        "Combined reviewer packets must contain 144 rows",
    )

    for packet in (reviewer_a, reviewer_b):
        require(
            list(packet.columns) == REVIEW_COLUMNS,
            "Unexpected combined reviewer schema",
        )

        require(
            set(packet["review_item_id"]) ==
            set(restricted_key["review_item_id"]),
            "Reviewer packet membership mismatch",
        )

        lookup = restricted_key.set_index(
            "review_item_id"
        )["requirement_text"]

        require(
            packet["review_item_id"]
            .map(lookup)
            .equals(packet["requirement_text"]),
            "Combined packet text mismatch",
        )

        require(
            packet["human_label"].eq("").all(),
            "Reviewer packet contains labels",
        )

    TABLES.mkdir(
        parents=True, exist_ok=True
    )

    REPORTS.mkdir(
        parents=True, exist_ok=True
    )

    sample.to_csv(
        OUT_SAMPLE, index=False
    )

    reviewer_a.to_csv(
        OUT_A, index=False
    )

    reviewer_b.to_csv(
        OUT_B, index=False
    )

    restricted_key.to_csv(
        OUT_KEY, index=False
    )

    report = {
        "script": "54_d1_agreement_sampling",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "sampling_seed": SEED,
        "original_population": 368,
        "disagreement_population": 64,
        "disagreements_reviewed": 64,
        "agreement_population": 304,
        "agreement_sample_size": 80,
        "agreement_sampling": {
            "method": (
                "STRATIFIED_SIMPLE_RANDOM_WITHOUT_REPLACEMENT"
            ),
            "strata": {
                "FR": {
                    "population": 129,
                    "sample": 34,
                    "selection_probability": 34 / 129,
                    "sampling_weight": 129 / 34,
                },
                "NFR": {
                    "population": 175,
                    "sample": 46,
                    "selection_probability": 46 / 175,
                    "sampling_weight": 175 / 46,
                },
            },
        },
        "combined_review_items": 144,
        "independent_reviewers_planned": 2,
        "reviewer_packets_blinded": True,
        "reviewer_orders_randomized": True,
        "source_predictions_sha256": sha256(PREDICTIONS),
        "script53_restricted_key_sha256": sha256(KEY53),
        "script53_metadata_sha256": sha256(META53),
        "review_codebook_sha256": sha256(CODEBOOK53),
        "outputs_sha256": {
            path.name: sha256(path)
            for path in (
                OUT_SAMPLE,
                OUT_A,
                OUT_B,
                OUT_KEY,
            )
        },
        "human_review_completed": False,
        "human_adjudication_completed": False,
        "model_predictions_modified": False,
        "original_labels_modified": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "limitations": [
            "Disagreements are fully included by design.",
            "Agreements are sampled by original class.",
            "Population estimates require sampling weights.",
            "Human annotations have not been collected.",
            "Corrected model accuracy cannot yet be claimed.",
            "Reviewers must not access the restricted key.",
            "The original dataset label taxonomy "
            "still needs independent confirmation.",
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
        "SCRIPT 54: AGREEMENT SAMPLING",
        "=" * 72,
        "",
        "ORIGINAL EVALUATION: 368",
        "Agreement population: 304",
        "Disagreement population: 64",
        "",
        "AGREEMENT SAMPLE",
        "FR: 34 / 129",
        "NFR: 46 / 175",
        "Total: 80 / 304",
        "",
        "COMBINED HUMAN REVIEW",
        "64 disagreements + 80 agreements = 144",
        "Reviewer A items: 144",
        "Reviewer B items: 144",
        "",
        "Reviewers blinded to model and dataset labels.",
        "Restricted sampling key must remain private.",
        "",
        "Independent human review: PENDING",
        "Classifier inference: NO",
        "Training: NO",
        "Frozen datasets: UNCHANGED",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nSAMPLING VERIFICATION")
    print("Baseline: 368")
    print("Agreements: 304")
    print("Disagreements: 64")
    print("Agreement FR sample: 34 / 129")
    print("Agreement NFR sample: 46 / 175")
    print("Agreement sample total: 80")
    print("Overlap between groups: 0")

    print("\nBLINDED HUMAN REVIEW")
    print("Reviewer A items:", len(reviewer_a))
    print("Reviewer B items:", len(reviewer_b))
    print("Original labels exposed: NO")
    print("Model predictions exposed: NO")
    print("AI judgments exposed: NO")
    print("Review stratum exposed: NO")

    print("\nGENERATED FILES")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Sampling: COMPLETED")
    print("Combined human review packets: PREPARED")
    print("Independent human annotation: PENDING")
    print("Model and original labels: UNCHANGED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 54 completed.")


if __name__ == "__main__":
    main()
