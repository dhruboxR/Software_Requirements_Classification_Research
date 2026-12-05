
#!/usr/bin/env python3
"""
SCRIPT 53: BLINDED HUMAN LABEL REVIEW PREPARATION

Prepare two independent, blinded reviewer packets
for the 64 D1 model-label disagreements.

Reviewer packets do not include:
- Original FR/NFR labels
- Model predictions or probabilities
- Model confidence
- AI assessments
- Error direction

The packet samples model disagreements only.
It cannot estimate whole-population label quality.

No model inference, relabeling, or training.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import random

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

SOURCE = TABLES / "51_d1_error_review_packet.csv"
SOURCE_META = REPORTS / "51_d1_error_diagnostics.json"

REVIEW52 = TABLES / "52_d1_qualitative_error_assessments.csv"
META52 = REPORTS / "52_d1_qualitative_error_review.json"

OUT_A = TABLES / "53_d1_blinded_reviewer_A.csv"
OUT_B = TABLES / "53_d1_blinded_reviewer_B.csv"
OUT_KEY = TABLES / "53_d1_restricted_review_key.csv"
OUT_CODEBOOK = CONFIGS / "53_d1_review_codebook_v1.json"
OUT_META = REPORTS / "53_d1_blinded_review_preparation.json"
OUT_TXT = REPORTS / "53_d1_blinded_review_preparation.txt"

SEED = 42

ALLOWED_LABELS = {
    "FR",
    "NFR",
    "MIXED",
    "UNCERTAIN",
}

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
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1048576), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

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
    print("CROSS-DATASET RESEARCH - SCRIPT 53")
    print("BLINDED HUMAN REVIEW PREPARATION")
    print("=" * 72)

    outputs = [
        OUT_A,
        OUT_B,
        OUT_KEY,
        OUT_CODEBOOK,
        OUT_META,
        OUT_TXT,
    ]

    for output in outputs:
        if output.exists():
            raise FileExistsError(
                f"Output already exists: {output}"
            )

    meta51 = load_json(SOURCE_META)
    meta52 = load_json(META52)

    require(
        sha256(SOURCE) ==
        meta51["outputs_sha256"][SOURCE.name],
        "Script 51 packet checksum mismatch",
    )

    require(
        sha256(REVIEW52) ==
        meta52["outputs_sha256"][REVIEW52.name],
        "Script 52 assessment checksum mismatch",
    )

    require(
        meta52.get("source_packet_sha256") ==
        sha256(SOURCE),
        "Script 52 source packet mismatch",
    )

    require(
        meta52.get("human_adjudication_completed")
        is False,
        "Unexpected adjudication status",
    )

    source = load_csv(SOURCE)
    ai_review = load_csv(REVIEW52)

    require(
        len(source) == len(ai_review) == 64,
        "Expected 64 disagreement records",
    )

    require(
        source["requirement_id"].is_unique,
        "Duplicate source requirement IDs",
    )

    require(
        ai_review["requirement_id"].is_unique,
        "Duplicate AI assessment IDs",
    )

    require(
        set(source["requirement_id"]) ==
        set(ai_review["requirement_id"]),
        "Source and AI review membership mismatch",
    )

    require(
        "requirement_text" in source.columns,
        "Requirement text missing",
    )

    require(
        source["requirement_text"]
        .str.strip().ne("").all(),
        "Blank requirement text",
    )

    require(
        source["label_review_decision"]
        .eq("PENDING").all(),
        "Source has been edited after review preparation",
    )

    # This is a reviewer-blinded packet, not an
    # anonymous release of the underlying dataset.
    # Source IDs and label information remain in
    # a separate restricted research key.

    rng = random.Random(SEED)

    indices = list(range(len(source)))
    rng.shuffle(indices)

    shuffled = source.iloc[indices].reset_index(
        drop=True
    )

    item_ids = [
        f"D1R-{i:03d}"
        for i in range(1, len(shuffled) + 1)
    ]

    key = shuffled[
        [
            "requirement_id",
            "requirement_text",
            "proposed_binary_label",
            "predicted_label",
            "error_direction",
            "confidence",
        ]
    ].copy()

    key.insert(0, "review_item_id", item_ids)

    key["source_packet_sha256"] = sha256(SOURCE)

    def make_packet(reviewer):
        packet = pd.DataFrame({
            "review_item_id": item_ids,
            "requirement_text": shuffled[
                "requirement_text"
            ].tolist(),
            "human_label": [""] * 64,
            "human_rationale": [""] * 64,
            "human_confidence": [""] * 64,
            "reviewer_id": [reviewer] * 64,
            "review_status": ["PENDING"] * 64,
        })

        # Independent order for Reviewer B.
        if reviewer == "B":
            order = list(range(64))
            random.Random(SEED + 1).shuffle(order)
            packet = packet.iloc[order].reset_index(
                drop=True
            )

        return packet

    reviewer_a = make_packet("A")
    reviewer_b = make_packet("B")

    require(
        list(reviewer_a.columns) == REVIEW_COLUMNS,
        "Unexpected Reviewer A schema",
    )

    require(
        list(reviewer_b.columns) == REVIEW_COLUMNS,
        "Unexpected Reviewer B schema",
    )

    require(
        set(reviewer_a["review_item_id"]) ==
        set(reviewer_b["review_item_id"]) ==
        set(key["review_item_id"]),
        "Reviewer packet membership mismatch",
    )

    # Check that no private assessment columns
    # appear in the reviewer-facing files.
    hidden = {
        "requirement_id",
        "proposed_binary_label",
        "predicted_label",
        "error_direction",
        "confidence",
        "probability_fr",
        "probability_nfr",
        "label_review_decision",
        "error_category",
        "review_explanation",
    }

    for packet in (reviewer_a, reviewer_b):
        require(
            not hidden.intersection(packet.columns),
            "Reviewer packet contains unblinded columns",
        )

    codebook = {
        "name": "D1_FR_NFR_HUMAN_REVIEW_CODEBOOK_V1",
        "objective": (
            "Independently assign an FR/NFR judgment "
            "using only requirement text."
        ),
        "labels": {
            "FR": (
                "Specifies a behavior, operation, service, "
                "or capability the system shall provide."
            ),
            "NFR": (
                "Specifies a quality attribute, measurable "
                "quality constraint, implementation or "
                "environment constraint, or system-wide "
                "restriction."
            ),
            "MIXED": (
                "Contains separable functional and "
                "non-functional obligations."
            ),
            "UNCERTAIN": (
                "Cannot be reliably assigned using the "
                "text and codebook alone."
            ),
        },
        "confidence_values": [
            "HIGH",
            "MEDIUM",
            "LOW",
        ],
        "instructions": [
            "Read the entire requirement before labeling.",
            "Do not use model predictions, original labels, "
            "or AI assessments.",
            "Identify what behavior or constraint is specified.",
            "Choose MIXED if the text has both substantive "
            "functional and non-functional obligations.",
            "Use UNCERTAIN if classification requires "
            "unavailable context.",
            "Provide a written rationale for each decision.",
            "Complete reviews independently.",
            "Do not discuss items with the other reviewer "
            "until both submissions are finalized.",
            "Do not modify the requirement text.",
        ],
        "allowed_human_labels": sorted(ALLOWED_LABELS),
        "selection_scope": (
            "64 model-label disagreement cases only"
        ),
        "independent_reviewers_planned": 2,
        "human_review_completed": False,
        "original_labels_modified": False,
    }

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)

    reviewer_a.to_csv(OUT_A, index=False)
    reviewer_b.to_csv(OUT_B, index=False)
    key.to_csv(OUT_KEY, index=False)

    OUT_CODEBOOK.write_text(
        json.dumps(
            codebook, indent=2, ensure_ascii=False
        ) + "\n",
        encoding="utf-8",
    )

    report = {
        "script": "53_d1_blinded_human_review_preparation",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "random_seed": SEED,
        "reviewed_items_planned": 64,
        "planned_reviewers": 2,
        "reviewer_order_randomized": True,
        "source_disagreement_packet_sha256":
            sha256(SOURCE),
        "source_ai_review_sha256":
            sha256(REVIEW52),
        "outputs_sha256": {
            path.name: sha256(path)
            for path in [
                OUT_A,
                OUT_B,
                OUT_KEY,
                OUT_CODEBOOK,
            ]
        },
        "reviewer_blinded_fields": sorted(hidden),
        "key_storage": (
            "Restricted local research file; "
            "do not share with blinded reviewers."
        ),
        "review_population": (
            "MODEL_LABEL_DISAGREEMENTS_ONLY"
        ),
        "human_review_performed": False,
        "human_adjudication_performed": False,
        "population_label_quality_estimated": False,
        "model_predictions_modified": False,
        "original_labels_modified": False,
        "classifier_inference": False,
        "classifier_training": False,
        "external_test_approved": False,
        "limitations": [
            "Disagreement-only sampling is selection-biased.",
            "The other 304 model-label agreements were not reviewed.",
            "Review cannot validate whole-population accuracy.",
            "Reviewer labels are not yet collected.",
            "FR/NFR taxonomy must be agreed before annotation.",
            "The restricted key retains original labels "
            "and prediction information.",
        ],
    }

    OUT_META.write_text(
        json.dumps(
            report, indent=2, ensure_ascii=False
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "SCRIPT 53: BLINDED HUMAN REVIEW",
        "=" * 72,
        "",
        "Review items: 64",
        "Independent reviewers planned: 2",
        "Reviewer order: RANDOMIZED",
        "Reviewer input: requirement text only",
        "",
        "Reviewer A: " + str(OUT_A),
        "Reviewer B: " + str(OUT_B),
        "Restricted key: " + str(OUT_KEY),
        "Codebook: " + str(OUT_CODEBOOK),
        "",
        "Human review: NOT YET PERFORMED",
        "Original labels: UNCHANGED",
        "Model predictions: UNCHANGED",
        "Dataset-wide label quality: NOT ESTIMATED",
    ]

    OUT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nPACKET SUMMARY")
    print("Review items:", len(reviewer_a))
    print("Independent reviewers planned: 2")
    print("Blinded item identifiers: VERIFIED")
    print("Original labels hidden: YES")
    print("Model predictions hidden: YES")
    print("AI judgments hidden: YES")

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Human review packets: PREPARED")
    print("Human annotation: NOT PERFORMED")
    print("Original labels: UNCHANGED")
    print("Model predictions: UNCHANGED")
    print("Further classifier inference: NO")
    print("Model training: NO")

    print("\nScript 53 completed.")


if __name__ == "__main__":
    main()
