
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 22: SEMANTIC EQUIVALENCE AND LABEL CONSISTENCY

Audit AI-assessed equivalent D1-D2 pairs.

Checks:
  - Proposed D1 FR/NFR label
  - Original raw D2 FR/NFR label
  - Label agreement and disagreement
  - Frozen D2 partition membership by text/ID
  - Class conflicts in equivalent requirement pairs

IMPORTANT:
  AI semantic judgments are preliminary evidence.
  A disagreement is a label conflict, not automatically
  proof that either source annotation is incorrect.

No relabeling, training or classification inference.
No evaluation dataset approval.
"""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

import pandas as pd


ROOT = Path.home() / "THESIS_DATASET_2"

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

INPUT = TABLES / "20_d1_ai_semantic_assessments.csv"

RAW = (
    ROOT / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_ASSESSMENTS = 54
EXPECTED_EQUIVALENT = 22

PROMISE_NFR = {
    "A", "FT", "L", "LF", "MN", "O",
    "PE", "PO", "SC", "SE", "US",
}


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def normalize(text):
    value = unicodedata.normalize(
        "NFKC", str(text)
    ).casefold()

    return re.sub(r"\s+", " ", value).strip()


def require(frame, columns, name):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )


def binary_label(code):
    value = str(code).strip().upper()

    if value in {"FR", "F"}:
        return "FR"

    if value == "NFR" or value in PROMISE_NFR:
        return "NFR"

    return "UNMAPPED"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 22")
    print("SEMANTIC EQUIVALENCE AND LABEL CONSISTENCY")
    print("=" * 72)

    assessments = load(INPUT)
    raw = load(RAW)
    frozen = load(FROZEN)

    require(
        assessments,
        [
            "candidate_id",
            "closest_d2_id",
            "sample_group",
            "proposed_binary_label",
            "ai_semantic_relationship",
            "candidate_requirement",
            "closest_d2_requirement",
        ],
        "Script 20",
    )

    require(
        raw,
        [ID, TEXT, "Datasets", "Class"],
        "Combined dataset",
    )

    require(
        frozen,
        ["split", TEXT],
        "Frozen manifest",
    )

    if len(assessments) != EXPECTED_ASSESSMENTS:
        raise ValueError("Assessment count changed")

    if assessments["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate identifiers")

    d2 = raw.loc[
        raw["Datasets"]
        .str.strip()
        .str.upper()
        .eq("D2")
    ].copy()

    if len(d2) != 4993:
        raise ValueError("Unexpected D2 source count")

    if d2[ID].duplicated().any():
        raise ValueError("Duplicate D2 requirement IDs")

    d2_index = d2.set_index(ID)

    frozen = frozen.copy()

    frozen["_split"] = (
        frozen["split"].str.strip().str.lower()
    )

    if frozen["_split"].value_counts().to_dict() != {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }:
        raise ValueError("Frozen split counts changed")

    frozen["_norm"] = frozen[TEXT].map(normalize)

    # Map normalized texts to all observed frozen splits.
    # Preserve ambiguity when a text occurs in several.
    text_splits = (
        frozen.groupby("_norm")["_split"]
        .agg(lambda values: "|".join(sorted(set(values))))
        .to_dict()
    )

    has_frozen_id = ID in frozen.columns

    id_text_splits = {}

    if has_frozen_id:
        for _, row in frozen.iterrows():
            key = (
                str(row[ID]).strip(),
                str(row["_norm"]),
            )

            id_text_splits.setdefault(key, set()).add(
                str(row["_split"])
            )

    equivalent = assessments.loc[
        assessments["ai_semantic_relationship"]
        .eq("SAME_REQUIREMENT")
    ].copy()

    if len(equivalent) != EXPECTED_EQUIVALENT:
        raise ValueError(
            f"Expected {EXPECTED_EQUIVALENT} equivalent pairs"
        )

    rows = []

    for _, item in equivalent.iterrows():
        candidate_id = str(item["candidate_id"])
        reference_id = str(item["closest_d2_id"])

        if reference_id not in d2_index.index:
            raise ValueError(
                f"Missing D2 reference: {reference_id}"
            )

        reference = d2_index.loc[reference_id]

        # Confirm provenance of the text being compared.
        if str(reference[TEXT]) != str(
            item["closest_d2_requirement"]
        ):
            raise ValueError(
                f"Reference text mismatch: {reference_id}"
            )

        proposed_d1 = binary_label(
            item["proposed_binary_label"]
        )

        raw_d2_class = str(reference["Class"]).strip()
        mapped_d2 = binary_label(raw_d2_class)

        if proposed_d1 not in {"FR", "NFR"}:
            raise ValueError(
                f"Invalid D1 proposed label: {candidate_id}"
            )

        if mapped_d2 == "UNMAPPED":
            agreement = "D2_CATEGORY_UNMAPPED"
        elif proposed_d1 == mapped_d2:
            agreement = "BINARY_LABEL_AGREES"
        else:
            agreement = "BINARY_LABEL_CONFLICT"

        key = normalize(reference[TEXT])

        frozen_by_text = text_splits.get(key, "")

        if has_frozen_id:
            frozen_by_id = "|".join(sorted(
                id_text_splits.get(
                    (reference_id, key), set()
                )
            ))
        else:
            frozen_by_id = ""

        rows.append({
            "candidate_id": candidate_id,
            "closest_d2_id": reference_id,
            "sample_group": item["sample_group"],
            "d1_proposed_label": proposed_d1,
            "d2_raw_class": raw_d2_class,
            "d2_binary_label": mapped_d2,
            "agreement_status": agreement,
            "frozen_text_splits": frozen_by_text,
            "frozen_id_text_splits": frozen_by_id,
            "d1_requirement": item["candidate_requirement"],
            "d2_requirement": reference[TEXT],
            "semantic_assessment_source": "SINGLE_AI",
            "independent_ground_truth_verified": False,
            "annotation_correctness_established": False,
        })

    records = pd.DataFrame(rows)

    status = (
        records.groupby(
            ["agreement_status", "d1_proposed_label",
             "d2_binary_label"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "records"})
        .sort_values("records", ascending=False)
    )

    split_rows = []

    for split in ["train", "validation", "test"]:
        split_rows.append({
            "split": split,
            "equivalent_pairs_with_reference_text": int(
                records["frozen_text_splits"].map(
                    lambda s: split in str(s).split("|")
                ).sum()
            ),
            "equivalent_pairs_with_id_text_match": int(
                records["frozen_id_text_splits"].map(
                    lambda s: split in str(s).split("|")
                ).sum()
            ),
        })

    split_summary = pd.DataFrame(split_rows)

    conflict_rows = records.loc[
        records["agreement_status"].ne(
            "BINARY_LABEL_AGREES"
        )
    ].copy()

    paths = {
        "records": (
            TABLES / "22_d1_equivalent_label_pairs.csv"
        ),
        "summary": (
            TABLES / "22_d1_label_consistency_summary.csv"
        ),
        "splits": (
            TABLES / "22_d1_equivalent_split_coverage.csv"
        ),
        "conflicts": (
            TABLES / "22_d1_label_conflict_review.csv"
        ),
        "metadata": (
            REPORTS / "22_d1_label_consistency.json"
        ),
        "report": (
            REPORTS / "22_d1_label_consistency_report.txt"
        ),
    }

    records.to_csv(paths["records"], index=False)
    status.to_csv(paths["summary"], index=False)
    split_summary.to_csv(paths["splits"], index=False)
    conflict_rows.to_csv(paths["conflicts"], index=False)

    summary = {
        "reviewed_pairs": len(assessments),
        "ai_equivalent_pairs": len(records),
        "binary_label_agreements": int(
            records["agreement_status"]
            .eq("BINARY_LABEL_AGREES").sum()
        ),
        "binary_label_conflicts": int(
            records["agreement_status"]
            .eq("BINARY_LABEL_CONFLICT").sum()
        ),
        "unmapped_d2_categories": int(
            records["agreement_status"]
            .eq("D2_CATEGORY_UNMAPPED").sum()
        ),
        "frozen_id_column_available": has_frozen_id,
        "independent_human_annotations": 0,
        "annotation_error_rate_established": False,
        "external_evaluation_approved": False,
        "training_performed": False,
        "classification_inference_performed": False,
    }

    metadata = {
        "script": "22_d1_semantic_label_consistency",
        "input_sha256": {
            str(path): sha256(path)
            for path in [INPUT, RAW, FROZEN]
        },
        "results": summary,
        "limitations": [
            "AI equivalence judgments are preliminary.",
            "Only closest D2 neighbors were reviewed.",
            "Binary class agreement does not verify labels.",
            "Disagreement does not establish which label is correct.",
            "Split membership from text can be ambiguous.",
            "No classifier predictions were examined.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    paths["report"].write_text(
        "\n".join([
            "SCRIPT 22: SEMANTIC LABEL CONSISTENCY",
            "=" * 72,
            "",
            "LABEL CONSISTENCY",
            status.to_string(index=False),
            "",
            "FROZEN SPLIT COVERAGE",
            split_summary.to_string(index=False),
            "",
            "SUMMARY",
            json.dumps(summary, indent=2),
            "",
            "LIMITATIONS",
            *metadata["limitations"],
        ]) + "\n",
        encoding="utf-8",
    )

    print("\nBINARY LABEL CONSISTENCY")
    print(status.to_string(index=False))

    print("\nFROZEN SPLIT COVERAGE")
    print(split_summary.to_string(index=False))

    print("\nRESEARCH SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nLABEL CONFLICTS REQUIRING REVIEW")
    if conflict_rows.empty:
        print("None detected")
    else:
        print(
            conflict_rows[
                [
                    "candidate_id",
                    "closest_d2_id",
                    "d1_proposed_label",
                    "d2_raw_class",
                    "agreement_status",
                ]
            ].to_string(index=False)
        )

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Semantic-label consistency: AUDITED")
    print("Annotation correctness: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Training: NO")
    print("Classification inference: NO")

    print("\nScript 22 completed.")


if __name__ == "__main__":
    main()
