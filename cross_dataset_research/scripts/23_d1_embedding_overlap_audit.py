
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 23: EMBEDDING-BASED SEMANTIC OVERLAP AUDIT

Screens 422 previously unreviewed D1 requirements
against all 4,993 original D2 requirements.

Uses a pretrained sentence embedding model for retrieval.
Does not use FR/NFR classifier predictions.

Outputs:
- Top 5 D2 neighbors per candidate
- Candidate-level similarity scores
- Threshold diagnostics
- Split membership and reproducibility metadata

No automatic exclusions or external test approval.
"""

from pathlib import Path
import hashlib
import json
import random
import re
import unicodedata

import numpy as np
import pandas as pd
import torch
import sentence_transformers
from sentence_transformers import SentenceTransformer


ROOT = Path.home() / "THESIS_DATASET_2"

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

BASE = ROOT / "cross_dataset_research/outputs"
TABLES = BASE / "tables"
REPORTS = BASE / "reports"

POLICY = TABLES / "21_d1_policy_record_flags.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SEED = 42
BATCH_SIZE = 64
TOP_K = 5
THRESHOLDS = [0.65, 0.75, 0.85, 0.95]

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"

EXPECTED_UNREVIEWED = 422


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def normalize(value):
    text = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


def to_bool(value):
    value = str(value).strip().lower()

    if value == "true":
        return True
    if value == "false":
        return False

    raise ValueError(f"Unexpected boolean: {value}")


def require(frame, columns, name):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {sorted(missing)}"
        )


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 23")
    print("D1 EMBEDDING-BASED SEMANTIC OVERLAP AUDIT")
    print("=" * 72)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    raw = load(RAW)
    frozen = load(FROZEN)
    policy = load(POLICY)

    require(
        raw, [ID, TEXT, "Datasets", "Class"],
        "Combined dataset"
    )

    require(
        frozen, [ID, TEXT, "split"],
        "Frozen D2 manifest"
    )

    require(
        policy,
        [
            "requirement_id",
            "proposed_binary_label",
            "reviewed",
        ],
        "Script 21"
    )

    d1 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].reset_index(drop=True)

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError("Original source counts changed")

    if len(policy) != 476:
        raise ValueError("Script 21 pool count changed")

    if (
        d1[ID].duplicated().any()
        or d2[ID].duplicated().any()
        or policy["requirement_id"].duplicated().any()
    ):
        raise ValueError("Duplicate requirement IDs")

    if not set(policy["requirement_id"]).issubset(set(d1[ID])):
        raise ValueError("Policy contains non-D1 IDs")

    unreviewed = policy.loc[
        ~policy["reviewed"].map(to_bool)
    ].copy()

    if len(unreviewed) != EXPECTED_UNREVIEWED:
        raise ValueError(
            "Unreviewed count differs from Script 21"
        )

    if not unreviewed["proposed_binary_label"].isin(
        ["FR", "NFR"]
    ).all():
        raise ValueError("Unknown proposed binary label")

    d1_index = d1.set_index(ID)

    unreviewed["candidate_text"] = (
        unreviewed["requirement_id"].map(
            d1_index[TEXT]
        )
    )

    if (
        unreviewed["candidate_text"].isna().any()
        or unreviewed["candidate_text"].str.strip().eq("").any()
    ):
        raise ValueError("Missing candidate text")

    unreviewed = unreviewed.sort_values(
        "requirement_id"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 1. Verify frozen D2 partition membership
    # --------------------------------------------------

    frozen["split"] = (
        frozen["split"].str.strip().str.lower()
    )

    if frozen["split"].value_counts().to_dict() != {
        "train": 3378,
        "validation": 728,
        "test": 727,
    }:
        raise ValueError("Frozen split counts changed")

    frozen["_norm"] = frozen[TEXT].map(normalize)
    d2["_norm"] = d2[TEXT].map(normalize)

    # Require ID and text agreement for membership.
    frozen_membership = {}

    for _, row in frozen.iterrows():
        key = (
            str(row[ID]).strip(),
            str(row["_norm"])
        )

        frozen_membership.setdefault(key, set()).add(
            str(row["split"])
        )

    d2["frozen_splits"] = [
        "|".join(sorted(
            frozen_membership.get(
                (str(row[ID]), str(row["_norm"])),
                set()
            )
        ))
        for _, row in d2.iterrows()
    ]

    # --------------------------------------------------
    # 2. Generate pretrained sentence embeddings
    # --------------------------------------------------

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nMODEL CONFIGURATION")
    print("Model:", MODEL_NAME)
    print("Device:", device)
    print("Candidate records:", len(unreviewed))
    print("D2 references:", len(d2))

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    query_texts = (
        unreviewed["candidate_text"]
        .astype(str)
        .tolist()
    )

    reference_texts = (
        d2[TEXT].astype(str).tolist()
    )

    print("\nEncoding D1 candidates...")

    query_embeddings = model.encode(
        query_texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("\nEncoding original D2 references...")

    reference_embeddings = model.encode(
        reference_texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    if (
        query_embeddings.shape[0] != len(unreviewed)
        or reference_embeddings.shape[0] != len(d2)
        or query_embeddings.shape[1] != reference_embeddings.shape[1]
    ):
        raise ValueError("Embedding dimensions inconsistent")

    # --------------------------------------------------
    # 3. Compute cosine similarity
    # --------------------------------------------------

    similarities = (
        query_embeddings @ reference_embeddings.T
    )

    if not np.isfinite(similarities).all():
        raise ValueError("Non-finite similarity detected")

    print("\nEmbedding dimensionality:",
          query_embeddings.shape[1])

    # --------------------------------------------------
    # 4. Recover top five D2 matches
    # --------------------------------------------------

    neighbors = []
    candidate_rows = []

    for i, candidate in unreviewed.iterrows():

        similarity_row = similarities[i]

        # Stable sorting makes ties reproducible.
        top_indices = np.argsort(
            -similarity_row,
            kind="stable"
        )[:TOP_K]

        best_score = float(
            similarity_row[top_indices[0]]
        )

        candidate_rows.append({
            "candidate_id": candidate["requirement_id"],
            "proposed_label": candidate[
                "proposed_binary_label"
            ],
            "max_embedding_similarity": best_score,
            "closest_d2_id": d2.iloc[
                int(top_indices[0])
            ][ID],
            "closest_d2_frozen_splits": d2.iloc[
                int(top_indices[0])
            ]["frozen_splits"],
            "semantic_equivalence_verified": False,
            "external_test_approved": False,
        })

        for rank, index in enumerate(
            top_indices, start=1
        ):
            reference = d2.iloc[int(index)]

            neighbors.append({
                "candidate_id": candidate[
                    "requirement_id"
                ],
                "proposed_label": candidate[
                    "proposed_binary_label"
                ],
                "candidate_requirement": candidate[
                    "candidate_text"
                ],
                "reference_id": reference[ID],
                "reference_class": reference["Class"],
                "reference_requirement": reference[TEXT],
                "reference_frozen_splits": reference[
                    "frozen_splits"
                ],
                "rank": rank,
                "embedding_cosine_similarity": float(
                    similarity_row[index]
                ),
                "ai_semantic_review": "PENDING",
                "same_requirement_confirmed": False,
            })

    candidates = pd.DataFrame(candidate_rows)
    neighbor_table = pd.DataFrame(neighbors)

    if len(neighbor_table) != EXPECTED_UNREVIEWED * TOP_K:
        raise ValueError("Neighbor count mismatch")

    # --------------------------------------------------
    # 5. Similarity threshold diagnostics
    # --------------------------------------------------

    threshold_rows = []

    for label in ["ALL", "FR", "NFR"]:
        subset = (
            candidates
            if label == "ALL"
            else candidates.loc[
                candidates["proposed_label"].eq(label)
            ]
        )

        for threshold in THRESHOLDS:
            threshold_rows.append({
                "proposed_label": label,
                "threshold": threshold,
                "records": len(subset),
                "at_or_above": int(
                    subset["max_embedding_similarity"]
                    .ge(threshold).sum()
                ),
                "below": int(
                    subset["max_embedding_similarity"]
                    .lt(threshold).sum()
                ),
            })

    thresholds = pd.DataFrame(threshold_rows)

    # --------------------------------------------------
    # 6. Save reports and results
    # --------------------------------------------------

    paths = {
        "scores": (
            TABLES / "23_d1_embedding_similarity_scores.csv"
        ),
        "neighbors": (
            TABLES / "23_d1_embedding_top_neighbors.csv"
        ),
        "thresholds": (
            TABLES / "23_d1_embedding_threshold_summary.csv"
        ),
        "metadata": (
            REPORTS / "23_d1_embedding_overlap.json"
        ),
        "report": (
            REPORTS / "23_d1_embedding_overlap_report.txt"
        ),
    }

    candidates.to_csv(paths["scores"], index=False)
    neighbor_table.to_csv(
        paths["neighbors"], index=False
    )
    thresholds.to_csv(
        paths["thresholds"], index=False
    )

    metadata = {
        "script": "23_d1_embedding_overlap_audit",
        "input_sha256": {
            str(path): digest(path)
            for path in [RAW, FROZEN, POLICY]
        },
        "embedding_model": MODEL_NAME,
        "model_revision": "NOT_PINNED",
        "sentence_transformers_version": (
            sentence_transformers.__version__
        ),
        "torch_version": torch.__version__,
        "device": device,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "embedding_dimensions": int(
            query_embeddings.shape[1]
        ),
        "candidate_count": len(candidates),
        "reference_count": len(d2),
        "top_k": TOP_K,
        "thresholds": THRESHOLDS,
        "thresholds_are_diagnostic": True,
        "semantic_ground_truth_verified": False,
        "evaluation_approved": False,
        "fr_nfr_classifier_inference": False,
        "training_performed": False,
        "limitations": [
            "Pretrained embeddings are retrieval features.",
            "Embedding scores are not calibrated probabilities.",
            "Low scores do not prove semantic independence.",
            "High scores do not establish semantic equivalence.",
            "Model revision must be pinned for final reproduction.",
            "Only the top five neighbors are exported.",
            "No external evaluation has been approved.",
        ],
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report = [
        "SCRIPT 23: EMBEDDING SEMANTIC OVERLAP AUDIT",
        "=" * 72,
        "",
        "THRESHOLD DIAGNOSTICS",
        thresholds.to_string(index=False),
        "",
        "TOP 20 CANDIDATES BY MAXIMUM SIMILARITY",
        candidates.sort_values(
            "max_embedding_similarity",
            ascending=False,
        ).head(20).to_string(index=False),
        "",
        "LIMITATIONS",
        *metadata["limitations"],
    ]

    paths["report"].write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\nEMBEDDING SIMILARITY THRESHOLDS")
    print(thresholds.to_string(index=False))

    print("\nTOP 20 CANDIDATES")
    print(
        candidates.sort_values(
            "max_embedding_similarity",
            ascending=False
        ).head(20).to_string(index=False)
    )

    print("\nFILES GENERATED")
    for path in paths.values():
        print(path)

    print("\nRESEARCH STATUS")
    print("Embedding-based retrieval: COMPLETED")
    print("AI semantic assessment of new pairs: PENDING")
    print("Semantic independence: NOT VERIFIED")
    print("External evaluation: NOT APPROVED")
    print("Classifier training: NO")
    print("Classifier inference: NO")

    print("\nScript 23 completed.")


if __name__ == "__main__":
    main()
