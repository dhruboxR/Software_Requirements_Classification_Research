
#!/usr/bin/env python3
"""
CROSS-DATASET RESEARCH
SCRIPT 38: RESIDUAL D1-D2 EMBEDDING RETRIEVAL

Retrieve top-5 D2 semantic neighbors for each of the
60 D1 requirements sampled in Script 37.

Retrieval model:
sentence-transformers/all-MiniLM-L6-v2

Outputs:
- 300 candidate-neighbor pairs
- 60 primary review pairs
- Similarity summary
- Retrieval metadata and checksums

No semantic annotations, classifier predictions,
model training, or evaluation approval.
"""

from pathlib import Path
from datetime import datetime, timezone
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
BASE = ROOT / "cross_dataset_research"

TABLES = BASE / "outputs/tables"
REPORTS = BASE / "outputs/reports"
CONFIGS = BASE / "configs"

SAMPLE = TABLES / "37_d1_residual_review_sample.csv"
SAMPLING_CONFIG = (
    CONFIGS / "37_d1_sampling_protocol_v1.json"
)

RAW = (
    ROOT
    / "A Unified Multi-Source Dataset of Software Require"
    / "Software Requirement Dataset (SR vs NSR) - "
    "After the Preprocessing.csv"
)

FROZEN = (
    ROOT
    / "dataset_exploration/outputs/validated"
    / "54_d2_v11_frozen_split_manifest.csv"
)

OUT_NEIGHBORS = (
    TABLES / "38_d1_residual_top5_neighbors.csv"
)

OUT_PRIMARY = (
    TABLES / "38_d1_residual_primary_review_packet.csv"
)

OUT_SUMMARY = (
    TABLES / "38_d1_residual_similarity_summary.csv"
)

OUT_JSON = (
    REPORTS / "38_d1_residual_retrieval.json"
)

OUT_TXT = (
    REPORTS / "38_d1_residual_retrieval.txt"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SEED = 42
TOP_K = 5
BATCH_SIZE = 32

ID = "Requirement ID"
TEXT = "Requirement Text (Original Requirement)"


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
        path,
        dtype="string",
        keep_default_na=False,
        low_memory=False,
    )


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def normalize_text(value):
    value = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", value).strip()


def normal_bool(value):
    value = str(value).strip().lower()

    if value == "true":
        return True

    if value == "false":
        return False

    raise ValueError(f"Invalid boolean: {value}")


def main():
    print("=" * 72)
    print("CROSS-DATASET RESEARCH - SCRIPT 38")
    print("D1 RESIDUAL SEMANTIC NEIGHBOR RETRIEVAL")
    print("=" * 72)

    outputs = [
        OUT_NEIGHBORS,
        OUT_PRIMARY,
        OUT_SUMMARY,
        OUT_JSON,
        OUT_TXT,
    ]

    # Do not overwrite previously frozen retrieval.
    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    sampling = load_json(SAMPLING_CONFIG)

    if sampling.get("protocol") != "D1_RESIDUAL_REVIEW_V1":
        raise ValueError("Unexpected sampling protocol")

    if sampling.get("sample_size") != 60:
        raise ValueError("Unexpected sample size")

    if sampling.get("seed") != SEED:
        raise ValueError("Sampling seed changed")

    if sampling.get("external_test_approved") is not False:
        raise ValueError("Unexpected evaluation approval")

    if sampling.get("classifier_inference") is not False:
        raise ValueError("Classifier inference state changed")

    if sha256(SAMPLE) != sampling.get("sample_sha256"):
        raise ValueError("Frozen sample checksum mismatch")

    if sha256(RAW) != sampling.get(
        "original_dataset_sha256"
    ):
        raise ValueError("Original dataset changed")

    sample = load_csv(SAMPLE)
    raw = load_csv(RAW)
    frozen = load_csv(FROZEN)

    required_sample = {
        "requirement_id",
        "proposed_binary_label",
        "requirement_text",
        "semantic_review_status",
    }

    if required_sample - set(sample.columns):
        raise ValueError("Missing sample columns")

    if len(sample) != 60:
        raise ValueError("Expected 60 sampled candidates")

    if sample["requirement_id"].duplicated().any():
        raise ValueError("Duplicate sampled IDs")

    if not sample["semantic_review_status"].eq(
        "PENDING"
    ).all():
        raise ValueError(
            "Sample review status has changed"
        )

    if sample["proposed_binary_label"].value_counts().to_dict() != {
        "FR": 24,
        "NFR": 36,
    }:
        raise ValueError("Sample class counts changed")

    if not {ID, TEXT, "Datasets", "Class"}.issubset(
        raw.columns
    ):
        raise ValueError("Original dataset schema changed")

    if not {ID, TEXT, "split"}.issubset(
        frozen.columns
    ):
        raise ValueError("Frozen manifest schema changed")

    d1 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D1")
    ].copy()

    d2 = raw.loc[
        raw["Datasets"].str.strip().str.upper().eq("D2")
    ].copy()

    if len(d1) != 979 or len(d2) != 4993:
        raise ValueError("Original source sizes changed")

    if d1[ID].duplicated().any():
        raise ValueError("Duplicate D1 IDs")

    if d2[ID].duplicated().any():
        raise ValueError("Duplicate D2 IDs")

    d1_lookup = d1.set_index(ID)

    # Verify the sampled text against original D1.
    for _, candidate in sample.iterrows():
        cid = str(candidate["requirement_id"])

        if cid not in d1_lookup.index:
            raise ValueError(f"Unknown D1 ID: {cid}")

        original = str(d1_lookup.loc[cid, TEXT])

        if original != str(candidate["requirement_text"]):
            raise ValueError(
                f"Sample text differs from original: {cid}"
            )

    # Deterministic reference order for tie-breaking.
    sample = sample.sort_values(
        "requirement_id"
    ).reset_index(drop=True)

    d2 = d2.sort_values(ID).reset_index(drop=True)

    if (
        sample["requirement_text"].str.strip().eq("").any()
        or d2[TEXT].str.strip().eq("").any()
    ):
        raise ValueError("Blank requirement text found")

    # Frozen split membership requires both
    # requirement ID and normalized text.
    frozen_lookup = {}

    for _, row in frozen.iterrows():
        key = (
            str(row[ID]).strip(),
            normalize_text(row[TEXT]),
        )

        split = str(row["split"]).strip().lower()

        if split not in {
            "train", "validation", "test"
        }:
            raise ValueError(
                f"Unknown frozen split: {split}"
            )

        frozen_lookup.setdefault(key, set()).add(
            split
        )

    # ---------------------------------------------
    # 1. Reproducible embedding retrieval
    # ---------------------------------------------

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nEMBEDDING CONFIGURATION")
    print("Model:", MODEL_NAME)
    print("Device:", device)
    print("Seed:", SEED)
    print("Reference D2 requirements:", len(d2))
    print("Sampled D1 requirements:", len(sample))
    print("Neighbors per candidate:", TOP_K)

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    sample_texts = sample[
        "requirement_text"
    ].astype(str).tolist()

    d2_texts = d2[TEXT].astype(str).tolist()

    d1_embeddings = model.encode(
        sample_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    d2_embeddings = model.encode(
        d2_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    d1_embeddings = np.asarray(
        d1_embeddings, dtype=np.float32
    )

    d2_embeddings = np.asarray(
        d2_embeddings, dtype=np.float32
    )

    if (
        d1_embeddings.shape[0] != 60
        or d2_embeddings.shape[0] != 4993
    ):
        raise ValueError(
            "Embedding dimensions changed"
        )

    if not (
        np.isfinite(d1_embeddings).all()
        and np.isfinite(d2_embeddings).all()
    ):
        raise ValueError("Nonfinite embedding values")

    similarity = (
        d1_embeddings @ d2_embeddings.T
    )

    if similarity.shape != (60, 4993):
        raise ValueError("Similarity matrix mismatch")

    rows = []

    # ---------------------------------------------
    # 2. Retrieve top five D2 records
    # ---------------------------------------------

    for i, candidate in sample.iterrows():
        scores = similarity[i]

        # Highest similarity first, then stable
        # ascending reference ID order on ties.
        ranking = np.lexsort((
            np.arange(len(d2)),
            -scores,
        ))[:TOP_K]

        for rank, j in enumerate(ranking, start=1):
            reference = d2.iloc[int(j)]

            reference_id = str(reference[ID])
            reference_text = str(reference[TEXT])

            key = (
                reference_id,
                normalize_text(reference_text),
            )

            splits = frozen_lookup.get(key, set())

            rows.append({
                "candidate_id": str(
                    candidate["requirement_id"]
                ),
                "proposed_label": str(
                    candidate["proposed_binary_label"]
                ),
                "candidate_requirement": str(
                    candidate["requirement_text"]
                ),
                "retrieval_method": (
                    "MINILM_EMBEDDING_COSINE"
                ),
                "neighbor_rank": rank,
                "reference_id": reference_id,
                "reference_class": str(
                    reference["Class"]
                ),
                "reference_requirement": (
                    reference_text
                ),
                "reference_frozen_splits": (
                    "|".join(sorted(splits))
                ),
                "embedding_cosine_similarity": (
                    float(scores[int(j)])
                ),
                "ai_semantic_relationship": "",
                "ai_assessment_explanation": "",
                "assessment_status": "PENDING",
                "semantic_independence_verified": False,
                "external_test_approved": False,
            })

    neighbors = pd.DataFrame(rows)

    if len(neighbors) != 300:
        raise ValueError("Expected 300 neighbor pairs")

    if neighbors["candidate_id"].nunique() != 60:
        raise ValueError(
            "Not all candidates have neighbors"
        )

    if neighbors[
        ["candidate_id", "neighbor_rank"]
    ].duplicated().any():
        raise ValueError("Duplicate neighbor rank")

    for cid, group in neighbors.groupby("candidate_id"):
        if set(group["neighbor_rank"]) != {
            1, 2, 3, 4, 5
        }:
            raise ValueError(
                f"Incomplete neighbors for {cid}"
            )

    primary = neighbors.loc[
        neighbors["neighbor_rank"].eq(1)
    ].copy()

    if len(primary) != 60:
        raise ValueError(
            "Expected 60 primary review pairs"
        )

    # ---------------------------------------------
    # 3. Descriptive similarity summary
    # ---------------------------------------------

    first_scores = primary[
        "embedding_cosine_similarity"
    ]

    summary = pd.DataFrame([
        {
            "group": "ALL",
            "candidates": 60,
            "mean_top1_similarity": float(
                first_scores.mean()
            ),
            "median_top1_similarity": float(
                first_scores.median()
            ),
            "top1_ge_065": int(
                (first_scores >= 0.65).sum()
            ),
            "top1_ge_075": int(
                (first_scores >= 0.75).sum()
            ),
            "top1_ge_085": int(
                (first_scores >= 0.85).sum()
            ),
        }
    ])

    for label in ("FR", "NFR"):
        subset = primary.loc[
            primary["proposed_label"].eq(label),
            "embedding_cosine_similarity",
        ]

        summary.loc[len(summary)] = {
            "group": label,
            "candidates": len(subset),
            "mean_top1_similarity": float(
                subset.mean()
            ),
            "median_top1_similarity": float(
                subset.median()
            ),
            "top1_ge_065": int(
                (subset >= 0.65).sum()
            ),
            "top1_ge_075": int(
                (subset >= 0.75).sum()
            ),
            "top1_ge_085": int(
                (subset >= 0.85).sum()
            ),
        }

    # ---------------------------------------------
    # 4. Save outputs
    # ---------------------------------------------

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    neighbors.to_csv(
        OUT_NEIGHBORS, index=False
    )

    primary.to_csv(
        OUT_PRIMARY, index=False
    )

    summary.to_csv(
        OUT_SUMMARY, index=False
    )

    metadata = {
        "script": "38_d1_residual_embedding_retrieval",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "sampling_protocol": "D1_RESIDUAL_REVIEW_V1",
        "sampling_config_sha256": sha256(
            SAMPLING_CONFIG
        ),
        "sample_sha256": sha256(SAMPLE),
        "original_dataset_sha256": sha256(RAW),
        "frozen_d2_manifest_sha256": sha256(FROZEN),
        "retrieval_model": MODEL_NAME,
        "model_revision": "NOT_PINNED",
        "model_revision_verified": False,
        "device": device,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "top_k": TOP_K,
        "embedding_dimension": int(
            d1_embeddings.shape[1]
        ),
        "sentence_transformers_version": (
            sentence_transformers.__version__
        ),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "sample_embedding_sha256": hashlib.sha256(
            d1_embeddings.tobytes()
        ).hexdigest(),
        "reference_embedding_sha256": hashlib.sha256(
            d2_embeddings.tobytes()
        ).hexdigest(),
        "sampled_candidates": 60,
        "reference_d2_records": 4993,
        "retrieved_pairs": 300,
        "primary_review_pairs": 60,
        "neighbors_sha256": sha256(OUT_NEIGHBORS),
        "primary_packet_sha256": sha256(OUT_PRIMARY),
        "similarity_thresholds": (
            "DESCRIPTIVE_ONLY_NOT_EXCLUSION_RULES"
        ),
        "semantic_assessment_completed": False,
        "semantic_independence_verified": False,
        "external_test_approved": False,
        "classifier_inference": False,
        "classifier_training": False,
        "limitations": [
            "Model revision is not pinned.",
            "GPU and library differences may affect scores.",
            "Only top-five embedding neighbors are retrieved.",
            "Low similarity does not prove independence.",
            "No semantic annotation has been performed.",
            "No external classifier predictions were made.",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(
            metadata, indent=2, default=str
        ) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "SCRIPT 38: RESIDUAL EMBEDDING RETRIEVAL",
        "=" * 72,
        "",
        "RETRIEVAL SUMMARY",
        summary.to_string(index=False),
        "",
        "MODEL",
        MODEL_NAME,
        "Revision: NOT PINNED",
        f"Device: {device}",
        f"Embedding dimension: {d1_embeddings.shape[1]}",
        "",
        "WORKLOAD",
        "Sampled candidates: 60",
        "Reference D2 records: 4993",
        "Retrieved neighbor pairs: 300",
        "Primary review pairs: 60",
        "",
        "LIMITATIONS",
        *metadata["limitations"],
        "",
        "External evaluation: NOT APPROVED",
        "Classifier inference: NO",
    ]

    OUT_TXT.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\nRETRIEVAL RESULTS")
    print("D1 candidates:", len(sample))
    print("D2 references:", len(d2))
    print("Total neighbor pairs:", len(neighbors))
    print("Primary review pairs:", len(primary))
    print("Embedding dimension:", d1_embeddings.shape[1])

    print("\nSIMILARITY SUMMARY")
    print(summary.to_string(index=False))

    print("\nOUTPUTS")
    for path in outputs:
        print(path)

    print("\nRESEARCH STATUS")
    print("Top-five retrieval: COMPLETED")
    print("Semantic assessments: PENDING")
    print("Frozen screening baseline: UNCHANGED")
    print("External evaluation: NOT APPROVED")
    print("Classifier inference: NO")
    print("Model training: NO")

    print("\nScript 38 completed.")


if __name__ == "__main__":
    main()
