import json
from pathlib import Path
from typing import Any

import numpy as np


INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"
Index = tuple[np.ndarray, list[dict[str, Any]]]


def _validate_index(vectors: np.ndarray, metadata: list[dict[str, Any]]) -> None:
    if vectors.ndim != 2 or vectors.size == 0:
        raise ValueError("비어 있지 않은 2차원 임베딩 배열이 필요합니다.")
    if len(vectors) != len(metadata):
        raise ValueError("벡터와 메타데이터의 개수가 다릅니다.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("임베딩에 유한하지 않은 값이나 영벡터가 있습니다.")


def save_index(chunks: list[dict[str, Any]], index_dir: str | Path = INDEX_DIR) -> None:
    vectors = np.array([chunk["embedding"] for chunk in chunks], dtype=np.float32)
    metadata = [
        {key: value for key, value in chunk.items() if key != "embedding"}
        for chunk in chunks
    ]
    _validate_index(vectors, metadata)
    metadata_json = json.dumps(metadata, ensure_ascii=False, indent=2)

    directory = Path(index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "embeddings.npy", vectors, allow_pickle=False)
    (directory / "metadata.json").write_text(metadata_json, encoding="utf-8")


def load_index(index_dir: str | Path = INDEX_DIR) -> Index:
    directory = Path(index_dir)
    vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    _validate_index(vectors, metadata)
    return vectors, metadata


def search(
    query_vector: list[float], top_k: int = 5, *, index: Index | None = None
) -> list[dict[str, Any]]:
    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")
    vectors, metadata = load_index() if index is None else index
    query = np.asarray(query_vector, dtype=np.float32)
    if query.shape != (vectors.shape[1],):
        raise ValueError("질문 벡터와 문서 벡터의 차원이 다릅니다.")
    query_norm = np.linalg.norm(query)
    if not np.isfinite(query_norm) or query_norm == 0:
        raise ValueError("질문 벡터의 길이는 유한한 양수여야 합니다.")

    scores = (vectors @ (query / query_norm)) / np.linalg.norm(vectors, axis=1)
    indices = np.argsort(-scores, kind="stable")[:top_k]
    return [{**metadata[i], "score": float(scores[i])} for i in indices]
