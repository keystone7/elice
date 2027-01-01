"""서비스와 평가에서 공통으로 쓰는 RAG 기본값. 인증 정보는 환경 변수에서 읽는다."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
RAW_DIR = ROOT / "data" / "raw"
INDEX_ROOT = ROOT / "data" / "index"

CHUNK_STRATEGY = "hierarchical"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
INDEX_DIRS = {
    "hierarchical": INDEX_ROOT / "deduplicated_ws",
    "hierarchical_exact": INDEX_ROOT / "deduplicated",
    "hierarchical_raw": INDEX_ROOT / "hierarchical",
    "fixed": INDEX_ROOT,
}
INDEX_DIR = INDEX_DIRS[CHUNK_STRATEGY]

RETRIEVER = "hybrid"
TOP_K = 5
LINK_REFERENCES = True
MAX_REFERENCES = 3
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60

EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_EFFORT = "medium"
MAX_COMPLETION_TOKENS = 8192
