import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from app.config import EMBEDDING_MODEL, ENV_PATH
from app.tracing import ApiRecorder, Trace


def embed_documents(
    texts: list[str], *, trace: Trace | None = None, stage: str = "document_embedding"
) -> list[list[float]]:
    if not texts:
        return []
    if any(not text.strip() for text in texts):
        raise ValueError("빈 텍스트는 임베딩할 수 없습니다.")

    load_dotenv(ENV_PATH)
    api_key = os.getenv("API_KEY", "").strip()
    base_url = os.getenv("EMBEDDING_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL)

    if api_key.lower() in {"", "none", "null", "api_key", "{api_key}"}:
        raise ValueError(".env의 API_KEY에 엘리스 Serverless API 키를 설정하세요.")
    if not base_url:
        raise ValueError(".env에 EMBEDDING_BASE_URL을 설정하세요.")

    vectors = []
    batch_size = 100
    recorder = ApiRecorder(trace, stage)
    with OpenAI(api_key=api_key, base_url=base_url, **recorder.client_options()) as client:
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            response = recorder.call(
                client.embeddings.create,
                model=model,
                input=batch,
                encoding_format="float",
            )
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError("임베딩 응답 인덱스가 요청한 텍스트와 일치하지 않습니다.")
            vectors.extend(item.embedding for item in items)

    return vectors


def embed_query(query: str, *, trace: Trace | None = None) -> list[float]:
    return embed_documents([query], trace=trace, stage="query_embedding")[0]


def embed_chunks(
    chunks: list[dict[str, Any]], *, trace: Trace | None = None
) -> list[dict[str, Any]]:
    vectors = embed_documents([chunk["text"] for chunk in chunks], trace=trace)
    return [
        {**chunk, "embedding": vector}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
