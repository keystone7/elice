from pathlib import Path
from typing import Any


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_size는 양수이고 chunk_overlap은 0 이상 chunk_size 미만이어야 합니다.")

    chunks = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page["text"]
        source = Path(page["source"]).stem

        for index, start in enumerate(range(0, len(text), step)):
            end = min(start + chunk_size, len(text))
            chunks.append({
                **page,
                "chunk_id": f"{source}_p{page['page']}_c{index}",
                "start": start,
                "end": end,
                "text": text[start:end],
            })
            if end >= len(text):
                break

    return chunks
