"""전처리된 페이지의 문자 위치로 근거 품질과 Recall@5를 계산한다."""

import re
from pathlib import Path
from time import perf_counter_ns

from app.ingest import RAW_DIR
from app.loader import load_pdf
from app.preprocessor import preprocess_pages
from evaluation.judges import faithfulness


TOP_K = 5
PRECISION_FACTOR = 2
Pages = dict[tuple[str, int], str]
Positions = set[tuple[str, int, int]]


def load_pages(raw_dir: Path = RAW_DIR) -> Pages:
    return {
        (path.name, page["page"]): page["text"]
        for path in raw_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"
        for page in preprocess_pages(load_pdf(path))
    }


def _positions(source: str, page: int, start: int, end: int) -> Positions:
    # 한 문항의 청크와 근거만 펼친다. 합집합은 겹친 글자를 한 번만 센다.
    return {(source, page, i) for i in range(start, end)}


def locate_span(source: str, span: dict, pages: Pages) -> tuple[int, int]:
    """지표 계산과 검수 화면에서 동일한 원문 범위를 사용한다."""
    page, text = span["page"], span["text"]
    if not text or (source, page) not in pages:
        raise ValueError(f"근거 원문 또는 페이지를 확인하세요. {source} p.{page}")
    # 겹쳐서 등장하는 문구도 시작 위치 순으로 센다.
    starts = [m.start() for m in re.finditer(f"(?={re.escape(text)})", pages[source, page])]
    occurrence = span.get("occurrence", 1)
    if (type(occurrence) is not int or not 1 <= occurrence <= len(starts)
            or ("occurrence" not in span and len(starts) != 1)):
        raise ValueError(f"근거 원문과 occurrence를 확인하세요. {source} p.{page}")
    start = starts[occurrence - 1]
    return start, start + len(text)


def _location(source: str, spans: list[dict], pages: Pages) -> Positions:
    location = set()
    for span in spans:
        start, end = locate_span(source, span, pages)
        location.update(_positions(source, span["page"], start, end))
    if not location:
        raise ValueError("근거 위치에 spans가 필요합니다.")
    return location


def _spans(chunk: dict) -> list[dict]:
    # 기존 인덱스와 Oracle 청크는 단일 페이지의 연속 구간이다.
    return chunk.get("spans", [chunk])


def _matches_original(chunk: dict, pages: Pages) -> bool:
    fragments = []
    spans = _spans(chunk)
    if not spans or chunk["page"] not in {span["page"] for span in spans}:
        return False
    for span in spans:
        start, end = span["start"], span["end"]
        original = pages.get((chunk["source"], span["page"]))
        if (type(start) is not int or type(end) is not int or original is None
                or not 0 <= start < end <= len(original)):
            return False
        fragments.append(original[start:end])
    return "\n".join(fragments) == chunk["text"]


def _chunks(row: dict, pages: Pages) -> dict[int, dict]:
    chunks = row.get("chunks")
    if chunks is None and row["status"] == "timeout":
        return {}
    if not isinstance(chunks, list):
        raise ValueError("검색 결과 기록이 없습니다.")
    ranked = {}
    for chunk in chunks:
        rank = chunk["rank"]
        if (type(rank) is not int or rank < 1 or rank in ranked
                or not _matches_original(chunk, pages)):
            raise ValueError(f"청크 순위와 원문 범위를 확인하세요. {chunk['chunk_id']}")
        ranked[rank] = chunk
    if row["status"] == "timeout" or (not ranked and not row.get("messages")):
        return ranked

    # 검색 후보 중 실제 생성 입력에 포함된 것만 사용한다.
    sent = faithfulness.build_input(row)["chunks"]
    for doc in sent:
        if doc["id"] not in ranked or ranked[doc["id"]]["text"] != doc["text"]:
            raise ValueError("생성 입력과 검색 기록이 일치하지 않습니다.")
    return {doc["id"]: ranked[doc["id"]] for doc in sent}


def _union(chunks: list[dict]) -> Positions:
    positions = set()
    for chunk in chunks:
        for span in _spans(chunk):
            positions.update(_positions(chunk["source"], span["page"], span["start"], span["end"]))
    return positions


def _citations(response: dict, chunks: dict[int, dict]) -> Positions:
    cited = []
    for citation in response["citations"]:
        chunk = chunks.get(citation["id"])
        if chunk is None or any(citation[k] != chunk[k] for k in ("chunk_id", "source", "page")):
            raise ValueError("최종 인용과 생성에 사용된 청크가 일치하지 않습니다.")
        if "spans" in chunk and citation.get("pages") != sorted({s["page"] for s in chunk["spans"]}):
            raise ValueError("인용 페이지 목록이 청크 원문과 일치하지 않습니다.")
        cited.append(chunk)
    return _union(cited)


def _quality(locations: dict[str, list[Positions]], cited: Positions) -> dict:
    gold = set()
    covered = []
    for eid, alternatives in locations.items():
        # max는 비율이 같을 때 먼저 등록한 위치를 선택한다.
        best = max(alternatives, key=lambda pos: len(pos & cited) / len(pos))
        gold.update(best)
        if best <= cited:
            covered.append(eid)
    matched = len(gold & cited)
    precision = min(1, PRECISION_FACTOR * matched / len(cited)) if cited else 0
    recall = len(covered) / len(locations)
    return {
        "status": "completed", "score": 100 * precision * recall,
        "precision": precision, "recall": recall, "covered_ids": covered,
        "cited_chars": len(cited), "matched_chars": matched,
    }


def resolve_locations(question: dict, pages: Pages) -> dict[str, list[Positions]]:
    """골든 셋의 모든 인정 위치를 전처리한 PDF 원문과 대조한다."""
    locations = {}
    for entry in question["evidence"]:
        eid = entry["id"]
        if eid in locations or not entry["alternatives"]:
            raise ValueError(f"근거 ID 또는 인정 위치를 확인하세요. {eid}")
        locations[eid] = [
            _location(entry["source"], alt["spans"], pages) for alt in entry["alternatives"]
        ]
    return locations


def calculate(question: dict, row: dict, verdict: str | None, pages: Pages) -> dict:
    """한 문항의 두 지표를 독립적으로 계산한다. 제외 및 미확정 점수는 null이다."""
    start = perf_counter_ns()
    if row["status"] not in {"completed", "timeout"}:
        raise ValueError("응답 수집이 끝나지 않았습니다.")
    locations = resolve_locations(question, pages)
    if not locations:
        quality = recall = {"status": "skipped", "reason": "no_evidence", "score": None}
    else:
        chunks = _chunks(row, pages)
        retrieved = _union([chunks[i] for i in sorted(chunks)[:TOP_K]])
        found = [
            eid for eid, alternatives in locations.items()
            if any(pos <= retrieved for pos in alternatives)
        ]
        recall = {
            "status": "completed", "score": 100 * len(found) / len(locations),
            "covered_ids": found,
        }
        if row["status"] == "timeout" or verdict in {"critical_error", "non_critical_error"}:
            quality = {"status": "skipped", "reason": "incorrect_answer", "score": None}
        elif verdict is None:
            quality = {"status": "pending", "reason": "awaiting_verdict", "score": None}
        elif verdict == "correct":
            quality = _quality(locations, _citations(row["response"], chunks))
        else:
            raise ValueError("알 수 없는 정오 판정입니다.")
    return {
        "status": "pending" if quality["status"] == "pending" else recall["status"],
        "required_ids": list(locations),
        "evidence_quality": quality, "recall_at_5": recall,
        "elapsed_ms": (perf_counter_ns() - start) / 1_000_000,
    }
