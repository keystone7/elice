"""원문 위치로 최초 검색, 최종 문맥, 인용에서 확보한 근거를 각각 측정한다."""

import re
from pathlib import Path
from time import perf_counter_ns

from app.chunker import citation_pages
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
    for location in (chunk, *chunk.get("alternative_locations", [])):
        fragments = []
        spans = _spans(location)
        if not spans or location["page"] not in {span["page"] for span in spans}:
            return False
        for span in spans:
            start, end = span["start"], span["end"]
            original = pages.get((chunk["source"], span["page"]))
            if (type(start) is not int or type(end) is not int or original is None
                    or not 0 <= start < end <= len(original)):
                return False
            fragments.append(original[start:end])
        original_text = "\n".join(fragments)
        if location is not chunk and location.get("whitespace_variant"):
            if original_text.split() != chunk["text"].split():
                return False
        elif original_text != chunk["text"]:
            return False
    return True


def _ranked(chunks: list[dict], pages: Pages) -> dict[int, dict]:
    if not isinstance(chunks, list):
        raise ValueError("검색 결과 기록이 없습니다.")
    ranked = {}
    for chunk in chunks:
        rank = chunk["rank"]
        if (type(rank) is not int or rank < 1 or rank in ranked
                or not _matches_original(chunk, pages)):
            raise ValueError(f"청크 순위와 원문 범위를 확인하세요. {chunk['chunk_id']}")
        ranked[rank] = chunk
    return ranked


def _chunks(row: dict, pages: Pages) -> dict[int, dict]:
    if row.get("chunks") is None and row["status"] == "timeout":
        return {}
    ranked = _ranked(row.get("chunks"), pages)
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
        for location in (chunk, *chunk.get("alternative_locations", [])):
            for span in _spans(location):
                positions.update(_positions(chunk["source"], span["page"], span["start"], span["end"]))
    return positions


def _aligned_offsets(text: str, variant: str) -> list[int | None]:
    """공백 길이가 다른 사본의 각 문자를 대표 본문의 위치에 대응시킨다."""
    offsets = [None] * len(variant)
    # 단어와 그 앞 공백을 따로 맞춘다. 대표 본문에 없는 여분의 공백은 세지 않는다.
    left = right = 0
    for first, other in zip(re.finditer(r"\S+", text), re.finditer(r"\S+", variant), strict=True):
        gap = min(first.start() - left, other.start() - right)
        offsets[right:right + gap] = range(left, left + gap)
        offsets[other.start():other.end()] = range(first.start(), first.end())
        left, right = first.end(), other.end()
    gap = min(len(text) - left, len(variant) - right)
    offsets[right:right + gap] = range(left, left + gap)
    return offsets


def _aliases(chunks: list[dict], pages: Pages) -> dict:
    """같은 본문의 같은 글자에 대응하는 원문 좌표를 하나로 묶는다."""
    aliases = {}
    for chunk in chunks:
        if not chunk.get("alternative_locations"):
            continue
        # 같은 문장도 수록 위치마다 페이지 경계가 다르므로 본문 내 오프셋으로 대응한다.
        by_offset = {}
        for location in (chunk, *chunk["alternative_locations"]):
            aligned = None
            if location.get("whitespace_variant"):
                variant = "\n".join(
                    pages[chunk["source"], s["page"]][s["start"]:s["end"]]
                    for s in location["spans"]
                )
                aligned = _aligned_offsets(chunk["text"], variant)
            offset = 0
            for span in location["spans"]:
                for i in range(span["start"], span["end"]):
                    pos = (chunk["source"], span["page"], i)
                    key = aligned[offset] if aligned is not None else offset
                    first = by_offset.setdefault(key, pos) if key is not None else None
                    if first != pos:
                        aliases[pos] = first
                    offset += 1
                offset += 1  # 청크를 구성할 때 원문 구간 사이에 삽입한 개행
    return aliases


def _citations(response: dict, chunks: dict[int, dict]) -> list[dict]:
    cited = []
    for citation in response["citations"]:
        chunk = chunks.get(citation["id"])
        if chunk is None or any(citation[k] != chunk[k] for k in ("chunk_id", "source", "page")):
            raise ValueError("최종 인용과 생성에 사용된 청크가 일치하지 않습니다.")
        if "spans" in chunk and citation.get("pages") != citation_pages(chunk):
            raise ValueError("인용 페이지 목록이 청크 원문과 일치하지 않습니다.")
        cited.append(chunk)
    return cited


def _quality(locations: dict[str, list[Positions]], chunks: list[dict], pages: Pages,
             required_ids: set[str]) -> dict:
    cited = _union(chunks)
    aliases = _aliases(chunks, pages)
    gold = set()
    covered = []
    for eid, alternatives in locations.items():
        # max는 비율이 같을 때 먼저 등록한 위치를 선택한다.
        best = max(alternatives, key=lambda pos: len(pos & cited) / len(pos))
        gold.update(best)
        # 보조 근거를 인용하면 관련 문자로 인정하되 빠져도 충족률은 낮추지 않는다.
        if eid in required_ids and best <= cited:
            covered.append(eid)
    # 어느 수록 위치의 근거든 인정하지만 실제로 한 번 제시한 글자는 한 번만 센다.
    matched = len({aliases.get(pos, pos) for pos in gold & cited} - {None})
    cited_chars = len({aliases.get(pos, pos) for pos in cited} - {None})
    precision = min(1, PRECISION_FACTOR * matched / cited_chars) if cited_chars else 0
    recall = len(covered) / len(required_ids)
    return {
        "status": "completed", "score": 100 * precision * recall,
        "precision": precision, "recall": recall, "covered_ids": covered,
        "cited_chars": cited_chars, "matched_chars": matched,
    }


def resolve_locations(question: dict, pages: Pages) -> dict[str, list[Positions]]:
    """골든 셋의 모든 인정 위치를 전처리한 PDF 원문과 대조한다."""
    locations = {}
    for entry in question["evidence"]:
        eid = entry["id"]
        if not isinstance(entry.get("required_for_recall", True), bool):
            raise ValueError(f"required_for_recall은 불리언이어야 합니다. {eid}")
        if eid in locations or not entry["alternatives"]:
            raise ValueError(f"근거 ID 또는 인정 위치를 확인하세요. {eid}")
        locations[eid] = [
            _location(entry["source"], alt["spans"], pages) for alt in entry["alternatives"]
        ]
    if locations and not any(e.get("required_for_recall", True) for e in question["evidence"]):
        raise ValueError("근거가 있는 문항은 필수 근거가 하나 이상 필요합니다.")
    return locations


def _recall(chunks: list[dict], locations: dict) -> dict:
    retrieved = _union(chunks)
    found = [
        eid for eid, alternatives in locations.items()
        if any(pos <= retrieved for pos in alternatives)
    ]
    return {"status": "completed", "score": 100 * len(found) / len(locations), "covered_ids": found}


def calculate(question: dict, row: dict, verdict: str | None, pages: Pages) -> dict:
    """제외 및 미확정 점수는 null이다."""
    start = perf_counter_ns()
    if row["status"] not in {"completed", "timeout"}:
        raise ValueError("응답 수집이 끝나지 않았습니다.")
    locations = resolve_locations(question, pages)
    required = {e["id"]: locations[e["id"]] for e in question["evidence"]
                if e.get("required_for_recall", True)}
    if not locations:
        quality = recall = context = {"status": "skipped", "reason": "no_evidence", "score": None}
    else:
        chunks = _chunks(row, pages)
        initial = row.get("initial_chunks", row.get("vector_chunks"))
        ranked = _ranked(initial, pages) if initial is not None else chunks
        recall = _recall([ranked[i] for i in sorted(ranked)[:TOP_K]], required)
        # 실제 전달된 문맥만 사용한다. 빈 자리를 검색 6~8위로 채우지 않는다.
        context = _recall(list(chunks.values()), required)
        if row["status"] == "timeout" or verdict in {"critical_error", "non_critical_error"}:
            quality = {"status": "skipped", "reason": "incorrect_answer", "score": None}
        elif verdict is None:
            quality = {"status": "pending", "reason": "awaiting_verdict", "score": None}
        elif verdict == "correct":
            quality = _quality(locations, _citations(row["response"], chunks), pages, set(required))
        else:
            raise ValueError("알 수 없는 정오 판정입니다.")
    return {
        "status": "pending" if quality["status"] == "pending" else recall["status"],
        "required_ids": list(required),
        "evidence_quality": quality, "recall_at_5": recall, "context_recall": context,
        "elapsed_ms": (perf_counter_ns() - start) / 1_000_000,
    }
