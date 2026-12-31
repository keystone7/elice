import re
from collections import defaultdict
from pathlib import Path
from typing import Any


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
STRATEGIES = ("hierarchical", "hierarchical_exact", "hierarchical_raw", "fixed")

# 본문의 "제12조제1항에 따라" 같은 참조는 새 조의 시작으로 보지 않는다.
ARTICLE = re.compile(r"^(제\d+조(?:의\d+)?)\s*\(([^)\n]+)\)", re.M)
DIVIDER = re.compile(r"^(?:제\d+[장절][ \t]+.*|부칙(?:[ \t]*<.*>)?)[ \t]*$", re.M)
PARAGRAPH = re.compile(r"^[①-⑳㉑-㉟㊱-㊿]", re.M)
ITEM = re.compile(r"^\d+(?:의\d+)?\.(?=\s|$)", re.M)
HEADER = re.compile(r"^법제처 \d+ 국가법령정보센터\n([^\n]+)(?:\n|$)")
Page = dict[str, Any]
Range = tuple[int, int]


def chunk_pages(
    pages: list[Page],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    *, strategy: str = STRATEGIES[0],
) -> list[Page]:
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_size는 양수이고 chunk_overlap은 0 이상 chunk_size 미만이어야 합니다.")
    if strategy not in STRATEGIES:
        raise ValueError(f"지원하지 않는 청킹 방식입니다. {strategy}")
    if strategy == "fixed":
        return _fixed(pages, chunk_size, chunk_overlap)

    documents = defaultdict(list)
    for page in pages:
        documents[page["source"]].append(page)
    chunks = []
    for document in documents.values():
        document.sort(key=lambda p: p["page"])
        if any(ARTICLE.search(p["text"]) for p in document):
            chunks.extend(_legal_chunks(document, chunk_size, chunk_overlap))
        else:
            chunks.extend(_fixed(document, chunk_size, chunk_overlap))
    if strategy == "hierarchical_raw":
        return chunks
    return _deduplicate(chunks, exact=strategy == "hierarchical_exact")


def _deduplicate(chunks: list[Page], *, exact: bool = False) -> list[Page]:
    """같은 PDF 안에서 비교할 때만 공백을 정리하고 첫 본문과 원문 좌표를 유지한다."""
    unique = {}
    for chunk in chunks:
        # 앞뒤 공백과 줄바꿈 차이는 무시하되 단어 경계를 없애지 않는다.
        text = chunk["text"]
        key = (chunk["source"], text if exact else " ".join(text.split()))
        if key not in unique:
            unique[key] = chunk
            continue
        first = unique[key]
        # 조문 없는 문서의 고정 길이 조각도 중복이면 같은 위치 형식으로 보관한다.
        for item in (first, chunk):
            if "spans" not in item:
                item["spans"] = [{k: item[k] for k in ("page", "start", "end")}]
        location = {"page": chunk["page"], "spans": chunk["spans"]}
        if text != first["text"]:
            location["whitespace_variant"] = True
        first.setdefault("alternative_locations", []).append(location)
    return list(unique.values())


def citation_pages(chunk: Page) -> list[int]:
    """상위 조문과 동일 본문의 다른 수록 위치를 포함한 인용 페이지."""
    return sorted({
        span["page"]
        for location in (chunk, *chunk.get("alternative_locations", []))
        for span in location["spans"]
    })


def _fixed(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[Page]:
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


class _Document:
    """반복 머리말을 뺀 본문과 전처리된 페이지의 원문 좌표를 연결한다."""

    def __init__(self, pages: list[Page]):
        self.source = pages[0]["source"]
        self.pages = {p["page"]: p["text"] for p in pages}
        self.headers = {}
        self.offsets = []
        bodies = []
        cursor = 0
        for number, text in self.pages.items():
            header = HEADER.match(text)
            offset = 0
            if header:
                offset = header.end()
                self.headers[number] = header.span(1)
            body = text[offset:]
            self.offsets.append((number, cursor, cursor + len(body), offset))
            bodies.append(body)
            cursor += len(body) + 1
        self.text = "\n".join(bodies)

    def spans(self, start: int, end: int) -> list[dict]:
        return [
            {"page": page, "start": offset + max(start - left, 0),
             "end": offset + min(end, right) - left}
            for page, left, right, offset in self.offsets
            if max(start, left) < min(end, right)
        ]

    def chunk(self, index: int, body: Range, parents: list[Range], meta: dict) -> dict:
        page = self.spans(*body)[0]["page"]
        # 연속 구간은 하나로 합쳐 제목과 ① 사이의 공백 등도 원문 그대로 보존한다.
        ranges = []
        for start, end in [*parents, body]:
            if start == end:
                continue
            if ranges and ranges[-1][1] == start:
                start = ranges.pop()[0]
            elif ranges:
                left, right = ranges[-1]
                ranges[-1] = left, left + len(self.text[left:right].rstrip())
            ranges.append((start, end))
        spans = [s for interval in ranges for s in self.spans(*interval)]
        if page in self.headers and "article" in meta:
            start, end = self.headers[page]
            spans.insert(0, {"page": page, "start": start, "end": end})
            meta = {**meta, "document": self.pages[page][start:end]}
        return {
            **meta, "source": self.source, "page": page, "spans": spans,
            "chunk_id": f"{Path(self.source).stem}_h{index}",
            "text": "\n".join(self.pages[s["page"]][s["start"]:s["end"]] for s in spans),
        }


def _legal_chunks(pages: list[Page], size: int, overlap: int) -> list[Page]:
    doc = _Document(pages)
    text = doc.text
    chunks = []

    def emit(start, end, parents, meta):
        if not text[start:end].strip():
            return
        if end - start <= size:
            chunks.append(doc.chunk(len(chunks), (start, end), parents, meta))
            return
        # 더 분해할 법령 단위가 없는 본문에만 고정 길이와 중첩을 적용한다.
        for left in range(start, end, size - overlap):
            right = min(end, left + size)
            if text[left:right].strip():
                chunks.append(doc.chunk(len(chunks), (left, right), parents, {**meta, "level": "fixed"}))
            if right == end:
                break

    def split(start, end, parents, meta, levels):
        # 항·호 사이의 원래 개행도 근거 범위에 포함될 수 있으므로 유지한다.
        if not levels or (meta["level"] != "article" and end - start <= size):
            emit(start, end, parents, meta)
            return
        level, pattern = levels[0]
        markers = list(pattern.finditer(text[start:end]))
        if not markers:
            split(start, end, parents, meta, levels[1:])
            return
        # "다음 각 호" 앞의 조건문은 모든 호에 반복한다.
        intro = (start, start + markers[0].start())
        if intro[1] - start > size:
            emit(*intro, parents, meta)
        elif intro[1] > start:
            parents = [*parents, intro]
        for i, match in enumerate(markers):
            stop = start + markers[i + 1].start() if i + 1 < len(markers) else end
            child = {**meta, "level": level, level: match.group()}
            split(start + match.start(), stop, parents, child, levels[1:])

    articles = list(ARTICLE.finditer(text))
    boundaries = list(DIVIDER.finditer(text))
    emit(0, articles[0].start(), [], {"level": "preface"})
    for i, article in enumerate(articles):
        start = article.start()
        end = articles[i + 1].start() if i + 1 < len(articles) else len(text)
        end = next((m.start() for m in boundaries if start < m.start() < end), end)
        meta = {"level": "article", "article": article[1], "article_title": article[2]}
        parents = []
        supplements = [m for m in boundaries if m.start() < start and m.group().startswith("부칙")]
        if supplements:
            title = supplements[-1]
            meta["supplement"] = title.group()
            stop = start if not text[title.end():start].strip() else title.end()
            parents.append((title.start(), stop))
        end = start + len(text[start:end].rstrip())
        if end - start <= size:
            emit(start, end, parents, meta)
            continue
        # 조 제목 바로 뒤의 ①은 행 중간에도 등장한다.
        first = article.end()
        while first < end and text[first].isspace():
            first += 1
        parents.append((start, first))
        split(first, end, parents, meta, [("paragraph", PARAGRAPH), ("item", ITEM)])
    return chunks
