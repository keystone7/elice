"""실제 생성 입력에서 선택한 주장에 연결된 원문 범위만 제거한다."""

import json
from itertools import groupby
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from evaluation import metrics, runner
from evaluation.judges import faithfulness
from evaluation.schemas import Text


DEFAULT_PLAN = runner.GOLDEN_SET.with_name("ablation_plan.json")


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Text
    fact_id: Text
    claim: Text
    extra_text: list[Text] = Field(default_factory=list)


def load_plan(path: Path) -> list[Target]:
    targets = TypeAdapter(list[Target]).validate_python(json.loads(path.read_text(encoding="utf-8")))
    if len(targets) != 5 or len({t.id for t in targets}) != 5:
        raise ValueError("근거 제거 실험에는 서로 다른 5문항이 필요합니다.")
    return targets


def _extra_positions(quote: str, pages: metrics.Pages, sent: metrics.Positions) -> metrics.Positions:
    """다른 조항에 같은 근거가 있는 경우 사람이 지정한 원문도 모든 사본에서 제거한다."""
    found = set()
    for source, page in {(src, p) for src, p, _ in sent}:
        text = pages[source, page]
        start = text.find(quote)
        while start >= 0:
            pos = metrics._positions(source, page, start, start + len(quote))
            if pos <= sent:
                found.update(pos)
            start = text.find(quote, start + 1)
    if not found:
        raise ValueError("추가로 제거할 원문을 전달 청크에서 찾을 수 없습니다.")
    return found


def prepare(target: Target, question: dict, row: dict, pages: metrics.Pages) -> tuple[dict, dict]:
    data = faithfulness.build_input(row)
    if target.id != question["id"] or target.id != row["id"] or target.claim not in data["answer"]:
        raise ValueError(f"{target.id}의 문항 ID와 답변에서 인용한 주장을 확인하세요.")
    fact = next((f for f in question["required_facts"] if f["id"] == target.fact_id), None)
    if not fact or not fact["evidence_ids"]:
        raise ValueError(f"{target.id}의 근거가 연결된 필수 사실을 선택하세요.")
    chunks = metrics._chunks(row, pages)
    sent = metrics._union(list(chunks.values()))
    locations = metrics.resolve_locations(question, pages)
    remove = set()
    for eid in fact["evidence_ids"]:
        alternatives = locations[eid]
        if not any(pos <= sent for pos in alternatives):
            raise ValueError(f"{target.id}의 {eid} 원문이 생성 입력에 온전히 포함되지 않았습니다.")
        for pos in alternatives:
            remove.update(pos)
    for quote in target.extra_text:
        remove.update(_extra_positions(quote, pages, sent))
    aliases = metrics._aliases(list(chunks.values()), pages)
    remove = {aliases.get(pos, pos) for pos in remove} - {None}
    remove.update(pos for pos, first in aliases.items() if first in remove)

    # 원문 좌표를 공유하는 겹친 청크에서도 같은 범위를 제거한다. ID와 순서는 유지한다.
    retained, removed = [], []
    for rank, chunk in chunks.items():
        source = chunk["source"]
        pieces = []
        offset = 0
        for span in metrics._spans(chunk):
            page = span["page"]
            indices = range(span["start"], span["end"])
            for drop, group in groupby(indices, lambda i: (source, page, i) in remove):
                positions = list(group)
                start, end = positions[0], positions[-1] + 1
                fragment = pages[source, page][start:end]
                if drop:
                    cut = {"id": rank, "source": source, "page": page,
                           "start": start, "end": end, "text": fragment}
                    if "spans" in chunk:
                        cut["offset"] = offset + start - span["start"]
                    removed.append(cut)
                else:
                    pieces.append(fragment)
            offset += len(indices) + 1
        remaining = "\n".join(pieces)
        if remaining.strip():
            retained.append({"id": rank, "text": remaining})

    audit = {**target.model_dump(), "evidence_ids": fact["evidence_ids"], "removed": removed}
    return {**data, "chunks": retained}, audit
