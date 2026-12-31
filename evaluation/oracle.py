"""검색을 생략하고 골든 셋에 등록된 원문만 생성기에 제공한다."""

from evaluation import metrics


def _chunks(question: dict, pages: metrics.Pages) -> list[dict]:
    locations = metrics.resolve_locations(question, pages)
    if not locations and question["expected_behavior"] != "abstain":
        raise ValueError("거절 문항 외에는 등록 근거가 필요합니다.")
    for fact in question["required_facts"]:
        if set(fact["evidence_ids"]) - locations.keys():
            raise ValueError(f"{fact['id']}의 근거가 누락됐습니다.")

    # 같은 조문이 반복되면 첫 위치만 남기고, 내용이 다른 인정 원문은 모두 쓴다.
    unique = {}
    for entry in question["evidence"]:
        source = entry["source"]
        for alternative in entry["alternatives"]:
            for span in alternative["spans"]:
                page = span["page"]
                start, end = metrics.locate_span(source, span, pages)
                text = pages[source, page][start:end]
                chunk = unique.setdefault((source, text), {
                    "source": source, "page": page, "start": start, "end": end,
                    "text": text, "evidence_ids": [],
                })
                if entry["id"] not in chunk["evidence_ids"]:
                    chunk["evidence_ids"].append(entry["id"])
    chunks = sorted(unique.values(), key=lambda c: (c["source"], c["page"], c["start"]))
    for rank, chunk in enumerate(chunks, 1):
        chunk.update(rank=rank, chunk_id=f"oracle_{question['id']}_{rank}")
    return chunks


def build_contexts(questions: dict, pages: metrics.Pages) -> dict[str, list[dict]]:
    contexts = {}
    for qid, question in questions.items():
        try:
            contexts[qid] = _chunks(question, pages)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{qid}의 Oracle 근거 오류. {exc}") from exc
    return contexts
