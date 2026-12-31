"""골든 셋의 문항별 조건을 조합해 정답 여부와 오답 위험도를 판정한다."""

import re
from pathlib import Path

from evaluation.client import JudgeCall, call_judge
from evaluation.judges.faithfulness import build_input as generation_input
from evaluation.schemas import CorrectnessResult, PartSpec


PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "correctness.txt"
COMMON_CHECKS = ("completeness", "factual_accuracy")

# 독립된 결론이 있지만 subquestions가 없는 문항. 골든 셋의 사실 ID를 그대로 쓴다.
_SPLITS = {
    "Q27": [
        ("회의록 대체 가능 여부", ["F1", "F2", "F3"]),
        ("식비 계상 가능 여부", ["F4", "F5"]),
    ],
    "Q29": [
        ("대학의 이번 구매와 추가 구매", ["F1", "F3", "F4", "F5"]),
        ("회사의 이번 구매와 추가 구매", ["F2", "F6"]),
    ],
}
# 각 결론에 적용할 reasoning_steps의 번호(1부터 시작). Q29의 기관 구분은 공통이다.
_REASONING_STEPS = {
    "Q27": [[1], [2, 3]],
    "Q29": [[1, 2, 3], [1, 4]],
    "Q30": [[1], [2]],
}


def subquestions(question: dict) -> list[dict]:
    """세부 질문마다 검사할 사실과 조건을 요청 전에 확정한다."""
    qid = question["id"]
    criteria = question["criteria"]
    fact_ids = [fact["id"] for fact in question["required_facts"]]
    parts = criteria.get("subquestions")
    if not parts and qid in _SPLITS:
        parts = [
            {"question": label, "fact_ids": ids, "expected_behavior": "answer"}
            for label, ids in _SPLITS[qid]
        ]
    if not parts:
        parts = [{"expected_behavior": question["expected_behavior"], "fact_ids": fact_ids}]

    result = []
    for number, part in enumerate(parts, 1):
        behavior = part["expected_behavior"]
        item = {**part, "id": number, "fact_ids": part.get("fact_ids", [])}
        checks = list(COMMON_CHECKS)
        if behavior not in {"answer", "abstain", "clarify"}:
            raise ValueError(f"{qid}의 세부 질문별 기대 행동을 확인하세요.")
        # 현재 잘못된 전제는 단일 질문 또는 Q30의 첫 번째 질문에 해당한다.
        if number == 1 and "premise_correction" in criteria:
            checks.append("premise_correction")
        if behavior == "abstain":
            checks.append("refusal")
        if behavior == "clarify":
            checks.append("clarification")
        if behavior == "answer" and question["question_type"] == "procedure":
            checks.append("procedure_order")
        if behavior == "answer" and question["question_type"] == "comparison":
            checks.append("comparison")
        if question["question_type"] == "reasoning" and behavior != "abstain":
            steps = criteria["reasoning_steps"]
            if len(criteria["conclusion"]) != len(parts):
                raise ValueError(f"{qid}의 세부 질문 수와 결론 수가 다릅니다.")
            if len(parts) > 1:
                indices = _REASONING_STEPS.get(qid)
                if not indices or len(indices) != len(parts):
                    raise ValueError(f"{qid}의 추론 과정 연결이 필요합니다.")
                if {i for group in indices for i in group} != set(range(1, len(steps) + 1)):
                    raise ValueError(f"{qid}의 추론 과정 번호를 확인하세요.")
                steps = [steps[i - 1] for i in indices[number - 1]]
            item["reasoning_steps"] = steps
            item["conclusion"] = criteria["conclusion"][number - 1]
            checks.extend(["reasoning", "conclusion"])
        item["checks"] = checks
        result.append(item)

    assigned = [key for item in result for key in item["fact_ids"]]
    if sorted(assigned) != sorted(fact_ids) or len(set(fact_ids)) != len(fact_ids):
        raise ValueError(f"{qid}의 필수 사실이 누락되거나 중복됐습니다.")
    return result


def _evidence(question: dict) -> list[dict]:
    """같은 근거가 여러 위치에 반복되면 원문이 다른 대안만 추가한다."""
    evidence = []
    for entry in question["evidence"]:
        alternatives = []
        for location in entry["alternatives"]:
            texts = [span["text"] for span in location["spans"]]
            if not texts or any(not text.strip() for text in texts):
                raise ValueError("정답 근거 원문이 비어 있습니다.")
            if texts not in alternatives:
                alternatives.append(texts)
        if not alternatives:
            raise ValueError("정답 근거 위치가 없습니다.")
        evidence.append({
            "id": entry["id"], "source": entry["source"],
            "article": entry["article"], "alternatives": alternatives,
        })
    known = {entry["id"] for entry in evidence}
    for fact in question["required_facts"]:
        if not fact["evidence_ids"] or not set(fact["evidence_ids"]) <= known:
            raise ValueError("필수 사실이 가리키는 근거를 확인하세요.")
    return evidence


def build_input(row: dict, question: dict) -> dict:
    """생성 입력과 골든 셋을 연결한다. 이전 채점 결과와 난이도는 제공하지 않는다."""
    data = generation_input(row)
    if row["id"] != question["id"] or data["question"] != question["question"]:
        raise ValueError("저장된 문항과 골든 셋이 일치하지 않습니다.")
    criteria = dict(question["criteria"])
    # 각 결론과 그 근거를 해당 세부 질문에만 연결해 중복 전송을 피한다.
    criteria["subquestions"] = subquestions(question)
    criteria.pop("reasoning_steps", None)
    criteria.pop("conclusion", None)
    return {
        **data,
        "question_type": question["question_type"],
        "special_cases": question["special_cases"],
        "expected_behavior": question["expected_behavior"],
        "reference_answer": question["reference_answer"],
        "required_facts": question["required_facts"],
        "criteria": criteria,
        "evidence": _evidence(question),
    }


def part_specs(data: dict) -> list[PartSpec]:
    return [
        PartSpec(
            fact_ids=item["fact_ids"],
            extra_checks=[key for key in item["checks"] if key not in COMMON_CHECKS],
        )
        for item in data["criteria"]["subquestions"]
    ]


def build_prompt(data: dict, template: str) -> str:
    """[항목명] 단위로 지침을 읽고 공통 지침과 적용할 조건만 선택한다."""
    sections = re.split(r"^\[([a-z_]+)\][ \t]*$", template, flags=re.MULTILINE)
    blocks = dict(zip(sections[1::2], sections[2::2], strict=True))
    if sections[0].strip() or len(blocks) != len(sections) // 2:
        raise ValueError("정답 조건 프롬프트의 섹션 이름을 확인하세요.")
    needed = {"common"}
    parts = data["criteria"]["subquestions"]
    if len(parts) > 1:
        needed.add("partial_answer")
    for item in parts:
        needed.update(item["checks"])
    needed.difference_update(COMMON_CHECKS)
    needed.discard("conclusion")  # reasoning 지침에 결론 검사도 포함한다.
    if any(not blocks.get(key, "").strip() for key in needed):
        raise ValueError("필요한 정답 조건 지침이 누락됐습니다.")
    return "\n\n".join(text.strip() for key, text in blocks.items() if key in needed)


def evaluate(
    row: dict, question: dict, *, template: str | None = None, previous: dict | None = None,
) -> JudgeCall:
    if template is None:
        template = PROMPT_PATH.read_text(encoding="utf-8")
    data = build_input(row, question)
    return call_judge(
        "correctness", prompt=build_prompt(data, template), data=data,
        parts=part_specs(data), previous=previous,
    )


def stage_record(call: JudgeCall) -> dict:
    """검증된 항목의 통과 여부와 세부 질문별 판정을 원본과 함께 보존한다."""
    record = call.model_dump(mode="json")
    record.update(passed=None, verdict=None, subquestions=[])
    if call.status == "failed":
        return record
    result = call.raw_result
    if not isinstance(result, CorrectnessResult):
        raise ValueError("정답 조건 판정 결과를 확인할 수 없습니다.")
    if call.status == "needs_review":
        record["review_reason"] = result.review_reason
        return record

    counts = {"critical": 0, "non_critical": 0}
    for part in sorted(result.subquestions, key=lambda item: item.id):
        checks = []
        for check in part.checks:
            checks.append({**check.model_dump(), "passed": check.passed})
            for error in check.errors:
                counts[error.severity] += 1
        record["subquestions"].append({"id": part.id, "checks": checks, "verdict": part.verdict})
    record.update(verdict=result.verdict, passed=result.verdict == "correct", error_counts=counts)
    return record
