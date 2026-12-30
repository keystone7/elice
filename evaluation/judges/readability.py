"""정답의 가독성을 평가하고 검증된 원점수를 문항별 100점 척도로 환산한다."""

from pathlib import Path

from evaluation.client import JudgeCall, call_judge
from evaluation.judges.correctness import subquestions
from evaluation.schemas import PartSpec, ReadabilityResult


PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "readability.txt"
SUMMARY_WEIGHT = 3


def build_input(row: dict, question: dict) -> dict:
    """2단계와 같은 세부 질문 번호를 쓰고 가독성 판단에 필요한 필드만 공개한다."""
    if row.get("status") != "completed":
        raise ValueError("완료된 응답만 채점할 수 있습니다.")
    if row["id"] != question["id"] or row["question"] != question["question"]:
        raise ValueError("저장된 문항과 골든 셋이 일치하지 않습니다.")
    response = row.get("response")
    answer = response.get("answer") if isinstance(response, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("채점할 최종 답변이 없습니다.")

    # reason, conclusion, reasoning_steps에는 모범 답안이 포함될 수 있다.
    parts = [
        {key: part[key] for key in ("id", "question", "expected_behavior") if key in part}
        for part in subquestions(question)
    ]
    data = {
        "question": row["question"],
        "answer": answer,
        "question_type": question["question_type"],
        "special_cases": question["special_cases"],
        "expected_behavior": question["expected_behavior"],
        "subquestions": parts,
    }
    if any(part["expected_behavior"] == "clarify" for part in parts):
        data["required_information"] = question["criteria"]["required_information"]
    return data


def part_specs(data: dict) -> list[PartSpec]:
    # 가독성 출력은 세부 질문별 두괄식 ID만 검증한다.
    return [PartSpec(fact_ids=[]) for _ in data["subquestions"]]


def evaluate(row: dict, question: dict, *, template: str | None = None) -> JudgeCall:
    if template is None:
        template = PROMPT_PATH.read_text(encoding="utf-8")
    data = build_input(row, question)
    return call_judge("readability", prompt=template, data=data, parts=part_specs(data))


def calculate_scores(result: ReadabilityResult, question_type: str) -> dict:
    weight = SUMMARY_WEIGHT if question_type == "summary" else 1
    scores = {
        "conclusion_first": min(item.score for item in result.conclusion_first),
        "conciseness": result.conciseness.score * weight,
        "clarity": result.clarity.score,
        "structure": result.structure.score,
    }
    total = sum(scores.values())
    maximum = 6 + 2 * weight
    return {
        "scores": scores,
        "total_score": total,
        "max_score": maximum,
        "normalized_score": 100 * total / maximum,
    }


def stage_record(call: JudgeCall, question_type: str) -> dict:
    record = call.model_dump(mode="json")
    if call.status == "failed":
        record.update(scores=None, total_score=None, max_score=None, normalized_score=None)
        return record
    if call.status != "completed" or not isinstance(call.raw_result, ReadabilityResult):
        raise ValueError("가독성 평가 결과를 확인할 수 없습니다.")
    return {**record, **calculate_scores(call.raw_result, question_type)}
