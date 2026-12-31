"""생성 모델이 실제로 받은 자료에 한정해 답변의 사실적 주장을 검사한다."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from evaluation.client import JudgeCall, call_judge
from evaluation.schemas import FaithfulnessResult, Text


PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "faithfulness.txt"


class _Document(BaseModel):
    # 순위, 유사도, 조항 등은 들어 있어도 채점 모델에 전달하지 않는다.
    model_config = ConfigDict(strict=True, extra="ignore")
    id: int = Field(ge=1)
    text: Text


class _GenerationInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    question: Text
    documents: list[_Document]


def build_input(row: dict) -> dict:
    """responses.jsonl에서 두 단계가 공통으로 사용할 질문·청크·최종 답변만 추출한다."""
    if row.get("status") != "completed":
        raise ValueError("완료된 응답만 채점할 수 있습니다.")
    messages = row.get("messages")
    response = row.get("response")
    answer = response.get("answer") if isinstance(response, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("채점할 최종 답변이 없습니다.")
    # 근거가 없는 Oracle 문항은 생성기가 모델 호출 전에 고정 거절문을 반환한다.
    if (row.get("context_mode") == "oracle" and row.get("chunks") == [] and messages is None
            and row.get("api_calls") == [] and response.get("answerable") is False):
        return {"question": row["question"], "chunks": [], "answer": answer}
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("실제 생성 입력 기록이 없습니다.")
    contents = [m.get("content") for m in messages if m.get("role") == "user"]
    if len(contents) != 1 or not isinstance(contents[0], str):
        raise ValueError("생성 입력의 사용자 메시지를 하나로 특정할 수 없습니다.")
    try:
        source = _GenerationInput.model_validate(json.loads(contents[0]))
    except ValueError:
        raise ValueError("생성 입력에 기록된 질문과 문서 조각을 확인하세요.") from None
    if source.question != row.get("question"):
        raise ValueError("생성 입력과 저장된 질문이 다릅니다.")
    if len({doc.id for doc in source.documents}) != len(source.documents):
        raise ValueError("생성 입력의 문서 조각 번호가 중복됐습니다.")
    # 검색 후보와 인용 목록은 실제 모델이 읽은 문서의 범위와 다를 수 있다.
    return {
        "question": source.question,
        "chunks": [doc.model_dump() for doc in source.documents],
        "answer": answer,
    }


def evaluate(
    row: dict, *, prompt: str | None = None, previous: dict | None = None,
) -> JudgeCall:
    """한 문항만 평가한다. 실험 단위 실행에서는 같은 프롬프트를 전달한다."""
    if prompt is None:
        prompt = PROMPT_PATH.read_text(encoding="utf-8")
    return call_judge("faithfulness", prompt=prompt, data=build_input(row), previous=previous)


def stage_record(call: JudgeCall) -> dict:
    """호출 실패와 근거 미충족을 구분해 저장용 결과를 만든다."""
    record = call.model_dump(mode="json")
    if call.status == "failed":
        return {**record, "passed": None, "unsupported_claims": None}
    if call.status != "completed" or not isinstance(call.raw_result, FaithfulnessResult):
        raise ValueError("충실성 판정 결과를 확인할 수 없습니다.")
    record.update(call.raw_result.model_dump())
    record["passed"] = call.raw_result.passed
    if not call.raw_result.passed:
        record["reason"] = "unsupported_claim"
    return record
