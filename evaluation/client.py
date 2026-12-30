"""Terra 채점 한 단계의 호출, 검증, 재시도와 비용 추적."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns, sleep
from typing import Literal
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import APIError, OpenAI
from pydantic import ValidationError

from app.tracing import ApiRecorder
from evaluation.schemas import (
    RESULT_TYPES,
    CorrectnessResult,
    JudgeResult,
    PartSpec,
    Schema,
    Stage,
    parse_result,
)


MAX_ATTEMPTS = 3
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


class JudgeCall(Schema):
    """실행 상태와 모델의 판정을 분리한다. 검증 실패는 오답이 아니다."""

    stage: Stage
    model: str
    prompt_version: str
    messages: list[dict[str, str]]
    status: Literal["completed", "failed", "needs_review"]
    raw_result: JudgeResult | None
    api_calls: list[dict]
    elapsed_ms: float
    attempts: int
    error: dict | None
    usage: dict[str, int | None]


def _total_usage(calls: list[dict]) -> dict[str, int | None]:
    # 형식 오류로 폐기한 응답도 과금될 수 있다. SDK가 보고한 값만 합산한다.
    totals = {}
    for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
        values = [(call["usage"] or {}).get(key) for call in calls]
        known = [value for value in values if value is not None]
        totals[key] = sum(known) if known else None
    return totals


class JudgeRequestError(RuntimeError):
    """인증·설정 오류가 발생하면 호출자가 기록을 저장하고 실행을 중단한다."""

    def __init__(self, record: JudgeCall):
        self.record = record
        super().__init__(f"{record.stage} 채점 중단 (HTTP {record.error['status_code']})")


def _settings() -> tuple[str, str, str]:
    load_dotenv(ENV_PATH)
    key = os.getenv("JUDGE_API_KEY", "").strip() or os.getenv("API_KEY", "").strip()
    url = os.getenv("JUDGE_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("JUDGE_MODEL", "").strip()
    if not key or not model or not url:
        raise ValueError("JUDGE_BASE_URL, JUDGE_MODEL, JUDGE_API_KEY 또는 API_KEY 설정을 확인하세요.")
    endpoint = urlsplit(url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("JUDGE_BASE_URL 설정을 확인하세요.")
    return key, url, model


def judge_settings(prompt: str) -> dict:
    """재개 시 비교할 설정만 노출한다. 인증 정보와 실제 주소는 저장하지 않는다."""
    _, url, model = _settings()
    return {
        "model": model,
        "endpoint_sha256": hashlib.sha256(url.encode()).hexdigest(),
        "prompt_version": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def _response_format(stage: Stage, parts: list[PartSpec]) -> dict:
    schema = RESULT_TYPES[stage].model_json_schema()
    if stage == "correctness":
        # 구조화 출력에서는 자유 형식 dict 대신 실제 문항의 F1, F2 등을 열거한다.
        shapes = []
        for part in parts:
            shape = {
                "type": "object",
                "properties": {key: {"type": "boolean"} for key in part.fact_ids},
                "required": part.fact_ids,
                "additionalProperties": False,
            }
            if shape not in shapes:
                shapes.append(shape)
        fields = schema["$defs"]["CompletenessCheck"]["properties"]
        fields["fact_results"] = shapes[0] if len(shapes) == 1 else {"anyOf": shapes}
        schema["properties"]["review_reason"].pop("default", None)
        schema["required"] = list(schema["properties"])
    return {
        "type": "json_schema",
        "json_schema": {"name": stage, "strict": True, "schema": schema},
    }


def _wait_seconds(exc: APIError | None, attempt: int) -> float:
    headers = getattr(getattr(exc, "response", None), "headers", {})
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
        try:
            seconds = float(headers.get(name, "")) * scale
        except ValueError:
            continue
        if 0 < seconds <= 60:
            return seconds
    return 0.5 * 2 ** (attempt - 1)


def call_judge(
    stage: Stage, *, prompt: str, data: dict, parts: list[PartSpec] | None = None
) -> JudgeCall:
    """완성된 평가 지침과 해당 단계에 공개할 데이터만 받아 한 문항을 채점한다."""
    if stage not in RESULT_TYPES or not prompt.strip():
        raise ValueError("채점 단계와 프롬프트를 확인하세요.")
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("채점할 최종 답변이 없습니다.")
    parts = parts or []
    if stage != "faithfulness" and not parts:
        raise ValueError("정답 조건 및 가독성 평가에는 세부 질문 명세가 필요합니다.")

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False, allow_nan=False)},
    ]
    response_format = _response_format(stage, parts)
    key, url, model = _settings()
    trace = {}
    recorder = ApiRecorder(trace, stage)
    start = perf_counter_ns()
    fatal = False
    result = None
    status = "failed"

    # SDK 재시도를 끄고 API 오류와 출력 검증 실패를 합쳐 최대 3회만 호출한다.
    with OpenAI(api_key=key, base_url=url, max_retries=0, **recorder.client_options()) as client:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            api_error = None
            error = None
            content = None
            try:
                response = recorder.call(
                    client.chat.completions.create,
                    model=model, messages=messages, response_format=response_format,
                )
                choices = getattr(response, "choices", None)
                choice = choices[0] if isinstance(choices, list) and choices else None
                content = getattr(getattr(choice, "message", None), "content", None)
                if getattr(choice, "finish_reason", None) != "stop":
                    raise ValueError("채점 응답이 완성되지 않았습니다.")
                if not isinstance(content, str):
                    raise ValueError("채점 응답 본문이 없습니다.")
                result = parse_result(stage, content, answer=answer, parts=parts)
            except APIError as exc:
                api_error = exc
                code = getattr(exc, "status_code", None)
                fatal = code is not None and code not in (408, 409, 429) and 400 <= code < 500
                error = {"type": type(exc).__name__, "status_code": code}
            except ValueError as exc:
                error = {"type": type(exc).__name__}
                if isinstance(exc, ValidationError):
                    error["fields"] = [list(item["loc"]) for item in exc.errors(include_input=False)]
                elif content is not None and not isinstance(exc, json.JSONDecodeError):
                    error["reason"] = str(exc)

            call = trace["api_calls"][-1]
            call.update(raw_output=content, error=error, retry_wait_ms=0.0)
            if result is not None:
                status = "completed"
                if isinstance(result, CorrectnessResult) and result.review_reason is not None:
                    status = "needs_review"
                break
            if fatal or attempt == MAX_ATTEMPTS:
                break
            wait_start = perf_counter_ns()
            sleep(_wait_seconds(api_error, attempt))
            call["retry_wait_ms"] = (perf_counter_ns() - wait_start) / 1_000_000

    calls = trace["api_calls"]
    record = JudgeCall(
        stage=stage, model=model, prompt_version=hashlib.sha256(prompt.encode()).hexdigest(),
        messages=messages, status=status, raw_result=result, api_calls=calls,
        attempts=len(calls), error=calls[-1]["error"], usage=_total_usage(calls),
        elapsed_ms=(perf_counter_ns() - start) / 1_000_000,
    )
    if fatal:
        raise JudgeRequestError(record)
    return record
