"""단계별 독립 채점과 치명적 오답 교차 검증."""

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
    FaithfulnessResult,
    JudgeResult,
    PartSpec,
    Schema,
    Stage,
    parse_result,
)


MAX_ATTEMPTS = 3
# 실제 요청과 재개 시 대조하는 실험 설정에 같은 추론 강도를 사용한다.
REASONING_EFFORT = {"terra": "medium", "sonnet": "medium", "helium": "low"}
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
SONNET_OUTPUT = Path(__file__).resolve().parent / "prompts" / "sonnet_output.txt"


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
    cross_check: dict | None = None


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


def _settings(role: str = "terra") -> tuple[str, str, str]:
    load_dotenv(ENV_PATH)
    prefix = "JUDGE" if role == "terra" else role.upper()
    key = os.getenv(f"{prefix}_API_KEY", "").strip() or os.getenv("API_KEY", "").strip()
    url = os.getenv(f"{prefix}_BASE_URL", "").strip().rstrip("/")
    model = os.getenv(f"{prefix}_MODEL", "").strip()
    if not key or not model or not url:
        raise ValueError(f"{prefix}_BASE_URL, {prefix}_MODEL, {prefix}_API_KEY 또는 API_KEY 설정을 확인하세요.")
    endpoint = urlsplit(url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError(f"{prefix}_BASE_URL 설정을 확인하세요.")
    return key, url, model


def _panel(enabled: bool) -> dict[str, tuple[str, str, str]]:
    panel = {"terra": _settings()}
    mode = os.getenv("JUDGE_CROSS_CHECK", "majority").strip()
    if not enabled or mode == "off":
        return panel
    if mode != "majority":
        raise ValueError("JUDGE_CROSS_CHECK는 majority 또는 off여야 합니다.")
    for role in ("sonnet", "helium"):
        panel[role] = _settings(role)
    if len({model.split("/")[-1].lower() for _, _, model in panel.values()}) != 3:
        raise ValueError("교차 검증에는 서로 다른 채점 모델 3개가 필요합니다.")
    return panel


def judge_settings(prompt: str, *, primary: bool = True) -> dict:
    """재개 시 비교할 설정만 노출한다. 인증 정보와 실제 주소는 저장하지 않는다."""
    panel = _panel(primary)
    public = {
        role: {
            "model": model,
            "endpoint_sha256": hashlib.sha256(url.encode()).hexdigest(),
            "reasoning_effort": REASONING_EFFORT[role],
        }
        for role, (_, url, model) in panel.items()
    }
    settings = {
        **public.pop("terra"),
        "prompt_version": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    if public:
        instruction = SONNET_OUTPUT.read_text(encoding="utf-8").strip()
        public["sonnet"]["format_version"] = hashlib.sha256(instruction.encode()).hexdigest()
        settings["cross_check"] = {"rule": "critical_median_v2", **public}
    return settings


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


def _call_model(
    role: str, settings: tuple[str, str, str], stage: Stage, messages: list[dict],
    answer: str, parts: list[PartSpec], response_format: dict,
) -> JudgeCall:
    key, url, model = settings
    prompt = messages[0]["content"]
    options = {"reasoning_effort": REASONING_EFFORT[role]}
    if role == "sonnet":
        # 이 엔드포인트는 response_format을 거부한다. 검증 규칙은 그대로 적용한다.
        schema = json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False)
        instruction = SONNET_OUTPUT.read_text(encoding="utf-8").strip()
        prompt += f"\n\n{instruction}\n{schema}"
        messages = [{"role": "system", "content": prompt}, messages[1]]
    else:
        options["response_format"] = response_format
    trace = {}
    recorder = ApiRecorder(trace, stage if role == "terra" else f"{role}.{stage}")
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
                    model=model, messages=messages, **options,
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


def _decision(result: JudgeResult | None) -> str | None:
    if isinstance(result, FaithfulnessResult):
        return "pass" if result.passed else "critical_error"
    if isinstance(result, CorrectnessResult):
        return result.verdict
    return None


def majority_decision(decisions: list[str]) -> str | None:
    """모델 교차 검증과 3회 실행 집계에 같은 판정 순서를 적용한다."""
    # 두 표가 같으면 세 번째 표에 관계없이 결과가 같다. 충실성은 이 규칙으로 충분하다.
    for decision in decisions:
        if decisions.count(decision) >= 2:
            return decision
    # 정답 조건이 세 갈래로 나뉘면 오답은 2표, 치명적 오답은 1표다.
    if set(decisions) == {"correct", "non_critical_error", "critical_error"}:
        return "non_critical_error"
    return None


def _select_vote(votes: dict) -> str | None:
    """판정을 대표할 모델을 고른다. 검수 요청과 호출 실패는 표가 아니다."""
    valid = {
        role: vote["decision"] for role, vote in votes.items()
        if vote["status"] == "completed" and vote["decision"] is not None
    }
    selected = majority_decision(list(valid.values()))
    return next((role for role, decision in valid.items() if decision == selected), None)


def call_judge(
    stage: Stage, *, prompt: str, data: dict, parts: list[PartSpec] | None = None,
    previous: dict | None = None,
) -> JudgeCall:
    """Terra의 치명적 판정만 같은 단계의 원래 입력으로 독립 검증한다."""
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
    panel = _panel(stage != "readability")
    saved = (previous or {}).get("cross_check") or {}
    if saved and (
        previous["messages"] != messages or previous["stage"] != stage
        or previous["status"] != "failed" or len(panel) != 3
    ):
        raise ValueError("재개할 교차 검증의 입력 또는 상태가 다릅니다.")

    # 이전 실행의 호출 비용은 previous_failures에 남는다. 완료된 표만 재사용한다.
    votes = {}
    results = {}
    calls = []
    elapsed = 0.0
    fatal = None
    selected = None
    error = None
    for role, settings in panel.items():
        cached = saved.get("votes", {}).get(role)
        if cached and cached["status"] != "failed":
            if cached["model"] != settings[2]:
                raise ValueError("교차 검증 모델이 변경됐습니다.")
            result = parse_result(stage, json.dumps(cached["raw_result"]), answer=answer, parts=parts)
            votes[role] = {**cached, "decision": _decision(result)}
        else:
            try:
                call = _call_model(role, settings, stage, messages, answer, parts, response_format)
            except JudgeRequestError as exc:
                if role == "terra":
                    raise
                fatal, call = exc, exc.record
            result = call.raw_result
            if role == "terra" and (len(panel) == 1 or _decision(result) != "critical_error"):
                return call
            calls.extend(call.api_calls)
            elapsed += call.elapsed_ms
            votes[role] = call.model_dump(include={
                "model", "prompt_version", "status", "raw_result", "attempts", "elapsed_ms", "error",
            })
            votes[role]["decision"] = _decision(result)
            if call.status == "failed":
                error = call.error
                break

        results[role] = result
        selected = _select_vote(votes)
        if selected is not None:
            break

    if error is not None:
        status, effective = "failed", None
    elif selected is not None:
        status, effective = "completed", results[selected]
    else:
        status = "needs_review"
        effective = CorrectnessResult(subquestions=[], review_reason="원문 충돌로 판정을 확정할 유효표가 부족합니다.")
    record = JudgeCall(
        stage=stage, model=panel["terra"][2], messages=messages,
        prompt_version=votes["terra"]["prompt_version"], status=status, raw_result=effective,
        api_calls=calls, elapsed_ms=elapsed, attempts=len(calls), error=error,
        usage=_total_usage(calls), cross_check={"votes": votes, "selected": selected},
    )
    if fatal:
        raise JudgeRequestError(record) from fatal
    return record
