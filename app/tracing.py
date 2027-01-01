"""한 번의 질의 또는 색인 생성에만 사용하는 실행 기록 도구."""

from collections.abc import Callable
from contextlib import contextmanager
from time import perf_counter_ns
from typing import Any

from openai import CallFinishedEvent, DefaultHttpxClient, RetryEvent


Trace = dict[str, Any]


class ProgressTrace(dict[str, Any]):
    """평가 실행기가 강제 종료 전에 완료된 단계와 진행 중인 구간을 받을 수 있게 한다."""

    def __init__(self, publish: Callable[[Trace, dict[str, int]], None]):
        super().__init__()
        self.publish = publish
        self.active: dict[str, int] = {}

    def checkpoint(self) -> None:
        self.publish(dict(self), self.active.copy())


@contextmanager
def trace_question(trace: Trace | None, question: str, top_k: int | None):
    if trace is None:
        yield
        return

    timings = {
        "index_load": None,
        "retrieval": {"query_embedding": None, "vector_search": None, "total": None},
        "generation": {
            "prompt_build": None,
            "llm_call": None,
            "postprocessing": None,
            "total": None,
        },
        "total": None,
    }
    trace.update(
        question=question,
        top_k=top_k,
        chunks=None,
        messages=None,
        model_output=None,
        response=None,
        error=None,
        api_calls=[],
        timings_ms=timings,
    )
    try:
        with measure(trace, "total"):
            yield
    finally:
        # 인덱스가 미리 로드되지 않은 CLI 실행에서도 준비 시간은 제외한다.
        if top_k is not None and timings["retrieval"]["total"] is None:
            timings["total"] = None
        elif timings["index_load"] is not None:
            timings["total"] = round(timings["total"] - timings["index_load"], 6)


@contextmanager
def measure(trace: Trace | None, stage: str, group: str | None = None):
    """실패해도 경과 시간과 가장 안쪽에서 실패한 단계를 남긴다."""
    if trace is None:
        yield
        return

    timings = trace.setdefault("timings_ms", {})
    if group:
        timings = timings.setdefault(group, {})
    name = f"{group}.{stage}" if group else stage
    start = perf_counter_ns()
    try:
        if isinstance(trace, ProgressTrace):
            trace.active[name] = start
            trace.checkpoint()
        yield
    except Exception as exc:
        if trace.get("error") is None:
            # SDK 오류 본문에는 요청 정보가 들어갈 수 있다.
            trace["error"] = {
                "stage": name,
                "type": type(exc).__name__,
                "status_code": getattr(exc, "status_code", None),
            }
        raise
    finally:
        timings[stage] = (perf_counter_ns() - start) / 1_000_000
        if isinstance(trace, ProgressTrace):
            del trace.active[name]


class ApiRecorder:
    """동기 SDK 호출 1건마다 배치 크기, 사용량과 실제 재시도 정보를 수집한다."""

    def __init__(self, trace: Trace | None, stage: str):
        self.trace = trace
        self.stage = stage
        self.current: dict[str, Any] = {}
        self.attempt_start: int | None = None

    def client_options(self) -> dict[str, Any]:
        if self.trace is None:
            return {}
        return {
            "http_client": DefaultHttpxClient(event_hooks={"request": [self._on_request]}),
            "on_retry": self._on_retry,
            "on_call_finished": self._on_finished,
        }

    def _on_request(self, _request) -> None:
        # 리다이렉트는 한 시도에 포함한다. 헤더와 URL은 기록하지 않는다.
        if self.attempt_start is None:
            self.attempt_start = perf_counter_ns()
            if isinstance(self.trace, ProgressTrace):
                self.current["attempts"] = len(self.current["attempts_ms"]) + 1
                self.current["retries"] = len(self.current["attempts_ms"])
                self.trace.checkpoint()

    def _end_attempt(self) -> None:
        if self.attempt_start is not None:
            elapsed = (perf_counter_ns() - self.attempt_start) / 1_000_000
            self.current["attempts_ms"].append(elapsed)
            self.attempt_start = None

    def _on_retry(self, event: RetryEvent) -> None:
        self._end_attempt()
        self.current["retry_events"].append({
            "attempt": event.attempt,
            "reason": event.reason,
            "status_code": event.status_code,
            "planned_wait_ms": round(event.planned_delay * 1000, 6),
        })
        if isinstance(self.trace, ProgressTrace):
            self.trace.checkpoint()

    def _on_finished(self, event: CallFinishedEvent) -> None:
        self._end_attempt()
        self.current.update(
            attempts=event.attempts_sent,
            retries=event.retries_sent,
            retry_wait_ms=round(event.total_wait * 1000, 6),
            status_code=event.status_code,
        )

    def call(self, method, **kwargs):
        if self.trace is None:
            return method(**kwargs)

        self.current = {
            "stage": self.stage,
            "model": kwargs["model"],
            "input_count": len(kwargs["input"]) if "input" in kwargs else 1,
            "attempts_ms": [],
            "retry_events": [],
            "usage": None,
        }
        self.trace.setdefault("api_calls", []).append(self.current)
        start = perf_counter_ns()
        try:
            response = method(**kwargs)
        finally:
            self.current["elapsed_ms"] = (perf_counter_ns() - start) / 1_000_000

        if hasattr(response, "finish_reason"):
            self.current["finish_reason"] = response.finish_reason
        usage = getattr(response, "usage", None)
        if usage is not None:
            details = getattr(usage, "completion_tokens_details", None)
            self.current["usage"] = {
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
                "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }
        return response
