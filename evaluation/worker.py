"""동기식 ask()에 문항별 제한 시간을 적용하는 순차 실행 프로세스."""

import multiprocessing as mp
import signal
from collections.abc import Callable
from multiprocessing.connection import Connection
from time import perf_counter_ns

from openai import APIError

from app.completion import IncompleteCompletion
from app.generator import generate_answer
from app.rag import ask
from app.retriever import SearchIndex
from app.tracing import ProgressTrace, Trace, measure, trace_question


def _serve(pipe: Connection, index: SearchIndex | None, top_k: int, link_references: bool) -> None:
    # Ctrl+C 처리는 결과 파일을 관리하는 부모 프로세스가 맡는다.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def publish(trace, active):
        pipe.send(("running", trace, active))

    with pipe:
        while (request := pipe.recv()) is not None:
            question, context = request
            trace = ProgressTrace(publish)
            try:
                if context is None:
                    ask(question, top_k=top_k, index=index, trace=trace, link_references=link_references)
                else:
                    # 빈 목록도 의도된 Oracle 입력이다. 검색으로 대체하지 않는다.
                    with trace_question(trace, question, None):
                        trace.update(context_mode="oracle", chunks=context)
                        with measure(trace, "total", "generation"):
                            trace["response"] = generate_answer(question, context, trace=trace)
            except Exception as exc:
                # 재시도는 SDK가 실패한 API 호출에 대해서만 수행한다.
                code = getattr(exc, "status_code", None)
                transient = isinstance(exc, IncompleteCompletion) or (
                    isinstance(exc, APIError) and (code is None or code in (408, 409, 429) or code >= 500)
                )
                pipe.send(("execution_error" if transient else "fatal", dict(trace), {}))
            else:
                pipe.send(("completed", dict(trace), {}))


def _timeout(trace: Trace, active: dict[str, int], deadline: int) -> Trace:
    # 마지막 체크포인트 이후의 단계는 시작하지 않은 상태(null)로 유지한다.
    for name, start in active.items():
        timings = trace["timings_ms"]
        if "." in name:
            group, name = name.split(".")
            timings = timings[group]
        timings[name] = (deadline - start) / 1_000_000
    trace["response"] = None
    trace["error"] = {"type": "TimeoutError", "stage": next(reversed(active))}
    return trace


class Worker:
    def __init__(self, index: SearchIndex | None, top_k: int, timeout_s: float, *, link_references: bool = False):
        self.index = index
        self.link_references = link_references
        self.top_k = top_k
        self.timeout_ns = int(timeout_s * 1_000_000_000)
        self.process = None
        self.busy = False

    def _start(self) -> None:
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        try:
            process = context.Process(
                target=_serve, args=(child, self.index, self.top_k, self.link_references), daemon=True
            )
            process.start()
            self.process = process
        finally:
            child.close()
            if self.process is None:
                self.pipe.close()

    def close(self) -> None:
        if self.process is None:
            return
        if not self.busy and self.process.is_alive():
            self.pipe.send(None)
            self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
        self.process.close()
        self.pipe.close()
        self.process = None

    def generate(
        self, question: str, save_progress: Callable[[Trace], None], *, context: list[dict] | None = None,
    ) -> tuple[str, Trace]:
        if self.process is None:
            self._start()
        self.busy = True
        self.pipe.send((question, context))
        # 프로세스 시작과 인덱스 전달에 걸린 시간은 응답 시간에 포함하지 않는다.
        if not self.pipe.poll(60):
            raise RuntimeError("평가 프로세스가 시작되지 않았습니다.")
        status, trace, active = self.pipe.recv()
        if status != "running" or "total" not in active:
            raise RuntimeError("질의 시작 시각을 확인할 수 없습니다.")
        deadline = active["total"] + self.timeout_ns
        while True:
            remaining = max(0, deadline - perf_counter_ns())
            if not self.pipe.poll(remaining / 1_000_000_000):
                break
            status, update, stages = self.pipe.recv()
            if status != "running":
                # 답변이 이미 완성됐다면 프로세스 간 결과 전달 지연은 제외한다.
                elapsed = update["timings_ms"]["total"]
                if elapsed is None or elapsed <= self.timeout_ns / 1_000_000:
                    self.busy = False
                    return status, update
                break
            if max(stages.values()) > deadline:
                break
            previous_stage = next(reversed(active))
            trace, active = update, stages
            stage = next(reversed(active))
            if stage != previous_stage and stage in {"generation.total", "generation.llm_call"}:
                save_progress(trace)
        # Future의 대기만 취소하면 SDK 호출이 뒤에서 계속될 수 있다.
        self.close()
        return "timeout", _timeout(trace, active, deadline)
