"""외부 API 호출 없이 Python 직접 호출과 로컬 POST /ask의 시간을 비교한다."""

import json
import socket
from collections import defaultdict
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from statistics import median, quantiles
from threading import Thread
from time import monotonic, perf_counter_ns, sleep
from unittest.mock import patch

import uvicorn

from app.generator import build_citations, build_prompt
from app.main import app
from app.rag import ask


GOLD = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "golden_set.json"
REPEATS = 10


@contextmanager
def local_server():
    config = uvicorn.Config(app, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("측정용 서버 시작 실패")
                sleep(0.01)
            yield sock.getsockname()
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def post(client, question):
    body = json.dumps({"question": question}, ensure_ascii=False).encode("utf-8")
    client.request("POST", "/ask", body, {"Content-Type": "application/json"})
    response = client.getresponse()
    data = response.read()
    if response.status != 200:
        raise RuntimeError(f"POST /ask failed: {response.status}")
    return json.loads(data)


def measure(questions, address, index, server_times):
    samples = defaultdict(list)
    with closing(HTTPConnection(*address, timeout=10)) as client:
        def new_connection(question):
            with closing(HTTPConnection(*address, timeout=10)) as fresh:
                return post(fresh, question)

        calls = {
            "direct": lambda question: ask(question, index=index),
            "keep_alive": lambda question: post(client, question),
            "new_connection": new_connection,
        }
        modes = list(calls)
        for run in range(REPEATS + 1):
            for i, question in enumerate(questions):
                # 첫 회는 준비용이다. 매 문항마다 첫 호출 경로를 바꾼다.
                first = (run + i) % len(modes)
                results = {}
                for mode in modes[first:] + modes[:first]:
                    start = perf_counter_ns()
                    results[mode] = calls[mode](question)
                    elapsed = perf_counter_ns() - start
                    if run:
                        samples[mode].append(elapsed)
                    if mode != "direct":
                        # 순차 요청이므로 방금 처리한 HTTP 요청의 내부 시간과 짝지을 수 있다.
                        inner_ns = server_times.pop()
                        if run:
                            samples[mode + "_extra"].append(elapsed - inner_ns)
                if not all(value == results["direct"] for value in results.values()):
                    raise ValueError("호출 경로별 응답 불일치")
    return samples


def main():
    rows = json.loads(GOLD.read_text(encoding="utf-8"))
    # 질문별로 같은 벡터와 응답 크기를 사용한다. 정답 내용은 사용하지 않는다.
    sizes = {row["question"]: len(row["reference_answer"]) for row in rows}
    server_times = []

    def timed_ask(question, index):
        start = perf_counter_ns()
        result = ask(question, index=index)
        server_times.append(perf_counter_ns() - start)
        return result

    def fixture_answer(question, chunks, *, trace=None):
        build_prompt(question, chunks)
        return {
            "answerable": True,
            "answer": "가" * sizes[question],
            "citations": build_citations([1, 2], chunks),
        }

    vectors = {}
    with (
        patch("app.retriever.embed_query", lambda query, *, trace=None: vectors[query]),
        patch("app.rag.generate_answer", fixture_answer),
        patch("app.main.ask", timed_ask),
        local_server() as address,
    ):
        index = app.state.index
        for i, question in enumerate(sizes):
            vectors[question] = index[0][i % len(index[0])].tolist()

        samples = measure(sizes, address, index, server_times)

    print("mode                      count   median_ms   p95_ms")
    for name, values in samples.items():
        p95 = quantiles(values, n=100, method="inclusive")[94]
        print(f"{name:25} {len(values):5}   {median(values) / 1e6:9.3f}   {p95 / 1e6:6.3f}")


if __name__ == "__main__":
    main()
