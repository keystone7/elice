import argparse
import json
from typing import Any

from openai import APIError, APIStatusError

from app.config import TOP_K
from app.generator import generate_answer
from app.retriever import SearchIndex, add_search_arguments, load_search_index, retrieve
from app.tracing import Trace, measure, trace_question


def ask(
    question: str, top_k: int = TOP_K, index: SearchIndex | None = None, *, trace: Trace | None = None,
    link_references: bool | None = None,
) -> dict[str, Any]:
    with trace_question(trace, question, top_k):
        chunks = retrieve(question, top_k=top_k, index=index, trace=trace, link_references=link_references)
        with measure(trace, "total", "generation"):
            answer = generate_answer(question, chunks, trace=trace)
    if trace is not None:
        trace["response"] = answer
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="검색한 문서를 근거로 답변을 생성합니다.")
    parser.add_argument("question", help="질문")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="최대 검색 결과 수")
    parser.add_argument("--trace", action="store_true", help="답변과 함께 실행 기록 출력")
    add_search_arguments(parser)
    args = parser.parse_args()

    trace = {} if args.trace else None
    try:
        index = load_search_index(args.index_dir, args.retriever)
        answer = ask(args.question, top_k=args.top_k, index=index, trace=trace,
                     link_references=args.link_references)
    except APIStatusError as exc:
        raise SystemExit(f"API 요청 실패 (HTTP {exc.status_code})") from None
    except APIError as exc:
        raise SystemExit(f"API 호출 실패 ({type(exc).__name__})") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    finally:
        if trace is not None:
            print(json.dumps(trace, ensure_ascii=False, indent=2))

    if trace is None:
        print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
