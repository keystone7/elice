import argparse
import json
from typing import Any

from openai import APIError, APIStatusError

from app.generator import generate_answer
from app.retriever import retrieve
from app.vector_store import Index


def ask(
    question: str, top_k: int = 5, index: Index | None = None
) -> dict[str, Any]:
    chunks = retrieve(question, top_k=top_k, index=index)
    return generate_answer(question, chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="검색한 문서를 근거로 답변을 생성합니다.")
    parser.add_argument("question", help="질문")
    parser.add_argument("--top-k", type=int, default=5, help="최대 검색 결과 수")
    args = parser.parse_args()

    try:
        answer = ask(args.question, top_k=args.top_k)
    except APIStatusError as exc:
        raise SystemExit(f"API 요청 실패 (HTTP {exc.status_code})") from None
    except APIError as exc:
        raise SystemExit(f"API 호출 실패 ({type(exc).__name__})") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None

    print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
