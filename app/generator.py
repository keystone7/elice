import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from app.chunker import citation_pages
from app.completion import CHAT_OPTIONS, collect_completion
from app.config import ENV_PATH, GENERATION_EFFORT
from app.tracing import ApiRecorder, Trace, measure


# Luna의 medium 추론에서는 온도를 지정하지 않는다.
GENERATION_OPTIONS = {"reasoning_effort": GENERATION_EFFORT, **CHAT_OPTIONS}
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "generation.txt").read_text(
    encoding="utf-8"
).strip()


FIXED_REFUSAL = "제공된 문서에서 답변에 필요한 근거를 찾지 못했습니다."


class ModelAnswer(BaseModel):
    answerable: bool
    answer: str
    citation_ids: list[int]


ANSWER_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": ModelAnswer.__name__, "strict": True,
        "schema": {**ModelAnswer.model_json_schema(), "additionalProperties": False},
    },
}


def build_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    documents = [
        {"id": i, "text": chunk["text"]}
        for i, chunk in enumerate(chunks, start=1)
    ]
    return json.dumps({"question": query, "documents": documents}, ensure_ascii=False)


def build_citations(
    citation_ids: list[int], chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    citations = []
    for i in dict.fromkeys(citation_ids):
        if not 1 <= i <= len(chunks):
            return []
        chunk = chunks[i - 1]
        citation = {
            "id": i,
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"],
        }
        if "spans" in chunk:
            citation["pages"] = citation_pages(chunk)
        citations.append(citation)
    return citations


def generate_answer(
    query: str, chunks: list[dict[str, Any]], *, trace: Trace | None = None
) -> dict[str, Any]:
    query = query.strip()
    if not query:
        raise ValueError("질문을 입력하세요.")

    insufficient = {
        "answerable": False,
        "answer": FIXED_REFUSAL,
        "citations": [],
    }
    if not chunks:
        return insufficient

    load_dotenv(ENV_PATH)
    api_key = os.getenv("API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not api_key or not base_url or not model:
        raise ValueError(".env의 API_KEY, LLM_BASE_URL, LLM_MODEL을 확인하세요.")

    with measure(trace, "prompt_build", "generation"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(query, chunks)},
        ]
        if trace is not None:
            trace["messages"] = messages

    recorder = ApiRecorder(trace, "llm_call")
    with measure(trace, "llm_call", "generation"):
        with OpenAI(api_key=api_key, base_url=base_url, **recorder.client_options()) as client:
            response = recorder.call(
                collect_completion, client=client,
                model=model,
                messages=messages,
                response_format=ANSWER_FORMAT,
                **GENERATION_OPTIONS,
            )

    with measure(trace, "postprocessing", "generation"):
        response.check_finished()
        result = ModelAnswer.model_validate_json(response.content) if response.content else None
        if trace is not None and result is not None:
            trace["model_output"] = result.model_dump(mode="json")
        if result is None or not result.answerable or not result.answer.strip():
            return insufficient

        citations = build_citations(result.citation_ids, chunks)
        if not citations:
            return insufficient
        return {"answerable": True, "answer": result.answer.strip(), "citations": citations}


if __name__ == "__main__":
    from app.rag import main

    main()
