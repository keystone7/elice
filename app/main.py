import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from openai import APIError, APITimeoutError

from app.completion import IncompleteCompletion
from app.config import ENV_PATH, INDEX_DIR, LINK_REFERENCES, RETRIEVER
from app.rag import ask
from app.schemas import AskRequest, AskResponse
from app.retriever import has_articles, load_search_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ENV_PATH)
    link = os.getenv("LINK_REFERENCES")
    if link not in (None, "0", "1"):
        raise RuntimeError("LINK_REFERENCES는 0 또는 1로 설정하세요.")
    app.state.link_references = LINK_REFERENCES if link is None else link == "1"
    try:
        app.state.index = load_search_index(
            os.getenv("RAG_INDEX_DIR") or INDEX_DIR, os.getenv("RAG_RETRIEVER", RETRIEVER)
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "인덱스가 없습니다. Docker에서는 'docker compose run --rm ingest', "
            "로컬 가상환경에서는 'python -m app.ingest'를 먼저 실행하세요."
        ) from exc
    if app.state.link_references and not has_articles(app.state.index):
        raise RuntimeError("RAG_INDEX_DIR에 조문 정보가 있는 계층형 인덱스를 지정하세요.")
    yield


app = FastAPI(title="문서 기반 질의응답 API", lifespan=lifespan)


@app.get("/health", summary="서버 및 인덱스 준비 상태 확인")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True,
          summary="문서에 근거한 답변과 출처 조회")
def ask_question(body: AskRequest, request: Request):
    try:
        return ask(body.question, index=request.app.state.index,
                   link_references=request.app.state.link_references)
    except APITimeoutError as exc:
        raise HTTPException(status_code=504, detail="모델 API 응답 시간이 초과됐습니다.") from exc
    except IncompleteCompletion as exc:
        raise HTTPException(status_code=502, detail="생성 모델의 응답이 완성되지 않았습니다.") from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail="모델 API 호출에 실패했습니다.") from exc
