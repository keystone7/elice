"""골든 셋 검수 및 실험별 사람 채점 서버. python -m evaluation.review [--run baseline]"""

import argparse
import hashlib
import json
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.ingest import RAW_DIR
from evaluation import metrics, runner
from evaluation.alignment import Alignment, VERDICTS
from evaluation.schemas import Verdict


ASSETS = Path(__file__).with_name("review_ui")
REVIEW_DIR = runner.ROOT / ".reviews"


class Update(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["pending", "keep", "revise", "hold"] | Verdict
    note: str = Field(max_length=10000)
    version: str
    revision: int = Field(ge=0)


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: str
    revisions: dict[str, int]


def _check_origin(request: Request):
    if request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
        raise HTTPException(403, "검수 화면에서 저장하세요.")


def create_app(
    golden_set: Path = runner.GOLDEN_SET, raw_dir: Path = RAW_DIR, review_dir: Path = REVIEW_DIR,
    *, run_name: str | None = None, results_dir: Path = runner.RESULTS,
) -> FastAPI:
    questions = json.loads(golden_set.read_text(encoding="utf-8"))
    ids = {q["id"] for q in questions}
    if not ids or len(ids) != len(questions):
        raise ValueError("골든 셋 문항 ID를 확인하세요.")
    pages = metrics.load_pages(raw_dir)
    documents = {}
    for (source, page), text in pages.items():
        documents.setdefault(source, {})[page] = text
    if not documents:
        raise ValueError("검수할 PDF 원문이 없습니다.")
    # 데이터가 달라지면 예전 검수 결과를 덮어쓰거나 새 문항에 잘못 적용하지 않는다.
    inputs = {
        "golden_set_sha256": runner._digest(golden_set),
        "pdf_sha256": {source: runner._digest(raw_dir / source) for source in documents},
    }
    alignment = None
    prefix = "golden"
    if run_name is not None:
        alignment = Alignment.load(run_name, golden_set, results_dir, pages)
        inputs.update(alignment.inputs)
        prefix = "alignment"
    version = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    path = review_dir / f"{prefix}_{version}.json"
    for q in questions:
        for entry in q["evidence"]:
            for alternative in entry["alternatives"]:
                for span in alternative["spans"]:
                    span["start"], span["end"] = metrics.locate_span(entry["source"], span, pages)

    def read_reviews():
        if not path.exists():
            reviews = alignment.timeouts.copy() if alignment else {}
            return {"version": version, **inputs, "reviews": reviews}
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["version"] != version or not saved["reviews"].keys() <= ids:
            raise ValueError("검수 파일 버전 또는 문항 ID가 일치하지 않습니다.")
        return saved

    def write_reviews(data):
        review_dir.mkdir(parents=True, exist_ok=True)
        runner._write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/")
    async def index():
        return FileResponse(ASSETS / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/review")
    async def review():
        payload = {"questions": questions, "documents": documents, **read_reviews()}
        if alignment:
            payload["answers"] = alignment.answers
        return JSONResponse(
            payload,
            headers={"Cache-Control": "no-store"},
        )

    @app.put("/api/review/{qid}")
    async def save(qid: str, update: Update, request: Request):
        _check_origin(request)
        if qid not in ids:
            raise HTTPException(404, "등록되지 않은 문항입니다.")
        choices = VERDICTS if alignment else ("keep", "revise")
        if update.status not in (*choices, "pending", "hold"):
            raise HTTPException(422, "현재 검수 방식에 맞는 판정을 선택하세요.")
        if alignment and qid in alignment.timeouts:
            raise HTTPException(409, "시간 초과 문항은 규칙으로 판정합니다.")
        if update.version != version:
            raise HTTPException(409, "검수 대상이 변경됐습니다. 메모를 복사한 뒤 새로고침하세요.")
        # 단일 프로세스에서 읽기부터 원자적 교체까지 다른 요청에 제어를 넘기지 않는다.
        data = read_reviews()
        if "comparison" in data:
            raise HTTPException(409, "판정이 확정됐습니다. 새로고침해 비교 결과를 확인하세요.")
        previous = data["reviews"].get(qid, {})
        if update.revision != previous.get("revision", 0):
            raise HTTPException(409, "다른 탭에서 수정했습니다. 메모를 복사한 뒤 새로고침하세요.")
        decision = {
            "status": update.status, "note": update.note, "revision": update.revision + 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        data["reviews"][qid] = decision
        write_reviews(data)
        return decision

    if alignment:
        @app.post("/api/finalize")
        async def finalize(body: Confirmation, request: Request):
            _check_origin(request)
            data = read_reviews()
            revisions = {key: item["revision"] for key, item in data["reviews"].items()}
            if body.version != version or body.revisions != revisions:
                raise HTTPException(409, "검수 기록이 바뀌었습니다. 새로고침 후 다시 확인하세요.")
            if "comparison" not in data:
                try:
                    data["comparison"] = alignment.compare(data["reviews"])
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
                data["finalized_at"] = datetime.now(timezone.utc).isoformat()
                write_reviews(data)
            return data["comparison"]

    @app.get("/api/export")
    async def export():
        return JSONResponse(read_reviews(), headers={
            "Content-Disposition": f'attachment; filename="{prefix}_review.json"',
            "Cache-Control": "no-store",
        })

    @app.get("/pdf/{source}")
    async def pdf(source: str):
        if source not in documents:
            raise HTTPException(404, "등록된 PDF가 아닙니다.")
        return FileResponse(raw_dir / source, media_type="application/pdf")

    app.mount("/static", StaticFiles(directory=ASSETS))
    return app


def main():
    parser = argparse.ArgumentParser(description="골든 셋 검수 또는 응답 채점 화면을 실행합니다.")
    parser.add_argument("--run", help="사람이 채점할 실험명. 생략하면 골든 셋 자체를 검수합니다.")
    parser.add_argument("--golden-set", type=Path, default=runner.GOLDEN_SET, help="검수할 골든 셋")
    parser.add_argument("--results-dir", type=Path, default=runner.RESULTS, help="실험 폴더가 있는 경로")
    parser.add_argument("--port", type=int, help="기본 포트는 골든 셋 8765, 응답 채점 8766입니다.")
    parser.add_argument("--open", action="store_true", help="기본 브라우저에서 검수 화면 열기")
    args = parser.parse_args()
    if args.port is None:
        args.port = 8766 if args.run is not None else 8765
    if not 1 <= args.port <= 65535:
        parser.error("포트 번호는 1~65535여야 합니다.")
    try:
        app = create_app(golden_set=args.golden_set, run_name=args.run, results_dir=args.results_dir)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    url = f"http://127.0.0.1:{args.port}"
    print(f"검수 화면  {url}  |  종료 Ctrl+C", flush=True)
    if args.open:
        import threading
        threading.Timer(1, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
