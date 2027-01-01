"""골든 셋을 순차 실행해 채점에 사용할 답변과 실행 기록을 저장한다."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from urllib.parse import urlsplit

import openai
from dotenv import load_dotenv

from app import bm25, hybrid
from app.generator import GENERATION_OPTIONS, SYSTEM_PROMPT
from app.references import POLICY
from app.retriever import RETRIEVERS, has_articles, load_search_index
from app.schemas import AskRequest
from app.vector_store import INDEX_DIR
from evaluation.worker import Worker


ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET = ROOT / "data" / "evaluation" / "golden_set.json"
RESULTS = ROOT / "results"
TOP_K = 5
TIMEOUT_S = 10
FINISHED = {"completed", "timeout"}


def _questions(path: Path) -> dict[str, str]:
    questions = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        qid = row["id"]
        if not isinstance(qid, str) or not qid.strip() or qid in questions:
            raise ValueError(f"문항 ID가 비어 있거나 중복됐습니다. {qid}")
        questions[qid] = AskRequest(question=row["question"]).question
    if not questions:
        raise ValueError("골든 셋이 비어 있습니다.")
    return questions


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _settings(
    golden_set: Path, index_dir: Path, timeout_s: float, *,
    oracle_contexts: dict[str, list[dict]] | None = None,
    link_references: bool = False, retriever: str = "vector",
) -> dict:
    if retriever not in RETRIEVERS or (oracle_contexts is not None and retriever != "vector"):
        raise ValueError("검색 방식이나 Oracle 설정을 확인하세요.")
    if link_references and oracle_contexts is not None:
        raise ValueError("Oracle에서는 참조 조항을 연결하지 않습니다.")
    load_dotenv(ROOT / ".env")
    urls = ["LLM_BASE_URL"]
    if oracle_contexts is None and retriever in ("vector", "hybrid"):
        urls.append("EMBEDDING_BASE_URL")
    for name in ("API_KEY", "LLM_MODEL", *urls):
        if os.getenv(name, "").strip().lower() in {"", "none", "null", "api_key", "{api_key}"}:
            raise ValueError(f"{name} 설정을 확인하세요.")

    endpoints = {}
    for key in urls:
        url = os.environ[key].strip().rstrip("/")
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"{key} 설정을 확인하세요.")
        # 모델명이 같아도 호출 대상이 달라지면 새 실험으로 구분한다.
        endpoints[key] = hashlib.sha256(url.encode()).hexdigest()

    common = {
        "golden_set_sha256": _digest(golden_set),
        "endpoint_sha256": endpoints,
        "generation_model": os.environ["LLM_MODEL"].strip(),
        "generation_options": GENERATION_OPTIONS,
        "system_prompt": SYSTEM_PROMPT,
        "timeout_s": timeout_s,
        "sdk_version": openai.__version__,
        "max_retries": openai.DEFAULT_MAX_RETRIES,
    }
    if oracle_contexts is not None:
        payload = json.dumps(oracle_contexts, ensure_ascii=False, sort_keys=True)
        return {**common, "context_mode": "oracle",
                "context_sha256": hashlib.sha256(payload.encode()).hexdigest()}

    ingest_path = index_dir / "ingest.json"
    ingest = json.loads(ingest_path.read_text(encoding="utf-8")) if ingest_path.exists() else {}
    settings = {
        **common,
        "index": {
            "id": ingest.get("index_id"),
            "metadata_sha256": _digest(index_dir / "metadata.json"),
            "chunk_size": ingest.get("chunk_size", 500),
            "chunk_overlap": ingest.get("chunk_overlap", 100),
            **({"chunk_strategy": ingest["chunk_strategy"]} if "chunk_strategy" in ingest else {}),
            **({"duplicates_removed": ingest["duplicates_removed"]} if "duplicates_removed" in ingest else {}),
        },
        "top_k": TOP_K,
        **({"reference_linking": POLICY} if link_references else {}),
    }
    if retriever == "bm25":
        return {**settings, "retriever": retriever, "bm25": bm25.SETTINGS}
    if retriever == "hybrid":
        settings.update(retriever=retriever, bm25=bm25.SETTINGS, fusion=hybrid.SETTINGS)

    # 기존 벡터 실험과 재개·집계 설정을 동일하게 유지한다.
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    if not embedding_model.strip():
        raise ValueError("EMBEDDING_MODEL 설정을 확인하세요.")
    if (ingest.get("embedding_model", embedding_model) != embedding_model
            or any(call["model"] != embedding_model for call in ingest.get("api_calls", []))):
        raise ValueError("인덱스와 질문의 임베딩 모델이 다릅니다.")
    settings["index"]["embeddings_sha256"] = _digest(index_dir / "embeddings.npy")
    settings["embedding_model"] = embedding_model
    return settings


def _write(path: Path, content: str) -> None:
    # 기존 파일을 먼저 비우지 않아야 중간에 종료돼도 직전 기록을 읽을 수 있다.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _read_responses(path: Path, questions: dict[str, str]) -> dict[str, dict]:
    records = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        row = json.loads(line)
        qid = row["id"]
        if qid in records or qid not in questions or row["question"] != questions[qid]:
            raise ValueError(f"저장된 문항을 확인하세요. {qid}")
        if row["status"] not in FINISHED | {"running", "execution_error"}:
            raise ValueError(f"알 수 없는 실행 상태입니다. {qid}")
        if row["status"] == "completed" and not row.get("response"):
            raise ValueError(f"완료된 문항의 답변이 없습니다. {qid}")
        records[qid] = row
    return records


def run(
    name: str, *, resume: bool = False, limit: int | None = None,
    golden_set: Path = GOLDEN_SET, index_dir: Path = INDEX_DIR,
    results_dir: Path = RESULTS, timeout_s: float = TIMEOUT_S,
    oracle_contexts: dict[str, list[dict]] | None = None,
    link_references: bool = False, retriever: str = "vector",
) -> dict[str, dict]:
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("실험명에는 한글, 영문, 숫자, 밑줄과 하이픈을 사용하세요.")
    if limit is not None and limit < 1:
        raise ValueError("실행할 문항 수는 1 이상이어야 합니다.")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("제한 시간은 양수여야 합니다.")
    directory = results_dir / name
    config_path = directory / "run_config.json"
    responses_path = directory / "responses.jsonl"
    if not resume and directory.exists():
        raise FileExistsError("이미 있는 실험입니다. 다른 이름을 쓰거나 --resume으로 재개하세요.")
    if resume and not (config_path.is_file() and responses_path.is_file()):
        raise FileNotFoundError("재개할 실험의 설정이나 응답 파일이 없습니다.")

    questions = _questions(golden_set)
    if oracle_contexts is not None and oracle_contexts.keys() != questions.keys():
        raise ValueError("모든 문항에 Oracle 입력이 필요합니다.")
    settings = _settings(golden_set, index_dir, timeout_s, oracle_contexts=oracle_contexts,
                         link_references=link_references, retriever=retriever)
    if resume:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["settings"] != settings or config["run_name"] != name:
            raise ValueError("골든 셋, 인덱스 또는 실행 설정이 달라졌습니다. 새 실험명을 사용하세요.")
        records = _read_responses(responses_path, questions)
    else:
        records = {}

    pending = [
        qid for qid in questions if records.get(qid, {}).get("status") not in FINISHED
    ]
    if not pending:
        print("모든 문항이 완료되어 기존 결과를 사용합니다.")
        return records

    index = index_load_ms = None
    if oracle_contexts is None:
        start = perf_counter_ns()
        index = load_search_index(index_dir, retriever)
        if link_references and not has_articles(index):
            raise ValueError("참조 조항 연결에는 조문 정보가 있는 계층형 인덱스가 필요합니다.")
        index_load_ms = (perf_counter_ns() - start) / 1_000_000
    if not resume:
        config = {
            "run_name": name,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "question_count": len(questions),
            "settings": settings,
            "index_load_ms": index_load_ms,
        }
        directory.mkdir(parents=True)
        _write(config_path, json.dumps(config, ensure_ascii=False, indent=2))
        _write(responses_path, "")

    # 한 문항에 한 줄을 유지하고, 중간 기록을 갱신할 때는 해당 문항만 직렬화한다.
    lines = {
        qid: json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for qid, row in records.items()
    }

    def save(qid, status, trace):
        records[qid] = {"id": qid, "status": status, **trace}
        lines[qid] = json.dumps(records[qid], ensure_ascii=False, allow_nan=False) + "\n"
        _write(responses_path, "".join(lines.values()))

    with closing(Worker(index, TOP_K, timeout_s, link_references=link_references)) as worker:
        for qid in pending[:limit]:
            print(f"[{qid}] 실행 중", flush=True)
            context = None if oracle_contexts is None else oracle_contexts[qid]
            status, trace = worker.generate(
                questions[qid], lambda data: save(qid, "running", data), context=context,
            )
            fatal = status == "fatal"
            if fatal:
                status = "execution_error"
            save(qid, status, trace)
            print(f"[{qid}] {status} ({trace['timings_ms']['total']} ms)", flush=True)
            if fatal:
                error = trace["error"]
                raise RuntimeError(f"{qid}에서 중단했습니다. {error['stage']} / {error['type']}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="골든 셋 문항별 답변과 검색 기록을 저장합니다.")
    parser.add_argument("--run", required=True, help="results 아래의 실험명")
    parser.add_argument("--resume", action="store_true", help="같은 설정으로 미완료 문항만 실행")
    parser.add_argument("--limit", type=int, help="이번에 실행할 최대 문항 수")
    parser.add_argument("--link-references", action="store_true", help="참조 조항 자동 연결")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--retriever", choices=RETRIEVERS, default="vector")
    args = parser.parse_args()
    try:
        records = run(args.run, resume=args.resume, limit=args.limit, index_dir=args.index_dir,
                      link_references=args.link_references, retriever=args.retriever)
    except KeyboardInterrupt:
        raise SystemExit("실행을 중단했습니다. --resume으로 재개할 수 있습니다.") from None
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        raise SystemExit(str(exc) or "평가 프로세스가 예기치 않게 종료됐습니다.") from None
    counts = Counter(row["status"] for row in records.values())
    print(f"답변 {counts['completed']}건, 시간 초과 {counts['timeout']}건, 오류 {counts['execution_error']}건")
    print(f"저장 위치: {RESULTS / args.run}")
    if counts["execution_error"]:
        raise SystemExit("미완료 문항이 있습니다. 오류를 해결한 후 --resume으로 재개하세요.")


if __name__ == "__main__":
    main()
