"""골든 셋 응답 수집부터 리포트 저장까지 같은 실험에서 순서대로 실행한다."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from evaluation import aggregate, judge, metrics, report, runner
from evaluation import oracle as oracle_context
from evaluation.judges import refusal
from app.config import LINK_REFERENCES, RETRIEVER
from app.references import POLICY
from app.retriever import RETRIEVERS, add_search_arguments


def _check_retriever(retriever: str, *, skip_search: bool, config: dict | None = None) -> None:
    if retriever not in RETRIEVERS or (skip_search and retriever != "vector"):
        raise ValueError("--retriever 옵션은 검색을 실행하는 실험에서만 사용할 수 있습니다.")
    if config and not skip_search and config["settings"].get("retriever", "vector") != retriever:
        raise ValueError(f"{config['run_name']}과 --retriever 옵션이 일치하지 않습니다.")


def _next_step(response: dict, record: dict, *, oracle: bool = False) -> str | None:
    """이번 실행에서 자동으로 처리할 수 있는 첫 단계를 찾는다."""
    if response.get("status") not in runner.FINISHED:
        return "response"
    if record.get("faithfulness", {}).get("status") in {None, "failed"}:
        return "faithfulness"
    if judge._passed_faithfulness(record):
        if record.get("correctness", {}).get("status") in {None, "failed"}:
            return "correctness"
    if oracle:
        return None
    status = record.get("metrics", {}).get("status")
    if status is None or (status == "pending" and record["verdict"] is not None):
        return "metrics"
    return None  # 검수 대기 문항은 재채점하지 않는다.


def run(
    name: str, *, resume: bool = False, limit: int | None = None, dry_run: bool = False,
    golden_set: Path = runner.GOLDEN_SET, results_dir: Path = runner.RESULTS,
    index_dir: Path = runner.INDEX_DIR, oracle: bool = False, regrade_from: str | None = None,
    link_references: bool = False, retriever: str = "vector",
) -> dict:
    _check_retriever(retriever, skip_search=oracle or bool(regrade_from))
    if link_references and (oracle or regrade_from):
        raise ValueError("참조 조항 연결은 검색을 실행하는 실험에서만 사용할 수 있습니다.")
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("실험명을 확인하세요.")
    if limit is not None and limit < 1:
        raise ValueError("실행할 문항 수는 1 이상이어야 합니다.")
    directory = results_dir / name
    if regrade_from and resume:
        raise ValueError("재채점 재개 시 새 실험명과 --resume만 사용하세요.")
    if resume:
        config, questions, responses, records = judge.load_run(name, golden_set, results_dir)
        _check_retriever(retriever, skip_search=bool(config.get("regrade_from")), config=config)
        if not config.get("regrade_from") and config["settings"].get("reference_linking") != (
            POLICY if link_references else None
        ):
            raise ValueError("기존 실험과 --link-references 옵션이 일치하지 않습니다.")
        if config.get("regrade_from"):
            oracle = config["settings"].get("context_mode") == "oracle"
        elif (config["settings"].get("context_mode") == "oracle") != oracle:
            raise ValueError("기존 실험과 --oracle 옵션이 일치하지 않습니다.")
    elif regrade_from:
        if directory.exists():
            raise FileExistsError("재채점 결과는 새 실험명에 저장하세요.")
        original, questions, responses, _ = judge.load_run(regrade_from, golden_set, results_dir)
        oracle = original["settings"].get("context_mode") == "oracle"
        config = {
            "run_name": name, "started_at": datetime.now(timezone.utc).isoformat(),
            "regrade_from": regrade_from, "responses_sha256": judge._fingerprint(responses),
            "question_count": len(questions), "settings": original["settings"],
            "index_load_ms": original.get("index_load_ms"),
        }
        records = {}
    else:
        if directory.exists():
            raise FileExistsError("이미 있는 실험입니다. 다른 이름을 쓰거나 --resume으로 재개하세요.")
        runner._questions(golden_set)
        questions = {q["id"]: q for q in json.loads(golden_set.read_text(encoding="utf-8"))}
        config, responses, records = {}, {}, {}

    if config.get("regrade_from") and (
        responses.keys() != questions.keys()
        or any(row["status"] not in runner.FINISHED for row in responses.values())
        or config["responses_sha256"] != judge._fingerprint(responses)
    ):
        raise ValueError("재채점에는 변경되지 않은 전체 응답이 필요합니다.")

    contexts = None
    if oracle and not config.get("regrade_from"):
        contexts = oracle_context.build_contexts(questions, metrics.load_pages())
        print(f"Oracle 원문 확인 완료. 근거가 있는 문항 {sum(map(bool, contexts.values()))}개")
    # 단계마다 limit를 따로 적용하면 각 단계가 서로 다른 문항을 처리할 수 있다.
    plan = {}
    for qid in questions:
        step = _next_step(responses.get(qid, {}), records.get(qid, {}), oracle=oracle)
        if step:
            plan[qid] = step
            if limit is not None and len(plan) == limit:
                break
    print(f"이번 실행 대상 {len(plan)}문항 / 전체 {len(questions)}문항")
    if dry_run:
        print("문항별 시작 단계 (모델 호출 및 파일 변경 없음)")
        for qid, step in plan.items():
            detail = f" (원문 조각 {len(contexts[qid])}개)" if contexts else ""
            if step in judge.PRIMARY_STAGES and refusal.matches(responses.get(qid, {})):
                detail = " (고정 거절문 · Python)"
            print(f"[{qid}] {step}{detail}")
        return plan

    # 유료 호출 전에 채점 설정과 기존 실험의 원문 버전을 확인한다.
    if any(
        step != "metrics" and responses.get(qid, {}).get("status") != "timeout"
        for qid, step in plan.items()
    ):
        for stage, module in judge.PRIMARY_STAGES.items():
            template = module.PROMPT_PATH.read_text(encoding="utf-8")
            judge.stage_settings(stage, template, config, questions)
        if not oracle:
            pages = metrics.load_pages()
            judge.metric_settings(config, pages)
            for qid in plan:
                try:
                    metrics.resolve_locations(questions[qid], pages)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{qid}의 원문 위치 오류. {exc}") from exc

    options = {"golden_set": golden_set, "results_dir": results_dir}
    if regrade_from:
        directory.mkdir(parents=True)
        runner._write(directory / "run_config.json", json.dumps(config, ensure_ascii=False, indent=2))
        judge._save(directory / "responses.jsonl", questions, responses)
    # 수집기는 같은 골든 셋 순서로 실행 오류와 미수집 문항부터 선택한다.
    count = sum(step == "response" for step in plan.values())
    stages = [
        ("근거 충실성", judge.run_faithfulness),
        ("정답 조건", judge.run_correctness),
    ]
    if not oracle:
        stages.append(("근거 품질, Recall@5, Context Recall", judge.run_metrics))
    total = len(stages) + 2
    if count:
        print(f"[1/{total}] 답변 수집 {count}문항", flush=True)
        responses = runner.run(
            name, resume=resume, limit=count, index_dir=index_dir, oracle_contexts=contexts,
            link_references=link_references, retriever=retriever, **options,
        )

    # 일시적인 API 오류로 답변 수집이 끝나지 않은 문항은 다음 실행으로 넘긴다.
    ids = [qid for qid in plan if responses[qid]["status"] in runner.FINISHED]
    if ids:
        for index, (title, execute) in enumerate(stages, 2):
            print(f"[{index}/{total}] {title}", flush=True)
            execute(name, ids=ids, resume=(directory / "evaluations.jsonl").is_file(), **options)

    print(f"[{total}/{total}] 리포트 생성", flush=True)
    result = report.run(name, **options)
    report.print_summary(result, directory / "report.json")
    return result


def _limit_reached(result: dict, limit: int | None) -> bool:
    return limit is not None and all(
        issue.endswith((".missing", ".pending"))
        for issues in result["incomplete"].values() for issue in issues
    )


def run_three(
    name: str, *, resume: bool = False, limit: int | None = None, dry_run: bool = False,
    golden_set: Path = runner.GOLDEN_SET, results_dir: Path = runner.RESULTS,
    index_dir: Path = runner.INDEX_DIR, oracle: bool = False,
    link_references: bool = False, retriever: str = "vector",
) -> dict | None:
    """각 회차를 독립 실행하고 세 회차가 모두 끝난 뒤에만 집계한다."""
    _check_retriever(retriever, skip_search=oracle)
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("실험명을 확인하세요.")
    if limit is not None and limit < 1:
        raise ValueError("실행할 문항 수는 1 이상이어야 합니다.")
    names = [name, f"{name}_2", f"{name}_3"]
    existing = [n for n in names if (results_dir / n).exists()]
    if existing and not resume:
        raise FileExistsError(f"이미 있는 실험입니다. {', '.join(existing)}. 새 이름이나 --resume을 사용하세요.")
    if resume and name not in existing:
        raise FileNotFoundError(f"재개할 첫 회차가 없습니다. {name}")

    # 앞 회차를 유료로 실행하기 전에 뒤 회차의 충돌과 설정 변경을 확인한다.
    saved = {}
    complete = set()
    for n in existing:
        config, questions, responses, records = judge.load_run(n, golden_set, results_dir)
        if config.get("regrade_from"):
            raise ValueError(f"{n}은 재채점본입니다. 독립 실행 세 회차가 필요합니다.")
        _check_retriever(retriever, skip_search=oracle, config=config)
        if (config["settings"].get("context_mode") == "oracle") != oracle:
            raise ValueError(f"{n}과 --oracle 옵션이 일치하지 않습니다.")
        if config["settings"].get("reference_linking") != (POLICY if link_references else None):
            raise ValueError(f"{n}과 --link-references 옵션이 일치하지 않습니다.")
        saved[n] = config
        if not report.build_report(config, questions, responses, records)["incomplete"]:
            complete.add(n)
    if saved and len(complete) < 3 and not dry_run:
        pages = metrics.load_pages()
        contexts = oracle_context.build_contexts(questions, pages) if oracle else None
        settings = runner._settings(golden_set, index_dir, runner.TIMEOUT_S, oracle_contexts=contexts,
                                    link_references=link_references, retriever=retriever)
        for n, config in saved.items():
            if config["settings"] != settings:
                raise ValueError(f"{n}의 인덱스 또는 실행 설정이 달라졌습니다. 새 실험명을 사용하세요.")
            for stage, module in judge.PRIMARY_STAGES.items():
                judge.stage_settings(stage, module.PROMPT_PATH.read_text(encoding="utf-8"), config, questions)
            if not oracle:
                judge.metric_settings(config, pages)

    for i, n in enumerate(names, 1):
        print(f"\n[{i}/3회차] {n}", flush=True)
        if n in complete:
            # 마지막 채점 직후 중단됐다면 미완료 상태로 남은 리포트만 갱신한다.
            path = results_dir / n / "report.json"
            previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            if not dry_run and previous.get("status") != "completed":
                report.run(n, golden_set=golden_set, results_dir=results_dir)
            print("이미 완료된 회차입니다.")
            continue
        result = run(n, resume=n in saved, limit=limit, dry_run=dry_run, oracle=oracle,
                     index_dir=index_dir, golden_set=golden_set, results_dir=results_dir,
                     link_references=link_references, retriever=retriever)
        if dry_run:
            continue
        if not result["incomplete"]:
            complete.add(n)
        elif not _limit_reached(result, limit):
            raise RuntimeError(f"{n}의 report.json에서 미완료 문항을 확인한 뒤 --resume으로 재개하세요.")
    if dry_run:
        print("세 회차 완료 후 문항별 다수결과 보조 지표를 집계합니다.")
        return None
    if len(complete) < 3:
        print("지정한 분량을 마쳤습니다. --repeat 3 --resume으로 나머지 문항을 실행하세요.")
        return None
    result = aggregate.run(names, golden_set=golden_set, results_dir=results_dir)
    print("\n[3회 종합 결과]")
    aggregate.print_summary(result)
    print("저장 위치", results_dir / name / "aggregate.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="답변 수집, 채점, 지표 계산과 리포트 생성을 실행합니다.")
    parser.add_argument("--run", help="results 아래의 실험명 (Oracle 기본값 oracle_context)")
    parser.add_argument("--golden-set", type=Path, default=runner.GOLDEN_SET, help="실험에 사용할 골든 셋")
    parser.add_argument("--repeat", type=int, choices=(1, 3), default=1,
                        help="3이면 같은 설정으로 세 번 실행하고 자동 집계 (기본 1)")
    parser.add_argument("--regrade-from", help="기존 실험의 답변과 검색 결과를 새 실험명으로 재채점")
    parser.add_argument("--oracle", action="store_true", help="검색 대신 골든 셋의 원문만 생성기에 전달")
    add_search_arguments(parser)
    parser.set_defaults(retriever=None, link_references=None)
    parser.add_argument("--resume", action="store_true", help="기존 실험의 미완료 작업만 재개")
    parser.add_argument("--limit", type=int, help="이번 실행에서 회차별로 처리할 최대 문항 수")
    parser.add_argument("--dry-run", action="store_true", help="실행할 문항과 시작 단계만 출력")
    args = parser.parse_args()
    # Oracle과 재채점은 검색을 건너뛴다. 명시한 옵션은 기존 검증을 거친다.
    skip_search = args.oracle or bool(args.regrade_from)
    if args.retriever is None:
        args.retriever = "vector" if skip_search else RETRIEVER
    if args.link_references is None:
        args.link_references = False if skip_search else LINK_REFERENCES
    try:
        if args.regrade_from and (not args.run or args.oracle):
            parser.error("--regrade-from에는 새 --run 이름이 필요하며 Oracle 여부는 자동으로 확인합니다.")
        if not args.run and not args.oracle:
            parser.error("일반 실험에는 --run이 필요합니다.")
        if args.repeat == 3:
            if args.regrade_from:
                parser.error("--repeat 3은 독립 실행이므로 --regrade-from과 함께 쓸 수 없습니다.")
            run_three(args.run or "oracle_context", oracle=args.oracle, index_dir=args.index_dir,
                      resume=args.resume, limit=args.limit, dry_run=args.dry_run,
                      link_references=args.link_references, retriever=args.retriever, golden_set=args.golden_set)
            return
        result = run(args.run or "oracle_context", oracle=args.oracle, index_dir=args.index_dir,
                     resume=args.resume, limit=args.limit, dry_run=args.dry_run,
                     regrade_from=args.regrade_from, link_references=args.link_references,
                     retriever=args.retriever, golden_set=args.golden_set)
    except KeyboardInterrupt:
        raise SystemExit("실행을 중단했습니다. --resume으로 재개할 수 있습니다.") from None
    except (OSError, ValueError, RuntimeError, EOFError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc) or "평가 실행이 중단됐습니다.") from None
    if args.dry_run or not result["incomplete"]:
        return
    if _limit_reached(result, args.limit):
        print("지정한 분량을 마쳤습니다. --resume으로 나머지 문항을 실행하세요.")
        return
    raise SystemExit("report.json의 incomplete에서 실행 오류와 검수 대기 문항을 확인하세요.")


if __name__ == "__main__":
    main()
