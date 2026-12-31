"""골든 셋 응답 수집부터 리포트 저장까지 같은 실험에서 순서대로 실행한다."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from evaluation import judge, metrics, report, runner
from evaluation import oracle as oracle_context
from evaluation.judges import refusal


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
) -> dict:
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("실험명을 확인하세요.")
    if limit is not None and limit < 1:
        raise ValueError("실행할 문항 수는 1 이상이어야 합니다.")
    directory = results_dir / name
    if regrade_from and resume:
        raise ValueError("재채점 재개 시 새 실험명과 --resume만 사용하세요.")
    if resume:
        config, questions, responses, records = judge.load_run(name, golden_set, results_dir)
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
        stages.append(("근거 품질과 Recall@5", judge.run_metrics))
    total = len(stages) + 2
    if count:
        print(f"[1/{total}] 답변 수집 {count}문항", flush=True)
        responses = runner.run(
            name, resume=resume, limit=count, index_dir=index_dir, oracle_contexts=contexts, **options,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="답변 수집, 채점, 지표 계산과 리포트 생성을 실행합니다.")
    parser.add_argument("--run", help="results 아래의 실험명 (Oracle 기본값 oracle_context)")
    parser.add_argument("--regrade-from", help="기존 실험의 답변과 검색 결과를 새 실험명으로 재채점")
    parser.add_argument("--oracle", action="store_true", help="검색 대신 골든 셋의 원문만 생성기에 전달")
    parser.add_argument("--index-dir", type=Path, default=runner.INDEX_DIR,
                        help="평가에 사용할 인덱스 폴더")
    parser.add_argument("--resume", action="store_true", help="기존 실험의 미완료 작업만 재개")
    parser.add_argument("--limit", type=int, help="이번 실행에서 처리할 최대 문항 수")
    parser.add_argument("--dry-run", action="store_true", help="실행할 문항과 시작 단계만 출력")
    args = parser.parse_args()
    try:
        if args.regrade_from and (not args.run or args.oracle):
            parser.error("--regrade-from에는 새 --run 이름이 필요하며 Oracle 여부는 자동으로 확인합니다.")
        if not args.run and not args.oracle:
            parser.error("일반 실험에는 --run이 필요합니다.")
        result = run(args.run or "oracle_context", oracle=args.oracle, index_dir=args.index_dir,
                     resume=args.resume, limit=args.limit, dry_run=args.dry_run,
                     regrade_from=args.regrade_from)
    except KeyboardInterrupt:
        raise SystemExit("실행을 중단했습니다. --resume으로 재개할 수 있습니다.") from None
    except (OSError, ValueError, RuntimeError, EOFError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc) or "평가 실행이 중단됐습니다.") from None
    if args.dry_run or not result["incomplete"]:
        return
    if args.limit and all(
        issue.endswith((".missing", ".pending"))
        for issues in result["incomplete"].values() for issue in issues
    ):
        print("지정한 분량을 마쳤습니다. --resume으로 나머지 문항을 실행하세요.")
        return
    raise SystemExit("report.json의 incomplete에서 실행 오류와 검수 대기 문항을 확인하세요.")


if __name__ == "__main__":
    main()
