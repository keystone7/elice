"""저장된 응답을 골든 셋 순서로 채점하고 단계별 결과를 같은 문항에 기록한다."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from evaluation import metrics, runner
from evaluation.client import JudgeRequestError, judge_settings
from evaluation.judges import correctness, faithfulness, readability, refusal


PRIMARY_STAGES = {
    "faithfulness": faithfulness,
    "correctness": correctness,
}
# 독립 실행과 과거 호출 기록 집계에만 이전 가독성 단계를 남긴다.
STAGES = {**PRIMARY_STAGES, "readability": readability}


def _part_count(question: dict) -> int:
    criteria = question.get("criteria", {})
    # Q27·Q29는 세부 질문 배열 대신 독립적인 결론을 두 개씩 갖는다.
    return len(criteria.get("subquestions") or criteria.get("conclusion") or []) or 1


def _faithfulness_row(qid: str, stage: dict, question: dict) -> dict:
    row = {"id": qid, "faithfulness": stage, "verdict": None}
    if stage["status"] == "skipped":
        row["verdict"] = "non_critical_error"
    elif stage["passed"] is False:
        row["verdict"] = "critical_error"
    else:
        # 통과한 답변의 최종 정오는 다음 단계에서 결정한다. 채점 실패도 미확정이다.
        return row

    skip = {"status": "skipped", "reason": stage["reason"]}
    row["correctness"] = {
        **skip,
        "subquestions": [
            {"id": i, **skip} for i in range(1, _part_count(question) + 1)
        ],
    }
    row["readability"] = {"status": "skipped", "reason": "incorrect_answer"}
    return row


def _fingerprint(data: dict | list) -> str:
    content = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def _previous(path: Path, responses: dict[str, dict]) -> dict[str, dict]:
    results = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        row = json.loads(line)
        qid = row["id"]
        if qid in results or qid not in responses:
            raise ValueError(f"채점 기록의 문항 ID를 확인하세요. {qid}")
        if row["response_sha256"] != _fingerprint(responses[qid]):
            raise ValueError(f"{qid}의 응답이 변경됐습니다. 새 실험을 사용하세요.")
        if "faithfulness" not in row and "metrics" not in row:
            raise ValueError(f"{qid}의 채점 기록이 비어 있습니다.")
        if "metrics" in row and row["metrics"]["status"] not in {"completed", "skipped", "pending"}:
            raise ValueError(f"{qid}의 지표 계산 상태를 확인하세요.")
        if "faithfulness" in row and row["faithfulness"]["status"] not in {
            "completed", "skipped", "failed",
        }:
            raise ValueError(f"{qid}의 충실성 평가 상태를 확인하세요.")
        if "correctness" in row and row["correctness"]["status"] not in {
            "completed", "skipped", "failed", "needs_review",
        }:
            raise ValueError(f"{qid}의 정답 조건 평가 상태를 확인하세요.")
        if "readability" in row and row["readability"]["status"] not in {
            "completed", "skipped", "failed",
        }:
            raise ValueError(f"{qid}의 가독성 평가 상태를 확인하세요.")
        results[qid] = row
    return results


def _passed_faithfulness(record: dict) -> bool:
    if "faithfulness" not in record:
        return False
    prior = record["faithfulness"]
    if prior["status"] != "completed":
        return False
    claims = prior.get("unsupported_claims")
    expected_pass = claims == []
    if not isinstance(claims, list) or prior.get("passed") is not expected_pass:
        raise ValueError(f"{record['id']}의 충실성 판정과 근거 미충족 목록이 일치하지 않습니다.")
    return prior["passed"]


def _is_correct(record: dict) -> bool:
    prior = record.get("correctness", {})
    if not _passed_faithfulness(record) or prior.get("status") != "completed":
        return False
    verdict = prior.get("verdict")
    correct = verdict == "correct"
    if (
        verdict not in {"correct", "critical_error", "non_critical_error"}
        or verdict != record.get("verdict")
        or prior.get("passed") is not correct
    ):
        raise ValueError(f"{record['id']}의 정답 조건과 최종 판정이 일치하지 않습니다.")
    return correct


def retry_options(previous: dict, stage: str) -> dict:
    saved = previous.get(stage, {})
    if saved.get("status") == "failed" and saved.get("cross_check"):
        return {"previous": saved}
    return {}


def _store_result(stage: str, result: dict, previous: dict, question: dict, row: dict) -> dict:
    if stage == "faithfulness":
        updated = _faithfulness_row(row["id"], result, question)
        updated["response_sha256"] = _fingerprint(row)
        if "metrics" in previous:
            updated["metrics"] = previous["metrics"]
    elif stage == "correctness":
        updated = {**previous, "correctness": result, "verdict": result["verdict"]}
        if result["passed"] is False:
            updated["readability"] = {"status": "skipped", "reason": "incorrect_answer"}
    else:
        # 가독성 채점에 실패해도 1차 판정과 기존 채점 기록은 그대로 보존한다.
        updated = {**previous, "readability": result}
    if previous.get(stage, {}).get("status") == "failed":
        updated["previous_failures"] = [
            *previous.get("previous_failures", []), previous[stage]
        ]
    return updated


def _message(stage: str, result: dict) -> str:
    message = _result_message(stage, result)
    if check := result.get("cross_check"):
        votes = ", ".join(
            f"{role}={vote['decision'] or vote['status']}" for role, vote in check["votes"].items()
        )
        return f"{message} ({votes})"
    return message


def _result_message(stage: str, result: dict) -> str:
    if result.get("method") == refusal.RULE:
        if stage == "faithfulness":
            return "고정 거절문 · 사실 주장 없음 (Python)"
        return "고정 거절문 · " + ("정답" if result["passed"] else "비치명적 오답") + " (Python)"
    if result["status"] == "failed":
        return f"채점 실패 ({result['error']['type']})"
    if result["status"] == "needs_review":
        return "검수 대기 · " + result["review_reason"]
    if result["status"] == "skipped":
        return "시간 초과로 채점 생략"
    if stage == "readability":
        return (
            f"가독성 {result['total_score']}/{result['max_score']}점 "
            f"({result['normalized_score']:.2f}/100)"
        )
    if stage == "correctness":
        return {
            "correct": "정답",
            "critical_error": "치명적 오답",
            "non_critical_error": "비치명적 오답",
        }[result["verdict"]]
    if result["passed"]:
        return "충실성 통과 (정오 미확정)"
    return f"근거 없는 주장 {len(result['unsupported_claims'])}건 (치명적 오답)"


def _save(output: Path, questions: dict, records: dict) -> None:
    lines = (
        json.dumps(records[key], ensure_ascii=False, allow_nan=False) + "\n"
        for key in questions if key in records
    )
    runner._write(output, "".join(lines))


def _display_score(metric: dict) -> str:
    if metric["status"] == "pending":
        return "판정 대기"
    if metric["status"] == "skipped":
        return "제외"
    return f"{metric['score']:.2f}점"


def metric_settings(config: dict, pages: metrics.Pages) -> dict:
    settings = {
        "top_k": metrics.TOP_K, "precision_factor": metrics.PRECISION_FACTOR,
        "pages_sha256": _fingerprint(sorted(pages.items())),
    }
    if "metrics" in config and config["metrics"] != settings:
        raise ValueError("기준 원문 또는 지표 설정이 변경됐습니다. 새 실험을 사용하세요.")
    return settings


def _measure(
    output: Path, config: dict, questions: dict, responses: dict, records: dict,
    pending: list[str], dry_run: bool,
) -> None:
    if not pending:
        return
    pages = metrics.load_pages()
    settings = metric_settings(config, pages)

    for qid in pending:
        row = responses[qid]
        record = records.get(qid)
        if record is None:
            record = {"id": qid, "response_sha256": _fingerprint(row), "verdict": None}
        if (record["verdict"] == "correct") != _is_correct(record):
            raise ValueError(f"{qid}의 정답 판정 기록을 확인하세요.")
        try:
            result = metrics.calculate(questions[qid], row, record["verdict"], pages)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{qid}의 지표 계산 오류. {exc}") from exc
        if dry_run:
            print(f"[{qid}] {json.dumps(result, ensure_ascii=False, indent=2)}")
            continue
        records[qid] = {**record, "metrics": result}
        print(f"[{qid}] 근거 품질 {_display_score(result['evidence_quality'])}, "
              f"Recall@5 {_display_score(result['recall_at_5'])}, "
              f"Context Recall {_display_score(result['context_recall'])}")

    if not dry_run:
        if "metrics" not in config:
            config["metrics"] = settings
            runner._write(
                output.parent / "run_config.json", json.dumps(config, ensure_ascii=False, indent=2)
            )
        _save(output, questions, records)


def load_run(name: str, golden_set: Path, results_dir: Path) -> tuple[dict, dict, dict, dict]:
    """채점과 리포트에서 같은 골든 셋, 응답 및 판정 기록을 검증한다."""
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("실험명을 확인하세요.")
    directory = results_dir / name
    config_path = directory / "run_config.json"
    output = directory / "evaluations.jsonl"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config["run_name"] != name
            or config["settings"]["golden_set_sha256"] != runner._digest(golden_set)):
        raise ValueError("답변 수집 시 사용한 실험명과 골든 셋을 확인하세요.")
    responses = runner._read_responses(directory / "responses.jsonl", runner._questions(golden_set))
    questions = {q["id"]: q for q in json.loads(golden_set.read_text(encoding="utf-8"))}
    records = _previous(output, responses) if output.is_file() else {}
    return config, questions, responses, records


def stage_settings(stage: str, template: str, config: dict, questions: dict) -> dict:
    settings = judge_settings(template, primary=stage in PRIMARY_STAGES)
    if stage in PRIMARY_STAGES:
        settings["refusal_rule"] = refusal.RULE
    if stage == "correctness":
        settings["criteria_version"] = 1
        settings["subquestions"] = {
            key: correctness.subquestions(q) for key, q in questions.items()
            if _part_count(q) > 1
        }
    elif stage == "readability":
        settings["criteria_version"] = 1
        settings["summary_conciseness_weight"] = readability.SUMMARY_WEIGHT
    judges = config.get("judges", {})
    if stage in PRIMARY_STAGES:
        for name in PRIMARY_STAGES:
            if name in judges and judges[name].get("cross_check") != settings.get("cross_check"):
                raise ValueError("충실성과 정답 조건의 교차 검증 설정이 다릅니다. 새 실험을 사용하세요.")
    if stage in judges and judges[stage] != settings:
        raise ValueError("채점 모델, 주소, 프롬프트 또는 기준이 변경됐습니다. 새 실험을 사용하세요.")
    return settings


def _run(
    name: str, stage: str, *, ids: list[str] | None = None, limit: int | None = None,
    resume: bool = False, dry_run: bool = False,
    golden_set: Path = runner.GOLDEN_SET, results_dir: Path = runner.RESULTS,
) -> dict[str, dict]:
    if limit is not None and limit < 1:
        raise ValueError("실행할 문항 수는 1 이상이어야 합니다.")
    config, questions, responses, records = load_run(name, golden_set, results_dir)
    if stage == "metrics" and config["settings"].get("context_mode") == "oracle":
        raise ValueError("Oracle 실험에서는 근거 품질과 검색 지표를 계산하지 않습니다.")
    config_path = results_dir / name / "run_config.json"
    output = results_dir / name / "evaluations.jsonl"
    selected = set(responses if ids is None else ids)
    if not selected or selected - responses.keys():
        raise ValueError("선택한 문항의 응답이 없습니다. 답변 수집 결과를 확인하세요.")
    if stage in {"correctness", "readability"} and not output.is_file():
        raise FileNotFoundError("먼저 --stage faithfulness부터 순서대로 채점하세요.")
    if resume and not output.is_file():
        raise FileNotFoundError("재개할 채점 기록이 없습니다. 처음 실행할 때는 --resume을 빼세요.")
    if stage == "metrics":
        unfinished = {qid for qid in selected if responses[qid]["status"] not in runner.FINISHED}
        if unfinished:
            print(f"답변 수집이 끝나지 않은 {len(unfinished)}문항은 건너뜁니다.")
        selected -= unfinished
    elif stage != "faithfulness":
        prerequisite = _is_correct if stage == "readability" else _passed_faithfulness
        eligible = {
            qid for qid in selected if qid in records and prerequisite(records[qid])
        }
        if len(eligible) != len(selected):
            condition = "정답 판정" if stage == "readability" else "충실성 통과"
            print(f"{condition} 기록이 없는 {len(selected - eligible)}문항은 건너뜁니다.")
        selected = eligible
    existing = records if stage == "faithfulness" else selected
    if not resume and not dry_run and any(stage in records.get(qid, {}) for qid in existing):
        raise FileExistsError("해당 단계의 채점 기록이 있습니다. --resume으로 재개하세요.")

    pending = []
    for qid in questions:
        if qid not in selected:
            continue
        previous = records.get(qid, {}).get(stage)
        ready = (
            stage == "metrics" and previous is not None
            and previous["status"] == "pending" and records[qid]["verdict"] is not None
        )
        if previous is None or previous["status"] == "failed" or ready or (dry_run and not resume):
            pending.append(qid)
    pending = pending[:limit]
    if stage == "metrics":
        _measure(output, config, questions, responses, records, pending, dry_run)
        return records

    # 유실된 생성 입력이 있으면 유료 호출을 시작하기 전에 알린다.
    module = STAGES[stage]
    template = module.PROMPT_PATH.read_text(encoding="utf-8")
    for qid in pending:
        row = responses[qid]
        if row["status"] == "timeout":
            if dry_run:
                print(f"[{qid}] timeout")
            continue
        if stage in PRIMARY_STAGES and refusal.matches(row):
            if dry_run:
                print(f"[{qid}] {_message(stage, refusal.stage_record(stage, questions[qid]))}")
            continue
        try:
            if stage == "faithfulness":
                data = faithfulness.build_input(row)
            else:
                data = module.build_input(row, questions[qid])
                module.part_specs(data)
                prompt = correctness.build_prompt(data, template) if stage == "correctness" else template
                if dry_run:
                    print(f"[{qid}] {prompt}")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{qid}의 채점 입력 오류. {exc}") from exc
        if dry_run:
            print(f"[{qid}] {json.dumps(data, ensure_ascii=False, indent=2)}")
    if dry_run:
        return records

    if any(responses[qid]["status"] == "completed" for qid in pending):
        settings = stage_settings(stage, template, config, questions)
        judges = config.setdefault("judges", {})
        if stage not in judges:
            judges[stage] = settings
            runner._write(config_path, json.dumps(config, ensure_ascii=False, indent=2))

    for qid in pending:
        row = responses[qid]
        fatal = None
        if row["status"] == "timeout":
            result = {"status": "skipped", "reason": "timeout"}
        elif stage in PRIMARY_STAGES and refusal.matches(row):
            result = refusal.stage_record(stage, questions[qid])
        else:
            retry = retry_options(records.get(qid, {}), stage)
            try:
                if stage == "faithfulness":
                    call = faithfulness.evaluate(row, prompt=template, **retry)
                else:
                    call = module.evaluate(row, questions[qid], template=template, **retry)
            except JudgeRequestError as exc:
                fatal = exc
                call = exc.record
            if stage == "readability":
                result = readability.stage_record(call, questions[qid]["question_type"])
            else:
                result = module.stage_record(call)

        records[qid] = _store_result(stage, result, records.get(qid, {}), questions[qid], row)
        _save(output, questions, records)
        print(f"[{qid}] {_message(stage, result)}", flush=True)
        if fatal is not None:
            raise fatal
    return records


def run_faithfulness(name: str, **options) -> dict[str, dict]:
    return _run(name, "faithfulness", **options)


def run_correctness(name: str, **options) -> dict[str, dict]:
    return _run(name, "correctness", **options)


def run_readability(name: str, **options) -> dict[str, dict]:
    return _run(name, "readability", **options)


def run_metrics(name: str, **options) -> dict[str, dict]:
    return _run(name, "metrics", **options)


def main() -> None:
    parser = argparse.ArgumentParser(description="저장한 응답을 채점하거나 근거 품질과 검색 지표를 계산합니다.")
    parser.add_argument("--run", required=True, help="답변을 수집한 실험명")
    parser.add_argument("--stage", required=True, choices=[*STAGES, "metrics"])
    parser.add_argument("--ids", nargs="+", help="선택할 문항 ID 목록")
    parser.add_argument("--limit", type=int, help="처리할 최대 문항 수")
    parser.add_argument("--resume", action="store_true", help="미완료 문항부터 재개")
    parser.add_argument("--dry-run", action="store_true", help="호출과 저장 없이 채점 입력 또는 계산 결과 출력")
    args = parser.parse_args()
    try:
        records = _run(
            args.run, args.stage, ids=args.ids, limit=args.limit,
            resume=args.resume, dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        raise SystemExit("채점을 중단했습니다.") from None
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    if not args.dry_run:
        statuses = [row[args.stage]["status"] for row in records.values() if args.stage in row]
        if "failed" in statuses:
            raise SystemExit("채점 실패 문항이 있습니다. --resume으로 재개하세요.")
        print(f"{args.stage} 누적 완료 {statuses.count('completed')}건, "
              f"생략 {statuses.count('skipped')}건, 검수 대기 {statuses.count('needs_review')}건, "
              f"판정 대기 {statuses.count('pending')}건")


if __name__ == "__main__":
    main()
