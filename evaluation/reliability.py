"""기존 답변을 고정하고 1차 판정 일관성 또는 충실성 근거 제거 실험을 실행한다."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation import ablation, alignment, client, judge, metrics, runner
from evaluation.judges import correctness, faithfulness, refusal


def _write(path: Path, value: dict) -> None:
    runner._write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _inputs(config, questions, responses, baseline, templates):
    """유료 호출 전에 1회차와 동일한 지침·질문·답변·청크로 재구성되는지 대조한다."""
    if questions.keys() != responses.keys() or questions.keys() != baseline.keys():
        raise ValueError("골든 셋 전체의 응답과 최초 채점이 필요합니다.")
    for stage, template in templates.items():
        if hashlib.sha256(template.encode()).hexdigest() != config["judges"][stage]["prompt_version"]:
            raise ValueError(f"{stage} 프롬프트가 최초 평가와 다릅니다.")
    inputs = {}
    for qid, question in questions.items():
        row, record = responses[qid], baseline[qid]
        if row["status"] not in runner.FINISHED:
            raise ValueError(f"{qid}의 답변 수집이 미완료입니다.")
        timeout = row["status"] == "timeout"
        alignment._machine_result(record, timeout)
        if timeout:
            continue
        if record["faithfulness"].get("method") == refusal.RULE:
            if not refusal.matches(row) or record["correctness"].get("method") != refusal.RULE:
                raise ValueError(f"{qid}의 고정 거절문 판정과 응답이 다릅니다.")
            continue
        inputs[qid] = {}
        for stage, prompt in templates.items():
            if stage == "faithfulness":
                data = faithfulness.build_input(row)
                parts = None
            else:
                data = correctness.build_input(row, question)
                parts = correctness.part_specs(data)
                prompt = correctness.build_prompt(data, prompt)
            inputs[qid][stage] = dict(prompt=prompt, data=data, parts=parts)
            # 이전 회차에서 충실성에 실패했다면 정답 조건 호출 기록은 없다.
            if stage == "correctness" and not judge._passed_faithfulness(record):
                continue
            saved = record[stage]
            expected = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ]
            if saved["messages"] != expected or saved["model"] != config["judges"][stage]["model"]:
                raise ValueError(f"{qid}의 {stage} 입력 또는 모델이 최초 평가와 다릅니다.")
    return inputs


def _next(record: dict, consistency: bool) -> str | None:
    if record.get("faithfulness", {}).get("status") in (None, "failed"):
        return "faithfulness"
    if consistency and judge._passed_faithfulness(record):
        if record.get("correctness", {}).get("status") in (None, "failed"):
            return "correctness"
    return None


def _rate(items: list[dict]) -> dict:
    complete = [item for item in items if item["success"] is not None]
    count = sum(item["success"] for item in complete)
    return {
        "total": len(items), "completed": len(complete), "successes": count,
        "percent": 100 * count / len(items) if items and len(items) == len(complete) else None,
    }


def _preview(row: dict, audit: dict) -> None:
    """앞뒤 문맥과 중복 근거를 사람이 함께 확인할 수 있도록 원문에 삭제 구간을 표시한다."""
    print("질문", row["question"])
    print("답변", row["response"]["answer"])
    for doc in faithfulness.build_input(row)["chunks"]:
        text = doc["text"]
        chunk = next(c for c in row["chunks"] if c["rank"] == doc["id"])
        for span in reversed(audit["removed"]):
            if span["id"] == doc["id"]:
                start = span["offset"] if "offset" in span else span["start"] - chunk["start"]
                end = start + len(span["text"])
                text = text[:start] + "[[" + text[start:end] + "]]" + text[end:]
        print(f"청크 {doc['id']} ([[ ]] 안을 제거)\n{text}\n")


def _report(baseline, trials, ids, audit):
    items = []
    for qid in ids:
        first = baseline[qid]
        records = [first, *(trial.get(qid, {}) for trial in trials.values())]
        if audit:
            decisions = []
            for record in records:
                stage = record.get("faithfulness", {})
                decisions.append({k: stage.get(k) for k in (
                    "status", "passed", "has_factual_claim", "unsupported_claims", "error"
                )})
            before, after = decisions
            success = None
            if after["status"] == "completed":
                success = before["passed"] is True and after["passed"] is False
            items.append({**audit[qid], "before": before, "after": after, "success": success})
        else:
            timeout = first["faithfulness"].get("reason") == "timeout"
            fixed = first["faithfulness"].get("method") == refusal.RULE
            rounds = []
            for record in records:
                if timeout or fixed or record.get("verdict") is not None:
                    rounds.append(alignment._machine_result(first if timeout or fixed else record, timeout))
                else:
                    step = record.get("correctness", record.get("faithfulness", {}))
                    rounds.append({"verdict": None, "status": step.get("status", "pending"),
                                   "review_reason": step.get("review_reason"), "error": step.get("error")})
            verdicts = [item["verdict"] for item in rounds]
            success = None if None in verdicts else len(set(verdicts)) == 1
            items.append({"id": qid, "timeout": timeout, "fixed_refusal": fixed,
                          "rounds": rounds, "success": success})

    calls = []
    for trial in trials.values():
        for record in trial.values():
            for step in [record.get("faithfulness", {}), record.get("correctness", {}),
                         *record.get("previous_failures", [])]:
                calls.extend(step.get("api_calls", []))
    summary = _rate(items)
    report = {
        "status": "completed" if summary["percent"] is not None else "incomplete",
        "summary": summary,
        "additional_usage": {"calls": len(calls), **client._total_usage(calls)},
        "pending": [i["id"] for i in items if i["success"] is None],
        "failures": [i["id"] for i in items if i["success"] is False],
        "items": items,
    }
    if not audit:
        report["without_timeout"] = _rate([item for item in items if not item["timeout"]])
        report["model_only"] = _rate([item for item in items
                                      if not item["timeout"] and not item["fixed_refusal"]])
    return report


def run(
    name: str, experiment: str, *, plan: Path | None = None,
    resume: bool = False, dry_run: bool = False, preview: bool = False,
    limit: int | None = None, golden_set: Path = runner.GOLDEN_SET,
    results_dir: Path = runner.RESULTS,
) -> dict:
    if experiment not in ("consistency", "ablation") or (limit is not None and limit < 1):
        raise ValueError("실험 종류와 실행할 문항 수를 확인하세요.")
    consistency = experiment == "consistency"
    if consistency and (plan or preview):
        raise ValueError("--plan과 --preview는 ablation 전용입니다.")
    dry_run = dry_run or preview
    config, questions, responses, baseline = judge.load_run(name, golden_set, results_dir)
    directory = results_dir / name / "reliability" / experiment
    manifest = directory / "experiment.json"
    stages = ["faithfulness", "correctness"] if consistency else ["faithfulness"]
    templates = {s: judge.STAGES[s].PROMPT_PATH.read_text(encoding="utf-8") for s in stages}
    inputs = _inputs(config, questions, responses, baseline, templates)
    audit = {}
    if not consistency:
        pages = metrics.load_pages()
        judge.metric_settings(config, pages)
        for target in ablation.load_plan(plan or ablation.DEFAULT_PLAN):
            k = target.id
            if k not in inputs:
                raise ValueError(f"{k}의 완료된 답변이 없습니다.")
            data, audit[k] = ablation.prepare(target, questions[k], responses[k], pages)
            inputs[k]["faithfulness"]["data"] = data
            print(f"[{k}] {target.fact_id} {target.claim} (제거 범위 {len(audit[k]['removed'])}개)")
            if preview:
                _preview(responses[k], audit[k])

    settings = {
        "experiment": experiment, "run_name": name, "version": 1,
        "config_sha256": judge._fingerprint(config),
        "responses_sha256": judge._fingerprint(responses),
        "evaluations_sha256": judge._fingerprint(baseline),
        "judges": {s: config["judges"][s] for s in stages}, "targets": audit,
    }
    if resume:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["settings"] != settings:
            raise ValueError("기준 실험 또는 근거 제거 계획이 변경되어 재개할 수 없습니다.")
    elif directory.exists() and not dry_run:
        raise FileExistsError("이미 시작한 실험입니다. --resume으로 이어서 실행하세요.")

    ids = list(questions if consistency else audit)
    files = ("round_2", "round_3") if consistency else ("without_evidence",)
    trials = {}
    tasks = []
    for label in files:
        path = directory / f"{label}.jsonl"
        records = judge._previous(path, responses) if resume and path.exists() else {}
        trials[label] = records
        for k in ids:
            if k in inputs and _next(records.get(k, {}), consistency):
                tasks.append((label, k))
    limited = limit is not None and limit < len(tasks)
    tasks = tasks[:limit]
    print(f"이번 실행 대상 {len(tasks)}건 (회차별 문항 기준)")
    if dry_run:
        print("모델 호출 및 파일 변경 없음")
        return {"tasks": tasks, "targets": audit}

    if tasks:
        for stage in stages:
            judge.stage_settings(stage, templates[stage], config, questions)
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
        _write(manifest, {"started_at": datetime.now(timezone.utc).isoformat(), "settings": settings})

    partial = False
    try:
        for label, k in tasks:
            records = trials[label]
            while stage := _next(records.get(k, {}), consistency):
                fatal = None
                try:
                    retry = judge.retry_options(records.get(k, {}), stage)
                    call = client.call_judge(stage, **inputs[k][stage], **retry)
                except client.JudgeRequestError as exc:
                    fatal, call = exc, exc.record
                step = judge.STAGES[stage].stage_record(call)
                updated = judge._store_result(
                    stage, step, records.get(k, {}), questions[k], responses[k],
                )
                if not consistency:
                    # 근거 제거 후의 충실성 실패는 RAG 시스템의 오답 판정에 쓰지 않는다.
                    for field in ("correctness", "verdict", "readability"):
                        updated.pop(field, None)
                records[k] = updated
                judge._save(directory / f"{label}.jsonl", questions, records)
                print(f"[{label} {k}] {judge._message(stage, step)}", flush=True)
                if fatal:
                    raise fatal
                if step["status"] != "completed":
                    break
        partial = limited and all(
            record.get(stage, {}).get("status") not in ("failed", "needs_review")
            for trial in trials.values() for record in trial.values() for stage in stages
        )
    finally:
        report = _report(baseline, trials, ids, audit)
        if partial:
            report["status"] = "partial"
        _write(directory / "report.json", {"run_name": name, "experiment": experiment, **report})
    print(f"저장 위치 {directory / 'report.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="저장된 답변으로 평가 모델의 신뢰성을 검증합니다.")
    parser.add_argument("experiment", choices=["consistency", "ablation"])
    parser.add_argument("--run", required=True, dest="name", help="최초 채점이 완료된 실험명")
    parser.add_argument("--golden-set", type=Path, default=runner.GOLDEN_SET, help="실행 당시의 골든 셋")
    parser.add_argument("--plan", type=Path, help="근거 제거 대상 5건을 지정한 JSON")
    parser.add_argument("--preview", action="store_true", help="유료 호출 없이 원문에 제거 범위 표시")
    parser.add_argument("--dry-run", action="store_true", help="API 호출과 저장 없이 실행 계획 확인")
    parser.add_argument("--resume", action="store_true", help="이미 채점한 단계는 재사용")
    parser.add_argument("--limit", type=int, help="회차별 문항을 합쳐 이번에 처리할 최대 건수")
    args = parser.parse_args()
    try:
        report = run(**vars(args))
    except KeyboardInterrupt:
        raise SystemExit("중단했습니다. --resume으로 이어서 실행하세요.") from None
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    if args.dry_run or args.preview:
        return
    for key, label in (("summary", "전체"), ("without_timeout", "시간 초과 제외"),
                       ("model_only", "모델 채점만")):
        if key in report:
            rate = report[key]
            if rate["percent"] is not None:
                print(f"{label} {rate['successes']}/{rate['total']} ({rate['percent']:.2f}%)")
    if report["failures"]:
        print("판정 불일치 또는 근거 제거 검증 실패", *report["failures"])
    if report["status"] == "partial":
        print("지정한 분량을 마쳤습니다. --resume으로 이어서 실행하세요.")
    elif report["pending"]:
        raise SystemExit("미완료 문항이 있습니다. 실패는 --resume으로 재개하고 검수 대기는 기록을 확인하세요.")


if __name__ == "__main__":
    main()
