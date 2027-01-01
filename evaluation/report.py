"""저장된 실험 한 건의 판정, 점수, 시간과 API 사용량을 집계한다."""

import argparse
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import fmean, median

from evaluation import judge, runner
from evaluation.client import _total_usage


WEIGHTS = {"evidence_quality": 0.5, "context_recall": 0.5}
METRICS = (*WEIGHTS, "recall_at_5")
VERDICTS = ("correct", "critical_error", "non_critical_error")


def _primary(response: dict, record: dict, issues: list[str]) -> tuple[str | None, set[str]]:
    status = response.get("status", "missing")
    if status not in runner.FINISHED:
        issues.append(f"response.{status}")
        return None, set()
    if status == "timeout":
        if record.get("verdict") not in (None, "non_critical_error"):
            raise ValueError("시간 초과 판정이 일치하지 않습니다.")
        return "non_critical_error", {"timeout"}

    for stage in ("faithfulness", "correctness"):
        step = record.get(stage, {})
        if step.get("status") != "completed":
            if record.get("verdict") is not None:
                raise ValueError("미완료 채점에 최종 판정이 있습니다.")
            issues.append(f"{stage}.{step.get('status', 'missing')}")
            return None, set()
        if stage == "faithfulness" and not judge._passed_faithfulness(record):
            if record.get("verdict") != "critical_error":
                raise ValueError("충실성 실패는 치명적 오답입니다.")
            return "critical_error", {"unsupported_claim"}

    judge._is_correct(record)  # 2단계의 통과 여부와 최종 판정의 일치 여부도 확인한다.
    causes = {
        error["type"]
        for part in record["correctness"]["subquestions"]
        for check in part["checks"]
        for error in check["errors"]
    }
    return record["verdict"], causes


def _item(q: dict, response: dict, record: dict, *, diagnostic: bool = False) -> dict:
    issues = []
    verdict, causes = _primary(response, record, issues)
    metrics = record.get("metrics", {})
    targets = {}
    if not diagnostic and q["evidence"] and response.get("status") in runner.FINISHED:
        if verdict == "correct":
            targets["evidence_quality"] = metrics.get("evidence_quality", {})
        # 초기 리포트는 최종 5개 점수만, 교체 실험은 최초 검색 점수를 별도로 저장했다.
        previous = metrics.get("recall_at_5", {})
        targets["recall_at_5"] = metrics.get("vector_recall_at_5", previous)
        targets["context_recall"] = metrics.get("context_recall", {})
        if "context_recall" not in metrics and len(response.get("chunks") or []) <= 5:
            targets["context_recall"] = previous

    scores = {}
    for name, step in targets.items():
        if step.get("status") != "completed":
            issues.append(f"{name}.{step.get('status', 'missing')}")
            continue
        value = step["score"]
        if type(value) not in (int, float) or not 0 <= value <= 100:
            raise ValueError(f"{name} 점수가 0~100 범위를 벗어났습니다.")
        scores[name] = value

    has_claim = record.get("faithfulness", {}).get("has_factual_claim")
    if causes & {"unsupported_claim", "false_claim"}:
        # 2단계에서 거짓 주장을 발견한 경우도 환각률 분모에 포함한다.
        has_claim = True
    details = {}
    if "initial_chunks" in response or "vector_chunks" in response:
        details["reference_count"] = sum("reference" in c for c in response["chunks"])
    if response.get("messages") and response.get("chunks") is not None:
        details["context_chunks"] = len(response["chunks"])
    for call in response.get("api_calls", []):
        if call.get("stage") == "llm_call" and call.get("usage"):
            details["generation_input_tokens"] = call["usage"].get("input_tokens")
    return {
        "id": q["id"], "question_type": q["question_type"],
        "difficulty": q["metadata"]["difficulty"], "expected_behavior": q["expected_behavior"],
        "verdict": verdict, "causes": sorted(causes), "scores": scores, "issues": issues,
        "has_factual_claim": has_claim,
        **details,
    }


def context_usage(items: list[dict]) -> dict:
    """토큰 사용량 미수신과 생성 전 시간 초과를 평균의 0값으로 처리하지 않는다."""
    usage = {}
    for key in ("context_chunks", "generation_input_tokens"):
        values = [i[key] for i in items if i.get(key) is not None]
        usage[key] = {"count": len(values), "mean": fmean(values) if values else None}
    return usage


def reference_summary(items: list[dict]) -> dict:
    """같은 검색의 연결 전후 점수가 모두 있는 시도만 비교한다."""
    pairs = [i for i in items if "reference_count" in i
             and {"context_recall", "recall_at_5"} <= i["scores"].keys()]
    changes = [(i["id"], i["scores"]["context_recall"] - i["scores"]["recall_at_5"]) for i in pairs]
    return {
        "linked_count": sum(i.get("reference_count", 0) > 0 for i in items),
        "added_chunks": sum(i.get("reference_count", 0) for i in items),
        "paired_count": len(pairs),
        "before": fmean(i["scores"]["recall_at_5"] for i in pairs) if pairs else None,
        "after": fmean(i["scores"]["context_recall"] for i in pairs) if pairs else None,
        "improved_ids": sorted({qid for qid, delta in changes if delta > 0}),
        "degraded_ids": sorted({qid for qid, delta in changes if delta < 0}),
    }


def _summary(items: list[dict], *, overall: bool = False, diagnostic: bool = False) -> dict:
    counts = Counter(item["verdict"] for item in items)
    complete = not any(item["issues"] for item in items)
    metrics = {}
    for key in (() if diagnostic else METRICS):
        values = [item["scores"][key] for item in items if key in item["scores"]]
        # 0건을 0점으로 환산하는 규칙은 전체 골든 셋의 평가가 끝난 경우에만 적용한다.
        mean = fmean(values) if values else (0 if overall and complete else None)
        metrics[key] = {"count": len(values), "mean": mean}
    result = {
        "total": len(items), **{key: counts[key] for key in VERDICTS},
        "unjudged": counts[None],
        "accuracy_pct": None if counts[None] else 100 * counts["correct"] / len(items),
        "metrics": metrics,
    }
    if overall:
        result["secondary_score"] = (
            sum(weight * metrics[key]["mean"] for key, weight in WEIGHTS.items())
            if complete and not diagnostic else None
        )
    return result


def _groups(items: list[dict], field: str, *, diagnostic: bool = False) -> dict:
    groups = defaultdict(list)
    for item in items:
        groups[item[field]].append(item)
    return {name: _summary(group, diagnostic=diagnostic) for name, group in groups.items()}


def _rate(numerator: int, denominator: int | None, complete: bool) -> dict:
    return {
        "numerator": numerator, "denominator": denominator,
        "percent": 100 * numerator / denominator if complete and denominator else None,
    }


def _diagnostics(items: list[dict]) -> dict:
    by_cause = defaultdict(list)
    for item in items:
        for cause in item["causes"]:
            by_cause[cause].append(item["id"])
    answered = [i for i in items if "timeout" not in i["causes"]]
    unknown = [i["id"] for i in answered if i["has_factual_claim"] is None]
    factual = None if unknown else sum(i["has_factual_claim"] for i in answered)
    hallucinated = set(by_cause.get("unsupported_claim", [])) | set(by_cause.get("false_claim", []))
    answerable = [i for i in items if i["expected_behavior"] in {"answer", "partial_answer"}]
    refusals = sum("over_refusal" in i["causes"] for i in answerable)
    return {
        "timeout_count": len(by_cause.get("timeout", [])),
        "unsupported_claim_count": len(by_cause.get("unsupported_claim", [])),
        "by_cause": {key: {"count": len(ids), "ids": ids} for key, ids in by_cause.items()},
        "hallucination_rate": _rate(
            len(hallucinated), factual, all(i["verdict"] for i in answered)
        ),
        "unknown_claim_ids": unknown,
        "over_refusal_rate": _rate(refusals, len(answerable), all(i["verdict"] for i in answerable)),
    }


def _time_stats(values: list[float | None]) -> dict:
    times = sorted(v for v in values if v is not None)
    return {
        "count": len(times), "total": sum(times) if times else None,
        "mean": fmean(times) if times else None, "median": median(times) if times else None,
        "p95": times[ceil(len(times) * 0.95) - 1] if times else None,
    }


def _resources(responses: dict, records: dict) -> dict:
    times = defaultdict(list)
    calls = defaultdict(list)
    for row in responses.values():
        for call in row.get("api_calls", []):
            calls[call["stage"]].append(call)
        if row["status"] not in runner.FINISHED:
            continue
        timing = row.get("timings_ms", {})
        times["response"].append(timing.get("total"))
        for group in ("retrieval", "generation"):
            for name, ms in timing.get(group, {}).items():
                times[f"{group}.{name}"].append(ms)

    for record in records.values():
        # 단계의 elapsed_ms에 이미 포함된 내부 재시도와 대기는 다시 더하지 않는다.
        stages = [*record.get("previous_failures", [])]
        stages.extend(record[name] for name in judge.STAGES if name in record)
        elapsed = []
        for stage in stages:
            if "stage" in stage and stage.get("elapsed_ms") is not None:
                times[stage["stage"]].append(stage["elapsed_ms"])
                elapsed.append(stage["elapsed_ms"])
            for call in stage.get("api_calls", []):
                calls[call["stage"]].append(call)
        metric_time = record.get("metrics", {}).get("elapsed_ms")
        times["metrics"].append(metric_time)
        if metric_time is not None:
            elapsed.append(metric_time)
        if elapsed:
            times["evaluation"].append(sum(elapsed))

    def usage(entries: list[dict]) -> dict:
        return {
            "calls": len(entries),
            "calls_without_usage": sum(not call.get("usage") for call in entries),
            **_total_usage(entries),
        }

    return {
        "timings_ms": {name: _time_stats(values) for name, values in times.items()},
        "api_usage": {
            "by_stage": {name: usage(entries) for name, entries in calls.items()},
            "total": usage([call for entries in calls.values() for call in entries]),
        },
    }


def _cross_checks(records: dict) -> list[dict]:
    checks = []
    for qid, record in records.items():
        for stage in judge.PRIMARY_STAGES:
            step = record.get(stage, {})
            if check := step.get("cross_check"):
                votes = {
                    role: vote["decision"] or vote["status"] for role, vote in check["votes"].items()
                }
                checks.append({
                    "id": qid, "stage": stage, "votes": votes,
                    "decision": votes.get(check["selected"], step["status"]),
                })
    return checks


def build_report(config: dict, questions: dict, responses: dict, records: dict) -> dict:
    diagnostic = config["settings"].get("context_mode") == "oracle"
    items = []
    for qid, q in questions.items():
        try:
            items.append(_item(q, responses.get(qid, {}), records.get(qid, {}), diagnostic=diagnostic))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{qid}의 집계 입력 오류. {exc}") from exc
    pending = {i["id"]: i["issues"] for i in items if i["issues"]}
    summary = _summary(items, overall=True, diagnostic=diagnostic)
    result = {
        "run_name": config["run_name"], "status": "incomplete" if pending else "completed",
        "settings": {
            "golden_set_sha256": config["settings"]["golden_set_sha256"],
            "timeout_s": config["settings"].get("timeout_s"),
            "top_k": config["settings"].get("top_k"),
            "generation_model": config["settings"].get("generation_model"),
            "embedding_model": config["settings"].get("embedding_model"),
            "judge_models": {key: v["model"] for key, v in config.get("judges", {}).items()},
            "metrics": config.get("metrics"), "weights": WEIGHTS,
        },
        "summary": summary,
        "ranking_key": None if pending or diagnostic else [
            summary["critical_error"], -summary["correct"], -summary["secondary_score"],
        ],
        "by_question_type": _groups(items, "question_type", diagnostic=diagnostic),
        "by_difficulty": _groups(items, "difficulty", diagnostic=diagnostic),
        "diagnostics": _diagnostics(items), "incomplete": pending,
        "index_load_ms": config.get("index_load_ms"),
        **_resources(responses, records),
        "questions": items,
    }
    result["diagnostics"]["context_usage"] = context_usage(items)
    if "retriever" in config["settings"]:
        result["settings"]["retriever"] = config["settings"]["retriever"]
        result["settings"]["bm25"] = config["settings"]["bm25"]
    if "fusion" in config["settings"]:
        result["settings"]["fusion"] = config["settings"]["fusion"]
    if "regrade_from" in config:
        result["regrade_from"] = config["regrade_from"]
    if "reference_linking" in config["settings"]:
        result["settings"]["reference_linking"] = config["settings"]["reference_linking"]
        result["diagnostics"]["reference_linking"] = reference_summary(items)
    if diagnostic:
        result["settings"].update(context_mode="oracle", weights=None)
        result["oracle"] = {
            "with_evidence": _summary(
                [item for item in items if questions[item["id"]]["evidence"]], diagnostic=True,
            ),
        }
    panel = config.get("judges", {}).get("faithfulness", {}).get("cross_check")
    if panel:
        result["settings"]["cross_check"] = panel
        result["cross_checks"] = _cross_checks(records)
    return result


def _compare_baseline(config: dict, current: dict, golden_set: Path, results_dir: Path) -> dict:
    if current["incomplete"]:
        return {"status": "pending"}
    try:
        baseline = judge.load_run("baseline_v2", golden_set, results_dir)
        previous = build_report(*baseline)
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "baseline_unavailable"}
    before = baseline[0]
    if (previous["incomplete"] or before["settings"].get("context_mode") == "oracle"
            or any(before["settings"].get(k) != config["settings"].get(k)
                   for k in ("generation_model", "generation_options", "system_prompt", "timeout_s"))
            or before["settings"].get("endpoint_sha256", {}).get("LLM_BASE_URL")
            != config["settings"].get("endpoint_sha256", {}).get("LLM_BASE_URL")
            or any(before.get("judges", {}).get(k) != v for k, v in config.get("judges", {}).items()
                   if k in judge.PRIMARY_STAGES)):
        return {"status": "baseline_incompatible"}
    old = {i["id"] for i in previous["questions"] if i["verdict"] == "correct"}
    new = {i["id"] for i in current["questions"] if i["verdict"] == "correct"}
    return {
        "status": "completed",
        "baseline_counts": {key: previous["summary"][key] for key in VERDICTS},
        "gained_correct": sorted(new - old), "lost_correct": sorted(old - new),
        "both_correct": sorted(old & new),
        "baseline_timeout_ids": previous["diagnostics"]["by_cause"].get("timeout", {}).get("ids", []),
    }


def run(
    name: str, *, golden_set: Path = runner.GOLDEN_SET, results_dir: Path = runner.RESULTS,
    dry_run: bool = False,
) -> dict:
    data = judge.load_run(name, golden_set, results_dir)
    report = build_report(*data)
    if "oracle" in report:
        report["oracle"]["comparison"] = _compare_baseline(data[0], report, golden_set, results_dir)
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if not dry_run:
        runner._write(results_dir / name / "report.json", content + "\n")
    return report


def print_summary(report: dict, path: Path) -> None:
    summary = report["summary"]
    print(f"전체 {summary['total']}문항, 정답 {summary['correct']}건, "
          f"치명적 오답 {summary['critical_error']}건, 비치명적 오답 {summary['non_critical_error']}건")
    for name, metric in summary["metrics"].items():
        mean = metric["mean"]
        score = f"{mean:.2f}점" if mean is not None else "미산출"
        print(f"{name} {score} ({metric['count']}건)")
    print(f"저장 위치 {path}")
    if "oracle" in report:
        diagnostic = report["oracle"]
        subset = diagnostic["with_evidence"]
        print(f"원문을 제공한 문항 중 정답 {subset['correct']}/{subset['total']}건")
        comparison = diagnostic["comparison"]
        if comparison["status"] == "completed":
            print(f"baseline_v2 대비 새 정답 {len(comparison['gained_correct'])}건, "
                  f"정답에서 오답으로 바뀐 문항 {len(comparison['lost_correct'])}건")
        elif not report["incomplete"]:
            print(f"baseline_v2 비교 생략 ({comparison['status']})")
        return
    if report["incomplete"]:
        print(f"미완료 {len(report['incomplete'])}문항이 있어 종합 점수를 보류했습니다.")
    else:
        print(f"2차 종합 점수 {summary['secondary_score']:.2f}점")


def main() -> None:
    parser = argparse.ArgumentParser(description="저장된 실험의 성적과 사용량을 집계합니다.")
    parser.add_argument("--run", required=True, help="실험명")
    parser.add_argument("--golden-set", type=Path, default=runner.GOLDEN_SET, help="실행 당시의 골든 셋")
    parser.add_argument("--results-dir", type=Path, default=runner.RESULTS, help="실험 폴더가 있는 경로")
    parser.add_argument("--dry-run", action="store_true", help="파일을 쓰지 않고 리포트 전체 출력")
    args = parser.parse_args()
    try:
        report = run(args.run, golden_set=args.golden_set, results_dir=args.results_dir, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from None
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print_summary(report, args.results_dir / args.run / "report.json")
    if report["incomplete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
