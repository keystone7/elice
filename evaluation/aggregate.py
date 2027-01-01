"""같은 설정으로 세 번 실행한 결과를 문항별로 집계한다. 모델을 호출하지 않는다."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from evaluation import judge, report, runner
from evaluation.client import majority_decision


def _question(qid: str, attempts: list[dict]) -> dict:
    votes = [item["verdict"] for item in attempts]
    verdict = majority_decision(votes)
    if verdict is None:
        raise ValueError(f"{qid}의 판정을 확인하세요.")
    scores = {}
    for key in report.METRICS:
        if key == "evidence_quality" and verdict != "correct":
            continue
        # 단일 리포트에 이미 지표별 대상 회차만 남아 있다.
        values = [item["scores"][key] for item in attempts if key in item["scores"]]
        if values:
            scores[key] = fmean(values)
    return {
        "id": qid, "votes": votes, "verdict": verdict, "scores": scores, "issues": [],
        "causes_by_run": [item["causes"] for item in attempts],
    }


def run(
    names: list[str], *, golden_set: Path = runner.GOLDEN_SET, results_dir: Path = runner.RESULTS,
    dry_run: bool = False,
) -> dict:
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("서로 다른 실행명 세 개가 필요합니다.")
    expected = None
    seen = set()
    runs = {}
    for name in names:
        config, questions, responses, records = judge.load_run(name, golden_set, results_dir)
        settings = (config["settings"], config.get("judges"), config.get("metrics"))
        if expected is not None and settings != expected:
            raise ValueError(f"{name}의 실행, 채점 또는 지표 설정이 다릅니다.")
        expected = settings
        result = report.build_report(config, questions, responses, records)
        if result["incomplete"]:
            raise ValueError(f"{name}에 미완료 문항이 있습니다. {', '.join(result['incomplete'])}")
        # 재채점본도 원본 응답의 시간과 호출 내역을 그대로 보존한다.
        fingerprint = judge._fingerprint(responses)
        if fingerprint in seen:
            raise ValueError(f"{name}의 응답 기록이 중복됩니다. 독립 실행 결과가 필요합니다.")
        seen.add(fingerprint)
        runs[name] = {q["id"]: q for q in result["questions"]}

    items = [_question(qid, [run[qid] for run in runs.values()]) for qid in runs[names[0]]]
    counts = Counter(vote for item in items for vote in item["votes"])
    critical = [i["id"] for i in items if "critical_error" in i["votes"]]
    disagreement = [i["id"] for i in items if len(set(i["votes"])) > 1]
    total = len(items)
    diagnostic = config["settings"].get("context_mode") == "oracle"
    summary = report._summary(items, overall=True, diagnostic=diagnostic)
    aggregate = {
        "runs": names, "status": "completed", "summary": summary,
        "ranking_key": None if diagnostic else [
            summary["critical_error"], -summary["correct"], -summary["secondary_score"],
        ],
        "diagnostics": {
            "attempt_counts": {key: counts[key] for key in report.VERDICTS},
            "critical_error_rate": report._rate(counts["critical_error"], total * 3, True),
            "any_critical_rate": report._rate(len(critical), total, True),
            "any_critical_ids": critical,
            "unanimity_rate": report._rate(total - len(disagreement), total, True),
            "disagreement_ids": disagreement,
            "timeout_count": sum("timeout" in c for i in items for c in i["causes_by_run"]),
        },
        "questions": items,
    }
    attempts = [item for run in runs.values() for item in run.values()]
    aggregate["diagnostics"]["context_usage"] = report.context_usage(attempts)
    if "reference_linking" in config["settings"]:
        aggregate["diagnostics"]["reference_linking"] = report.reference_summary(attempts)
    if not dry_run:
        content = json.dumps(aggregate, ensure_ascii=False, indent=2, allow_nan=False)
        runner._write(results_dir / names[0] / "aggregate.json", content + "\n")
    return aggregate


def print_summary(result: dict) -> None:
    summary, diag = result["summary"], result["diagnostics"]
    print(f"전체 {summary['total']}문항, 정답 {summary['correct']}건, "
          f"치명적 오답 {summary['critical_error']}건, 비치명적 오답 {summary['non_critical_error']}건")
    if summary["secondary_score"] is not None:
        print(f"2차 종합 점수 {summary['secondary_score']:.2f}점")
        for key, label in [("recall_at_5", "Recall@5"), ("context_recall", "Context Recall")]:
            print(f"{label} {summary['metrics'][key]['mean']:.2f}점")
    for key, label in [("context_chunks", "평균 전달 청크 수"), ("generation_input_tokens", "평균 생성 입력 토큰 수")]:
        stat = diag["context_usage"][key]
        if stat["count"]:
            print(f"{label} {stat['mean']:.2f} ({stat['count']}건)")
    for key, label in [
        ("critical_error_rate", "전체 시도 중 치명적 오답"),
        ("any_critical_rate", "치명적 오답이 한 번 이상 발생한 문항"),
        ("unanimity_rate", "세 판정이 모두 일치한 문항"),
    ]:
        rate = diag[key]
        print(f"{label} {rate['numerator']}/{rate['denominator']} ({rate['percent']:.2f}%)")
    print("치명적 오답 발생 문항", ", ".join(diag["any_critical_ids"]) or "없음")
    print("판정 불일치 문항", ", ".join(diag["disagreement_ids"]) or "없음")
    if (link := diag.get("reference_linking")) and link["paired_count"]:
        print(f"참조 연결 {link['linked_count']}회, 동일 검색 {link['paired_count']}회 "
              f"Recall@5 {link['before']:.2f} → Context Recall {link['after']:.2f}")
        print("상승 문항", ", ".join(link["improved_ids"]) or "없음")
        print("하락 문항", ", ".join(link["degraded_ids"]) or "없음")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, required=True, help="세 회차의 실행명")
    parser.add_argument("--golden-set", type=Path, default=runner.GOLDEN_SET, help="실행 당시의 골든 셋")
    parser.add_argument("--results-dir", type=Path, default=runner.RESULTS, help="실험 폴더가 있는 경로")
    parser.add_argument("--dry-run", action="store_true", help="파일을 저장하지 않고 집계")
    args = parser.parse_args()
    try:
        result = run(args.runs, golden_set=args.golden_set, results_dir=args.results_dir, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from None
    print_summary(result)
    if not args.dry_run:
        print("저장 위치", args.results_dir / args.runs[0] / "aggregate.json")


if __name__ == "__main__":
    main()
