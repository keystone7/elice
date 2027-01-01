"""같은 골든 셋에서 다섯 검색 구성을 각각 세 번 실행하고 비교한다."""

import argparse
import json
from pathlib import Path

from app.chunker import chunk_pages
from app.config import INDEX_ROOT
from app.vector_store import load_index
from evaluation import judge, metrics, pipeline, runner


RESULTS = runner.RESULTS / "part_c_final"
# 실험명, 청킹 방식, 최초 검색, 참조 연결
EXPERIMENTS = (
    ("baseline", "fixed", "vector", False),
    ("hierarchical", "hierarchical", "vector", False),
    ("hierarchical_refs", "hierarchical", "vector", True),
    ("bm25_refs", "hierarchical", "bm25", True),
    ("hybrid_refs", "hierarchical", "hybrid", True),
)


def _check_index(directory: Path, strategy: str, pages: dict) -> None:
    _, chunks = load_index(directory)
    source = [{"source": s, "page": p, "text": text} for (s, p), text in sorted(pages.items())]
    expected = chunk_pages(source, strategy=strategy)
    if strategy == "fixed":
        # 최초 500자/100자 인덱스에는 start, end 필드가 없었다.
        for stored, original in zip(chunks, expected):
            for key in ("start", "end"):
                if key not in stored:
                    original.pop(key)
    if chunks != expected:
        raise ValueError(f"{directory}의 청크가 현재 PDF의 {strategy} 청킹 결과와 다릅니다.")
    print(f"{strategy} 인덱스 확인 완료 ({len(chunks)}개)")


def _plan(golden_set: Path, results_dir: Path, index_dir: Path, resume: bool) -> list:
    """첫 유료 요청 전에 뒤에 실행할 구성의 원문, 설정, 이름 충돌도 확인한다."""
    runner._questions(golden_set)
    questions = {q["id"]: q for q in json.loads(golden_set.read_text(encoding="utf-8"))}
    pages = metrics.load_pages()
    for q in questions.values():
        metrics.resolve_locations(q, pages)
    directories = {"fixed": index_dir, "hierarchical": index_dir / "deduplicated_ws"}
    for strategy, directory in directories.items():
        _check_index(directory, strategy, pages)

    plan = []
    for name, strategy, retriever, link in EXPERIMENTS:
        options = dict(index_dir=directories[strategy], retriever=retriever, link_references=link)
        expected = runner._settings(golden_set, timeout_s=runner.TIMEOUT_S, **options)
        runs = (name, f"{name}_2", f"{name}_3")
        existing = [n for n in runs if (results_dir / n).exists()]
        if existing and not resume:
            raise FileExistsError(f"{existing[0]} 기록이 있습니다. --resume을 사용하세요.")
        if existing and name not in existing:
            raise ValueError(f"{name}의 첫 회차 기록이 없습니다.")
        for n in existing:
            config, _, _, _ = judge.load_run(n, golden_set, results_dir)
            if config.get("regrade_from") or config["settings"] != expected:
                raise ValueError(f"{n}의 기존 설정이 이번 비교 조건과 다릅니다.")
            judge.metric_settings(config, pages)
            for stage, module in judge.PRIMARY_STAGES.items():
                judge.stage_settings(stage, module.PROMPT_PATH.read_text(encoding="utf-8"), config, questions)
        plan.append((name, dict(**options, resume=bool(existing))))

    if resume and not any(options["resume"] for _, options in plan):
        raise FileNotFoundError("재개할 실험이 없습니다. 처음 실행하려면 --resume을 빼세요.")
    for stage, module in judge.PRIMARY_STAGES.items():
        settings = judge.stage_settings(stage, module.PROMPT_PATH.read_text(encoding="utf-8"), {}, questions)
        if not settings.get("cross_check"):
            raise ValueError("다섯 방식 비교에는 기존 교차 검증 설정 JUDGE_CROSS_CHECK=majority가 필요합니다.")
    print(f"{len(questions)}문항 × 3회 × {len(plan)}개 구성, 전체 {len(questions)*3*len(plan)}건")
    return plan


def _comparison(results: dict) -> dict:
    rows = {}
    for name, result in results.items():
        diag = result["diagnostics"]
        rows[name] = {
            "runs": result["runs"], "summary": result["summary"],
            "ranking_key": result["ranking_key"],
            "critical_ids": [q["id"] for q in result["questions"] if q["verdict"] == "critical_error"],
            "attempt_counts": diag["attempt_counts"], "any_critical_ids": diag["any_critical_ids"],
            "unanimity_rate": diag["unanimity_rate"], "timeout_count": diag["timeout_count"],
            "context_usage": diag["context_usage"],
        }
    ranking = sorted(rows, key=lambda name: rows[name]["ranking_key"])
    return {"ranking": ranking, "experiments": rows}


def run(*, resume: bool = False, dry_run: bool = False, golden_set: Path = runner.GOLDEN_SET,
        results_dir: Path = RESULTS, index_dir: Path = INDEX_ROOT) -> dict | None:
    plan = _plan(golden_set, results_dir, index_dir, resume)
    results = {}
    for i, (name, options) in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] {name}  {options['retriever']}  "
              f"참조 {'사용' if options['link_references'] else '미사용'}  "
              f"{'재개' if options['resume'] else '신규'}", flush=True)
        if not dry_run:
            results[name] = pipeline.run_three(
                name, **options, golden_set=golden_set, results_dir=results_dir,
            )
    if dry_run:
        print("사전 점검 완료. 모델 호출과 파일 저장을 생략했습니다.")
        return None
    result = _comparison(results)
    result["golden_set_sha256"] = runner._digest(golden_set)
    output = results_dir / "comparison.json"
    runner._write(output, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for name in result["ranking"]:
        s = result["experiments"][name]["summary"]
        print(f"{name}  치명적 오답 {s['critical_error']}건  정답 {s['correct']}건  "
              f"2차 {s['secondary_score']:.2f}점")
    print("비교 결과", output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="외부 호출 없이 실행 조건만 확인")
    parser.add_argument("--resume", action="store_true", help="저장된 회차를 재사용하고 나머지 실행")
    args = parser.parse_args()
    try:
        run(**vars(args))
    except KeyboardInterrupt:
        raise SystemExit("중단했습니다. python -m evaluation.compare --resume으로 재개하세요.") from None
    except (OSError, ValueError, RuntimeError, EOFError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc) or "평가 프로세스가 중단됐습니다.") from None


if __name__ == "__main__":
    main()
