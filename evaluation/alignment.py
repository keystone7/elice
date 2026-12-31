"""이미 수집한 응답을 사람이 독립 채점하고 최초 자동 판정과 비교한다."""

from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from evaluation import judge, runner
from evaluation.judges.faithfulness import build_input
from evaluation.schemas import Verdict


VERDICTS = get_args(Verdict)


def _machine_result(record: dict, timeout: bool) -> dict:
    verdict = record["verdict"]
    if timeout:
        if verdict != "non_critical_error" or record["faithfulness"].get("reason") != "timeout":
            raise ValueError("시간 초과 판정이 일치하지 않습니다.")
        return {"verdict": verdict, "reasons": ["시간 초과"]}
    if record["faithfulness"]["status"] != "completed":
        raise ValueError("충실성 판정이 미완료 상태입니다.")
    if not judge._passed_faithfulness(record):
        if verdict != "critical_error":
            raise ValueError("충실성 실패와 최종 판정이 일치하지 않습니다.")
        reasons = [
            f"‘{claim['claim']}’ — {claim['reason']}"
            for claim in record["faithfulness"]["unsupported_claims"]
        ]
    else:
        if record.get("correctness", {}).get("status") != "completed":
            raise ValueError("정답 조건 판정이 미완료 상태입니다.")
        judge._is_correct(record)
        reasons = [
            error["reason"]
            for part in record["correctness"]["subquestions"]
            for check in part["checks"] for error in check["errors"]
        ]
    return {"verdict": verdict, "reasons": list(dict.fromkeys(reasons))}


@dataclass
class Alignment:
    inputs: dict
    answers: dict
    timeouts: dict
    machine: dict

    @classmethod
    def load(cls, name: str, golden_set: Path, results_dir: Path, pages: dict):
        config, questions, responses, records = judge.load_run(name, golden_set, results_dir)
        if questions.keys() != responses.keys() or questions.keys() != records.keys():
            raise ValueError("전체 골든 셋의 응답과 자동 판정이 필요합니다.")
        judge.metric_settings(config, pages)
        answers, timeouts, machine = {}, {}, {}
        limit = config["settings"]["timeout_s"]
        for qid in questions:
            row = responses[qid]
            if row["status"] not in runner.FINISHED:
                raise ValueError(f"{qid}의 답변 수집을 완료하세요.")
            timeout = row["status"] == "timeout"
            try:
                machine[qid] = _machine_result(records[qid], timeout)
                if timeout:
                    answers[qid] = {"timeout": True, "limit": limit}
                    timeouts[qid] = {
                        "status": "non_critical_error", "note": f"제한 시간 {limit}초 초과",
                        "revision": 0, "rule": "timeout",
                    }
                    continue
                # 모델에 전달된 문서 번호와 텍스트만 사용한다. 검색 후보로 대체하지 않는다.
                data = build_input(row)
                answers[qid] = {
                    "answer": data["answer"], "chunks": data["chunks"],
                    "citations": [c["id"] for c in row["response"]["citations"]],
                }
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{qid}의 검수 입력 오류. {exc}") from exc
        inputs = {
            "run_name": name, "responses_sha256": judge._fingerprint(responses),
            "evaluations_sha256": judge._fingerprint(records),
        }
        return cls(inputs, answers, timeouts, machine)

    def compare(self, reviews: dict) -> dict:
        rows = []
        for qid, result in self.machine.items():
            decision = reviews.get(qid, {})
            if decision.get("status") not in VERDICTS or not decision.get("note", "").strip():
                raise ValueError(f"{qid}의 판정과 이유를 먼저 기록하세요.")
            if qid in self.timeouts and decision != self.timeouts[qid]:
                raise ValueError("시간 초과 처리 기록을 확인하세요.")
            rows.append({
                "id": qid, "human": decision["status"], "note": decision["note"],
                "automatic": result["verdict"], "reasons": result["reasons"],
                "match": decision["status"] == result["verdict"], "timeout": qid in self.timeouts,
            })

        def summary(items):
            matched = sum(item["match"] for item in items)
            return {
                "matched": matched, "total": len(items),
                "percent": 100 * matched / len(items) if items else None,
            }

        return {
            "overall": summary(rows),
            "without_timeout": summary([row for row in rows if not row["timeout"]]),
            "timeout_count": len(self.timeouts), "items": rows,
        }
