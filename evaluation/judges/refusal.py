"""생성기가 반환하는 고정 거절문에만 적용하는 결정적 판정."""

from app.generator import FIXED_REFUSAL
from evaluation.judges import correctness


RULE = "fixed_refusal_v1"
MISSING = {
    "premise_correction": ("missing_correction", "잘못된 전제를 정정하지 않았습니다."),
    "clarification": ("missing_information_request", "필요한 추가 정보를 요청하지 않았습니다."),
    "procedure_order": ("missing_order", "절차를 설명하지 않았습니다."),
    "comparison": ("missing_comparison", "요청한 비교가 없습니다."),
    "reasoning": ("missing_reasoning", "판단 근거를 설명하지 않았습니다."),
    "conclusion": ("missing_conclusion", "결론을 제시하지 않았습니다."),
}


def matches(row: dict) -> bool:
    response = row.get("response")
    return (
        row.get("status") == "completed" and isinstance(response, dict)
        and response.get("answerable") is False
        and response.get("answer") == FIXED_REFUSAL
        and response.get("citations") == []
    )


def _error(kind: str, reason: str) -> dict:
    return {"type": kind, "severity": "non_critical", "reason": reason}


def _part(spec: dict) -> dict:
    checks = []
    for name in spec["checks"]:
        errors = []
        check = {"criterion": name, "errors": errors}
        if name == "completeness":
            check["fact_results"] = dict.fromkeys(spec["fact_ids"], False)
            if spec["fact_ids"]:
                ids = ", ".join(spec["fact_ids"])
                errors.append(_error("missing_fact", f"필수 사실을 제시하지 않았습니다. {ids}"))
            if spec["expected_behavior"] == "answer":
                errors.append(_error("over_refusal", "답변 가능한 부분까지 거절했습니다."))
        elif name in MISSING:
            errors.append(_error(*MISSING[name]))
        elif name not in {"refusal", "factual_accuracy"}:
            raise ValueError(f"고정 거절문 판정 기준이 없는 항목입니다. {name}")
        checks.append({**check, "passed": not errors})
    passed = all(check["passed"] for check in checks)
    return {"id": spec["id"], "checks": checks,
            "verdict": "correct" if passed else "non_critical_error"}


def stage_record(stage: str, question: dict) -> dict:
    result = {"stage": stage, "method": RULE, "status": "completed",
              "api_calls": [], "attempts": 0, "error": None}
    if stage == "faithfulness":
        return {**result, "passed": True, "has_factual_claim": False, "unsupported_claims": []}
    if stage != "correctness":
        raise ValueError(f"고정 거절문을 판정할 수 없는 단계입니다. {stage}")
    parts = [_part(spec) for spec in correctness.subquestions(question)]
    count = sum(len(check["errors"]) for part in parts for check in part["checks"])
    return {
        **result, "subquestions": parts, "passed": count == 0,
        "verdict": "non_critical_error" if count else "correct",
        "error_counts": {"critical": 0, "non_critical": count},
    }
