"""Terra가 반환하는 세 단계의 채점 결과와 문항별 검증 규칙."""

import json
import re
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("빈 문자열은 허용하지 않습니다.")
    return value  # 발췌문의 공백까지 원문과 대조한다.


Text = Annotated[str, AfterValidator(_nonblank)]
FactID = Annotated[str, Field(pattern=r"^F[1-9][0-9]*$")]
Stage = Literal["faithfulness", "correctness", "readability"]
Verdict = Literal["correct", "critical_error", "non_critical_error"]


class UnsupportedClaim(Schema):
    claim: Text
    reason: Text


class FaithfulnessResult(Schema):
    has_factual_claim: bool
    unsupported_claims: list[UnsupportedClaim]

    @model_validator(mode="after")
    def check_claims(self) -> Self:
        if self.unsupported_claims and not self.has_factual_claim:
            raise ValueError("근거가 부족한 주장도 사실적 주장에 포함됩니다.")
        return self

    @property
    def passed(self) -> bool:
        return not self.unsupported_claims

    def validate_quotes(self, answer: str) -> None:
        if any(item.claim not in answer for item in self.unsupported_claims):
            raise ValueError("최종 답변에 존재하지 않는 문구가 있습니다.")


Criterion = Literal[
    "factual_accuracy", "procedure_order", "comparison", "reasoning",
    "conclusion", "premise_correction", "clarification", "refusal",
]


class PartSpec(Schema):
    """세부 질문 하나의 기대 출력. 배열 순서대로 1부터 번호를 부여한다."""

    fact_ids: list[FactID]
    extra_checks: list[Criterion] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_spec(self) -> Self:
        _unique(self.fact_ids)
        _unique(["factual_accuracy", *self.extra_checks])
        return self


def _unique(items: list) -> None:
    if len(set(items)) != len(items):
        raise ValueError("평가 항목 또는 ID가 중복됐습니다.")


class JudgeError(Schema):
    type: Literal[
        "missing_fact", "false_claim", "calculation_error", "misleading_omission",
        "missing_order", "wrong_order", "missing_comparison", "wrong_comparison",
        "missing_reasoning", "wrong_reasoning", "missing_conclusion", "wrong_conclusion",
        "missing_correction", "accepted_false_premise", "missing_information_request",
        "unwarranted_assumption", "missing_refusal_reason", "over_refusal",
    ]
    severity: Literal["critical", "non_critical"]
    reason: Text

    @model_validator(mode="after")
    def validate_severity(self) -> Self:
        # 단순 누락과 결론을 왜곡하는 누락(misleading_omission)은 구분한다.
        minor = self.type.startswith("missing_") or self.type == "over_refusal"
        if minor != (self.severity == "non_critical"):
            raise ValueError("오류 유형과 위험도가 일치하지 않습니다.")
        return self


class Check(Schema):
    criterion: Criterion
    errors: list[JudgeError]

    @property
    def passed(self) -> bool:
        return not self.errors


class CompletenessCheck(Schema):
    criterion: Literal["completeness"]
    fact_results: dict[FactID, bool]
    errors: list[JudgeError]

    @model_validator(mode="after")
    def consistency(self) -> Self:
        missing = {key for key, present in self.fact_results.items() if not present}
        if bool(missing) != bool(self.errors):
            raise ValueError("필수 사실 충족 여부와 오류 기록이 일치하지 않습니다.")
        references = {
            key for error in self.errors for key in re.findall(r"F[0-9]+", error.reason)
        }
        if not missing <= references:
            raise ValueError("누락된 필수 사실 ID를 오류 사유에 명시해야 합니다.")
        return self

    @property
    def passed(self) -> bool:
        return not self.errors and all(self.fact_results.values())


def _verdict(errors: list[JudgeError]) -> Verdict:
    if any(error.severity == "critical" for error in errors):
        return "critical_error"
    return "non_critical_error" if errors else "correct"


class SubquestionResult(Schema):
    id: int = Field(ge=1)
    checks: list[CompletenessCheck | Check]

    @model_validator(mode="after")
    def common_checks(self) -> Self:
        names = [check.criterion for check in self.checks]
        _unique(names)
        if not {"completeness", "factual_accuracy"}.issubset(names):
            raise ValueError("공통 평가 항목이 누락됐습니다.")
        return self

    @property
    def verdict(self) -> Verdict:
        return _verdict([error for check in self.checks for error in check.errors])


class CorrectnessResult(Schema):
    subquestions: list[SubquestionResult]
    review_reason: Text | None = None

    @model_validator(mode="after")
    def validate_status(self) -> Self:
        _unique([part.id for part in self.subquestions])
        if bool(self.subquestions) == (self.review_reason is not None):
            raise ValueError("세부 판정 또는 원문 충돌 검수 사유 중 하나가 필요합니다.")
        return self

    def validate_parts(self, specs: list[PartSpec]) -> None:
        if self.review_reason is not None:
            return
        _check_ids([part.id for part in self.subquestions], specs)
        for part in self.subquestions:
            spec = specs[part.id - 1]
            expected = {"completeness", "factual_accuracy", *spec.extra_checks}
            if {check.criterion for check in part.checks} != expected:
                raise ValueError("문항에 지정된 평가 항목과 일치하지 않습니다.")
            for check in part.checks:
                if isinstance(check, CompletenessCheck) and set(check.fact_results) != set(
                    spec.fact_ids
                ):
                    raise ValueError("문항에 지정된 필수 사실 ID와 일치하지 않습니다.")

    @property
    def verdict(self) -> Verdict | None:
        if self.review_reason is not None:
            return None
        errors = [
            error for part in self.subquestions for check in part.checks for error in check.errors
        ]
        return _verdict(errors)


def _check_ids(ids: list[int], specs: list[PartSpec]) -> None:
    if not specs or sorted(ids) != list(range(1, len(specs) + 1)):
        raise ValueError("세부 질문 ID가 골든 셋과 일치하지 않습니다.")


def _check_reason(deducted: bool, reason: str | None) -> None:
    if deducted != (reason is not None):
        raise ValueError("감점된 항목에만 사유가 필요합니다.")


class Score(Schema):
    score: int = Field(ge=0, le=2)
    reason: Text | None

    @model_validator(mode="after")
    def validate_reason(self) -> Self:
        _check_reason(self.score < 2, self.reason)
        return self


class ConclusionFirst(Score):
    subquestion_id: int = Field(ge=1)


class Clarity(Schema):
    difficult_vocabulary: bool
    complex_sentences: bool
    excessive_omission: bool
    reason: Text | None

    @property
    def score(self) -> int:
        deductions = self.difficult_vocabulary + self.complex_sentences + self.excessive_omission
        return max(0, 2 - deductions)

    @model_validator(mode="after")
    def validate_reason(self) -> Self:
        _check_reason(self.score < 2, self.reason)
        return self


class ReadabilityResult(Schema):
    conclusion_first: list[ConclusionFirst] = Field(min_length=1)
    conciseness: Score
    clarity: Clarity
    structure: Score

    def validate_parts(self, specs: list[PartSpec]) -> None:
        _check_ids([item.subquestion_id for item in self.conclusion_first], specs)


RESULT_TYPES = {
    "faithfulness": FaithfulnessResult,
    "correctness": CorrectnessResult,
    "readability": ReadabilityResult,
}
JudgeResult = FaithfulnessResult | CorrectnessResult | ReadabilityResult


def _unique_object(pairs: list[tuple]) -> dict:
    # JSON 기본 파서는 중복된 F1 등의 앞 값을 조용히 버린다.
    _unique([key for key, _ in pairs])
    return dict(pairs)


def parse_result(
    stage: Stage, content: str, *, answer: str, parts: list[PartSpec]
) -> JudgeResult:
    data = json.loads(content, object_pairs_hook=_unique_object)
    result = RESULT_TYPES[stage].model_validate(data)
    if isinstance(result, FaithfulnessResult):
        result.validate_quotes(answer)
    else:
        result.validate_parts(parts)
    return result
