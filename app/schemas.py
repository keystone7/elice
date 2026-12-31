from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=1000,
        description="공백과 줄바꿈을 포함해 최대 1,000자",
        examples=["직접비와 간접비의 차이는 무엇인가?"],
    )

    @field_validator("question", mode="after")
    @classmethod
    def strip_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("질문을 입력하세요.")
        return question


class Citation(BaseModel):
    id: int = Field(ge=1, description="검색 결과에서 인용한 청크의 번호")
    source: str = Field(min_length=1, description="원본 문서 파일명")
    page: int = Field(ge=1, description="청크 본문이 시작하는 페이지 번호")
    pages: list[int] | None = Field(default=None, description="상위 조항과 동일 본문의 다른 수록 위치를 포함한 인용 페이지")
    chunk_id: str = Field(min_length=1, description="청크 식별자")


class AskResponse(BaseModel):
    answerable: bool
    answer: str = Field(min_length=1)
    citations: list[Citation]

    @model_validator(mode="after")
    def validate_citations(self) -> Self:
        if self.answerable and not self.citations:
            raise ValueError("답변에는 하나 이상의 출처가 필요합니다.")
        if not self.answerable and self.citations:
            raise ValueError("근거가 부족한 경우 출처 목록은 비어 있어야 합니다.")
        return self
