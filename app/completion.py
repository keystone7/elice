"""엘리스의 스트리밍 응답을 한 건의 JSON 검증 입력으로 모은다."""

from dataclasses import dataclass

import httpx2
from openai import APIConnectionError, OpenAI
from openai.types import CompletionUsage

from app.config import MAX_COMPLETION_TOKENS


# 비스트리밍 요청의 2,000토큰 제한을 넘기려면 스트리밍이 필요하다.
CHAT_OPTIONS = {
    "max_completion_tokens": MAX_COMPLETION_TOKENS,
    "stream": True,
    "stream_options": {"include_usage": True},
}


class IncompleteCompletion(ValueError):
    pass


@dataclass
class Completion:
    content: str
    finish_reason: str | None
    usage: CompletionUsage | None

    def check_finished(self) -> None:
        if self.finish_reason != "stop":
            raise IncompleteCompletion(f"응답이 완성되지 않았습니다. finish_reason={self.finish_reason}")


def collect_completion(*, client: OpenAI, **options) -> Completion:
    """본문만 합친다. 종료 신호 뒤 별도 이벤트로 오는 토큰 사용량까지 읽는다."""
    parts = []
    finish_reason = usage = None
    with client.chat.completions.create(**options) as stream:
        try:
            for event in stream:
                if event.usage is not None:
                    usage = event.usage
                for choice in event.choices or ():
                    if choice.index != 0:
                        continue
                    if choice.delta and choice.delta.content:
                        parts.append(choice.delta.content)
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
        except httpx2.TransportError as exc:
            # 응답 헤더 수신 이후의 연결 오류도 기존 API 오류 처리 경로로 전달한다.
            raise APIConnectionError(request=stream.response.request) from exc
    return Completion("".join(parts), finish_reason, usage)
