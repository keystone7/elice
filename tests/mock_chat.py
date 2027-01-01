"""실제 SDK가 읽을 수 있는 로컬 Chat Completions 이벤트."""

import json

import httpx2


def chat_events(content, usage=None, finish_reason="stop"):
    base = {"id": "test", "created": 1, "model": "mock", "object": "chat.completion.chunk"}
    events = []
    middle = len(content) // 2
    for delta, reason in [({"role": "assistant"}, None), ({"content": content[:middle]}, None),
                          ({"content": content[middle:]}, None), ({}, finish_reason)]:
        choice = {"index": 0, "delta": delta, "finish_reason": reason}
        events.append({**base, "choices": [choice]})
    if usage:
        events.append({**base, "choices": [], "usage": usage})
    return ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode()


def chat_response(content, usage=None, finish_reason="stop"):
    return httpx2.Response(200, headers={"Content-Type": "text/event-stream"},
                           content=chat_events(content, usage, finish_reason))
