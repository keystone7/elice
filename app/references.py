"""계층형 청크의 명시적인 조문 참조를 한 단계만 따라간다."""

import re
from collections import defaultdict
from unicodedata import numeric

from app.config import MAX_REFERENCES

POLICY = f"explicit_article_append_{MAX_REFERENCES}_one_hop_v2"
_REFERENCE = re.compile(
    r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?"
    r"(?:\s*제\s*(\d+)\s*항)?(?:\s*제\s*(\d+)\s*호(?:의(\d+))?)?"
)
_ALIAS = re.compile(r'「([^」]+)」\s*\(이하\s*["“]법["”]이라\s*한다\)')
_PARAGRAPH = re.compile(r"([①-⑳㉑-㉟㊱-㊿])")
_ITEM = re.compile(r"(?m)^(\d+(?:의\d+)?)\.(?=\s|$)")


def _target_source(prefix: str, source: str, titles: dict, aliases: dict) -> str | None:
    """다른 법령의 번호를 현재 문서의 같은 번호로 연결하지 않는다."""
    clause = re.split(r"[.。;]\s*|\n\d+\.\s+", prefix)[-1].rstrip()
    named = re.search(r"「([^」]+)」$", clause)
    if named:
        targets = titles.get(named[1], set())
        return next(iter(targets)) if len(targets) == 1 else None
    if re.search(r"같은\s*법$|[가-힣]+법$|부칙$|시행령$|시행규칙$|대통령령$|법률$", clause):
        return None
    if re.search(r"(?<!\w)법$", clause):
        targets = aliases.get(source, set())
        return next(iter(targets)) if len(targets) == 1 else None
    # 시행령·다른 법령에 딸린 후속 열거도 보수적으로 제외한다.
    if re.search(r"[「」]|시행령|시행규칙|대통령령|법률|(?<!\w)(?:영|법|규칙)(?:\s*제|$)", clause):
        return None
    return source


def _contains(chunk: dict, paragraph: str | None, item: str | None) -> bool:
    text = chunk["text"]
    if paragraph:
        # 한 청크가 여러 항을 담는 경우 해당 항 안에서만 호를 확인한다.
        if marker := chunk.get("paragraph"):
            if numeric(marker, -1) != int(paragraph):
                return False
        else:
            parts = _PARAGRAPH.split(text)
            text = next((body for mark, body in zip(parts[1::2], parts[2::2])
                         if numeric(mark) == int(paragraph)), "")
            if not text:
                return False
    if item:
        if marker := chunk.get("item"):
            return marker.rstrip(".") == item
        return item in _ITEM.findall(text)
    return True


def link_reference(ranked: list[dict], top_k: int, *, rank_key: str = "vector_rank") -> list[dict]:
    """검색 순서를 보존하고 최초 K개가 직접 참조하는 청크만 덧붙인다."""
    original = ranked[:top_k]
    if not original or len(ranked) <= top_k:
        return original

    articles = defaultdict(list)
    titles = defaultdict(set)
    aliases = defaultdict(set)
    for rank, chunk in enumerate(ranked, 1):
        if not chunk.get("article") or chunk.get("supplement"):
            continue
        articles[chunk["source"], chunk["article"]].append((rank, chunk))
        if chunk.get("document"):
            titles[chunk["document"]].add(chunk["source"])
    for (_, article), entries in articles.items():
        if article == "제1조":
            for _, chunk in entries:
                for title in _ALIAS.findall(chunk["text"]):
                    aliases[chunk["source"]].update(titles.get(title, set()))

    existing = {c["chunk_id"] for c in original}
    extra = []
    for parent in original:
        if not parent.get("article") or parent.get("supplement"):
            continue
        text = parent["text"]
        for match in _REFERENCE.finditer(text):
            number, sub, paragraph, item, subitem = match.groups()
            article = f"제{number}조" + (f"의{sub}" if sub else "")
            source = _target_source(text[:match.start()], parent["source"], titles, aliases)
            if not source or (source == parent["source"] and article == parent["article"]):
                continue
            if subitem:
                item = f"{item}의{subitem}"
            targets = [(rank, c) for rank, c in articles.get((source, article), [])
                       if _contains(c, paragraph, item)]
            # 분할 조문이나 복수 시행본 중 하나를 임의로 고르지 않는다.
            if len(targets) != 1:
                continue
            rank, target = targets[0]
            if rank <= top_k or target["chunk_id"] in existing:
                continue
            existing.add(target["chunk_id"])
            extra.append({**target, "reference": {
                "from_chunk_id": parent["chunk_id"], "text": match.group(),
                rank_key: rank,
            }})
            if len(extra) == MAX_REFERENCES:
                return original + extra
    return original + extra
