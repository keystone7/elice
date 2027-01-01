"""청크 본문만으로 만드는 문자 bigram BM25 색인."""

import math
import re
from collections import Counter, defaultdict

from app.config import BM25_B as B, BM25_K1 as K1

SETTINGS = {"tokenizer": "word_char_bigram_lower_v1", "k1": K1, "b": B,
            "query_tf": "binary", "idf": "log1p"}


def bigrams(text: str):
    for word in re.findall(r"\w+", text.lower()):
        for i in range(len(word) - 1):
            yield word[i:i + 2]


class BM25Index:
    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("BM25 색인에 사용할 청크가 없습니다.")
        self.chunks = chunks
        counts = [Counter(bigrams(c["text"])) for c in chunks]
        lengths = [c.total() for c in counts]
        avg_length = sum(lengths) / len(chunks)
        if not avg_length:
            raise ValueError("BM25 색인에 사용할 두 글자 이상의 단어가 없습니다.")
        df = Counter(term for doc in counts for term in doc)
        idf = {t: math.log((len(chunks) + 1) / (freq + 0.5)) for t, freq in df.items()}

        # 문서별 가중치는 질문에 무관하므로 색인을 만들 때 한 번만 계산한다.
        self.postings = defaultdict(list)
        for i, doc in enumerate(counts):
            norm = K1 * (1 - B + B * lengths[i] / avg_length)
            for term, tf in doc.items():
                weight = idf[term] * tf * (K1 + 1) / (tf + norm)
                self.postings[term].append((i, weight))

    def rank(self, query: str) -> list[dict]:
        """동점은 원래 청크 순서로 정렬한다. 참조 대상 조회를 위해 0점도 보존한다."""
        scores = [0.0] * len(self.chunks)
        for term in dict.fromkeys(bigrams(query)):
            for i, weight in self.postings.get(term, ()):
                scores[i] += weight
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [{**self.chunks[i], "score": scores[i]} for i in order]
