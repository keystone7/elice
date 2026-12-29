import re
from typing import Any

def preprocess_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned_pages = []

    for page in pages:
        lines = page["text"].splitlines()
        text = "\n".join(" ".join(line.split()) for line in lines).strip()
        if not text:
            continue

        text = re.sub(r"\n{3,}", "\n\n", text)
        cleaned_pages.append({**page, "text": text})

    return cleaned_pages
