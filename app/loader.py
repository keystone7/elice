from pathlib import Path
from pypdf import PdfReader

def load_pdf(file_path: str | Path) -> list[dict[str, str | int]]:
    path = Path(file_path)
    pages = []

    with path.open("rb") as file:
        reader = PdfReader(file)

        for number, page in enumerate(reader.pages, start=1):
            pages.append({
                "source": path.name,
                "page": number,
                "text": (page.extract_text() or "").strip(),
            })

    return pages
