from pathlib import Path

from bs4 import BeautifulSoup

from backend.ingestion.schema import Document


def load_html(file_path: str) -> list[Document]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Expected an HTML file")

    html = path.read_text(encoding="utf-8")

    soup = BeautifulSoup(html, "lxml")

    for element in soup([
        "script",
        "style",
        "noscript"
    ]):
        element.decompose()

    content = soup.get_text(
        separator="\n",
        strip=True
    )

    if not content.strip():
        return []

    return [
        Document(
            filename=path.name,
            file_type="html",
            content=content,
            metadata={
                "source": str(path),
                "title": (
                    soup.title.string.strip()
                    if soup.title and soup.title.string
                    else None
                ),
            },
        )
    ]
