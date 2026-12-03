from pathlib import Path

from backend.ingestion.schema import Document


def load_text(file_path: str) -> list[Document]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if path.suffix.lower() != ".txt":
        raise ValueError("Expected a TXT file")

    content = path.read_text(
        encoding="utf-8"
    )

    if not content.strip():
        return []

    return [
        Document(
            filename=path.name,
            file_type="txt",
            content=content,
            metadata={
                "source": str(path),
            },
        )
    ]
