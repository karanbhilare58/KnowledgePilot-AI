from pathlib import Path

from docx import Document as DocxDocument

from backend.ingestion.schema import Document


def load_docx(file_path: str) -> list[Document]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if path.suffix.lower() != ".docx":
        raise ValueError("Expected a DOCX file")

    doc = DocxDocument(path)

    paragraphs = [
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    ]

    content = "\n".join(paragraphs)

    if not content.strip():
        return []

    return [
        Document(
            filename=path.name,
            file_type="docx",
            content=content,
            metadata={
                "source": str(path),
            },
        )
    ]
