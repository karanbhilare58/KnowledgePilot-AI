from pathlib import Path

import pymupdf

from backend.ingestion.schema import Document


def load_pdf(file_path: str) -> list[Document]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("Expected a PDF file")

    documents = []

    with pymupdf.open(path) as pdf:

        for page_index, page in enumerate(pdf):

            text = page.get_text("text").strip()

            if not text:
                continue

            documents.append(
                Document(
                    filename=path.name,
                    file_type="pdf",
                    page_number=page_index + 1,
                    content=text,
                    metadata={
                        "source": str(path),
                        "total_pages": len(pdf),
                    },
                )
            )

    return documents
