from pathlib import Path

from backend.ingestion.loaders.docx_loader import load_docx
from backend.ingestion.loaders.html_loader import load_html
from backend.ingestion.loaders.pdf_loader import load_pdf
from backend.ingestion.loaders.text_loader import load_text
from backend.ingestion.schema import Document

SUPPORTED_LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".html": load_html,
    ".htm": load_html,
}


def ingest_document(file_path: str) -> list[Document]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(file_path)

    extension = path.suffix.lower()

    loader = SUPPORTED_LOADERS.get(extension)

    if loader is None:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    return loader(str(path))
