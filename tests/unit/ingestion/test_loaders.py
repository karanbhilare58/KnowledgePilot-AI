import pymupdf
import pytest
from docx import Document as DocxDocument

from backend.ingestion.pipeline import ingest_document


def test_txt_ingestion(tmp_path):

    file = tmp_path / "sample.txt"
    file.write_text(
        "Retrieval Augmented Generation",
        encoding="utf-8"
    )

    result = ingest_document(str(file))

    assert len(result) == 1
    assert result[0].file_type == "txt"
    assert "Retrieval Augmented Generation" in result[0].content


def test_pdf_ingestion(tmp_path):

    file = tmp_path / "sample.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Hybrid search combines dense and sparse retrieval."
    )
    pdf.save(file)
    pdf.close()

    result = ingest_document(str(file))

    assert len(result) == 1
    assert result[0].file_type == "pdf"
    assert result[0].page_number == 1
    assert "Hybrid search" in result[0].content


def test_docx_ingestion(tmp_path):

    file = tmp_path / "sample.docx"

    doc = DocxDocument()
    doc.add_paragraph(
        "Embeddings represent text as vectors."
    )
    doc.save(file)

    result = ingest_document(str(file))

    assert len(result) == 1
    assert result[0].file_type == "docx"
    assert "Embeddings" in result[0].content


def test_html_ingestion(tmp_path):

    file = tmp_path / "sample.html"

    file.write_text(
        """
        <html>
            <head>
                <title>RAG Guide</title>
                <script>alert('test')</script>
            </head>
            <body>
                <h1>Retrieval Systems</h1>
                <p>Hybrid search improves retrieval.</p>
            </body>
        </html>
        """,
        encoding="utf-8"
    )

    result = ingest_document(str(file))

    assert len(result) == 1
    assert result[0].metadata["title"] == "RAG Guide"
    assert "Hybrid search" in result[0].content
    assert "alert" not in result[0].content


def test_unsupported_file(tmp_path):

    file = tmp_path / "sample.csv"
    file.write_text("name,value")

    with pytest.raises(ValueError):
        ingest_document(str(file))


def test_missing_file():

    with pytest.raises(FileNotFoundError):
        ingest_document("missing.pdf")
