"""Authenticated document ingestion and trusted ownership binding."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Protocol
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import pymupdf
from pydantic import BaseModel, ConfigDict

from backend.api.security import AuthenticatedPrincipal
from backend.ingestion.chunking import chunk_document
from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.embedding.encoder import SentenceTransformerEncoder
from backend.ingestion.normalization import normalize_document
from backend.ingestion.pipeline import SUPPORTED_LOADERS, ingest_document
from backend.ingestion.schema import Document


class DocumentEncoder(Protocol):
    """Document embedding interface used by the ingestion service."""

    tokenizer: object

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per supplied chunk."""


class DocumentVectorStore(Protocol):
    """Vector-store interface used by the ingestion service."""

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        """Persist chunk/vector pairs."""


class DocumentIngestionResult(BaseModel):
    """Safe summary returned after the complete upload has been indexed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_count: int


class DocumentIngestionService:
    """Validate, parse, scope, chunk, embed, and index bounded uploads.

    Upload bodies are written only to a private temporary directory. Ownership
    always comes from the verified principal, never from file metadata. The
    service accepts a narrow set of document formats and rejects malformed
    Office archives and oversized inputs before parsing.
    """

    def __init__(
        self,
        encoder: DocumentEncoder | SentenceTransformerEncoder,
        vector_store: DocumentVectorStore,
        *,
        max_upload_bytes: int = 10 * 1024 * 1024,
        max_document_pages: int = 250,
        max_chunks: int = 2_000,
        max_extracted_characters: int = 2_000_000,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
    ) -> None:
        if (
            max_upload_bytes <= 0
            or max_document_pages <= 0
            or max_chunks <= 0
            or max_extracted_characters <= 0
        ):
            raise ValueError(
                "Upload, page, chunk, and extracted-text limits must be positive"
            )
        if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Chunk overlap must be non-negative and smaller than size")
        tokenizer = getattr(encoder, "tokenizer", None)
        if tokenizer is None or not callable(getattr(tokenizer, "tokenize", None)):
            raise ValueError("The document encoder must expose a compatible tokenizer")

        self.encoder = encoder
        self.vector_store = vector_store
        self.max_upload_bytes = max_upload_bytes
        self.max_document_pages = max_document_pages
        self.max_chunks = max_chunks
        self.max_extracted_characters = max_extracted_characters
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tokenizer

    @staticmethod
    def _validate_filename(filename: str) -> tuple[str, str]:
        if (
            not filename
            or len(filename) > 255
            or Path(filename).name != filename
            or PureWindowsPath(filename).name != filename
            or any(ord(character) < 32 or ord(character) == 127 for character in filename)
        ):
            raise ValueError("Filename must be a plain basename without control characters")
        suffix = Path(filename).suffix.casefold()
        if suffix not in SUPPORTED_LOADERS:
            raise ValueError("Supported file types are PDF, DOCX, TXT, and HTML")
        return filename, suffix

    @staticmethod
    def _validate_file_content(suffix: str, content: bytes) -> None:
        if suffix == ".pdf":
            if b"%PDF-" not in content[:1_024]:
                raise ValueError("The uploaded file is not a valid PDF signature")
            return

        if suffix == ".docx":
            try:
                with ZipFile(BytesIO(content)) as archive:
                    entries = archive.infolist()
                    names = {entry.filename for entry in entries}
                    if (
                        len(entries) > 2_000
                        or "[Content_Types].xml" not in names
                        or "word/document.xml" not in names
                        or any(
                            entry.filename.startswith("/")
                            or ".." in PurePosixPath(entry.filename).parts
                            or ".." in PureWindowsPath(entry.filename).parts
                            for entry in entries
                        )
                        or sum(entry.file_size for entry in entries) > 64 * 1024 * 1024
                        or any(
                            entry.compress_size > 0
                            and entry.file_size / entry.compress_size > 100
                            for entry in entries
                        )
                        or any(
                            entry.compress_size == 0 and entry.file_size > 0
                            for entry in entries
                        )
                    ):
                        raise ValueError("DOCX archive structure is unsafe or invalid")
            except BadZipFile as exc:
                raise ValueError("The uploaded DOCX file is not a valid Office archive") from exc
            return

        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("TXT and HTML uploads must be UTF-8 encoded") from exc
        if "\x00" in decoded:
            raise ValueError("TXT and HTML uploads cannot contain NUL characters")

    def ingest(
        self,
        filename: str,
        content: bytes,
        principal: AuthenticatedPrincipal,
    ) -> DocumentIngestionResult:
        """Index one upload and return its tenant-owned document summary."""

        safe_filename, suffix = self._validate_filename(filename)
        if not content:
            raise ValueError("Uploaded file is empty")
        if len(content) > self.max_upload_bytes:
            raise ValueError(
                f"Upload exceeds the {self.max_upload_bytes}-byte limit"
            )
        self._validate_file_content(suffix, content)

        with TemporaryDirectory(prefix="knowledgepilot-upload-") as temp_dir:
            temp_path = Path(temp_dir) / f"source{suffix}"
            temp_path.write_bytes(content)
            if suffix == ".pdf":
                try:
                    with pymupdf.open(temp_path) as pdf:
                        if len(pdf) > self.max_document_pages:
                            raise ValueError(
                                f"Document exceeds the {self.max_document_pages}-page limit"
                            )
                except (pymupdf.FileDataError, RuntimeError) as exc:
                    raise ValueError("The uploaded PDF could not be opened") from exc
            try:
                parsed_documents = ingest_document(str(temp_path))
            except Exception as exc:
                raise ValueError("The uploaded document could not be parsed") from exc

        if not parsed_documents:
            raise ValueError("No extractable text was found in the uploaded document")

        extracted_characters = sum(len(document.content) for document in parsed_documents)
        if extracted_characters > self.max_extracted_characters:
            raise ValueError(
                "Extracted document text exceeds the "
                f"{self.max_extracted_characters}-character limit"
            )

        page_count = max(
            (int(document.metadata.get("total_pages", 1)) for document in parsed_documents),
            default=1,
        )
        if page_count > self.max_document_pages:
            raise ValueError(
                f"Document exceeds the {self.max_document_pages}-page limit"
            )

        document_id = str(uuid4())
        chunks: list[Chunk] = []
        for parsed in parsed_documents:
            metadata = {
                key: value
                for key, value in parsed.metadata.items()
                if key != "source"
            }
            scoped = parsed.model_copy(
                update={
                    "document_id": document_id,
                    "filename": safe_filename,
                    "metadata": metadata,
                }
            )
            scoped = apply_principal_scope(scoped, principal)
            normalized = normalize_document(scoped)
            chunks.extend(
                chunk_document(
                    normalized,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    tokenizer=self.tokenizer,
                )
            )
            if len(chunks) > self.max_chunks:
                raise ValueError(
                    f"Document exceeds the {self.max_chunks}-chunk limit"
                )

        if not chunks:
            raise ValueError("No indexable text was found in the uploaded document")

        vectors = self.encoder.embed_documents([chunk.content for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding provider returned an incomplete vector batch")
        self.vector_store.upsert(chunks, vectors)

        file_type = "html" if suffix in {".html", ".htm"} else suffix[1:]
        return DocumentIngestionResult(
            document_id=document_id,
            filename=safe_filename,
            file_type=file_type,
            page_count=page_count,
            chunk_count=len(chunks),
        )


def apply_principal_scope(
    document: Document,
    principal: AuthenticatedPrincipal,
) -> Document:
    """Copy a loaded document with tenant/owner values from verified identity.

    File contents and loader metadata are untrusted. This helper deliberately
    overwrites any tenant/owner values already present on the loaded document;
    callers must invoke it after parsing and before normalization/chunking.
    """

    return document.model_copy(
        update={
            "tenant_id": principal.tenant_id,
            "owner_id": principal.subject,
        }
    )