"""Authenticated document ingestion and trusted ownership binding."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Protocol
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from pydantic import BaseModel, ConfigDict, Field

from backend.api.audit import (
    AuditStoreUnavailableError,
    PiiSecurityAuditEvent,
    UploadAuditStore,
)
from backend.api.security import AuthenticatedPrincipal
from backend.ingestion.chunking import chunk_document
from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.embedding.encoder import SentenceTransformerEncoder
from backend.ingestion.normalization import normalize_document
from backend.ingestion.pipeline import SUPPORTED_LOADERS
from backend.ingestion.schema import Document
from backend.security.pii_policy import PiiPolicyEngine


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
    pii_alert_count: int = Field(default=0, ge=0, exclude=True)
    pii_alert_entity_types: list[str] = Field(default_factory=list, exclude=True)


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
        parser_timeout_seconds: int = 30,
        parser_memory_mb: int = 1_536,
        parser_cpu_seconds: int = 25,
        parser_max_output_bytes: int = 32 * 1024 * 1024,
        pii_policy_engine: PiiPolicyEngine | None = None,
        pii_alert_audit_store: UploadAuditStore | None = None,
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
        if (
            parser_timeout_seconds <= 0
            or parser_memory_mb < 256
            or parser_cpu_seconds <= 0
            or parser_max_output_bytes <= 0
        ):
            raise ValueError("Parser timeout and resource limits are invalid")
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
        self.parser_timeout_seconds = parser_timeout_seconds
        self.parser_memory_mb = parser_memory_mb
        self.parser_cpu_seconds = parser_cpu_seconds
        self.parser_max_output_bytes = parser_max_output_bytes
        self.pii_policy_engine = pii_policy_engine
        self.pii_alert_audit_store = pii_alert_audit_store

    def _parse_in_worker(self, source_path: Path, output_path: Path) -> list[Document]:
        """Parse one upload in a non-root, no-network Bubblewrap sandbox."""

        project_root = Path(__file__).resolve().parents[2]
        bubblewrap = shutil.which("bwrap")
        if bubblewrap is None:
            raise ValueError(
                "Secure document parsing requires Bubblewrap (bwrap); "
                "install it before accepting uploads"
            )

        input_dir = source_path.parent.resolve()
        output_dir = output_path.parent.resolve()
        if not input_dir.is_dir() or not output_dir.is_dir():
            raise ValueError("Parser input/output directories are unavailable")
        if input_dir == output_dir:
            raise ValueError("Parser input and output directories must be separate")

        # Prepare only the parent directories needed for explicit read-only
        # mounts. The whole project root (which may contain .env) is never bound.
        mount_directories = {
            Path("/etc"),
            Path("/input"),
            Path("/output"),
            project_root,
            *project_root.parents,
            *Path(sys.prefix).parents,
            *Path(sys.base_prefix).parents,
        }
        mount_directories = {
            path
            for path in mount_directories
            if path != Path("/") and not path.is_relative_to("/usr")
        }

        command = [
            bubblewrap,
            "--unshare-all",
            "--unshare-user",
            "--die-with-parent",
            "--new-session",
            "--disable-userns",
            "--uid",
            "65534",
            "--gid",
            "65534",
            "--cap-drop",
            "ALL",
        ]
        for directory in sorted(mount_directories, key=lambda item: len(item.parts)):
            command.extend(["--dir", str(directory)])

        command.extend(
            [
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
                "--ro-bind",
                "/lib",
                "/lib",
                "--ro-bind",
                "/lib64",
                "/lib64",
            ]
        )

        # Python may live in a virtual environment outside /usr (as it does in
        # the developer workspace). Mount only its two runtime prefixes.
        runtime_prefixes = {
            Path(sys.prefix).resolve(),
            Path(sys.base_prefix).resolve(),
        }
        for prefix in sorted(runtime_prefixes, key=str):
            if prefix != Path("/") and (
                prefix == project_root or project_root.is_relative_to(prefix)
            ):
                raise ValueError(
                    "Python runtime prefix would expose the application workspace"
                )
            if prefix != Path("/") and not prefix.is_relative_to("/usr"):
                command.extend(["--ro-bind", str(prefix), str(prefix)])

        command.extend(
            [
                "--ro-bind",
                str(project_root / "backend"),
                str(project_root / "backend"),
                "--ro-bind",
                "/etc/ld.so.cache",
                "/etc/ld.so.cache",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--size",
                str(32 * 1024 * 1024),
                "--tmpfs",
                "/tmp",
                "--ro-bind",
                str(input_dir),
                "/input",
                "--bind",
                str(output_dir),
                "/output",
                "--chdir",
                str(project_root),
                "--clearenv",
                "--setenv",
                "HOME",
                "/tmp",
                "--setenv",
                "TMPDIR",
                "/tmp",
                "--setenv",
                "PATH",
                f"{sys.prefix}/bin:/usr/bin",
                "--setenv",
                "PYTHONPATH",
                str(project_root),
                "--setenv",
                "PYTHONIOENCODING",
                "utf-8",
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
                "1",
                "--setenv",
                "PYTHONNOUSERSITE",
                "1",
                "--setenv",
                "LANG",
                "C.UTF-8",
                sys.executable,
                "-m",
                "backend.ingestion.parser_worker",
                "--source",
                f"/input/{source_path.name}",
                "--output",
                "/output/parsed-documents.json",
                "--max-pages",
                str(self.max_document_pages),
                "--max-characters",
                str(self.max_extracted_characters),
                "--memory-mb",
                str(self.parser_memory_mb),
                "--cpu-seconds",
                str(self.parser_cpu_seconds),
                "--max-output-bytes",
                str(self.parser_max_output_bytes),
            ]
        )
        try:
            completed = subprocess.run(
                command,
                cwd=project_root,
                env={},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=self.parser_timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                f"Document parsing exceeded the {self.parser_timeout_seconds}-second time limit"
            ) from exc
        except OSError as exc:
            raise ValueError("The isolated document parser could not be started") from exc

        if completed.returncode == 2:
            raise ValueError(
                f"Document exceeds the {self.max_document_pages}-page limit"
            )
        if completed.returncode == 3:
            raise ValueError(
                "Extracted document text exceeds the "
                f"{self.max_extracted_characters}-character limit"
            )
        if completed.returncode != 0:
            raise ValueError("The uploaded document could not be parsed safely")

        try:
            if output_path.stat().st_size > self.parser_max_output_bytes:
                raise ValueError("Parser output exceeds the configured size limit")
            raw_documents = json.loads(output_path.read_text(encoding="utf-8"))
            if not isinstance(raw_documents, list):
                raise TypeError("Parser returned an invalid document collection")
            return [Document.model_validate(item) for item in raw_documents]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            raise ValueError("The isolated parser returned an invalid result") from exc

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
        *,
        request_id: str | None = None,
    ) -> DocumentIngestionResult:
        """Index one upload and return its tenant-owned document summary."""

        safe_filename, suffix = self._validate_filename(filename)
        filename_policy_alert = False
        filename_policy_entity_types: list[str] = []
        pii_alert_count = 0
        pii_entity_count = 0
        pii_alert_entity_types: set[str] = set()
        if self.pii_policy_engine is not None:
            filename_result = self.pii_policy_engine.process(
                safe_filename, surface="document_ingestion"
            )
            if not filename_result.decision.allowed or filename_result.output_text is None:
                raise ValueError(
                    "Upload filename was blocked by the personal-data policy"
                )
            filename_policy_alert = filename_result.decision.alert
            if filename_result.decision.detection is not None:
                filename_policy_entity_types = (
                    filename_result.decision.detection.entity_types
                )
            if filename_result.decision.alert:
                pii_alert_count += 1
                pii_entity_count += filename_result.decision.detection.entity_count
                pii_alert_entity_types.update(filename_policy_entity_types)
            if filename_result.decision.outcome == "redacted":
                candidate = filename_result.output_text
                if (
                    Path(candidate).name != candidate
                    or PureWindowsPath(candidate).name != candidate
                    or any(
                        ord(character) < 32 or ord(character) == 127
                        for character in candidate
                    )
                ):
                    raise ValueError(
                        "Redacted upload filename is not a safe basename"
                    )
                if Path(candidate).suffix.casefold() != suffix:
                    candidate = f"{Path(candidate).stem}{suffix}"
                safe_filename, validated_suffix = self._validate_filename(candidate)
                if validated_suffix != suffix:
                    raise ValueError(
                        "Redacted upload filename changed the document type"
                    )
        if not content:
            raise ValueError("Uploaded file is empty")
        if len(content) > self.max_upload_bytes:
            raise ValueError(
                f"Upload exceeds the {self.max_upload_bytes}-byte limit"
            )
        self._validate_file_content(suffix, content)

        with TemporaryDirectory(prefix="knowledgepilot-upload-") as temp_dir:
            temp_root = Path(temp_dir)
            input_dir = temp_root / "input"
            output_dir = temp_root / "output"
            input_dir.mkdir(mode=0o755)
            output_dir.mkdir(mode=0o777)
            temp_path = input_dir / f"source{suffix}"
            output_path = output_dir / "parsed-documents.json"
            temp_path.write_bytes(content)
            temp_path.chmod(0o444)
            # The host temporary root remains mode 0700, so this writable
            # child directory is reachable only through the sandbox bind mount.
            output_dir.chmod(0o777)
            parsed_documents = self._parse_in_worker(temp_path, output_path)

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

        if self.pii_policy_engine is not None:
            protected_chunks: list[Chunk] = []
            for chunk in chunks:
                result = self.pii_policy_engine.process(
                    chunk.content, surface="document_ingestion"
                )
                if not result.decision.allowed or result.output_text is None:
                    # Do not include source content, entity values or scanner
                    # exception text in upload errors.
                    raise ValueError(
                        "Document content was blocked by the personal-data policy"
                    )
                metadata = dict(chunk.metadata)
                if result.decision.outcome == "redacted":
                    metadata["pii_redacted"] = True
                    metadata["pii_entity_types"] = (
                        result.decision.detection.entity_types
                        if result.decision.detection is not None
                        else []
                    )
                if result.decision.alert or filename_policy_alert:
                    metadata["pii_alert"] = True
                    metadata["pii_entity_types"] = sorted(
                        set(metadata.get("pii_entity_types", []))
                        | set(
                            result.decision.detection.entity_types
                            if result.decision.detection is not None
                            else []
                        )
                        | set(filename_policy_entity_types)
                    )
                if result.decision.alert:
                    pii_alert_count += 1
                    if result.decision.detection is not None:
                        pii_entity_count += result.decision.detection.entity_count
                        pii_alert_entity_types.update(
                            result.decision.detection.entity_types
                        )
                protected_chunks.append(
                    chunk.model_copy(
                        update={
                            "content": result.output_text,
                            "token_count": len(self.tokenizer.tokenize(result.output_text)),
                            "metadata": metadata,
                        }
                    )
                )
            chunks = protected_chunks

        if pii_alert_count:
            if self.pii_alert_audit_store is None:
                raise AuditStoreUnavailableError(
                    "PII alert audit storage is unavailable; document was not indexed"
                )
            try:
                self.pii_alert_audit_store.append_pii_alert(
                    PiiSecurityAuditEvent(
                        request_id=request_id or str(uuid4()),
                        tenant_id=principal.tenant_id,
                        owner_id=principal.subject,
                        surface="document_ingestion",
                        resource_type="document",
                        resource_id=document_id,
                        alert_count=pii_alert_count,
                        entity_count=pii_entity_count,
                        entity_types=sorted(pii_alert_entity_types),
                    )
                )
            except Exception as exc:
                raise AuditStoreUnavailableError(
                    "PII alert audit write failed; document was not indexed"
                ) from exc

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
            pii_alert_count=pii_alert_count,
            pii_alert_entity_types=sorted(pii_alert_entity_types),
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