"""Process-isolated Presidio client for PII detection and explicit redaction.

Presidio and spaCy are intentionally absent from the production environment.
The opt-in client communicates with ``experiments.security.pii_worker`` in
``.venv-pii`` using bounded JSONL requests. Detection diagnostics never expose
matched values; redaction returns only the transformed text.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
PiiSurface = Literal[
    "user_input",
    "conversation_history",
    "retrieved_context",
    "generated_output",
    "document_ingestion",
    "standalone",
]
_PII_SURFACES = frozenset(get_args(PiiSurface))


class PiiFinding(BaseModel):
    """Metadata about a detected span without retaining the matched value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_type: str = Field(min_length=1, max_length=80)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    score: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_span(self) -> Self:
        if self.end <= self.start:
            raise ValueError("PII finding end must be greater than start")
        return self


class PiiDetectionReport(BaseModel):
    """Privacy-safe PII detector diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    surface: PiiSurface
    entity_count: int = Field(ge=0)
    entity_types: list[str] = Field(default_factory=list)
    findings: list[PiiFinding] = Field(default_factory=list)
    engine: Literal["presidio"] = "presidio"
    model: str = "en_core_web_sm"

    @model_validator(mode="after")
    def validate_findings(self) -> Self:
        if self.entity_count != len(self.findings):
            raise ValueError("PII entity_count must match the findings length")
        observed_types = sorted({finding.entity_type for finding in self.findings})
        if self.entity_types != observed_types:
            raise ValueError("PII entity_types must match the findings")
        return self


class PiiRedactionResult(BaseModel):
    """Explicitly anonymized text and the associated safe detection metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    redacted_text: str
    detection: PiiDetectionReport
    redacted: bool

    @model_validator(mode="after")
    def validate_redaction_flag(self) -> Self:
        if self.redacted != (self.detection.entity_count > 0):
            raise ValueError("redacted must reflect whether PII findings exist")
        return self


class PiiDlpClient:
    """Long-lived worker client; constructing it loads the local NLP model."""

    def __init__(
        self,
        *,
        project_root: Path = ROOT,
        startup_timeout_seconds: float = 90.0,
        request_timeout_seconds: float = 30.0,
    ) -> None:
        self.project_root = project_root.resolve()
        self.startup_timeout_seconds = startup_timeout_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self._lock = threading.Lock()
        self._request_id = 0
        self._closed = False
        python = self.project_root / ".venv-pii" / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(
                f"PII worker environment is missing: {python}; install requirements-pii.lock.txt"
            )
        # The NLP worker needs no application credentials. Do not pass API
        # keys, database URLs or unrelated runtime secrets into the sidecar.
        environment = {
            "PATH": os.defpath,
            "HOME": os.getenv("HOME", "/tmp"),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "OTEL_SDK_DISABLED": "true",
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
        self._process = subprocess.Popen(
            [str(python), "-m", "experiments.security.pii_worker"],
            cwd=self.project_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=environment,
        )
        try:
            ready = self._read_response(self.startup_timeout_seconds)
            if (
                ready.get("ready") is not True
                or ready.get("engine") != "presidio"
                or ready.get("model") != "en_core_web_sm"
            ):
                raise RuntimeError("PII worker returned an invalid startup handshake")
            self.engine_version = str(ready.get("version", "unknown"))
            self.model = str(ready["model"])
            self.supported_entities = list(ready.get("supported_entities", []))
        except Exception:
            self.close()
            raise

    def _read_response(self, timeout_seconds: float) -> dict[str, Any]:
        if self._process.stdout is None:
            raise RuntimeError("PII worker stdout is unavailable")
        result: list[str] = []
        finished = threading.Event()

        def read_line() -> None:
            try:
                result.append(self._process.stdout.readline())
            finally:
                finished.set()

        reader = threading.Thread(target=read_line, daemon=True)
        reader.start()
        if not finished.wait(timeout_seconds):
            self._terminate()
            raise TimeoutError("Timed out waiting for the Presidio PII worker")
        if not result or not result[0]:
            raise RuntimeError(
                "Presidio PII worker exited without a response "
                f"(exit={self._process.poll()})"
            )
        try:
            payload = json.loads(result[0])
        except json.JSONDecodeError as exc:
            raise RuntimeError("Presidio PII worker emitted invalid JSON") from exc
        if not isinstance(payload, dict):
            raise TypeError("Presidio PII worker response must be a JSON object")
        if "error_type" in payload:
            raise RuntimeError(
                f"Presidio PII worker {payload['error_type']}: {payload.get('error', '')}"
            )
        return payload

    def _request(
        self,
        operation: Literal["analyze", "redact"],
        text: str,
        *,
        surface: PiiSurface,
    ) -> dict[str, Any]:
        if self._closed or self._process.poll() is not None:
            raise RuntimeError("Presidio PII worker is closed")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("PII input text must be a non-empty string")
        if len(text) > 100_000:
            raise ValueError("PII input exceeds the 100000-character safety limit")
        if not isinstance(surface, str) or surface not in _PII_SURFACES:
            raise ValueError("Unsupported PII processing surface")
        if self._process.stdin is None:
            raise RuntimeError("Presidio PII worker stdin is unavailable")
        with self._lock:
            self._request_id += 1
            request_id = self._request_id
            request = {
                "request_id": request_id,
                "operation": operation,
                "surface": surface,
                "text": text,
            }
            self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
            response = self._read_response(self.request_timeout_seconds)
            if response.get("request_id") != request_id:
                raise RuntimeError("Presidio PII worker response ID mismatch")
            return response

    @staticmethod
    def _detection(payload: dict[str, Any]) -> PiiDetectionReport:
        return PiiDetectionReport.model_validate(payload["detection"])

    def analyze(self, text: str, *, surface: PiiSurface = "standalone") -> PiiDetectionReport:
        """Return only entity types, confidence and offsets—not matched values."""

        return self._detection(self._request("analyze", text, surface=surface))

    def redact(self, text: str, *, surface: PiiSurface = "standalone") -> PiiRedactionResult:
        """Return a copy with recognized values replaced by typed placeholders."""

        payload = self._request("redact", text, surface=surface)
        detection = self._detection(payload)
        redacted_text = payload.get("redacted_text")
        if not isinstance(redacted_text, str):
            raise TypeError("Presidio worker did not return redacted text")
        return PiiRedactionResult(
            redacted_text=redacted_text,
            detection=detection,
            redacted=bool(payload.get("redacted")),
        )

    def _terminate(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._process.poll() is None and self._process.stdin is not None:
                self._process.stdin.write('{"operation":"close"}\n')
                self._process.stdin.flush()
                self._process.wait(timeout=5)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            self._terminate()
        finally:
            for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
                if stream is not None:
                    stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()