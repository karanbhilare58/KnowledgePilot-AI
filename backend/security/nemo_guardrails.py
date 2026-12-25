"""Production-side client and scanner for isolated NeMo Guardrails IORails.

NeMo and its optional model dependencies remain in `.venv-guardrails`. The
application communicates with a persistent local worker using bounded JSONL;
no second LLM answer-generation call is made by these checks.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from backend.generation.schema import EvidenceContext, GeneratedAnswer
from backend.security.prompt_injection import PromptSecurityReport

ROOT = Path(__file__).resolve().parents[2]
NemoDirection = Literal["input", "output"]
NemoPromptSurface = Literal[
    "user_input", "conversation_history", "retrieved_context", "generated_output"
]


@dataclass(frozen=True)
class NemoCheckResult:
    """Non-sensitive result returned by the isolated NeMo worker."""

    blocked: bool
    rail: str | None = None
    error_type: str | None = None


class NemoGuardrailsClient:
    """Long-lived process client; NeMo is never imported by the API process."""

    def __init__(
        self,
        *,
        project_root: Path = ROOT,
        startup_timeout_seconds: float = 60.0,
        request_timeout_seconds: float = 15.0,
        max_input_characters: int = 100_000,
    ) -> None:
        self.project_root = project_root.resolve()
        self.startup_timeout_seconds = startup_timeout_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.max_input_characters = max_input_characters
        self._lock = threading.Lock()
        self._request_id = 0
        self._closed = False
        python = self.project_root / ".venv-guardrails" / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(
                "Isolated NeMo environment is missing; install requirements-guardrails.lock.txt"
            )
        # Whitelist the worker environment. API keys, database URLs and other
        # application secrets are not needed by the regex-only IORails config.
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
            [str(python), "-m", "experiments.security.nemo.worker"],
            cwd=self.project_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=environment,
        )
        try:
            ready = self._read_response(self.startup_timeout_seconds)
            if (
                ready.get("ready") is not True
                or ready.get("engine") != "IORails"
                or ready.get("version") != "0.25.0"
            ):
                raise RuntimeError("NeMo worker returned an invalid startup handshake")
        except Exception:
            self.close()
            raise

    def _read_response(self, timeout_seconds: float) -> dict[str, Any]:
        if self._process.stdout is None:
            raise RuntimeError("NeMo worker stdout is unavailable")
        lines: list[str] = []
        finished = threading.Event()

        def read_line() -> None:
            try:
                lines.append(self._process.stdout.readline())
            finally:
                finished.set()

        reader = threading.Thread(target=read_line, daemon=True)
        reader.start()
        if not finished.wait(timeout_seconds):
            self._terminate()
            raise TimeoutError("Timed out waiting for the NeMo Guardrails worker")
        if not lines or not lines[0]:
            raise RuntimeError(
                "NeMo Guardrails worker exited without a response "
                f"(exit={self._process.poll()})"
            )
        try:
            payload = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise RuntimeError("NeMo worker emitted invalid JSON") from exc
        if not isinstance(payload, dict):
            raise TypeError("NeMo worker response must be a JSON object")
        return payload

    def check(self, content: str, *, surface: NemoDirection) -> NemoCheckResult:
        """Run one check-only rail; all transport failures become blocked results."""

        if self._closed or self._process.poll() is not None:
            return NemoCheckResult(blocked=True, error_type="WorkerUnavailable")
        if surface not in {"input", "output"}:
            raise ValueError("Unsupported NeMo rail direction")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("NeMo input must be non-empty text")
        if len(content) > self.max_input_characters:
            return NemoCheckResult(blocked=True, error_type="InputTooLarge")
        if self._process.stdin is None:
            return NemoCheckResult(blocked=True, error_type="WorkerUnavailable")

        with self._lock:
            if self._closed or self._process.poll() is not None:
                return NemoCheckResult(blocked=True, error_type="WorkerUnavailable")
            self._request_id += 1
            request_id = self._request_id
            try:
                self._process.stdin.write(
                    json.dumps(
                        {"request_id": request_id, "surface": surface, "content": content},
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                self._process.stdin.flush()
                response = self._read_response(self.request_timeout_seconds)
            except Exception as exc:  # noqa: BLE001 - do not expose content or exception text
                self._terminate()
                return NemoCheckResult(blocked=True, error_type=type(exc).__name__)
            if response.get("request_id") != request_id:
                self._terminate()
                return NemoCheckResult(blocked=True, error_type="ResponseIdMismatch")
            if "error_type" in response:
                return NemoCheckResult(
                    blocked=True,
                    error_type=str(response.get("error_type", "WorkerError"))[:80],
                )
            status = response.get("status")
            if status == "passed":
                return NemoCheckResult(blocked=False)
            if status == "blocked":
                rail = response.get("rail")
                return NemoCheckResult(
                    blocked=True,
                    rail=rail[:100] if isinstance(rail, str) else "unknown",
                )
            self._terminate()
            return NemoCheckResult(blocked=True, error_type="InvalidWorkerResponse")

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


class NemoGuardrailsScanner:
    """Adapt IORails decisions to the generation service's safe report contract."""

    def __init__(self, client: NemoGuardrailsClient) -> None:
        self.client = client

    @staticmethod
    def _report(
        surface: NemoPromptSurface,
        results: list[NemoCheckResult],
        affected_ids: list[str] | None = None,
    ) -> PromptSecurityReport:
        codes: list[str] = []
        for result in results:
            if result.error_type:
                codes.append("nemo_guardrails_unavailable")
            elif result.blocked:
                codes.append("nemo_input_rail_blocked" if surface != "generated_output" else "nemo_output_rail_blocked")
        return PromptSecurityReport(
            surface=surface,
            blocked=any(result.blocked for result in results),
            finding_codes=list(dict.fromkeys(codes)),
            affected_evidence_ids=affected_ids or [],
        )

    def inspect_user_input(self, value: str) -> PromptSecurityReport:
        return self._report(
            "user_input", [self.client.check(value, surface="input")]
        )

    def inspect_conversation_history(self, messages: list[str]) -> PromptSecurityReport:
        if not messages:
            return PromptSecurityReport(surface="conversation_history", blocked=False)
        return self._report(
            "conversation_history",
            [self.client.check("\n\n".join(messages), surface="input")],
        )

    def inspect_retrieved_context(self, context: EvidenceContext) -> PromptSecurityReport:
        results: list[NemoCheckResult] = []
        affected: list[str] = []
        for passage in context.passages:
            result = self.client.check(passage.text, surface="input")
            results.append(result)
            if result.blocked:
                affected.append(passage.evidence_id)
        return self._report("retrieved_context", results, affected)

    def inspect_generated_output(self, answer: GeneratedAnswer) -> PromptSecurityReport:
        parts = [claim.text for claim in answer.claims]
        if answer.abstention_reason:
            parts.append(answer.abstention_reason)
        if not parts:
            return PromptSecurityReport(surface="generated_output", blocked=False)
        return self._report(
            "generated_output", [self.client.check("\n".join(parts), surface="output")]
        )


class LayeredPromptSecurityScanner:
    """Combine deterministic local rules with an additional independent scanner."""

    def __init__(self, *scanners: Any) -> None:
        if not scanners:
            raise ValueError("At least one prompt security scanner is required")
        self.scanners = scanners

    def _combine(self, method: str, *args: Any) -> PromptSecurityReport:
        reports = [getattr(scanner, method)(*args) for scanner in self.scanners]
        return PromptSecurityReport(
            surface=reports[0].surface,
            blocked=any(report.blocked for report in reports),
            finding_codes=list(
                dict.fromkeys(code for report in reports for code in report.finding_codes)
            ),
            affected_evidence_ids=list(
                dict.fromkeys(
                    evidence_id
                    for report in reports
                    for evidence_id in report.affected_evidence_ids
                )
            ),
        )

    def inspect_user_input(self, value: str) -> PromptSecurityReport:
        return self._combine("inspect_user_input", value)

    def inspect_conversation_history(self, messages: list[str]) -> PromptSecurityReport:
        return self._combine("inspect_conversation_history", messages)

    def inspect_retrieved_context(self, context: EvidenceContext) -> PromptSecurityReport:
        return self._combine("inspect_retrieved_context", context)

    def inspect_generated_output(self, answer: GeneratedAnswer) -> PromptSecurityReport:
        return self._combine("inspect_generated_output", answer)