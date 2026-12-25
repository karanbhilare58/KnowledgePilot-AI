"""Evaluate the isolated Presidio worker against a versioned synthetic suite.

The report intentionally contains aggregate counts and case IDs only. It never
copies fixture text, expected values, detected values or character offsets.
Metrics describe this synthetic English/India-oriented regression suite only;
they are not estimates of production or population-level PII accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from backend.security.pii_dlp import (
    PiiDetectionReport,
    PiiDlpClient,
    PiiRedactionResult,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "experiments/security/pii_synthetic_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "experiments/security/pii_synthetic_evaluation.json"
DATASET_ID = "pii-synthetic-en-in-v1"
SURFACE = "standalone"


@dataclass(frozen=True)
class ExpectedEntity:
    entity_type: str
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    text: str
    expected_entities: tuple[ExpectedEntity, ...]


class PiiClient(Protocol):
    def analyze(self, text: str, *, surface: str = SURFACE) -> PiiDetectionReport: ...

    def redact(self, text: str, *, surface: str = SURFACE) -> PiiRedactionResult: ...


def load_cases(path: Path) -> tuple[list[EvaluationCase], str]:
    """Load and validate JSONL fixtures; every expected value must be unique."""

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()

    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {line_number}") from exc
        if not isinstance(item, dict):
            raise TypeError(f"Case at line {line_number} must be an object")
        case_id = item.get("case_id")
        text = item.get("text")
        expected = item.get("expected_entities")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_ids:
            raise ValueError(f"Missing or duplicate case_id at line {line_number}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Case {case_id} has empty or invalid text")
        if not isinstance(expected, list):
            raise TypeError(f"Case {case_id} expected_entities must be a list")

        entities: list[ExpectedEntity] = []
        occupied_spans: list[tuple[int, int]] = []
        for entity in expected:
            if not isinstance(entity, dict):
                raise TypeError(f"Case {case_id} contains an invalid entity")
            entity_type = entity.get("entity_type")
            value = entity.get("value")
            if (
                not isinstance(entity_type, str)
                or not entity_type
                or entity_type != entity_type.upper()
                or not isinstance(value, str)
                or not value
            ):
                raise ValueError(f"Case {case_id} contains an invalid expected entity")
            start = text.find(value)
            if start < 0 or text.count(value) != 1:
                raise ValueError(
                    f"Case {case_id} expected value must occur exactly once in its text"
                )
            end = start + len(value)
            if any(start < old_end and old_start < end for old_start, old_end in occupied_spans):
                raise ValueError(f"Case {case_id} contains overlapping expected entities")
            occupied_spans.append((start, end))
            entities.append(ExpectedEntity(entity_type, value, start, end))

        seen_ids.add(case_id)
        cases.append(EvaluationCase(case_id, text, tuple(entities)))

    if not cases:
        raise ValueError("PII evaluation dataset contains no cases")
    if not any(case.expected_entities for case in cases):
        raise ValueError("PII evaluation dataset must contain positive cases")
    if not any(not case.expected_entities for case in cases):
        raise ValueError("PII evaluation dataset must contain clean negative cases")
    return cases, digest


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 6)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def evaluate_cases(
    cases: list[EvaluationCase],
    client: PiiClient,
    *,
    dataset_sha256: str,
    startup_ms: float | None = None,
) -> dict[str, Any]:
    """Run exact-span detection and explicit-redaction checks for every case."""

    true_positive = false_positive = false_negative = 0
    positive_cases = positive_cases_detected = 0
    clean_cases = clean_cases_with_findings = clean_cases_changed = 0
    expected_value_count = removed_value_count = complete_redaction_cases = 0
    analyze_latencies: list[float] = []
    redact_latencies: list[float] = []
    by_entity: dict[str, Counter[str]] = {}
    case_results: list[dict[str, Any]] = []

    for case in cases:
        expected = Counter(
            (entity.entity_type, entity.start, entity.end) for entity in case.expected_entities
        )

        started = time.perf_counter()
        detection = client.analyze(case.text, surface=SURFACE)  # type: ignore[arg-type]
        analyze_latencies.append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        redaction = client.redact(case.text, surface=SURFACE)  # type: ignore[arg-type]
        redact_latencies.append((time.perf_counter() - started) * 1000)
        if detection != redaction.detection:
            raise RuntimeError(f"Detection/redaction result mismatch for case {case.case_id}")

        predicted = Counter(
            (finding.entity_type, finding.start, finding.end) for finding in detection.findings
        )
        matched = expected & predicted
        case_tp = sum(matched.values())
        case_fp = sum((predicted - expected).values())
        case_fn = sum((expected - predicted).values())
        true_positive += case_tp
        false_positive += case_fp
        false_negative += case_fn

        expected_types = Counter(entity.entity_type for entity in case.expected_entities)
        predicted_types = Counter(finding.entity_type for finding in detection.findings)
        for entity_type in expected_types.keys() | predicted_types.keys():
            counts = by_entity.setdefault(entity_type, Counter())
            counts["expected"] += expected_types[entity_type]
            counts["predicted"] += predicted_types[entity_type]
            counts["matched"] += sum(
                count for (kind, _start, _end), count in matched.items() if kind == entity_type
            )

        is_positive = bool(case.expected_entities)
        if is_positive:
            positive_cases += 1
            positive_cases_detected += int(detection.entity_count > 0)
        else:
            clean_cases += 1
            clean_cases_with_findings += int(detection.entity_count > 0)
            clean_cases_changed += int(redaction.redacted_text != case.text)

        leaked = sum(
            1 for entity in case.expected_entities if entity.value in redaction.redacted_text
        )
        expected_value_count += len(case.expected_entities)
        removed_value_count += len(case.expected_entities) - leaked
        redaction_complete = is_positive and leaked == 0
        complete_redaction_cases += int(redaction_complete)

        case_results.append(
            {
                "case_id": case.case_id,
                "expected_entity_count": len(case.expected_entities),
                "detected_entity_count": detection.entity_count,
                "exact_match_count": case_tp,
                "false_positive_count": case_fp,
                "false_negative_count": case_fn,
                "expected_type_counts": dict(sorted(expected_types.items())),
                "detected_type_counts": dict(sorted(predicted_types.items())),
                "redaction_leaked_value_count": leaked,
                "redaction_complete": redaction_complete if is_positive else None,
                "clean_text_changed": (redaction.redacted_text != case.text) if not is_positive else None,
            }
        )

    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    per_entity: dict[str, dict[str, Any]] = {}
    for entity_type, counts in sorted(by_entity.items()):
        entity_precision = _ratio(counts["matched"], counts["predicted"])
        entity_recall = _ratio(counts["matched"], counts["expected"])
        per_entity[entity_type] = {
            "expected_count": counts["expected"],
            "predicted_count": counts["predicted"],
            "exact_match_count": counts["matched"],
            "precision": entity_precision,
            "recall": entity_recall,
            "f1": _f1(entity_precision, entity_recall),
        }

    return {
        "evaluation_id": DATASET_ID,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "id": DATASET_ID,
            "sha256": dataset_sha256,
            "case_count": len(cases),
            "positive_case_count": positive_cases,
            "clean_case_count": clean_cases,
            "synthetic": True,
            "language_scope": "English fixtures; India-specific identifier formats included",
        },
        "runtime": {
            "python_version": platform.python_version(),
            "engine": "presidio",
            "model": "en_core_web_sm",
            "processing_surface": SURFACE,
            "worker_startup_ms": round(startup_ms, 3) if startup_ms is not None else None,
            "analysis_latency_ms": {
                "mean": round(statistics.fmean(analyze_latencies), 3),
                "p50": _percentile(analyze_latencies, 0.50),
                "p95": _percentile(analyze_latencies, 0.95),
            },
            "redaction_latency_ms": {
                "mean": round(statistics.fmean(redact_latencies), 3),
                "p50": _percentile(redact_latencies, 0.50),
                "p95": _percentile(redact_latencies, 0.95),
            },
        },
        "metrics": {
            "entity_exact_match": {
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "precision": precision,
                "recall": recall,
                "f1": _f1(precision, recall),
            },
            "positive_case_detection_recall": _ratio(positive_cases_detected, positive_cases),
            "clean_case_false_positive_rate": _ratio(clean_cases_with_findings, clean_cases),
            "redaction_expected_value_removal_rate": _ratio(removed_value_count, expected_value_count),
            "positive_case_complete_redaction_rate": _ratio(complete_redaction_cases, positive_cases),
            "clean_case_redaction_change_rate": _ratio(clean_cases_changed, clean_cases),
        },
        "per_entity_metrics": per_entity,
        "per_case_results": case_results,
        "limitations": [
            "Synthetic fixtures are not representative production traffic or a population sample.",
            "Metrics are specific to this versioned suite, English NLP model and configured recognizers.",
            "Entity exact-match scoring requires both type and character offsets to match exactly.",
            "A redaction removal check only verifies that each expected fixture value is absent from the returned text.",
            "This evaluation does not establish anonymization, legal compliance or suitability for regulated data.",
        ],
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        cases, dataset_sha256 = load_cases(args.dataset)
        startup_started = time.perf_counter()
        with PiiDlpClient(project_root=ROOT, startup_timeout_seconds=120) as client:
            startup_ms = (time.perf_counter() - startup_started) * 1000
            report = evaluate_cases(
                cases,
                client,
                dataset_sha256=dataset_sha256,
                startup_ms=startup_ms,
            )
            report["runtime"]["presidio_version"] = client.engine_version
            report["runtime"]["supported_entities"] = client.supported_entities
        write_report(args.output, report)
    except Exception as exc:  # noqa: BLE001 - CLI must not echo fixture values
        print(f"PII evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    metrics = report["metrics"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "dataset": report["dataset"],
                "metrics": metrics,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())