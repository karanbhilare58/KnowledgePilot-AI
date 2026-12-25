"""Persistent JSONL worker for offline Presidio PII detection/redaction."""

from __future__ import annotations

import json
import sys
from typing import Any

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def validate_verhoeff(value: str) -> bool:
    """Validate the Verhoeff checksum used as an Aadhaar format check."""

    if not value.isdigit() or not value:
        return False
    checksum = 0
    for index, digit in enumerate(reversed(value)):
        checksum = _D[checksum][_P[index % 8][int(digit)]]
    return checksum == 0


def verhoeff_check_digit(prefix: str) -> str:
    """Generate a deterministic checksum for synthetic test identifiers."""

    if not prefix.isdigit() or not prefix:
        raise ValueError("Verhoeff prefix must contain digits")
    checksum = 0
    for index, digit in enumerate(reversed(prefix)):
        checksum = _D[checksum][_P[(index + 1) % 8][int(digit)]]
    return str(_INV[checksum])


class AadhaarRecognizer(PatternRecognizer):
    """Detect Aadhaar-shaped identifiers only when the checksum is valid."""

    def validate_result(self, pattern_text: str) -> bool:
        return validate_verhoeff(pattern_text)


def build_analyzer() -> AnalyzerEngine:
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
    )
    analyzer = AnalyzerEngine(
        nlp_engine=provider.create_engine(),
        supported_languages=["en"],
    )
    custom_recognizers: list[PatternRecognizer] = [
        AadhaarRecognizer(
            supported_entity="IN_AADHAAR",
            name="Indian Aadhaar recognizer",
            supported_language="en",
            country_code="IN",
            patterns=[Pattern("aadhaar_12_digit_verhoeff", r"(?<!\d)[2-9]\d{11}(?!\d)", 0.75)],
            context=["aadhaar", "aadhar", "uidai", "aadhaar number"],
        ),
        PatternRecognizer(
            supported_entity="IN_PAN",
            name="Indian PAN recognizer",
            supported_language="en",
            country_code="IN",
            patterns=[Pattern("pan_format", r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])", 0.55)],
            context=["pan", "permanent account number", "tax identifier"],
        ),
        PatternRecognizer(
            supported_entity="IN_GSTIN",
            name="Indian GSTIN recognizer",
            supported_language="en",
            country_code="IN",
            patterns=[Pattern("gstin_format", r"(?<![A-Z0-9])(?:0[1-9]|[12][0-9]|3[0-8])[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[A-Z0-9](?![A-Z0-9])", 0.6)],
            context=["gstin", "goods and services tax", "gst registration"],
        ),
        PatternRecognizer(
            supported_entity="IN_VOTER",
            name="Indian voter ID recognizer",
            supported_language="en",
            country_code="IN",
            patterns=[Pattern("voter_id_format", r"(?<![A-Z0-9])[A-Z]{3}[0-9]{7}(?![A-Z0-9])", 0.55)],
            context=["voter id", "elector id", "election commission"],
        ),
        PatternRecognizer(
            supported_entity="IN_PASSPORT",
            name="Indian passport recognizer",
            supported_language="en",
            country_code="IN",
            patterns=[Pattern("passport_format", r"(?<![A-Z0-9])[A-Z][0-9]{7}(?![A-Z0-9])", 0.55)],
            context=["passport", "passport number", "travel document"],
        ),
    ]
    for recognizer in custom_recognizers:
        analyzer.registry.add_recognizer(recognizer)
    return analyzer


_ENTITIES = [
    "PERSON", "LOCATION", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD",
    "IBAN_CODE", "IP_ADDRESS", "IN_AADHAAR", "IN_PAN", "IN_GSTIN",
    "IN_VOTER", "IN_PASSPORT",
]
_SURFACES = {
    "user_input",
    "conversation_history",
    "retrieved_context",
    "generated_output",
    "document_ingestion",
    "standalone",
}


def analyze_text(analyzer: AnalyzerEngine, text: str):
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=_ENTITIES,
        score_threshold=0.35,
    )
    return sorted(
        [result for result in results if result.entity_type in _ENTITIES],
        key=lambda result: (result.start, result.end, result.entity_type),
    )


def main() -> None:
    analyzer = build_analyzer()
    anonymizer = AnonymizerEngine()
    supported = sorted({entity for recognizer in analyzer.registry.recognizers for entity in recognizer.supported_entities})
    sys.stdout.write(json.dumps({
        "ready": True,
        "engine": "presidio",
        "version": "2.2.366",
        "model": "en_core_web_sm",
        "supported_entities": supported,
    }) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        request: Any = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise TypeError("Request must be a JSON object")
            if request.get("operation") == "close":
                sys.stdout.write('{"closed":true}\n')
                sys.stdout.flush()
                return
            operation = request.get("operation")
            text = request.get("text")
            surface = request.get("surface", "standalone")
            if operation not in {"analyze", "redact"}:
                raise ValueError("Unsupported PII worker operation")
            if not isinstance(surface, str) or surface not in _SURFACES:
                raise ValueError("Unsupported PII processing surface")
            if not isinstance(text, str) or not text.strip() or len(text) > 100_000:
                raise ValueError("text must be non-empty and <=100000 characters")
            findings = analyze_text(analyzer, text)
            detection = {
                "surface": surface,
                "entity_count": len(findings),
                "entity_types": sorted({result.entity_type for result in findings}),
                "findings": [{
                    "entity_type": result.entity_type,
                    "start": result.start,
                    "end": result.end,
                    "score": round(float(result.score), 4),
                } for result in findings],
                "engine": "presidio",
                "model": "en_core_web_sm",
            }
            response: dict[str, Any] = {
                "request_id": request.get("request_id"),
                "detection": detection,
            }
            if operation == "redact":
                operators = {
                    entity: OperatorConfig("replace", {"new_value": f"[{entity}]"})
                    for entity in {result.entity_type for result in findings}
                }
                redacted = anonymizer.anonymize(text=text, analyzer_results=findings, operators=operators)
                response["redacted_text"] = redacted.text
                response["redacted"] = bool(findings)
            else:
                response["redacted"] = False
        except Exception as exc:  # noqa: BLE001 - do not echo original input on errors
            response = {
                "request_id": request.get("request_id") if isinstance(request, dict) else None,
                "error_type": type(exc).__name__,
                # Exception messages from NLP pipelines can contain snippets of
                # the analyzed text. Keep the JSONL protocol strictly metadata-only.
                "error": "PII worker request failed; input content was not logged",
            }
        sys.stdout.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()