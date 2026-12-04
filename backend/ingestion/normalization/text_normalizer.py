"""Conservative normalization for technical-document text.

The normalizer deliberately preserves case, punctuation, and indentation because
they can carry meaning in source code, shell commands, paths, and configuration.
"""

import unicodedata

from backend.ingestion.schema import Document


def normalize_text(text: str) -> str:
    """Normalize Unicode and line endings while preserving meaningful layout.

    - Apply Unicode NFC normalization.
    - Convert CRLF and CR line endings to LF.
    - Remove NUL characters commonly introduced by extraction artifacts.
    - Remove trailing whitespace from non-empty lines.
    - Collapse runs of blank lines to at most one empty line.
    - Remove blank lines at the beginning and end of the text.

    This function does not lowercase text, remove punctuation, or collapse
    indentation/horizontal whitespace inside non-empty lines.
    """

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\x00", "")

    cleaned_lines: list[str] = []
    consecutive_blank_lines = 0

    for line in normalized.split("\n"):
        if not line.strip():
            consecutive_blank_lines += 1
            if cleaned_lines and consecutive_blank_lines <= 1:
                cleaned_lines.append("")
            continue

        consecutive_blank_lines = 0
        cleaned_lines.append(line.rstrip())

    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)


def normalize_document(document: Document) -> Document:
    """Return a normalized copy without mutating the source document."""

    return document.model_copy(
        update={"content": normalize_text(document.content)}
    )