"""Text normalization utilities for ingested documents."""

from backend.ingestion.normalization.text_normalizer import (
    normalize_document,
    normalize_text,
)

__all__ = ["normalize_document", "normalize_text"]