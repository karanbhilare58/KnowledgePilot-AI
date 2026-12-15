"""Overlapping, provenance-preserving document chunking."""

import hashlib

from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.chunking.tokenizer import RegexTokenizer, Tokenizer
from backend.ingestion.schema import Document


def chunk_document(
    document: Document,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
    tokenizer: Tokenizer | None = None,
) -> list[Chunk]:
    """Split a document into overlapping token-span windows.

    Character offsets are half-open offsets into ``document.content``. Chunk
    text is sliced from the original content so punctuation and whitespace
    between token spans are retained. ``token_count`` counts units from the
    selected tokenizer; with the default RegexTokenizer these are lexical
    units, not model-specific subword tokens.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    active_tokenizer = tokenizer or RegexTokenizer()
    tokens = active_tokenizer.tokenize(document.content)

    if not tokens:
        return []

    chunks: list[Chunk] = []
    start_token = 0

    while start_token < len(tokens):
        end_token = min(start_token + chunk_size, len(tokens))
        start_char = tokens[start_token].start
        end_char = tokens[end_token - 1].end
        content = document.content[start_char:end_char]
        chunk_index = len(chunks)

        identity = (
            f"{document.document_id}:{chunk_index}:"
            f"{start_char}:{end_char}:{content}"
        )
        chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                chunk_index=chunk_index,
                filename=document.filename,
                file_type=document.file_type,
                content=content,
                tenant_id=document.tenant_id,
                owner_id=document.owner_id,
                page_number=document.page_number,
                start_char=start_char,
                end_char=end_char,
                token_count=end_token - start_token,
                tokenizer=active_tokenizer.name,
                metadata=document.metadata.copy(),
            )
        )

        if end_token == len(tokens):
            break

        start_token = end_token - chunk_overlap

    return chunks