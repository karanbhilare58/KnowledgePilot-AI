"""Retrieval services and citation-ready result contracts."""

from backend.retrieval.bm25 import BM25Index, BM25Retriever
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.retriever import DenseRetriever
from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse

__all__ = [
    "BM25Index",
    "BM25Retriever",
    "DenseRetriever",
    "HybridRetriever",
    "RetrievalHit",
    "RetrievalRequest",
    "RetrievalResponse",
    "reciprocal_rank_fusion",
]