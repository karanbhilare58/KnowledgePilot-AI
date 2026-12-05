"""Retrieval services and citation-ready result contracts."""

from backend.retrieval.bge_reranker import BGEReranker
from backend.retrieval.bm25 import BM25Index, BM25Retriever
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.reranker import FlashRankReranker
from backend.retrieval.reranking import RerankingRetriever
from backend.retrieval.retriever import DenseRetriever
from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse

__all__ = [
    "BGEReranker",
    "BM25Index",
    "BM25Retriever",
    "DenseRetriever",
    "FlashRankReranker",
    "HybridRetriever",
    "RerankingRetriever",
    "RetrievalHit",
    "RetrievalRequest",
    "RetrievalResponse",
    "reciprocal_rank_fusion",
]