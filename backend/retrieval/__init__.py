"""Retrieval services and citation-ready result contracts."""

from backend.retrieval.bge_reranker import BGEReranker
from backend.retrieval.bm25 import BM25Index, BM25Retriever
from backend.retrieval.evidence_gate import (
    EvidenceGateDecision,
    EvidenceSufficiencyGate,
)
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.query_cache import CachedQueryEncoder
from backend.retrieval.refinement import (
    QueryRefinementResult,
    QueryRefinementRetriever,
    QueryRefiner,
)
from backend.retrieval.reranker import FlashRankReranker
from backend.retrieval.reranking import RerankingRetriever
from backend.retrieval.retriever import DenseRetriever
from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse

__all__ = [
    "BGEReranker",
    "BM25Index",
    "BM25Retriever",
    "CachedQueryEncoder",
    "DenseRetriever",
    "EvidenceGateDecision",
    "EvidenceSufficiencyGate",
    "FlashRankReranker",
    "HybridRetriever",
    "QueryRefinementResult",
    "QueryRefinementRetriever",
    "QueryRefiner",
    "RerankingRetriever",
    "RetrievalHit",
    "RetrievalRequest",
    "RetrievalResponse",
    "reciprocal_rank_fusion",
]