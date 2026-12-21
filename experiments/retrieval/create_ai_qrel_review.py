"""Serialize the recorded AI-only source audit for dataset v4.

The source-grounded judgments are the recorded GPT-6 audit decisions below.
This script writes those decisions to CSV; it does not make a live LLM/API call.
The deterministic validator separately checks the ledger against local sources.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.create_ai_qrel_review
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from experiments.retrieval.qrel_dataset import load_external_context

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "experiments/retrieval/corpus/AI_QREL_REVIEW.csv"

SUPPORTED_IDS = {
    "Q055", "Q056", "Q057", "Q058",
    "Q063", "Q064", "Q065", "Q066",
    "Q071", "Q072", "Q073", "Q074",
    "Q079", "Q080", "Q081", "Q082",
    "Q087", "Q088", "Q089", "Q090",
    "Q095", "Q096", "Q097", "Q098",
    "Q103", "Q104", "Q105", "Q106",
    "Q111", "Q112", "Q113", "Q114",
}

UNSUPPORTED_REASONS = {
    "Q059": "The pinned dependency tutorial does not configure or state a database connection-pool size.",
    "Q060": "The pinned page does not define a timeout that cancels a slow dependency function.",
    "Q061": "The pinned page does not describe automatic retries for dependency failures or database errors.",
    "Q062": "The pinned page does not define a maximum number of dependency calls per request.",
    "Q067": "The guide gives a 384-dimensional output for one example model, but does not require one embedding dimension across every Sentence Transformer model.",
    "Q068": "The usage guide does not specify a universal maximum token length enforced by encode().",
    "Q069": "The guide demonstrates similarity values but does not prescribe a minimum cosine-similarity acceptance threshold.",
    "Q070": "The usage guide does not require a particular GPU model or state that a GPU is mandatory.",
    "Q075": "The ConfigMap page does not prescribe an encryption-key rotation interval.",
    "Q076": "The page mentions TTL-based cache propagation, but gives no numeric default time-to-live for a ConfigMap object.",
    "Q077": "The pinned ConfigMap page does not identify an admission controller or a maximum key-value-pair count.",
    "Q078": "The page does not state how many etcd replicas store each ConfigMap by default.",
    "Q083": "The README describes vector types and gives a small vector-size example, but does not state a maximum collection vector dimensionality.",
    "Q084": "The README mentions replication as a scaling capability, but does not state a default replica count for new collections.",
    "Q085": "The README links to benchmarks but provides no p99 search-latency guarantee for one million vectors.",
    "Q086": "The README does not specify a default at-rest encryption algorithm for vector data.",
    "Q091": "The Compose page does not specify a global dependency-readiness timeout. Its example's healthcheck timeout is a different, service-level setting.",
    "Q092": "The pinned Compose startup-order page does not specify a maximum number of dependencies per service.",
    "Q093": "The example sets five retries on a database healthcheck; it does not define a Compose retry count for dependencies using service_started.",
    "Q094": "The example explicitly sets a 10-second interval for one database healthcheck; the page does not state a universal default interval when omitted.",
    "Q099": "The signals overview does not specify a default trace-sampling probability.",
    "Q100": "The signals overview does not specify a default metrics-retention duration.",
    "Q101": "The signals overview does not define a maximum baggage payload size in bytes.",
    "Q102": "The signals overview does not require a network port for exporters.",
    "Q107": "The Prometheus data-model page does not impose a maximum number of labels on a time series.",
    "Q108": "The data-model page does not specify a default scrape interval.",
    "Q109": "The data-model page does not specify a default metric-history retention period.",
    "Q110": "The data-model page does not state a maximum number of samples processed by one PromQL query.",
    "Q115": "The PostgreSQL indexes chapter does not state a maximum number of indexes permitted on one table.",
    "Q116": "The PostgreSQL indexes chapter does not specify a default B-tree fillfactor percentage.",
    "Q117": "The chapter does not state that an index is automatically created on every foreign-key referencing column. Its discussion of automatically created indexes concerns unique constraints and primary keys, which is a different case.",
    "Q118": "The chapter describes planner cost and selectivity estimates, but does not give an exact percentage of table rows at which PostgreSQL switches to an index scan.",
}

SPECIAL_NOTES = {
    "Q067": "The local example prints shape [3, 384]; that is an example output, not a universal model constraint.",
    "Q076": "The occurrence of TTL in this page concerns ConfigMap cache propagation and does not supply the numeric default requested.",
    "Q081": "The README calls should, must, and must_not filter clauses. The question's phrase 'logical operators' is less precise than the source's terminology.",
    "Q091": "Do not confuse the example's healthcheck timeout: 10s with a global Compose dependency-readiness timeout.",
    "Q093": "The nearby retries: 5 setting belongs to the db healthcheck, not to service_started dependency handling.",
    "Q094": "The nearby interval: 10s setting is explicit in the db healthcheck example, not a default for every service.",
    "Q112": "The source makes index use conditional: PostgreSQL chooses it when the planner estimates it is more efficient than a sequential scan.",
    "Q113": "The chapter explicitly names UPDATE and DELETE with search conditions and join searches; it does not claim every INSERT is accelerated.",
    "Q114": "The following source lines enumerate <, <=, =, >=, and > as B-tree comparison operators, in addition to stating equality and range support.",
}


def build_rows(queries: dict[str, Any], source_metadata: dict[str, Any]) -> list[dict[str, str]]:
    external_ids = set(queries)
    expected_ids = SUPPORTED_IDS | set(UNSUPPORTED_REASONS)
    if external_ids != expected_ids:
        raise ValueError(
            "Audit mapping does not cover the current external query set: "
            f"missing={sorted(external_ids - expected_ids)}, "
            f"unexpected={sorted(expected_ids - external_ids)}"
        )

    rows: list[dict[str, str]] = []
    for query_id in sorted(queries):
        query = queries[query_id]
        source = query["scope_source"]
        metadata = source_metadata[source]
        if query_id in SUPPORTED_IDS:
            evidence = "\n---\n".join(
                item["evidence"] for item in query.get("relevant_evidence", [])
            )
            if not evidence:
                raise ValueError(f"{query_id}: supported judgment has no source quote")
            answerability, grade = "supported", "3"
        else:
            evidence = UNSUPPORTED_REASONS[query_id]
            answerability, grade = "unsupported", "0"

        rows.append({
            "query_id": query_id,
            "source_title": metadata["title"],
            "source_url": metadata["url"],
            "source_commit": metadata["commit"],
            "source_document": source,
            "query_type": query["query_type"],
            "split": query["split"],
            "fold_b_split": query["fold_b_split"],
            "scope_note": "Judge only this exact pinned page or chapter; do not rely on other documents or general model knowledge.",
            "query": query["query"],
            "ai_answerability": answerability,
            "ai_grade": grade,
            "ai_evidence_or_reason": evidence,
            "ai_notes": SPECIAL_NOTES.get(query_id, "Direct source-scope judgment; see the exact quotation or source-specific reason."),
            "audit_confidence": "medium" if query_id in {"Q067", "Q076", "Q081", "Q091", "Q093", "Q094", "Q113"} else "high",
            "audit_status": "audited",
            "audit_method": "AI source-grounded review of the pinned local source snapshot",
            "auditor": "GPT-6 (AI; not a human reviewer)",
        })
    return rows


def main() -> int:
    _, queries, source_metadata = load_external_context()
    rows = build_rows(queries, source_metadata)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} AI-audited rows to {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Supported: {sum(r['ai_answerability'] == 'supported' for r in rows)}")
    print(f"Unsupported: {sum(r['ai_answerability'] == 'unsupported' for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())