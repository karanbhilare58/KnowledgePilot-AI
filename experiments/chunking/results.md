# Chunking experiment 01 — size and overlap comparison

## Method

- Corpus: five implementation files plus one fixed, long technical-guide fixture.
- Tokenizer: `regex_word_punctuation_v1` (lexical units, not model tokens).
- Chunk settings: 200/30, 400/60, and 700/100 (size/overlap).
- Retrieval: BM25 lexical baseline over chunks; top-5 ranking.
- Relevance: a result is relevant only when it fully contains the manually labeled evidence span.
- Query set: nine natural-language questions with fixed source evidence labels.
- This is a small pipeline sanity-check, not a generalizable RAG benchmark.

## Results

| Size / overlap | Chunks | Avg units | Median | Duplication overhead | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200/30 | 21 | 175.9 | 200.0 | 13.9% | 0.111 | 0.333 | 0.556 | 0.272 |
| 400/60 | 12 | 300.2 | 389.0 | 11.1% | 0.111 | 0.444 | 0.444 | 0.259 |
| 700/100 | 8 | 430.4 | 411.0 | 6.2% | 0.111 | 0.444 | 0.778 | 0.313 |

## Query-level evidence retrieval

### 200 units / 30 overlap

- **Which limits are used by default for each text chunk?** — rank 4
- **Can these word-like tokens be treated as the model tokenizer output?** — rank 2
- **What transformations preserve source code formatting during cleanup?** — not in top 5
- **How does extraction tie text to a specific PDF page?** — rank 2
- **How does the sliding window begin after its overlap?** — not in top 5
- **What parent attributes travel with each generated segment?** — not in top 5
- **How does segmentation keep original punctuation and spaces?** — not in top 5
- **What boundary coordinates are exposed by a segment?** — rank 5
- **Why should an index retain where each extracted passage originated?** — rank 1

### 400 units / 60 overlap

- **Which limits are used by default for each text chunk?** — not in top 5
- **Can these word-like tokens be treated as the model tokenizer output?** — rank 2
- **What transformations preserve source code formatting during cleanup?** — not in top 5
- **How does extraction tie text to a specific PDF page?** — rank 2
- **How does the sliding window begin after its overlap?** — not in top 5
- **What parent attributes travel with each generated segment?** — not in top 5
- **How does segmentation keep original punctuation and spaces?** — not in top 5
- **What boundary coordinates are exposed by a segment?** — rank 3
- **Why should an index retain where each extracted passage originated?** — rank 1

### 700 units / 100 overlap

- **Which limits are used by default for each text chunk?** — rank 5
- **Can these word-like tokens be treated as the model tokenizer output?** — rank 2
- **What transformations preserve source code formatting during cleanup?** — rank 3
- **How does extraction tie text to a specific PDF page?** — rank 3
- **How does the sliding window begin after its overlap?** — not in top 5
- **What parent attributes travel with each generated segment?** — not in top 5
- **How does segmentation keep original punctuation and spaces?** — rank 5
- **What boundary coordinates are exposed by a segment?** — rank 4
- **Why should an index retain where each extracted passage originated?** — rank 1

## Interpretation limits

The scores depend on this repository's small corpus, manually selected evidence strings, and lexical BM25 ranking. A higher score here does not establish better semantic retrieval or answer quality. The strict evidence-containment rule also penalizes chunks that contain only part of a labeled passage. Repeat the experiment on representative user documents and later with the exact embedding tokenizer and retrieval stack before choosing production settings.
