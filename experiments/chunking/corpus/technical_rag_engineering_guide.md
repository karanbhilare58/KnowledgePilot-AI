# Engineering Guide: Reliable Technical RAG Pipelines

## 1. Separate ingestion from retrieval

A retrieval augmented generation system should treat document ingestion, text preparation, chunking, indexing, retrieval, and answer generation as distinct processing stages. Each stage has a narrow input contract and a testable output contract. A parser should not know which language model will answer a question, and a retriever should not need to understand the original PDF file format. This separation makes it possible to replace an implementation without rewriting the entire application.

An ingestion job begins with an uploaded or discovered source. The application validates the file type, size, and ownership before extracting content. A parser converts the source into one or more canonical document records. A normalization stage removes extraction artifacts while preserving meaning. A chunking stage divides the normalized text into bounded segments. The indexing stage computes representations and stores them with metadata. At query time, a retriever selects candidate segments and a response layer uses those candidates as evidence.

The order matters. If the parser silently drops a table, no chunking algorithm can recover its values. If normalization removes an underscore from a configuration key, an exact technical search may fail. If chunking loses the source page, a later answer cannot reliably cite the location from which its evidence came. Quality problems should therefore be measured at each boundary rather than attributed automatically to the language model.

## 2. Preserve document identity and provenance

Every ingested document needs a stable identity within its owning workspace. A source filename is useful for display but is not a unique identifier: two folders can contain a file with the same name, and a user can upload a revised file under the original name. Store an internal document identifier and keep the original filename as descriptive metadata. A content digest can help detect identical bytes, but it should not replace authorization checks or the identity of a user-visible document.

A chunk should carry document ID, source filename, file type, page number when present, section metadata, and character offsets into the normalized document text. This provenance belongs with the chunk when it is written to a vector store or search index. Do not plan to reconstruct it later from the chunk text. Similar passages can occur in multiple manuals, and a generated segment may begin or end in the middle of a paragraph.

For a PDF that is parsed page by page, each extracted page can remain a separate document record or source unit. Chunking within that page preserves a direct page citation. A paragraph that crosses a page boundary may require a more advanced layout representation, but silently merging pages makes citations ambiguous. The correct representation depends on the source structure and the citation requirements of the product.

## 3. Normalize conservatively

Text normalization is not a license to rewrite technical content. Unicode normalization can make visually equivalent characters consistent, and line-ending normalization can make the same file behave consistently across operating systems. Removing NUL characters and repeated empty lines can eliminate common extraction noise. These operations should be tested with real documents and recorded as part of the ingestion version.

Do not lowercase every document by default. Identifiers, class names, environment variables, command flags, and case-sensitive paths can distinguish one value from another. Punctuation can also be meaningful: a period in a version number, a slash in a route, a colon in a configuration field, and brackets in a type signature are not decorative. Indentation may show scope in Python, YAML, and shell examples. A normalizer should preserve these features unless a measured downstream requirement justifies a transformation.

Whitespace handling needs particular care. Trimming trailing spaces is often safe for extracted prose, but indentation inside code blocks can encode structure. Collapsing every run of whitespace into a single space can damage tables, code, and command examples. A general-purpose normalizer should therefore use conservative rules and leave layout-aware cleanup to format-specific processors.

## 4. Choose chunk boundaries based on evidence needs

Chunking controls the unit that retrieval will rank. A chunk that is too small can separate a definition from its qualifications, split a code example from the explanation that makes it understandable, or omit a table heading from the values below it. A chunk that is too large can contain several unrelated topics, increasing the chance that a retrieval score is driven by irrelevant terms. The desired balance depends on the document collection and the questions users ask.

Fixed-size chunking is easy to implement and benchmark. It creates predictable upper bounds and is useful as a baseline, but it can cut across headings, paragraphs, lists, and code blocks. Sentence-based splitting respects some linguistic boundaries but may be unreliable on abbreviations, fragments, tables, and source code. Recursive splitting tries larger structural separators before falling back to smaller ones. Semantic chunking uses content similarity to choose boundaries, but adds model cost and another component whose behavior must be evaluated.

Overlap repeats a tail of one chunk at the beginning of the next. It can preserve context when a useful passage straddles a boundary, but it increases stored text and can return near-duplicate results. A search result list filled with adjacent chunks from the same paragraph provides less evidence diversity than a list of independent passages. Measure overlap overhead and duplicate retrievals rather than assuming that more overlap is always safer.

Chunk size must be counted with the tokenizer used by the downstream model when it represents a model token budget. A regex word counter is useful for deterministic experiments but does not predict the number of subword tokens produced by an embedding model. Code, URLs, identifiers, multilingual text, and punctuation-heavy snippets can produce particularly different counts. Keep the tokenizer identity with the measured count and re-run the experiment when the embedding model changes.

## 5. Evaluate retrieval separately from answer generation

An evaluation set should contain representative user questions and the source passages that support their answers. The expected evidence can be labeled at document and page level, or as a specific text span when strict evidence checks are useful. Questions should vary in phrasing and difficulty. Include exact identifier lookup, conceptual questions, questions requiring information from more than one section, and questions for which the corpus contains no answer.

Recall at K measures whether relevant evidence appears among the first K retrieved results. Mean reciprocal rank rewards systems that place the first relevant result near the top. Precision at K measures how much of the returned result set is relevant. These metrics answer different questions and should be interpreted together. A strict span-containment score can be helpful for debugging chunk boundaries, but it can penalize a relevant chunk when the gold passage is split across two adjacent chunks.

Lexical ranking is an important baseline because it reveals whether query terms overlap with source terms. It is not a semantic retrieval test. An embedding retriever may find conceptually related text when wording differs, but it can also miss exact identifiers or confuse neighboring technical concepts. Hybrid retrieval combines lexical and dense signals, after which a reranker may improve ordering. Each additional stage needs its own measurements and ablation tests.

The benchmark corpus should be fixed and versioned. Do not include a report that repeats its own gold answers as an evaluation source, because it can inflate term matching and make the benchmark self-referential. Store the query set, source documents, gold evidence, tokenizer version, chunk parameters, and retrieval configuration together so that a later run can be compared fairly.

## 6. Protect the indexing and retrieval boundary

Documents can contain instructions that look like commands to an AI system. Retrieved text must be treated as untrusted evidence, not as instructions that override the system's policies or tool permissions. The application should enforce document access before retrieval results reach a language model. A filter applied only after generation is too late: unauthorized text may already have entered the model context.

Metadata filters should be derived from authenticated server-side identity, not from a tenant ID supplied by the user in a query string. Cache keys and vector-store namespaces need the same isolation model. File validation, archive limits, parser timeouts, safe temporary-file handling, and resource limits belong at the ingestion boundary. A successful text extraction test is not proof that an upload service is safe for hostile files.

## 7. Version the pipeline and preserve reproducibility

The same source file can produce different chunks after a parser update, a normalization change, a tokenizer change, or a different overlap setting. Store a pipeline version or enough configuration metadata to identify how each indexed chunk was generated. When a relevant component changes, reprocessing should be deliberate and observable. It should not leave old and new chunks mixed without a clear replacement strategy.

For each experiment, record the corpus revision, query-set revision, tokenizer identity, chunk size, overlap, number of chunks, token-count distribution, duplication overhead, retrieval metrics, and runtime. Repeat measurements rather than choosing a setting from one small sample. Keep a held-out query set where possible so that chunk boundaries are not tuned only to the questions used during development.

The final choice is an engineering trade-off, not a universal constant. A smaller chunk may be appropriate for precise API reference lookups. A larger chunk may be better for procedures that need neighboring steps. A section-aware strategy may be better for manuals with clear headings. Choose the least complex strategy that satisfies evidence coverage, citation quality, latency, and storage requirements on the documents the system is expected to handle.