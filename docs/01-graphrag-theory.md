# Phase 1: GraphRAG theory and research

*Research date: 2026-12-03. Version numbers move fast. Check the linked repos before you pin anything.*

---

## 0. TL;DR

- **Vector RAG** cuts documents into chunks, embeds them, and returns the chunks most similar to the question. It is good at "find the paragraph that says X".
- **GraphRAG** also turns the documents into a **knowledge graph**: entities (people, drugs, companies, laws) and the relationships between them. Retrieval can then **follow connections** and **summarise whole regions of the graph**.
- That makes it better for two question types:
  1. **Multi-hop questions:** "Which suppliers of company A were also sued by regulator B?" No single chunk holds the answer. You must join facts.
  2. **Global or sensemaking questions:** "What are the main themes in this corpus?" No chunk is "similar" to that question. You need a summary of everything.
- It is **not** always better. On simple fact lookup, benchmarks show plain RAG matches or beats it, at a fraction of the cost. Good systems are **hybrid**: vector search plus graph, with a router that picks the right mode per question.

---

## 1. Recap: how normal (vector-only) RAG works and where it breaks

```
Documents ──chunk──► chunks ──embed──► vector index
Question ──embed──► top-k similar chunks ──► LLM ──► answer
```

This works well when the answer sits inside one or two chunks and is phrased like the question.

It breaks in four common ways:

| Failure | Why vector RAG struggles | Example |
|---|---|---|
| **Multi-hop** | Each needed fact sits in a different chunk. The chunk that holds hop 2 does not look like the question. | "Who directed the film that won the award the lead actor of *X* was nominated for?" |
| **Global / aggregate** | The question matches no single chunk. Top-k sees only a tiny slice of the corpus. | "What are the recurring risks across these 500 incident reports?" |
| **Entity fragmentation** | The same thing is named many ways ("J&J", "Johnson & Johnson", "the company"). Similarity search does not merge them. | "Everything we know about J&J" misses half the mentions. |
| **Relationship blindness** | Embeddings capture topic, not structure. "A acquired B" and "B acquired A" embed almost the same. | Direction, causality and hierarchy get lost. |

The Microsoft GraphRAG paper frames the second failure precisely. A question like "What are the main themes in the dataset?" is a **query-focused summarisation** task over the whole corpus, not a retrieval task. So top-k retrieval cannot answer it well ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)).

---

## 2. What GraphRAG is

**GraphRAG** = Retrieval-Augmented Generation where a **graph** is part of the index and part of the retrieval step.

The Peng et al. survey splits every GraphRAG system into three stages ([Peng et al., 2024](https://arxiv.org/abs/2408.08921)):

1. **Graph-based indexing:** build the graph (from text with an LLM, or from an existing knowledge graph).
2. **Graph-guided retrieval:** use the graph to find what is relevant (traverse, rank, select a subgraph, or read community summaries).
3. **Graph-enhanced generation:** turn the retrieved nodes, edges, paths and text into an LLM prompt and generate the answer.

A typical end-to-end pipeline:

```
                    ┌───────────────── INDEXING (offline) ─────────────────┐
Documents ─► chunk ─► LLM extracts entities + relations + claims ─► entity resolution (merge duplicates)
                                                                       │
            ┌──────────────────────────────────────────────────────────┤
            ▼                                    ▼                     ▼
   vector index of chunks          knowledge graph (nodes,      community detection (Leiden)
   (+ entity embeddings)           edges, provenance links)      ─► LLM community summaries
                    └───────────────────────────────────────────────────────┘

                    ┌───────────────── QUERYING (online) ──────────────────┐
Question ─► router ─┬─► LOCAL:  find seed entities ─► expand k hops ─► gather chunks/edges
                    ├─► GLOBAL: map over community summaries ─► reduce to one answer
                    └─► HYBRID: vector + keyword + graph ─► fuse (RRF) ─► rerank
                                         ─► LLM answer with citations
```

---

## 3. Core concepts

### 3.1 Knowledge graph (KG)

A **knowledge graph** stores facts as **nodes** (entities) and **edges** (relationships).

- **Triple:** the atomic fact, `(subject, predicate, object)`. Example: `(Aspirin, TREATS, Headache)`.
- **Labeled property graph (LPG):** nodes and edges carry a type *and* key-value properties. Example: `(:Drug {name:"Aspirin"})-[:TREATS {evidence:"RCT", year:2019}]->(:Condition {name:"Headache"})`. Neo4j, Memgraph, FalkorDB and Kùzu use this model. It is the usual choice for GraphRAG because you can store descriptions, embeddings and source links right on the nodes.
- **RDF / triple store:** everything is triples with URIs, queried with SPARQL. It is stronger for formal ontologies and linked open data (Wikidata), but clumsier for LLM pipelines.
- **Schema / ontology:** the allowed node and edge types. It can be **open** (the LLM invents types), **fixed** (you define them), or **guided** (a fixed core plus "OTHER").

**Lexical graph vs. domain graph.** A useful idea from Neo4j's GraphRAG patterns: keep two layers.

- The **lexical graph** holds `Document → Chunk` nodes linked in order (`NEXT_CHUNK`).
- The **domain graph** holds entities and relations.
- Link the two layers with `(:Chunk)-[:MENTIONS]->(:Entity)`.

This gives every fact **provenance**: you can always show the source text ([Neo4j GraphRAG patterns](https://graphrag.com/)).

### 3.2 Entity and relationship extraction

This step turns unstructured text into nodes and edges. Today it is usually done by an LLM with a structured-output prompt.

- **Input:** a chunk (commonly 300–1,200 tokens). Smaller chunks give higher recall but cost more LLM calls.
- **Output per chunk:**
  - entities: `name`, `type`, `description`
  - relationships: `source`, `target`, `type/description`, `strength/weight`
  - optionally **claims (covariates):** time-bound factual statements such as "Company X was fined $5M in 2021".

  Microsoft GraphRAG extracts all three ([GraphRAG docs](https://microsoft.github.io/graphrag/)).
- **Gleaning:** after the first pass, ask the LLM "did you miss any entities?" and loop 1–2 times. Microsoft reports this raises recall on large chunks without making chunks smaller ([Edge et al.](https://arxiv.org/abs/2404.16130)).
- **Schema-guided extraction:** constrain to allowed types to reduce noise.
  - LlamaIndex `SchemaLLMPathExtractor` takes `possible_entities`, `possible_relations` and a validation schema with `strict=True` ([LlamaIndex docs](https://developers.llamaindex.ai/python/framework/module_guides/indexing/lpg_index_guide/)).
  - LangChain `LLMGraphTransformer` takes `allowed_nodes` and `allowed_relationships` ([Neo4j guide](https://neo4j.com/developer/genai-ecosystem/importing-graph-from-unstructured-data/)).
- **Open IE:** extract free-form triples with no schema. HippoRAG uses this ([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831)). It gets high coverage but a messier graph.
- **Non-LLM alternatives:** spaCy NER, GLiNER and REBEL are cheaper and faster but less flexible. LazyGraphRAG uses cheap **noun-phrase co-occurrence** instead of LLM extraction at index time ([Microsoft Research, LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)).

### 3.3 Entity resolution (deduplication)

The LLM will output "OpenAI", "OpenAI Inc." and "Open AI" as three nodes. If you skip resolution, the graph fragments and traversal misses connections.

Techniques, from cheap to expensive:

1. Normalise names (case, punctuation, legal suffixes).
2. Exact or alias matching against a reference list (for example, UMLS for medicine, Wikidata IDs, ticker symbols).
3. Embedding similarity of `name + description`, then cluster candidates above a threshold.
4. An LLM judge on ambiguous pairs ("Are these the same entity? yes/no").

After merging, **summarise the descriptions**. Each entity has collected many partial descriptions from different chunks. One LLM call condenses them into one canonical description. Microsoft GraphRAG does this ([GraphRAG docs](https://microsoft.github.io/graphrag/)).

Recent work shows that denoising and deduplicating LLM-built graphs improves answers and cuts graph size ([Deg-RAG, 2025](https://arxiv.org/abs/2510.14271)).

### 3.4 Community detection and community summaries

A **community** is a group of nodes that are densely connected to each other and sparsely connected to the rest. Example: all entities about one product recall.

- **Leiden algorithm** ([Traag et al., 2019](https://www.nature.com/articles/s41598-019-41695-z)) improves on Louvain. It guarantees well-connected communities and runs fast.
- **Hierarchical Leiden** runs recursively. It produces levels: level 0 = a few big themes, deeper levels = finer sub-topics. Microsoft GraphRAG uses this hierarchy ([Edge et al.](https://arxiv.org/abs/2404.16130)).
- **Community reports:** for each community, an LLM writes a report (title, summary, key findings, importance rating) from its entities, relations and claims.

  These reports are the key innovation. They pre-compute "what this part of the corpus is about", so global questions can be answered **without reading every chunk at query time**.

### 3.5 Graph traversal and graph-based ranking

Once the retriever has **seed nodes** (entities that match the question), it explores outward from them.

| Technique | What it does | When to use |
|---|---|---|
| **k-hop expansion** | Take neighbours within 1–2 hops of the seeds. | Default local search. Cap the fan-out, because hubs explode. |
| **Path finding** | Shortest or all paths between two seed entities. | "How is A connected to B?" questions. |
| **Personalized PageRank (PPR)** | Random walk that restarts at the seed nodes. Nodes reachable by many short paths score high. | Multi-hop QA. This is the core of HippoRAG and HippoRAG 2 ([Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)). |
| **Subgraph selection** | Pick a compact connected subgraph that covers the relevant nodes. G-Retriever uses Prize-Collecting Steiner Tree ([He et al., 2024](https://arxiv.org/abs/2402.07630)). | When you want a tight, connected context. |
| **Text2Cypher / Text2SPARQL** | The LLM writes a graph query from the question. | Precise structured questions: counts, filters, aggregations. Needs guardrails: read-only, schema in the prompt, validation, retry. |
| **Agentic traversal** | The LLM decides step by step which edge to follow next. Think-on-Graph is an example ([Sun et al., 2023](https://arxiv.org/abs/2307.07697)). | Hard reasoning. Slower and costlier. |

### 3.6 Hybrid retrieval (graph + vector + keyword)

In practice the best systems combine several signals. The graph does not replace vectors.

1. **Vector search** over chunks, and over entity descriptions and community reports. Use it for semantic matching and as the **entry point into the graph** ("which entities is this question about?").
2. **Keyword / BM25 / full-text** for exact names, codes and IDs. Embeddings handle these badly.
3. **Graph expansion** from the seed entities, to pull in connected facts and their source chunks.
4. **Fusion:** merge the ranked lists. **Reciprocal Rank Fusion (RRF)**, `score = Σ 1/(k + rank)` with k≈60, is simple and robust. It needs no score calibration ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)).
5. **Reranking:** a cross-encoder or LLM reranker re-scores the top ~50 candidates against the question. Keep the best ~10.

Neo4j's `HybridCypherRetriever` does steps 1–3 in one call:

- vector plus full-text search finds nodes;
- then a custom Cypher `retrieval_query` traverses from them ([Neo4j blog](https://neo4j.com/developer-blog/enhancing-hybrid-retrieval-graphrag-python-package/)).

The large comparison by Han et al. found that hybrid strategies that combine RAG and GraphRAG gave consistent gains, at some efficiency cost ([Han et al., 2025](https://arxiv.org/abs/2502.11371)).

### 3.7 Query modes (Microsoft GraphRAG vocabulary)

These names are now common across the field ([GraphRAG docs](https://microsoft.github.io/graphrag/)):

- **Local search:** questions about specific entities. It finds the relevant entities by embedding, then gathers their neighbours, relationships, claims, source chunks and the reports of their communities. Everything is packed into a token-budgeted context.
- **Global search:** corpus-wide questions. It works as **map-reduce over community reports**:
  - map: each report batch gives a partial answer and a helpfulness score;
  - reduce: the top partial answers are merged.

  It is expensive but uniquely good at "themes" questions.
- **DRIFT search:** starts like global search (community reports give a broad first answer and follow-up questions). It then runs local searches to drill down. Microsoft reports it beat local search on comprehensiveness 78% of the time ([Microsoft Research, DRIFT](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)).
- **LazyGraphRAG:** skips LLM summarisation at index time. It uses cheap noun-phrase graphs and defers LLM work to query time. Microsoft reports quality comparable to global search at more than 700× lower query cost for global queries ([Microsoft Research, LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)).

---

## 4. Key approaches and tools

| Tool | What it is | Strengths | Weaknesses | Best for |
|---|---|---|---|---|
| **Microsoft GraphRAG** ([repo](https://github.com/microsoft/graphrag), [paper](https://arxiv.org/abs/2404.16130)) | Reference pipeline: LLM extraction, hierarchical Leiden, community reports, local/global/DRIFT search. Now v3.x, restructured into a monorepo with pluggable cache, LLM and vector packages ([releases](https://github.com/microsoft/graphrag/releases)). | The most complete. Global search is unique. Well documented. | Indexing is **expensive** (many LLM calls). Re-indexing after updates is costly. Opinionated, file/parquet-based storage. | Sensemaking over a fixed corpus. Learning the canonical design. |
| **LightRAG** ([repo](https://github.com/HKUDS/LightRAG), [paper](https://arxiv.org/abs/2410.05779), EMNLP 2025 Findings) | Lighter GraphRAG. Builds an entity/relation graph with key-value profiles. **Dual-level retrieval**: low-level (specific entities) plus high-level (broad themes via relation keywords). Supports incremental updates. | Much cheaper than MS GraphRAG. Incremental inserts. Many storage backends. | No community hierarchy, so global questions are weaker. Extraction quality depends on the LLM. | Cost-sensitive apps. Data that changes. |
| **HippoRAG 2** ([paper](https://arxiv.org/abs/2502.14802), ICML 2025) | Open-IE graph of phrases **plus passage nodes**. Query embeddings pick seed triples and passages. An LLM filters the triples. PPR ranks the passages. | Strong multi-hop QA. Unlike many graph methods, it does **not** hurt simple-fact QA. | Research code. No global summarisation. | Multi-hop factual QA ("associative memory"). |
| **Neo4j + `neo4j-graphrag`** ([docs](https://neo4j.com/docs/neo4j-graphrag-python/current/)) | Official Python package. `SimpleKGPipeline` for extraction. Retrievers: `VectorRetriever`, `VectorCypherRetriever`, `HybridRetriever`, `HybridCypherRetriever`, `Text2CypherRetriever`. | Real graph database: Cypher, indexes, ACID, GDS library (Leiden, PageRank, node similarity), visualisation in Browser/Bloom. Production-grade. | You build community summaries yourself. Needs a running DB. | Production systems. Anything needing Cypher queries and graph algorithms. |
| **LlamaIndex `PropertyGraphIndex`** ([guide](https://developers.llamaindex.ai/python/framework/module_guides/indexing/lpg_index_guide/)) | Pluggable extractors (`SimpleLLMPathExtractor`, `SchemaLLMPathExtractor`, `ImplicitPathExtractor`) and retrievers (`VectorContextRetriever`, `LLMSynonymRetriever`, `TextToCypherRetriever`). Works with Neo4j and others. | Very flexible. Easy to mix strategies. | Abstractions can hide what is happening. Graph quality depends on your schema. | Fast prototyping with custom combos. |
| **LangChain `LLMGraphTransformer`** + `Neo4jGraph` / `GraphCypherQAChain` | Converts documents to graph documents with `allowed_nodes` / `allowed_relationships`. | Few lines of code to get a graph into Neo4j. | Mostly extraction plus Text2Cypher. You assemble the rest. | Quick graph construction inside LangChain/LangGraph apps. |
| **Graphiti (Zep)** ([paper](https://arxiv.org/abs/2501.13956)) | **Temporal** knowledge graph. Edges carry validity intervals and are invalidated when facts change. Hybrid search (semantic + BM25 + graph). | Handles facts that change over time. Built for incremental updates. | Aimed at agent memory more than document corpora. | Evolving data, chat memory, timelines. |

Others worth knowing: **nano-graphrag** (small hackable re-implementation of MS GraphRAG), **KAG** (Ant Group, logic-form reasoning), **FalkorDB / Memgraph / Kùzu** (alternative graph databases), and **GraphRAG-Bench** (evaluation; see §6).

---

## 5. Best practices and advanced techniques

### Indexing quality (most quality is won or lost here)

1. **Design a schema for your domain.** Start from the questions you want answered, then list the entity and relation types those questions need. Use a guided schema: fixed core types plus a fallback. Fully open extraction creates hundreds of near-duplicate relation types.
2. **Use domain-tuned extraction prompts** with 2–3 few-shot examples from your data. Microsoft GraphRAG ships **auto prompt tuning** that generates domain-specific prompts from a sample of your corpus ([GraphRAG docs](https://microsoft.github.io/graphrag/)).
3. **Chunk sensibly.** Use 300–1,200 tokens with ~10–15% overlap, and respect structure (sections, headings, tables). Keep `Document → Chunk` links for provenance.
4. **Run gleaning passes** (1–2) to raise recall.
5. **Resolve entities aggressively** (§3.3). It is the most underrated step, and a fragmented graph silently kills multi-hop retrieval.
6. **Summarise the descriptions** of merged entities and relations.
7. **Store provenance everywhere.** Every node and edge links to its source chunk(s). You need this for citations and for debugging hallucinated edges.
8. **Weight edges** by co-occurrence count or LLM-rated strength. Traversal and PPR use the weights.
9. **Embed the graph objects,** not just chunks: entity `name + description`, relation descriptions, community reports. These become vector entry points.
10. **Use hierarchical communities** (Leiden levels) with LLM reports, and rate each report's importance. This lets you prune at query time.
11. **Use canonical IDs** where an authority exists (MeSH/UMLS, Wikidata, LEI, ticker, case number). It gives free resolution and linking to outside data.
12. **Cost control:** cache every LLM call (hash of prompt), use a cheaper model for extraction and a stronger one for answers, batch requests, and sample a small subset first to tune prompts before indexing everything.

### Retrieval and generation quality

13. **Route each query.** Classify the question (local / global / multi-hop / structured-filter / simple lookup) and send it to the right retriever. Simple lookups go to plain vector RAG, which is cheaper and often better ([Han et al.](https://arxiv.org/abs/2502.11371); [GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)).
14. **Use hybrid entry points:** vector + BM25 to find seed entities and chunks, then graph expansion.
15. **Control fan-out.** Cap neighbours per hop, prefer high-weight edges, and down-weight hub nodes (degree normalisation), or use PPR instead of raw BFS.
16. **Fuse with RRF, then rerank** with a cross-encoder (for example, the `bge-reranker` family) or an LLM reranker.
17. **Use token-budgeted context assembly.** Split the budget across sections (e.g. 50% source text, 25% relations, 25% community reports), ranked by relevance. Format graph facts as readable lines, not raw JSON.
18. **Make the model cite.** Ask for citations to chunk/entity IDs, and verify after generation that each claim maps to retrieved context.
19. **Use Text2Cypher with guardrails:** a read-only DB user, the schema in the prompt, few-shot examples, `EXPLAIN` validation, retry on error, and a row limit.
20. **Plan for change.** Support incremental updates (LightRAG and Graphiti do this natively). For facts that change, store `valid_from` / `valid_to` on edges.

### Advanced techniques

- **DRIFT-style search:** global first pass, then local drill-down on generated follow-up questions.
- **Lazy / deferred summarisation:** summarise communities only when a query touches them, to cut indexing cost.
- **Query decomposition:** split multi-hop questions into sub-questions, retrieve for each, then combine (IRCoT-style iterative retrieval).
- **Agentic GraphRAG:** give an LLM agent tools (`vector_search`, `expand_entity`, `cypher_query`, `get_community_report`) and let it plan.
- **Graph embeddings / GNNs** (node2vec, GNN retrievers such as GNN-RAG) for structure-aware similarity. These are more research-grade.

---

## 6. When GraphRAG helps, and when it doesn't (evidence)

Be honest about this. It drives both the project choice and the evaluation design.

- **Helps:** multi-hop reasoning, corpus-level summarisation, and diverse, comprehensive answers. Gains depend strongly on design choices such as local vs. global search ([Han et al., 2025](https://arxiv.org/abs/2502.11371)).
- **Hurts or neutral:** simple single-fact lookups and time-sensitive facts. Prior work cited in the ICLR 2026 "When to use Graphs in RAG" paper reports GraphRAG ~13.4% *below* vanilla RAG on Natural Questions ([Xiang et al., 2025](https://arxiv.org/abs/2506.05690)).
- **Domain reasoning:** on a textbook benchmark, nine GraphRAG methods improved reasoning, but the gains varied a lot by question type ([GraphRAG-Bench, 2025](https://arxiv.org/abs/2506.02404)).
- **HippoRAG 2** is notable for improving multi-hop QA *without* the usual drop on simple QA ([Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)).

**Takeaway for our build:** always keep a **vector-RAG baseline** and a **router**. Pick a project whose questions are naturally multi-hop or global, so the graph earns its cost.

---

## 7. How to evaluate a GraphRAG system

Evaluate at **four levels**. Always compare against the vector-only baseline on the *same* questions.

### 7.1 Graph quality (indexing)

- **Extraction precision and recall:** hand-label ~50 chunks with gold entities and relations, then compare with the extractor output.
- **Entity resolution quality:** duplicate rate (sample node pairs with similar names) and wrong-merge rate.
- **Structural health:** number of orphan nodes, degree distribution (giant hubs?), number of relation types (schema drift?), community sizes, share of edges with provenance.

### 7.2 Retrieval quality

- **Context recall@k:** did the retrieved context contain the facts needed? For multi-hop, check *all* hops (supporting-fact recall).
- **Context precision, MRR, nDCG:** how much of the context is relevant, and how high it ranks.
- **Reference-free versions** via an LLM judge: RAGAS `context_precision` and `context_recall` ([RAGAS paper](https://arxiv.org/abs/2309.15217)).

### 7.3 Answer quality

- **Correctness:** exact match or F1 against gold answers (for factual QA), or LLM-as-judge correctness against a reference.
- **Faithfulness / groundedness:** is every claim supported by the retrieved context? (RAGAS `faithfulness`.)
- **Answer relevance:** does it answer the question asked?
- **Citation accuracy:** do the cited sources actually support the claims?
- **For global questions** (which have no single gold answer): Microsoft's protocol is **pairwise LLM-as-judge** on **comprehensiveness, diversity, empowerment and directness**, with randomised order and multiple runs to reduce position bias ([Edge et al.](https://arxiv.org/abs/2404.16130)).

### 7.4 System metrics

- Indexing cost (LLM tokens, $) and time.
- Query latency (p50 / p95) and cost per query.
- Update cost: what it takes to add 1 new document.

### 7.5 Building the test set

- **Public multi-hop benchmarks:** HotpotQA, 2WikiMultiHopQA, MuSiQue (used by HippoRAG), and GraphRAG-Bench ([repo](https://github.com/GraphRAG-Bench/GraphRAG-Benchmark)).
- **Domain test set:** 50–200 questions tagged by type (single-hop, multi-hop, global, structured/aggregate, unanswerable). Generate candidates with an LLM from graph paths (e.g. sample a 2-hop path and ask the LLM to write the question), then **review them by hand**.
- **Ablations:** vector-only → +graph expansion → +community reports → +reranking → +router. This shows which piece earns its cost.
- **Tools:** RAGAS, DeepEval, TruLens, Arize Phoenix (tracing), or a small custom LLM-judge harness.

---

## 8. Glossary

- **Seed entities:** graph nodes matched to the question, where traversal starts.
- **Community report:** LLM-written summary of one cluster of the graph.
- **Map-reduce answering:** answer per chunk of context (map), then combine the partial answers (reduce).
- **RRF:** Reciprocal Rank Fusion, which merges ranked lists by summing `1/(k+rank)`.
- **PPR:** Personalized PageRank, a random walk that keeps restarting from the seed nodes.
- **Gleaning:** extra extraction passes that ask the LLM what it missed.
- **Provenance:** the link from a graph fact back to its source text.

---

## Sources

**Papers**
- Edge et al., *From Local to Global: A GraphRAG Approach to Query-Focused Summarization* (2024/2025): https://arxiv.org/abs/2404.16130
- Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024): https://arxiv.org/abs/2408.08921
- Guo et al., *LightRAG: Simple and Fast Retrieval-Augmented Generation* (EMNLP 2025 Findings): https://arxiv.org/abs/2410.05779
- Gutiérrez et al., *HippoRAG* (NeurIPS 2024): https://arxiv.org/abs/2405.14831
- Gutiérrez et al., *From RAG to Memory: Non-Parametric Continual Learning for LLMs* (HippoRAG 2, ICML 2025): https://arxiv.org/abs/2502.14802
- He et al., *G-Retriever* (2024): https://arxiv.org/abs/2402.07630
- Sun et al., *Think-on-Graph* (2023): https://arxiv.org/abs/2307.07697
- Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (Graphiti, 2025): https://arxiv.org/abs/2501.13956
- Han et al., *RAG vs. GraphRAG: A Systematic Evaluation* (2025): https://arxiv.org/abs/2502.11371
- Xiang et al., *When to use Graphs in RAG* (GraphRAG-Bench, ICLR 2026): https://arxiv.org/abs/2506.05690
- *GraphRAG-Bench: Challenging Domain-Specific Reasoning* (2025): https://arxiv.org/abs/2506.02404
- *Less is More: Denoising Knowledge Graphs for RAG* (Deg-RAG, 2025): https://arxiv.org/abs/2510.14271
- Traag, Waltman, van Eck, *From Louvain to Leiden* (Sci. Reports 2019): https://www.nature.com/articles/s41598-019-41695-z
- Cormack, Clarke, Büttcher, *Reciprocal Rank Fusion* (SIGIR 2009): https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- Es et al., *RAGAS: Automated Evaluation of RAG* (2023): https://arxiv.org/abs/2309.15217

**Docs, blogs and repos**
- Microsoft GraphRAG docs: https://microsoft.github.io/graphrag/ and releases: https://github.com/microsoft/graphrag/releases
- Microsoft Research, DRIFT search: https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/
- Microsoft Research, LazyGraphRAG: https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/
- Microsoft Research, GraphRAG 1.0: https://www.microsoft.com/en-us/research/blog/moving-to-graphrag-1-0-streamlining-ergonomics-for-developers-and-users/
- LightRAG repo: https://github.com/HKUDS/LightRAG
- Neo4j GraphRAG Python docs: https://neo4j.com/docs/neo4j-graphrag-python/current/
- Neo4j blog, hybrid retrieval with graph traversal: https://neo4j.com/developer-blog/enhancing-hybrid-retrieval-graphrag-python-package/
- Neo4j, building KGs from unstructured data (LangChain `LLMGraphTransformer`): https://neo4j.com/developer/genai-ecosystem/importing-graph-from-unstructured-data/
- GraphRAG patterns catalogue (Neo4j-led): https://graphrag.com/
- LlamaIndex Property Graph Index guide: https://developers.llamaindex.ai/python/framework/module_guides/indexing/lpg_index_guide/
- GraphRAG-Bench repo: https://github.com/GraphRAG-Bench/GraphRAG-Benchmark
