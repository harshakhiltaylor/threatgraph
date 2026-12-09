# ThreatGraph

A local, zero-cost GraphRAG copilot for cyber threat intelligence (CTI). It builds one knowledge graph in Neo4j from authoritative public sources (MITRE ATT&CK, CISA KEV, CVE, CWE, CAPEC, EPSS, MISP, CTID mappings). It then adds a layer extracted by a local LLM from CISA advisories. Questions are answered with citations from that graph, or the system abstains.

Everything runs on your machine: Neo4j in Docker, a local Ollama model, local BGE embedding and rerank models. No paid APIs, no cloud models. The total cost of building, running and evaluating the project is **$0**.

## Architecture

```mermaid
flowchart TB
  subgraph IDX["Indexing: tg download / ingest / corpus / extract / enrich"]
    SRC["ATT&CK STIX, KEV, CVE records, NVD (not wired), CWE, CAPEC,<br/>CTID KEV-to-ATT&CK, EPSS, MISP, synthetic inventory"] --> LOAD["parse, GraphBatch, loader (MERGE + provenance)"]
    LOAD --> NEO[("Neo4j 5.26 + GDS<br/>backbone graph")]
    ADV["CISA advisories"] --> CH["parse, gold tables, chunk,<br/>Document / Chunk / regex MENTIONS"] --> NEO
    CH --> EXT["local LLM extraction (Ollama)<br/>resolver cascade, technique linker,<br/>writer: source='llm' + evidence"] --> NEO
    NEO --> EMB["embeddings (bge-m3), vector + fulltext indexes,<br/>GDS Leiden, community reports"] --> NEO
  end
  subgraph QRY["Querying: tg ask / Streamlit app"]
    Q["question"] --> AN["analyze: regex IDs, revoked remap,<br/>entity linking, question type"] --> RT{"router"}
    RT -->|"ID_LOOKUP"| R1["node + 1-hop"]
    RT -->|"PROFILE"| R2["hybrid seeds + local expansion + community report"]
    RT -->|"EXPOSURE / COVERAGE_GAP"| R3["Cypher templates"]
    RT -->|"CONNECTION"| R4["shortest paths"]
    RT -->|"PRIORITIZE"| R5["Personalized PageRank"]
    RT -->|"AGGREGATE"| R6["guarded Text2Cypher + hybrid fallback"]
    RT -->|"GLOBAL"| R7["map-reduce over community reports"]
    RT -->|"OUT_OF_SCOPE / empty"| AB["abstain"]
    R1 & R2 & R3 & R4 & R5 & R6 & R7 --> CTX["hybrid text (BM25 + vector, RRF), rerank,<br/>token-budgeted context"] --> ANS["local LLM answer + citations,<br/>citation check, ATT&CK Navigator layer"]
  end
  NEO <--> QRY
```

Evaluation (`tg eval`) sits beside this: extraction P/R/F1, entity-resolution accuracy, retrieval recall@k, QA set-F1, LLM judge scores, abstention rate, latency, and baselines.

## Data sources and licences

`tg download` fetches the bulk sources listed in `SOURCES` in `src/ingest/download.py`: `attack`, `kev`, `cwe`, `capec`, `misp_actors`, `ctid_kev`. CVE records (`fetch_cve_records`, cached per ID) and EPSS are fetched by `ingest`, and the CISA advisories by `corpus`. NVD fetch support exists (`fetch_nvd`, optional `TG_NVD_API_KEY`) but is not wired into `tg ingest`; CVE data comes from CVE records, EPSS and KEV. Details are in [docs/03-threatgraph-research.md](docs/03-threatgraph-research.md).

| Source | Licence / terms |
|---|---|
| MITRE ATT&CK, CWE, CAPEC | MITRE Terms of Use: free, attribution required |
| CISA KEV | CC0 |
| CVE List / records | CVE Terms of Use |
| NVD (fetcher exists, not wired into `tg ingest`) | NVD Terms of Use |
| CTID Mappings Explorer (KEV to ATT&CK) | Apache-2.0 |
| MISP Galaxy (threat actors, aliases) | per-cluster licence, mostly CC0 / BSD |
| EPSS | FIRST terms |
| CISA advisories | US government publications, used as text to extract from |

Vendor reports are not downloaded or redistributed. The asset inventory (hosts, products, sectors) is **synthetic** and generated for demonstration; it says nothing about any real organisation. ATT&CK data is used with attribution to MITRE.

## Quickstart

Prerequisites: Python 3.12 with [uv](https://docs.astral.sh/uv/), Docker, and [Ollama](https://ollama.com). Tested on an Apple-silicon Mac with 16 GB RAM.

```bash
uv sync
cp .env.example .env            # set TG_NEO4J_PASSWORD
docker compose up -d            # Neo4j 5.26 + GDS plugin on 127.0.0.1:7474 / :7687 (localhost only)
ollama pull qwen3.5:9b

uv run tg init-db               # constraints, indexes, Sector / Country seeds
uv run tg download              # bulk sources into data/raw/<source>/<date>/
uv run tg ingest                # backbone graph
uv run tg corpus                # CISA advisories, lexical graph, node embeddings
uv run tg extract               # LLM extraction (slow; resumable)
uv run tg enrich                # Leiden communities, community reports, embeddings

uv run tg ask "Which ATT&CK techniques does APT29 use for initial access?"
uv run streamlit run app/streamlit_app.py
```

Other commands:

| Command | Purpose |
|---|---|
| `tg stats` | Node counts per label and relationship counts per type |
| `tg update` | Incremental update: new KEV/CVE/EPSS, new advisories, stale community reports (no Leiden re-run) |
| `tg eval` | Run the evaluation suites |

Useful flags (checked against `tg <cmd> --help`):

- `tg download --force`: re-download today's snapshot.
- `tg ingest --offline-dir DIR` and `tg update --offline-dir DIR`: load local files with no network calls.
- `tg corpus --max N`: cap the number of advisories (default `TG_MAX_ADVISORIES`). `--fake-embed` is for a dim-32 test database only.
- `tg extract --limit N`: max documents. `--redo` re-extracts documents already done. `--fake` is a smoke test.
- `tg ask --json`, `--show-context`, `--fake`.
- `tg eval --system closed_book,vector_rag,t2c_only,full --suite extraction,er,qa,global --limit N --fake`.
- `--fake` on `enrich`, `extract`, `update` is a smoke test for a dim-32 test database. Never use it on the live graph.
- Global `tg -v` turns on debug logging.

Configuration is read from `.env` with the `TG_` prefix (see `.env.example` and `src/config.py`). Key settings: `TG_LLM_MODEL` (default `qwen3.5:9b`), `TG_LLM_NUM_CTX` (16384), optional per-role overrides `TG_EXTRACT_MODEL`, `TG_ANSWER_MODEL`, `TG_JUDGE_MODEL`, `TG_ROUTER_MODEL`, `TG_EMBED_MODEL` (`BAAI/bge-m3`), `TG_RERANK_MODEL` (`BAAI/bge-reranker-v2-m3`), `TG_TORCH_DEVICE` (`mps`), `TG_GLEANING_PASSES`, `TG_CONTEXT_BUDGET_TOKENS`, `TG_MIN_RERANK_SCORE`.

### Zero-cost rule

Cloud models are refused. `src/config.py` defines `is_cloud_model`, which flags any model name containing `cloud`. The settings validator raises "cloud models are not allowed (zero-cost rule)" for any LLM model setting that matches.

## GraphRAG techniques and where they live

| Technique | Files |
|---|---|
| LLM entity/relation extraction with optional gleaning; entity resolution cascade; retrieval-augmented technique linking; provenance-tagged writes | `src/extract/` (`extractor.py`, `resolver.py`, `technique_linker.py`, `writer.py`, `pipeline.py`) |
| Leiden communities (GDS), community reports, embeddings | `src/graph/` (`communities.py`, `reports.py`, `embeddings.py`, `projections.py`) |
| Local search: seeds, graph expansion | `src/retrieve/local.py` |
| Hybrid search (BM25 + vector) fused with RRF, then cross-encoder rerank | `src/retrieve/hybrid.py`, `src/retrieve/rerank.py` |
| Personalized PageRank and shortest paths | `src/retrieve/ppr.py`, `src/retrieve/paths.py` |
| Cypher templates for exposure and coverage gaps | `src/retrieve/templates.py`, `src/retrieve/facts.py` |
| Text2Cypher, guarded | `src/retrieve/text2cypher.py`, `src/retrieve/schema_doc.py` |
| Global search: map-reduce over community reports | `src/retrieve/global_search.py` |
| Question analysis, router, token-budgeted context | `src/retrieve/query_analysis.py`, `src/retrieve/router.py`, `src/retrieve/context.py` |
| Cited answers, citation validation, abstention, ATT&CK Navigator layer | `src/answer/` (`generate.py`, `citations.py`, `navigator.py`) |
| Incremental update | `src/update.py` |
| Evaluation suites, baselines, judge, metrics | `src/eval/` |
| Streamlit UI | `app/streamlit_app.py`, `app/components.py` |
| Service facade used by CLI, UI and eval | `src/service.py` |

## Evaluation

`tg eval` writes `eval/results/<timestamp>/results.jsonl` and `summary.md` (only `summary.md` is kept in git).

Suites:

- `extraction`: technique extraction against the CTID gold tables (precision, recall, F1).
- `er`: entity-resolution accuracy on held-out aliases.
- `qa`: generated and 30 handwritten questions (`eval/handwritten.jsonl`).
- `global`: pairwise judging of global (corpus-wide) questions.

Systems:

- `closed_book`: the LLM alone, no retrieval. Measures memorisation.
- `vector_rag`: plain vector retrieval over chunks.
- `t2c_only`: Text2Cypher over the graph only.
- `full`: the complete router and retrieval pipeline.

Metrics: set precision / recall / F1 against gold answers, recall@5, recall@10, MRR, LLM-judge correctness / faithfulness / relevance, abstention accuracy on unanswerable questions, false-abstain rate on answerable ones, LLM seconds and mean latency.

First full run: `tg eval --limit 100` on `qwen3.5:9b` (local Ollama), 100 QA items (stratified over 10 templates, including 10 handwritten and 6 unanswerable), 10 global questions, 2026-12-09. Raw rows: `eval/results/<timestamp>/results.jsonl`; tables: `summary.md`.

**QA (100 items)**

| system | F1 | R@5 | R@10 | MRR | judge correctness (1-5) | judge faithfulness | judge relevance | abstain acc (unanswerable) | false abstain (answerable) | mean latency |
|---|---|---|---|---|---|---|---|---|---|---|
| closed_book | 0.047 | - | - | - | 1.27 | - | 3.13 | 0.000 | 0.000 | 20.1 s |
| vector_rag | 0.026 | 0.000* | 0.000* | 0.000* | 2.57 | 4.80 | 4.25 | 0.000 | 0.000 | 20.1 s |
| t2c_only | 0.277 | 0.217 | 0.243 | 0.598 | 2.60 | 5.00 | 4.21 | 1.000 | 0.372 | 7.9 s |
| **full** | **0.429** | **0.481** | **0.544** | **0.751** | **3.57** | 4.84 | **4.72** | 0.667 | 0.117 | 21.0 s |

\* `vector_rag` context items are chunks, which carry chunk IDs, not entity IDs, so entity-level recall@k and MRR are 0 by construction for it.

What it shows:

- The graph matters. `full` beats the LLM alone (`closed_book`) by about 9x on answer F1 and by 2.3 points on judged correctness, and beats plain chunk RAG on both.
- Text2Cypher alone is precise but brittle: it abstains on 37% of answerable questions. `full` cuts that to 12%.
- `full` is strongest where the answer is a graph walk: `cve_enables` F1 0.84, `technique_detection_gap` 0.62, `actor_techniques_mitigated` 0.57, `cve_weakness` 0.68 (judge correctness 4.7-5.0 on all four).
- Weak spots: `actor_alias` ("Which group is also known as X?": F1 0 for every system; `full` abstains on 64% of them, so alias lookup on the question path needs work), `kev_ransomware_vendor` (0.20, below `t2c_only` 0.47) and `org_kev_recent` (0.28, low recall on long lists).

**Global (10 questions, pairwise vs `vector_rag`, win rate; ties 0.5)**

| comprehensiveness | diversity | empowerment | directness |
|---|---|---|---|
| 0.30 | 0.25 | 0.25 | 0.30 |

Community-report global search loses to plain chunk RAG on corpus-wide questions in this run. Treat global search as experimental.

**Extraction (95 documents with CTID gold, micro-averaged)**

| variant | P | R | F1 |
|---|---|---|---|
| combined | 0.520 | 0.679 | 0.589 |
| llm_only | 0.317 | 0.286 | 0.301 |
| regex_only | 0.968 | 0.630 | 0.763 |

The LLM adds recall (0.63 to 0.68) but costs precision, so combined F1 is below regex alone. Non-literal recall (techniques never named by ID in the text) is 0.118.

**Entity resolution (290 held-out aliases)**

Accuracy 0.055 (16 of 290 correct). Methods used: 14 by ID, 4 by fuzzy match, 272 resolved as new. This suite disables the vector and LLM steps to avoid leakage, so it measures exact, ID and fuzzy matching only. Unseen aliases need the vector or LLM step.

## Run times

Measured: full extraction over 177 CISA advisories (2,075 chunks) on `qwen3.5:9b` through local Ollama took about 15 s per chunk on average, of which about 9.7 s is the LLM extract call. That is roughly 8 to 9 hours of LLM time (derived: 2,075 chunks x ~15 s = ~8.6 h) on an Apple-silicon Mac with 16 GB RAM. The pace slowed under RAM contention.

Measured: `tg enrich` (Leiden communities, 141 community reports, 583 entity summaries, re-embedding) took 3,375 s (about 56 min). A later `tg update` that regenerated 25 stale reports took 359 s.

Measured: `tg ask` with the `full` pipeline averaged 21.0 s per question over the 100 eval items (`t2c_only` 7.9 s). Retrieval itself is about 0.2 s; the rest is LLM generation. Repeated questions hit the local LLM cache and return in under 1 s.

Measured: `tg eval --limit 100` (four systems, LLM judge, ten pairwise global questions) took 2 h 48 min wall time, of which 8,890 s was LLM time.

Total cost: **$0**. Everything runs locally with no paid APIs.

## Limitations

- **LLM-reported edges.** Edges from extraction are what an advisory says, not verified fact. The UI draws them dashed, and answers mark them "reported in advisory". Authoritative edges (ATT&CK, KEV, CWE/CAPEC, CTID) are solid.
- **Memorisation.** A local LLM may know ATT&CK and CVEs from training. The `closed_book` baseline measures how much of the QA score needs no graph at all.
- **CVE program dependency.** CVE and KEV data feed the backbone. Disruption to the CVE program would affect freshness. Records are cached locally under `data/raw/` and not re-fetched.
- **Synthetic inventory.** Hosts, products and sectors are generated. Exposure answers show the method, not a real organisation's risk.
- **`org_exposure_actor` gold is empty** until authoritative EXPLOITS edges exist, so that question template has no scored items.
- **`tg update` does not regenerate the synthetic inventory** for new products, and does not re-run Leiden; it refreshes only stale community reports.
- **ER eval runs without vector or LLM resolution.** Node embeddings were built from full alias lists, so using them would leak the held-out aliases. The ER number measures only the non-embedding, non-LLM resolution steps.
- Small local model: slow (see run times) and weaker than hosted models on long or multi-hop answers.

## Troubleshooting

- **GDS plugin missing.** `tg enrich` and PPR need the Graph Data Science library. `docker-compose.yml` sets `NEO4J_PLUGINS=["graph-data-science"]`; the first start downloads it, so the container needs internet once. Check with `RETURN gds.version()` in the Neo4j browser at http://localhost:7474.
- **NVD rate limits.** Only relevant if you wire `fetch_nvd` into your own flow; `tg ingest` does not call it. NVD allows 5 requests per 30 s without a key and 50 with one (`TG_NVD_API_KEY`), and `fetch_nvd` paces itself to that. The CVE record fetch that `tg ingest` does use is separate: it caches each record under `data/raw/cve/<CVE-ID>.json` and never re-fetches it, and the shared HTTP helper retries on 429 and 5xx. If a run stops on a network error, re-run it; cached records are skipped.
- **Ollama model not pulled.** Run `ollama pull qwen3.5:9b` (or whatever `TG_LLM_MODEL` names) and make sure Ollama is running at `TG_OLLAMA_URL`.
- **Out of memory.** Switch `TG_LLM_MODEL` to a smaller model, lower `TG_LLM_NUM_CTX`, or close other apps. Memory contention also slows extraction noticeably.
- **Neo4j vector quantisation.** Vector indexes are created with only dimensions and cosine similarity (`src/schema.py`); the index uses Neo4j defaults, which include quantisation in 5.x. Raw vector-index scores are not cosine: Neo4j returns `(1+cos)/2`, and `src/retrieve/hybrid.py` converts them back with `2*s - 1`. Raw scores cluster near 1.0 (for example ~0.9999), so near-duplicate scores can tie.
- **HF offline mode.** Once the BGE models are cached, set `HF_HUB_OFFLINE=1` to stop Hugging Face network checks.
- **Long runs on macOS.** Prefix with `caffeinate -i` so the machine does not sleep, for example `caffeinate -i uv run tg extract`. Extraction is resumable.

## Tests

```bash
uv run ruff check .
uv run pytest -q -m "not integration"   # unit tests
uv run pytest -m integration            # needs Docker (testcontainers Neo4j)
uv run pytest -m live                   # needs internet or Ollama with the model pulled
```
