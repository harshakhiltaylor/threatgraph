# Phase 3: ThreatGraph research (domain, data, schema, techniques)

*Research date: 2026-12-03. Counts marked "≈" are estimates: verify them when the data is loaded.*

**Project:** ThreatGraph, a cyber-threat-intelligence (CTI) copilot built on GraphRAG.

**One-line pitch:** ask *"Are we exposed, who would attack us, how, and what do we fix first?"* and get a cited answer. The answer joins MITRE ATT&CK, CISA KEV, CVE/NVD, CWE/CAPEC, EPSS and threat advisories through one knowledge graph.

---

## 1. Domain primer: CTI in 10 minutes

### 1.1 Core vocabulary

| Term | What it is | Example | Source |
|---|---|---|---|
| **CVE** | A unique ID for a publicly known vulnerability. | `CVE-2024-3400` (PAN-OS GlobalProtect command injection) | CVE Program / CVE List |
| **CVSS** | Severity score (0–10) with a vector string. v3.1 is most common. v4.0 is growing. | `9.8 CRITICAL` | NVD, CNAs, CISA ADP |
| **CPE** | A standard name for a product and version. It connects CVEs to "what we run". | `cpe:2.3:o:paloaltonetworks:pan-os:10.2.0:*:*:*:*:*:*:*` | NVD |
| **CWE** | The *type* of weakness that caused a CVE. | `CWE-77` Command Injection | MITRE CWE |
| **CAPEC** | Catalog of attack patterns that exploit weaknesses. | `CAPEC-88` OS Command Injection | MITRE CAPEC |
| **KEV** | CISA's list of CVEs **known to be exploited in the wild**. It includes a ransomware-use flag and a remediation due date. | `knownRansomwareCampaignUse: "Known"` | CISA |
| **EPSS** | Probability (0–1) that a CVE is exploited in the next 30 days. Updated daily. | `0.94` | FIRST.org |
| **ATT&CK** | MITRE's knowledge base of adversary behaviour. **Tactics** = the *why* (goal). **Techniques / sub-techniques** = the *how*. **Procedures** = how a specific group did it. | `TA0001` Initial Access → `T1190` Exploit Public-Facing Application | MITRE ATT&CK |
| **Group (intrusion set)** | A tracked threat actor, with aliases. | `G0016` APT29 = Cozy Bear = Midnight Blizzard = NOBELIUM | ATT&CK, vendors |
| **Software** | Malware or a dual-use tool. | `S0154` Cobalt Strike | ATT&CK |
| **Campaign** | A bounded intrusion operation, attributed to a group. | `C0024` SolarWinds Compromise | ATT&CK |
| **Mitigation** | A preventive control mapped to techniques. | `M1032` Multi-factor Authentication | ATT&CK |
| **Detection strategy / analytic / data component** | How to detect a technique. In ATT&CK v18+, a technique links to a Detection Strategy, which holds platform-specific Analytics, which use Data Components / log sources. | | ATT&CK |
| **STIX 2.1** | JSON graph format for CTI: objects plus `relationship` objects. ATT&CK is published in it. | `intrusion-set --uses--> attack-pattern` | OASIS |

**Actor naming chaos.** This is a core entity-resolution problem. Every vendor names actors differently:

- Microsoft uses weather families. Blizzard = Russia, Typhoon = China, Sandstorm = Iran, Sleet = North Korea.
- CrowdStrike uses animals (Bear, Panda, Kitten, Chollima).
- Mandiant uses APT/UNC/FIN numbers.

ATT&CK `aliases` and the MISP galaxy `synonyms` lists are the public alias dictionaries.

### 1.2 How the pieces connect: the "exposure chain"

```
Asset ─RUNS─► Product(CPE) ◄─AFFECTS─ CVE ─HAS_WEAKNESS─► CWE ─ENABLES─► CAPEC ─MAPS_TO─► Technique
                                       │  ▲                                                  ▲   ▲
                                 IN_KEV│  └─EXPLOITS─ ThreatActor ─USES────────────────────────┘   │
                                       ▼                    │  └─USES─► Software ─USES────────────┘
                              (ransomware flag,             └─TARGETS─► Sector / Country
                               EPSS, due date)                              Technique ◄─MITIGATES─ Mitigation
                                                                            Technique ◄─DETECTS── DetectionStrategy
```

No single document contains this chain. **That is exactly why this project needs GraphRAG.**

### 1.3 Who uses it, and for what (personas)

| Persona | Job to be done | Typical question |
|---|---|---|
| **Vulnerability manager** | Prioritise patching beyond "CVSS ≥ 9". | "Which of our exposed CVEs are in KEV, used by ransomware, with EPSS > 0.5?" |
| **CTI analyst** | Profile actors, track campaigns, attribute reports. | "Profile Volt Typhoon: aliases, targets, techniques, exploited CVEs, recent advisories." |
| **Detection engineer / SOC** | Close detection gaps against relevant threats. | "Which techniques used by actors targeting healthcare have no detection strategy for Linux?" |
| **CISO / risk** | Get a strategic picture. | "What are the dominant ransomware tradecraft trends in 2025–2026 advisories?" |

### 1.4 Commercial products that do this

All of these combine an LLM with a security knowledge graph. That pattern is what we are replicating:

- Microsoft Security Copilot
- Google Threat Intelligence (Gemini + Mandiant + VirusTotal)
- CrowdStrike Charlotte AI
- Recorded Future AI

---

## 2. Data sources (all free)

### 2.1 Structured backbone (authoritative)

| Source | Content | Format / access | Size (≈) | Licence | Update cadence | Gotchas |
|---|---|---|---|---|---|---|
| **MITRE ATT&CK Enterprise**, current **v20.1** (released 2026-11-05) | Tactics, techniques, sub-techniques, groups, software, campaigns, mitigations, detection strategies, analytics, data components, and all relationships. Relationship `description` fields hold **procedure examples with citations**. | STIX 2.1 JSON: `github.com/mitre-attack/attack-stix-data` (`enterprise-attack/enterprise-attack-20.1.json`). Python: `mitreattack-python`. | v20 totals: 182 groups, 971 software, 61 campaigns (across domains). v18 Enterprise: 691 detection strategies, 1,739 analytics, 106 data components. ~200+ techniques and ~470+ sub-techniques. | ATT&CK Terms of Use (free, attribution required) | 2 major releases/year (Apr, Oct) | Filter out `revoked: true` and `x_mitre_deprecated: true`. Follow `revoked-by` relationships to remap old IDs. **v19 split TA0005 Defense Evasion into Stealth (TA0005) and Defense Impairment (TA0112)**. **v18 replaced the old detection fields** with the Detection-Strategy → Analytic → Data-Component model. |
| **CISA KEV** | Exploited CVEs: `cveID, vendorProject, product, vulnerabilityName, dateAdded, shortDescription, requiredAction, dueDate, knownRansomwareCampaignUse, notes, cwes` | JSON/CSV + JSON schema: `github.com/cisagov/kev-data`, or the cisa.gov feed | ≈1.5k+ entries (growing ~15–25/month) | **CC0** | Multiple times per week | `vendorProject` and `product` are **free text, not CPE**. Mapping them to CPE products is an entity-resolution task. |
| **CVE List v5** | Every CVE record (description, references, affected products), plus the **CISA ADP "Vulnrichment"** container: CVSS, CWE, CPE and SSVC for many records the NVD has not yet enriched | JSON 5.x: `github.com/CVEProject/cvelistV5`, bulk zip | ~300k records; we load a subset | CVE Terms of Use | Continuous | The program had a funding scare in April 2025 (CISA extended MITRE's contract with an option to March 2026, and the CVE Foundation was launched). **Mirror the data locally** and do not depend on live APIs. |
| **NVD API 2.0** | CVSS, CWE and **CPE applicability configurations** (precise version ranges) | REST `services.nvd.nist.gov/rest/json/cves/2.0`. Rate limit: **5 req / 30 s without a key, 50 req / 30 s with a free key** (sent as the `apiKey` header) | Subset | Public; NVD Terms of Use | Continuous | Enrichment backlog since 2024: many recent CVEs lack CPE/CVSS in NVD. Fall back to CISA ADP data in CVE List v5. |
| **CWE** | ~940 weaknesses, hierarchy, `Related_Attack_Patterns` (→ CAPEC) | XML/CSV: `cwe.mitre.org/data/downloads.html` | small | MITRE ToU | ~quarterly | Use View 1000 (Research) for the hierarchy. |
| **CAPEC** | ~550 attack patterns, `Related_Weaknesses` (→ CWE), **taxonomy mappings to ATT&CK** | XML, plus STIX 2.1 in `github.com/mitre/cti` | small | MITRE ToU | rare | ATT&CK mappings exist only for a subset of patterns. |
| **CTID Mappings Explorer: KEV → ATT&CK** | For each KEV CVE: `exploitation_technique`, `primary_impact`, `secondary_impact` ATT&CK IDs, made by the "Mapping ATT&CK to CVE for Impact" method. Also NIST 800-53 and cloud-control → ATT&CK mappings. | JSON/CSV/Navigator layers: `center-for-threat-informed-defense.github.io/mappings-explorer` | ≈KEV size (latest seen: KEV snapshot 07.28.2025 on ATT&CK v16.1) | Apache-2.0 | irregular | Built on an older ATT&CK version: **remap revoked IDs to v20**. Newer KEV entries are unmapped, so LLM classification fills that gap (and the mapped set doubles as gold data). |
| **EPSS** | Exploit probability and percentile, per CVE, daily | `api.first.org/data/v1/epss?cve=...` (batch), or daily bulk CSV | all CVEs | free (FIRST terms) | daily | Store `epss` and `epss_date`. The model version changes over time (v4 since 2025). |
| **MISP Galaxy** | `threat-actor.json` (aliases via `meta.synonyms`, country, victims), plus malware/tool clusters | JSON: `github.com/MISP/misp-galaxy` | ~800+ actors | check per-cluster licence (mostly CC0/BSD) | frequent | Broader than ATT&CK. Use it as the **alias dictionary** for entity resolution. |

### 2.2 Unstructured corpus (what the LLM extracts from)

| Source | Why | Access | Notes |
|---|---|---|---|
| **CISA Cybersecurity Advisories (AA-series, joint advisories)** | High-quality, actor-focused, recent. **Most include an ATT&CK technique table**, which is *gold labels for free* (§7). | `cisa.gov/news-events/cybersecurity-advisories` (HTML + PDF) | US-government work. Some joint advisories include partner content. Scope: a few hundred advisories, 2020–2026. |
| **ATT&CK procedure examples** (relationship descriptions) | Short, cited sentences such as "APT29 has used spearphishing with a link…". A great text layer and an ER test bed. | Already in the STIX bundle | Thousands of short texts. Each links to the original vendor report URL. |
| **Vendor threat reports** (Microsoft, Mandiant, Talos, Unit 42 …) | Richest detail. | Via ATT&CK `external_references` URLs | **Copyrighted**: fetch only for local research and do not redistribute. Optional, phase 2 of the build. |
| **Synthetic asset inventory** | Makes "are *we* exposed?" answerable. Also *defeats LLM memorisation* in evaluation. | Generated by us: ~50–100 assets with CPEs drawn from KEV products | Clearly labelled synthetic. |

### 2.3 Evaluation datasets (external)

| Dataset | What it tests | Licence / access |
|---|---|---|
| **CTIArena / CTIConnect** ([arXiv 2510.11974](https://arxiv.org/abs/2510.11974)) | 691 QA pairs (371 structured, 150 unstructured, 170 hybrid; 9 tasks) grounded in **CVE, CWE, CAPEC and ATT&CK**, the same sources as ours. A later version reports 1,860 expert-verified QA (KDD '26). Hybrid tasks stay hard even with retrieval. | `github.com/peng-gao-lab/CTIArena` |
| **CTIBench** ([arXiv 2406.07599](https://arxiv.org/abs/2406.07599), NeurIPS 2024) | CTI-RCM (CVE → CWE), CTI-VSP (CVSS), CTI-ATE (ATT&CK technique extraction), CTI-TAA (actor attribution, aliases accepted), CTI-MCQ | HF `AI4Sec/cti-bench` |
| **AnnoCTR** ([arXiv 2404.07765](https://arxiv.org/abs/2404.07765), LREC-COLING 2024) | 400 CTI reports, 120 annotated with entities, tactics and techniques linked to ATT&CK and Wikipedia. It found that **ATT&CK descriptions are effective for augmenting technique linking**. | CC-BY-SA |
| **TRAM** (MITRE CTID) | Sentence-level multi-label ATT&CK technique annotations | Apache-2.0 |

---

## 3. Prior art and what it teaches us

1. **"Beyond RAG for CTI"** (Hamzić et al., AIT/TU Wien, [arXiv 2604.11419](https://arxiv.org/abs/2604.11419), Apr 2026). It compares four approaches on a Neo4j CTI graph (17 entity types, 20 relation types), over 3,300 QA pairs:
   - vector RAG;
   - graph-only Text2Cypher (GRAG);
   - agentic Text2Cypher with critique (AGRAG);
   - hybrid Cypher + full-text/vector (HRAG).

   Findings:
   - The hybrid improved composite quality **by up to 35% on multi-hop** vs vector RAG.
   - Hallucination rate: RAG 45.8%, GRAG 34.1%, AGRAG 17.4%, **HRAG 12.4%**.
   - Correct refusal on unanswerable questions: **HRAG 76%**, GRAG 44%, RAG 0%.
   - **Graph-only Text2Cypher was brittle.** Unknown relation or property names caused endless repair loops, it never abstained on empty results, it collapsed on out-of-schema questions, and it was vulnerable to "schema evasion" prompts (82.5% attack success).
   - Latency: RAG 1.3 s, AGRAG 9.5 s, HRAG 47 s, GRAG 128 s.
   - **Lessons:**
     - Text2Cypher must never be the only path.
     - Always run a text fallback in parallel.
     - Treat empty results as a reason to abstain, not to retry forever.
     - Cap retries.
     - Prefer **deterministic Cypher templates** for the common multi-hop patterns.
2. **"Operationalizing CTI with GraphRAG"** (Kabra et al., IIT Bombay, [arXiv 2608.13050](https://arxiv.org/abs/2608.13050), Aug 2026). It compares Microsoft GraphRAG Local and Global search vs naive RAG for generating threat-hunting plans from 9 reports.
   - Total scores were roughly tied.
   - But GraphRAG plans survived IOC rotation 100% of the time vs 29% for naive RAG, because they were more behaviour-focused and less tied to brittle IOCs.
   - Global search *silently failed on sparse graphs*.
   - PDF artefacts (watermarks) broke extraction.
   - Prompt changes moved scores more than the retriever choice did.
   - **Lessons:**
     - Clean the text before extraction.
     - Community reports need enough graph density.
     - Invest in prompts.
     - Keep naive RAG for fact lookups.
3. **CTIArena / CTIConnect:** LLMs do poorly closed-book on heterogeneous CTI. Retrieval helps a lot, and *hybrid structured + unstructured* questions remain the hardest. Our router and hybrid retriever target exactly this category.
4. **AnnoCTR:** technique linking works much better when the model is given ATT&CK technique descriptions as candidates or context. That supports **retrieval-augmented classification** (§5.3).
5. **General GraphRAG lessons** (Phase 1): entity resolution quality, provenance, routing, and a vector baseline all matter.

---

## 4. Graph schema

### 4.1 Design principles

1. **Four layers.**
   - *Backbone*: authoritative structured data.
   - *Extracted*: LLM output from text.
   - *Lexical*: documents and chunks.
   - *Derived*: communities, scores, embeddings.

   Plus an *Org* layer for the synthetic inventory.
2. **Canonical IDs** are the primary keys wherever an authority exists: ATT&CK IDs (`T1190`, `G0016`, `S0154`, `M1032`, `C0024`, `TA0001`), plus STIX UUIDs, `CVE-…`, `CWE-…`, `CAPEC-…`, and CPE `vendor:product`.
3. **Every edge carries provenance:**
   - `source` ∈ {attack, kev, cvelist, nvd, cwe, capec, ctid, epss, misp, llm};
   - `source_ref` (URL or doc ID), `confidence` (1.0 for authoritative), `evidence` (chunk IDs), `first_seen`, `last_seen`;
   - `attack_version` where relevant.
4. **LLM edges never overwrite authoritative ones.** If the LLM finds an edge that already exists, increment `support_count` and append evidence. If the edge is new, mark it `source:'llm'` so it is shown as "reported in advisory X" and not as fact.
5. **Time-aware:** `kev_date_added`, `published`, `first_seen`/`last_seen` on edges, and an advisory `published_date`. This enables "what's new this quarter?".

### 4.2 Node labels

| Label | Key | Main properties | Layer |
|---|---|---|---|
| `Tactic` | `attack_id` (TA00xx) | name, shortname, description | backbone |
| `Technique` | `attack_id` (T1234 / T1234.001) | name, description, is_subtechnique, platforms[], url, embedding | backbone |
| `ThreatActor` | `attack_id` (G0xxx) or `ta:<slug>` | name, aliases[], description, country, motivation, embedding | backbone + extracted |
| `Malware` / `Tool` (also `:Software`) | `attack_id` (S0xxx) or slug | name, aliases[], platforms[], description, embedding | backbone + extracted |
| `Campaign` | `attack_id` (C0xxx) or slug | name, first_seen, last_seen, description | backbone + extracted |
| `Mitigation` | `attack_id` (M1xxx) | name, description | backbone |
| `DetectionStrategy` / `Analytic` / `DataComponent` | attack_id / stix_id | name, platforms[], description | backbone |
| `Vulnerability` | `cve_id` | description, cvss_score, cvss_vector, severity, published, in_kev, kev_date_added, kev_due_date, ransomware_use, epss, epss_percentile, embedding | backbone |
| `Weakness` | `cwe_id` | name, description, abstraction | backbone |
| `AttackPattern` | `capec_id` | name, description, likelihood, severity | backbone |
| `Product` | `cpe_vendor:cpe_product` | vendor, product, display_name, aliases[] (from KEV free text) | backbone + ER |
| `Vendor` | `cpe_vendor` | name | backbone |
| `Sector` | slug | name (fixed list: healthcare, energy, government, finance, …) | extracted |
| `Country` | ISO-3166 alpha-2 | name | extracted |
| `Asset` | asset_id | hostname, role, criticality, internet_facing, owner | org (synthetic) |
| `Document` | doc_id (e.g. `AA24-193A`) | title, url, published_date, source_type, tlp | lexical |
| `Chunk` | chunk_id | text, position, token_count, embedding | lexical |
| `Community` | `level:id` | level, title, summary, findings[], rating, embedding | derived |

### 4.3 Relationships

| Relationship | From → To | Source(s) |
|---|---|---|
| `SUBTECHNIQUE_OF` | Technique → Technique | attack |
| `IN_TACTIC` | Technique → Tactic | attack (kill-chain phases) |
| `USES` | ThreatActor / Campaign / Software → Technique / Software | attack, llm |
| `ATTRIBUTED_TO` | Campaign → ThreatActor | attack, llm |
| `MITIGATES` | Mitigation → Technique | attack |
| `DETECTS` | DetectionStrategy → Technique; `HAS_ANALYTIC` DetectionStrategy → Analytic; `USES_DATA` Analytic → DataComponent | attack (v18+ model) |
| `EXPLOITS` | ThreatActor / Software / Campaign → Vulnerability | llm (advisories), attack (procedure text) |
| `AFFECTS` | Vulnerability → Product (props: version ranges) | nvd, cvelist/ADP, kev |
| `MADE_BY` | Product → Vendor | nvd |
| `HAS_WEAKNESS` | Vulnerability → Weakness | nvd, cvelist/ADP, kev `cwes` |
| `CHILD_OF` | Weakness → Weakness | cwe |
| `EXPLOITED_BY_PATTERN` | Weakness → AttackPattern | cwe/capec |
| `MAPS_TO` | AttackPattern → Technique | capec |
| `ENABLES` (props: `mapping_type` ∈ exploitation / primary_impact / secondary_impact) | Vulnerability → Technique | ctid, llm |
| `TARGETS` | ThreatActor / Campaign → Sector / Country | llm, misp |
| `ORIGINATES_FROM` | ThreatActor → Country | misp, llm |
| `RUNS` | Asset → Product (props: version) | org |
| `HAS_CHUNK`, `NEXT_CHUNK` | Document → Chunk, Chunk → Chunk | lexical |
| `MENTIONS` | Chunk → any entity (props: span, confidence) | llm/regex |
| `DESCRIBES` | Document → ThreatActor / Campaign (main subject) | llm |
| `IN_COMMUNITY` | entity → Community; `PARENT_OF` Community → Community | derived |

### 4.4 Indexes

- **Unique constraints** on every key above.
- **Full-text (BM25) index** on `name + aliases` for actors, software, techniques, products and campaigns, and on `Chunk.text`. This is essential, because IDs and names (`T1566.001`, `CVE-2024-3400`, "Volt Typhoon") are lexical, not semantic.
- **Vector indexes** on `Technique`, `ThreatActor`, `Software`, `Vulnerability`, `Chunk` and `Community` embeddings.

### 4.5 Example query (the "are we exposed?" template)

```cypher
// Exposed KEV vulns on our assets, who exploits them, and the mitigations that cover the most of their techniques
MATCH (a:Asset)-[:RUNS]->(p:Product)<-[:AFFECTS]-(v:Vulnerability {in_kev: true})
OPTIONAL MATCH (actor:ThreatActor)-[:EXPLOITS]->(v)
OPTIONAL MATCH (v)-[:ENABLES]->(t:Technique)<-[:MITIGATES]-(m:Mitigation)
RETURN a.hostname, v.cve_id, v.epss, v.ransomware_use,
       collect(DISTINCT actor.name)  AS actors,
       collect(DISTINCT m.attack_id + ' ' + m.name) AS mitigations
ORDER BY v.ransomware_use = 'Known' DESC, v.epss DESC
LIMIT 25
```

### 4.6 Expected size (≈, for planning)

- Backbone: ~15–30k nodes and ~60–150k edges (ATT&CK, KEV-centred CVE subset of ~5–10k, CWE, CAPEC, products).
- Corpus: a few hundred advisories → ~5–10k chunks.
- This easily fits a laptop: Neo4j Community and Neo4j GDS Community, which includes Leiden, PageRank and node similarity (limited to 4 cores).
- LLM extraction cost: a few hundred advisories × ~10k tokens × (1 pass + 1 gleaning) ≈ **5–10M input tokens**. That is low tens of dollars with a mid-tier model. Cache everything.

---

## 5. Which GraphRAG techniques fit, and how

### 5.1 Build-time techniques

| Technique | How it applies to ThreatGraph |
|---|---|
| **Structured ingest first** | Load ATT&CK, KEV, CVE/NVD, CWE, CAPEC, CTID and EPSS deterministically. This gives a clean backbone *before* any LLM runs. Most GraphRAG projects lack this, and it is our biggest quality lever. |
| **Text cleaning + structure-aware chunking** | Advisories have sections (summary, technical details, ATT&CK tables, IOC tables, mitigations). Chunk by section, ~600–1,000 tokens with 10–15% overlap. **Strip the ATT&CK and IOC tables from the extraction input and keep them as gold labels.** Remove PDF artefacts (lesson from the IIT Bombay paper). |
| **Regex pre-extraction** | Exact IDs at zero cost and 100% precision: `CVE-\d{4}-\d{4,7}`, `T\d{4}(\.\d{3})?`, `CWE-\d+`, `CAPEC-\d+`, `G\d{4}`, `S\d{4}`, `M\d{4}`, `C\d{4}`, `TA\d{4}`. |
| **Schema-guided LLM extraction** with structured output + 1 gleaning pass | Closed schema from §4: ThreatActor, Malware, Tool, Campaign, Vulnerability, Technique (as a *behaviour description*), Sector, Country, Product. Relations: USES, EXPLOITS, TARGETS, ATTRIBUTED_TO, ORIGINATES_FROM. Each relation must quote an **evidence span**. |
| **Entity linking / resolution (cascade)** | 1) regex ID → 2) exact alias dictionary (ATT&CK `aliases` + MISP `synonyms` + KEV product strings) → 3) fuzzy string match (normalised) → 4) embedding kNN over `name + description` → 5) LLM adjudication on ambiguous pairs → 6) otherwise create a new node flagged `unlinked`, for review. |
| **Retrieval-augmented technique classification** | ATT&CK has 600+ techniques, too many for one prompt. For each behaviour span: embed it, retrieve the top-20 candidate techniques by description, then the LLM picks 0–N with justification. This follows the AnnoCTR finding and the TRAM approach. |
| **KEV product → CPE resolution** | Map KEV `vendorProject`/`product` free text to NVD CPE `vendor:product` (exact → fuzzy → embedding → LLM). This is needed to join KEV with the inventory. |
| **Version bridging** | Remap CTID KEV mappings and old procedure references from ATT&CK v16 to v20 via `revoked-by`. Handle the v19 tactic split. |
| **Description summarisation** | Merge an entity's LLM-extracted descriptions from many advisories into one canonical "reported activity" summary, kept separate from the authoritative ATT&CK description. |
| **Embeddings** | Embed Technique (name + description + a few procedure examples), Actor, Software, Vulnerability, Chunk and Community. |
| **Community detection: Leiden, hierarchical** | Run it on an **actor–software–technique–CVE projection**, weighted by evidence count. Communities ≈ tradecraft clusters (e.g. "edge-device exploitation by PRC actors", "ransomware affiliates using RMM tools"). Run it per time slice (by year) as well, for trend questions. |
| **Community reports** | LLM-written title, summary, key findings and importance rating, with ATT&CK and CVE IDs cited. Skip or merge communities that are too sparse (the Global-search failure mode). |
| **Graph features** | Node similarity (Jaccard on technique sets) for "actors similar to X". PageRank for technique prevalence. Degree-normalised weights to tame hub nodes such as T1059 Command and Scripting Interpreter. |

### 5.2 Query-time techniques: router + retrievers

| Question type | Example | Retriever | Why |
|---|---|---|---|
| **ID lookup** | "What is CVE-2024-3400?" | Regex → direct node fetch + 1-hop neighbourhood | Exact, cheap, no hallucination. |
| **Entity profile (local)** | "Profile Volt Typhoon." | Hybrid seed (BM25 aliases + vector) → k-hop expansion with fan-out caps → procedure texts + advisory chunks + community report → token-budgeted context | Classic GraphRAG local search. |
| **Exposure / known multi-hop pattern** | "Are we exposed to actors targeting energy?" | **Parametrised Cypher templates** (asset → product → CVE → actor → technique → mitigation), then the LLM narrates | Deterministic, fast and correct. This avoids the Text2Cypher brittleness found by Hamzić et al. |
| **Connection** | "How is APT29 linked to CVE-2023-42793?" | Weighted shortest / all-shortest paths with relationship-type filters | Path *is* the answer. |
| **Ad-hoc structured / aggregate** | "How many KEV CVEs affecting Ivanti were added in 2026 and used by ransomware?" | **Text2Cypher with guardrails** (read-only user, schema + few-shots in the prompt, `EXPLAIN` validation, max 2 retries, LIMIT, **abstain on empty**) **run in parallel with hybrid text retrieval as fallback** | The paper shows the hybrid fallback cuts hallucination and enables refusal. |
| **Prioritisation / ranking** | "Which mitigations give us the most coverage against actors exploiting our CVEs?" | **Personalized PageRank** seeded on the relevant actors and CVEs, over USES/ENABLES/MITIGATES; or greedy set cover | Ranks by how many independent paths lead to a node (HippoRAG idea). |
| **Global / trend** | "Main ransomware tradecraft trends in 2025–26 advisories?" | **Global search**: map-reduce over (time-sliced) community reports; **DRIFT** for follow-up drill-down | Only community summaries can answer corpus-wide questions. |
| **Detection/mitigation gaps** | "Which APT29 techniques lack a Windows detection strategy?" | Cypher template with set difference | Pure graph logic. |
| **Unanswerable / out-of-scope** | "What is APT29's favourite food?" | Router plus empty-result check → **abstain** | Required for trust, and measured in evaluation. |

**Shared retrieval stack:**

- query analysis: regex IDs, entity linking with the same cascade as indexing, question-type classification;
- **hybrid search**: BM25 + vector on chunks, entities and community reports, fused with **RRF**;
- **cross-encoder reranking** of the top ~50 down to ~10;
- context assembly with a token budget per section (graph facts as readable lines, source text, community report);
- an answer prompt that **requires citations**: ATT&CK IDs, CVE IDs, advisory IDs and chunk IDs;
- **a post-hoc citation check**: every cited ID must appear in the retrieved context.

---

## 6. Distinctive "industry-grade" features this enables

- **Exposure report:** for the inventory, a ranked list of exposed KEV CVEs, with actors, techniques and the top mitigations, plus a reasoning path for each.
- **Actor dossier:** aliases across vendors, targets, TTP heatmap, exploited CVEs, advisories, and similar actors.
- **ATT&CK Navigator layer export:** download the technique set of any answer as a Navigator JSON layer. This is the standard way security teams share TTPs.
- **Explainability:** every answer shows the subgraph or path used, with each edge's `source`. Authoritative and LLM-reported edges are visually distinct.
- **Incremental updates:** daily KEV and EPSS refresh, new advisories ingested without a full re-index, and community reports re-generated only for touched communities.

---

## 7. Evaluation plan (domain-specific)

The rare advantage of this domain is that **ground truth exists for almost every layer**.

| Layer | Gold source | Metric |
|---|---|---|
| Technique extraction from text | ATT&CK tables in CISA advisories (removed from input); TRAM; AnnoCTR; CTIBench CTI-ATE | Precision / recall / F1 per document (micro and macro) |
| Relation extraction | Hold out ATT&CK `uses`/`attributed-to` edges whose procedure text is in the corpus. Check whether extraction recovers them. | Edge recall@doc, precision (LLM-judge + spot checks) |
| Entity resolution | ATT&CK `aliases` + MISP `synonyms` (held-out alias → canonical); hand-labelled KEV product → CPE sample (~100) | Linking accuracy; duplicate rate; wrong-merge rate |
| CVE → CWE, CVE → technique | NVD/ADP CWE labels; CTID KEV mappings; CTIBench CTI-RCM | Accuracy / F1 |
| Retrieval | Templated questions with known supporting nodes | Recall@k of supporting nodes/chunks, MRR, nDCG |
| QA (factual, multi-hop) | **Auto-generated from graph paths with exact set answers** (e.g. "Which KEV CVEs in products by vendor X are exploited by actors that target sector Y?" → Cypher gives the gold set), plus ~50 hand-written; CTIArena/CTIConnect subset | Set precision/recall/F1, exact match, LLM-judge correctness |
| Global questions | Pairwise LLM-judge vs the vector baseline (comprehensiveness, diversity, empowerment, directness), randomised order, multiple runs | Win rate |
| Trust | Unanswerable set (~10%) + adversarial / out-of-schema prompts | Correct-refusal rate, faithfulness (RAGAS-style), citation validity, hallucination rate |
| System | — | p50/p95 latency per route, $ per query, indexing $ and time, incremental-update time |

**Contamination control.** This domain has a specific trap: LLMs have *memorised* much of ATT&CK and older CVEs, so a good score can come from memory instead of retrieval. Defences:

1. Always report a **closed-book baseline** (LLM, no retrieval).
2. Weight the test set towards **post-cutoff data**: 2026 KEV additions, ATT&CK v19/v20 changes such as the TA0112 split, and recent advisories.
3. Weight it towards **org-specific questions** over the synthetic inventory, which no model has seen.
4. Score **faithfulness and citations**, not just correctness.

**Baselines and ablations:**

- closed-book LLM;
- vector RAG;
- graph-only Text2Cypher;
- the full hybrid system;
- then remove one component at a time: entity resolution, community reports, reranker, router, templates.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| CVE/NVD availability (funding events, NVD backlog) | Mirror the data locally; prefer CVE List v5 + CISA ADP; NVD is an optional enrichment. |
| ATT&CK version drift (revocations, tactic split) | Pin the version per load; `attack_version` on nodes; remap via `revoked-by`; version check in tests. |
| Extraction noise and hallucinated edges | Closed schema, evidence spans, confidence, `source:'llm'` separation, ER cascade, evaluation against gold. |
| Text2Cypher brittleness and prompt-injection via questions | Templates first, read-only DB user, validation, retry cap, abstain on empty, parallel text fallback. |
| Prompt injection *inside documents* (threat reports quote attacker text) | Treat document text as data. Use delimiters, and never execute instructions from retrieved text. Note that GraphRAG-specific attack research exists (GraphRAG-LTM, [arXiv 2610.19549](https://arxiv.org/abs/2610.19549)). |
| Licensing | Use only free sources. Do not redistribute vendor reports. Attribute MITRE. Label the inventory as synthetic. |
| LLM memorisation inflating scores | Contamination controls (§7). |
| Cost | Regex + structured backbone first; cache LLM calls; cheap model for extraction and strong model for answers; tune prompts on a 10-document sample before the full run. |

---

## 9. Decisions to make before Phase 4 (build plan)

1. **LLM provider:** Claude API (recommended: strong structured extraction and long context), OpenAI, or local models (Ollama; free, but weaker extraction).
2. **Embeddings and reranker:** hosted (e.g. Voyage, OpenAI) vs local (`bge-m3` / `bge-reranker-v2-m3`, free, runs on a laptop).
3. **Graph DB:** Neo4j Community + GDS in Docker (recommended: Cypher, vector + full-text indexes, Leiden/PageRank built in) vs a lighter embedded option (Kùzu / NetworkX).
4. **UI:** Streamlit (fast, Python-only) vs Next.js (more polished, more work) vs API + CLI only.
5. **Scope of the first release:** structured backbone + CISA advisories only (recommended), or vendor reports too.
6. **Budget ceiling** for LLM spend during indexing and evaluation.

---

## Sources

**Data and standards**
- ATT&CK updates and v20/v20.1 changelog: https://attack.mitre.org/resources/updates/ , https://attack.mitre.org/resources/changelog.html
- ATT&CK v19 (Defense Evasion split): https://attack.mitre.org/resources/updates/updates-april-2026/
- ATT&CK v18 (detection strategies): https://attack.mitre.org/resources/updates/updates-october-2025/ , https://mitre-attack.github.io/attack-data-model/docs/principles/attack-detections
- ATT&CK data and tools: https://attack.mitre.org/resources/attack-data-and-tools/
- CISA KEV: https://www.cisa.gov/kev , data repo: https://github.com/cisagov/kev-data
- NVD API: https://nvd.nist.gov/developers/start-here
- CVE program contract extension (2025): https://therecord.media/cisa-extends-cve-program-contract-with-mitre
- CTID Mappings Explorer (KEV → ATT&CK): https://center-for-threat-informed-defense.github.io/mappings-explorer/external/kev , https://ctid.mitre.org/projects/mapping-attck-to-cve-for-impact/ , https://ctid.mitre.org/blog/2025/02/13/pkev-blog/
- FIRST EPSS API: https://api.first.org/epss
- MISP Galaxy: https://github.com/MISP/misp-galaxy , format draft: https://datatracker.ietf.org/doc/html/draft-dulaunoy-misp-galaxy-format-08
- CISA ATT&CK mapping best practices: https://www.cisa.gov/uscert/best-practices-mitre-attckr-mapping ; example advisory with ATT&CK table: https://www.cisa.gov/news-events/cybersecurity-advisories/aa24-193a

**Research**
- Hamzić et al., *Beyond RAG for Cyber Threat Intelligence* (2026): https://arxiv.org/abs/2604.11419
- Kabra et al., *Operationalizing Cyber Threat Intelligence with GraphRAG* (2026): https://arxiv.org/abs/2608.13050
- *CTIArena / CTIConnect* (2025/KDD '26): https://arxiv.org/abs/2510.11974
- *CTIBench* (NeurIPS 2024): https://arxiv.org/abs/2406.07599
- Lange et al., *AnnoCTR* (LREC-COLING 2024): https://arxiv.org/abs/2404.07765
- *GraphRAG-LTM* (attacks on GraphRAG, 2026): https://arxiv.org/abs/2610.19549
- Plus the Phase 1 GraphRAG references in `01-graphrag-theory.md`.
