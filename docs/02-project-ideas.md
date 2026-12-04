# Phase 2: Project ideas

All five ideas meet the same bar:

- each mirrors a category of **commercial products that exist today**;
- each runs on **free, real, public data**;
- each has questions that are naturally **multi-hop** (facts must be joined) or **global** (about the whole corpus), which is where GraphRAG beats vector RAG (see §6 of `01-graphrag-theory.md`).

Each also mixes **structured data**, which gives a clean backbone graph, with **unstructured text**, which supplies LLM-extracted facts and evidence. That mix is what production GraphRAG systems look like.

---

## 1. FinGraph: SEC filings intelligence and supply-chain risk analyst

**Industry analogs:** AlphaSense, Bloomberg Terminal research, S&P Capital IQ, and Neo4j's SEC-filings GraphRAG reference apps.

**Problem.** Analysts read thousands of 10-K and 10-Q filings to map out who supplies whom, who competes with whom, shared risks, executive and board overlaps, and how risk language changes year over year. The information is spread across filings, and keyword search cannot connect it.

**Data (free).**
- SEC EDGAR APIs (`data.sec.gov`: submissions, XBRL company facts) and EDGAR full-text search. Rules: https://www.sec.gov/os/accessing-edgar-data (requires a descriptive User-Agent and at most 10 requests/sec).
- 10-K sections: Item 1 (business), Item 1A (risk factors), Item 7 (MD&A). Exhibit 21 lists subsidiaries.
- EDGAR-CORPUS (pre-parsed 10-K sections, 1993–2020) on Hugging Face: https://huggingface.co/datasets/eloukas/edgar-corpus
- Insider and ownership filings (Forms 3, 4, 5 and 13F) for people-to-company links.
- Suggested scope: S&P 100 or a single sector (e.g. semiconductors), last 3 fiscal years. That is about 300 filings.

**Example questions.**
- Multi-hop: *"Which suppliers named by both Apple and NVIDIA also cite Taiwan geopolitical risk, and what share of their revenue is exposed?"*
- Global: *"What new risk themes appeared across semiconductor 10-Ks in 2025 compared with 2023?"*
- Structured: *"Which directors sit on the boards of two or more competitors?"*

**Why GraphRAG over normal RAG.**
- Supply chains and board interlocks are graph structures by nature. The answer is a path (`Company → SUPPLIES → Company → FACES_RISK → Risk`), not a paragraph.
- Year-over-year theme questions are global questions. Community reports per sector and per year answer them.
- XBRL gives exact financial numbers, so the system relies less on LLM-extracted numbers.

**Difficulty: Medium–Hard.** Filing HTML is messy. Company name resolution (CIK, ticker, name variants) is the core challenge, and a good one to learn on.

---

## 2. ThreatGraph: Cyber threat intelligence copilot

**Industry analogs:** Microsoft Security Copilot, Recorded Future, Mandiant Threat Intelligence, Google Threat Intelligence.

**Problem.** Security teams must connect vulnerabilities (CVEs), affected products, threat actors, malware, attack techniques and mitigations. That information is spread across NVD, MITRE and hundreds of vendor threat reports. Analysts manually join these sources to answer "are we exposed, and what do we do?".

**Data (free).**
- MITRE ATT&CK (STIX 2.1 JSON): groups, techniques, software, mitigations, campaigns, all already linked. https://github.com/mitre-attack/attack-stix-data
- NVD CVE API 2.0 (CVEs, CVSS scores, CPE product identifiers, CWE weakness types): https://nvd.nist.gov/developers/vulnerabilities
- CISA Known Exploited Vulnerabilities (KEV) catalog, JSON: https://www.cisa.gov/known-exploited-vulnerabilities-catalog
- MITRE CWE and CAPEC (weakness and attack-pattern taxonomies): https://cwe.mitre.org, https://capec.mitre.org
- Unstructured text: CISA cybersecurity advisories, and threat reports from vendor blogs. The LLM extracts actor → CVE → technique links that the structured feeds do not have yet.
- Optional: a mock "company asset inventory" CSV (products and versions), to answer exposure questions.

**Example questions.**
- Multi-hop: *"Which threat groups exploit KEV-listed CVEs in products in our inventory, which ATT&CK techniques do they use, and which mitigations cover the most of them?"*
- Global: *"Summarise the main ransomware tradecraft trends in 2025 advisories."*
- Path: *"How is APT29 connected to CVE-2024-XXXX?"*

**Why GraphRAG over normal RAG.**
- Threat intelligence *is* a graph: STIX itself is a graph format.
- Exposure analysis means traversing **asset → product → CVE → actor → technique → mitigation**. No chunk contains that chain.
- Communities group naturally into campaigns and actor clusters, which makes community reports meaningful.
- The structured backbone (ATT&CK, NVD) is clean, so you can measure the quality of LLM extraction against it. That is a strong evaluation story.

**Difficulty: Medium.** It has the best ratio of data quality to effort of the five. The structured sources are free, clean and well documented.

---

## 3. BioGraph: Biomedical research and drug-repurposing assistant

**Industry analogs:** BenevolentAI, Elsevier Embase AI, BenchSci, and the knowledge-graph platforms pharma companies build in-house.

**Problem.** Researchers ask *"Which approved drugs could plausibly treat disease X?"* or *"Why might drug A cause side effect B?"*. Answering means chaining **drug → target protein → pathway → gene → disease** across millions of papers and databases, with evidence for each link.

**Data (free).**
- PrimeKG (Harvard): a precision-medicine KG with 17k diseases, 4M+ relationships, drugs, genes, pathways and phenotypes. https://github.com/mims-harvard/PrimeKG (Chandak et al., *Scientific Data* 2023).
- PubMed abstracts via NCBI E-utilities, and full texts from the PMC Open Access subset: https://www.ncbi.nlm.nih.gov/books/NBK25501/
- ClinicalTrials.gov API v2: https://clinicaltrials.gov/data-api/api
- openFDA drug adverse events (FAERS): https://open.fda.gov/apis/drug/event/
- Ontologies for entity resolution: MeSH, UMLS (free license), and the ChEMBL / UniProt IDs already in PrimeKG.
- Suggested scope: one disease area (e.g. Alzheimer's or type 2 diabetes), ~5–20k abstracts.

**Example questions.**
- Multi-hop: *"Which FDA-approved drugs target proteins in pathways dysregulated in Alzheimer's, and which have active trials?"*
- Mechanism: *"Explain, with citations, the likely mechanism linking metformin to reduced dementia risk."*
- Global: *"What are the main hypothesis clusters in 2023–2025 Alzheimer's research?"*

**Why GraphRAG over normal RAG.**
- Biology is a network. Drug repurposing is literally path-finding and link prediction.
- Personalized PageRank (HippoRAG-style) surfaces drugs connected to a disease by many independent short paths.
- Ontology IDs make entity resolution precise.
- Scientific claims need provenance. Every edge links back to a PubMed ID.

**Difficulty: Hard.** The domain vocabulary is dense. The data is large. Evaluation needs care, because medical claims are high-stakes, so the system must cite sources and avoid giving advice.

---

## 4. LexGraph: Legal precedent and case-law research assistant

**Industry analogs:** Westlaw KeyCite, LexisNexis Shepard's, Harvey AI, CoCounsel (Thomson Reuters).

**Problem.** Lawyers need to know whether a case is still good law, how a legal principle developed through a chain of citations, and which cases interpret a statute in a certain way. Citation networks and treatment signals (followed, distinguished, overruled) are structure that vector search ignores.

**Data (free).**
- CourtListener (Free Law Project): opinions, the citation graph, dockets, judges. REST API v4 and bulk data. https://www.courtlistener.com/help/api/
- Caselaw Access Project (Harvard): 6.7M US cases, fully open since 2024. https://case.law
- US Code / CFR (statutes and regulations): https://uscode.house.gov, https://www.ecfr.gov
- Suggested scope: one jurisdiction and topic. Examples: US Supreme Court and federal appellate cases on the Fourth Amendment, or copyright fair use. ~5–10k opinions.

**Example questions.**
- Multi-hop: *"Trace how the 'reasonable expectation of privacy' test evolved from Katz to Carpenter, citing the key intermediate cases."*
- Treatment: *"Which cases citing* Smith v. Maryland *distinguished it for digital data?"*
- Global: *"What are the main doctrinal splits among circuits on geofence warrants?"*

**Why GraphRAG over normal RAG.**
- The citation graph is the backbone of legal research.
- LLM-extracted edges such as `FOLLOWS`, `DISTINGUISHES` and `OVERRULES`, plus `INTERPRETS → Statute`, turn it into a reasoning graph.
- PageRank over citations gives a precedent-authority score.
- Communities correspond to doctrines.

**Difficulty: Hard.** Opinions are long (chunking matters). Classifying treatment is subtle. Eval needs legal judgement, though CourtListener's citation data gives some ground truth.

---

## 5. TraceGraph: KYC/AML beneficial-ownership and sanctions investigator

**Industry analogs:** Quantexa, Moody's Orbis / KYC, LSEG World-Check, Sayari, and ICIJ's own Neo4j-based investigations (Panama Papers, Pandora Papers).

**Problem.** Compliance teams must find out who *really* owns or controls a company, and whether anyone in the ownership chain is sanctioned or a politically exposed person (PEP). Ownership is hidden behind layers of shell companies across jurisdictions. Adverse news is unstructured text.

**Data (free for non-commercial use; check each licence).**
- ICIJ Offshore Leaks database (Panama, Paradise, Pandora Papers, etc.), CSV, ODbL licence: https://offshoreleaks.icij.org/pages/database
- OpenSanctions: consolidated sanctions lists, PEPs, and entity links. Free for non-commercial use. https://www.opensanctions.org/datasets/
- GLEIF LEI data, including Level 2 "who owns whom" parent relationships: https://www.gleif.org/en/lei-data/gleif-golden-copy
- UK Companies House bulk data, including Persons with Significant Control: https://download.companieshouse.gov.uk/en_pscdata.html
- Unstructured text: news via the GDELT project (https://www.gdeltproject.org) or OCCRP articles, for adverse-media extraction.

**Example questions.**
- Multi-hop: *"Is Company X ultimately owned by anyone on the OFAC or EU sanctions lists? Show the ownership path and percentages."*
- Network: *"Which officers connect these two shell companies, and through which intermediaries?"*
- Global: *"Summarise the main adverse-media themes linked to this corporate network."*

**Why GraphRAG over normal RAG.**
- Beneficial ownership *is* a path query (`Person -[OWNS 25%]-> Co -[OWNS 60%]-> Co`). Vector search cannot compute it at all.
- **Entity resolution across sources is the whole game**: matching the same person across ICIJ, OpenSanctions, GLEIF and Companies House. That makes it the best project for showing a skill industry values.
- Communities show the shape of networks (shell clusters).
- LLM-extracted news facts attach evidence to graph nodes.

**Difficulty: Medium–Hard.** The structured data is big but clean-ish. The hard part is cross-source entity resolution. Note: use it for research and education only. Real KYC decisions need licensed data and human review.

---

## Comparison

| # | Project | Industry analog | Data quality / access | Multi-hop strength | Global-question strength | Difficulty |
|---|---|---|---|---|---|---|
| 1 | FinGraph (SEC filings) | AlphaSense, Bloomberg | High / free API | ★★★★ | ★★★★★ | Medium–Hard |
| 2 | ThreatGraph (Cyber TI) | MS Security Copilot, Recorded Future | Very high / free | ★★★★★ | ★★★★ | Medium |
| 3 | BioGraph (Drug repurposing) | BenevolentAI, BenchSci | High / free, large | ★★★★★ | ★★★★ | Hard |
| 4 | LexGraph (Case law) | Westlaw KeyCite, Harvey | High / free | ★★★★ | ★★★★ | Hard |
| 5 | TraceGraph (KYC/AML) | Quantexa, Moody's Orbis | Medium–high / free non-commercial | ★★★★★ | ★★★ | Medium–Hard |

## Recommendation

- **Best overall: #2 ThreatGraph.**
  - The data is clean and free.
  - The structured backbone (ATT&CK, NVD, KEV) plus unstructured reports exercises *every* GraphRAG technique: extraction, entity resolution, communities, hybrid search, Text2Cypher and evaluation against ground truth.
  - It is a strong portfolio piece for security, AI and data roles.
- **Best for a finance or industry portfolio: #1 FinGraph.**
- **Most impressive but riskiest: #3 BioGraph.**
