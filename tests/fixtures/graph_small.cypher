// Hand-written ThreatGraph fixture (Task 21). Loaded by the `small_graph` fixture in
// tests/conftest.py, which splits this file on ";" at line ends, so no statement may contain
// one inside a string. Shape: 2 actors, 6 techniques, 3 CVEs, 2 products, 3 assets,
// 6 mitigations, 2 detection strategies (one analytic each), 2 chunks, 1 level-0 community.
// CWE-999 is deliberately absent.

// --- nodes ------------------------------------------------------------------------------
CREATE (:ThreatActor {uid: 'G0001', name: 'APT29', aliases: ['APT29', 'Cozy Bear'],
        aliases_text: 'APT29 | Cozy Bear',
        description: 'APT29 is a Russian espionage group that exploits edge devices.'})
CREATE (:ThreatActor {uid: 'G0002', name: 'FIN7', aliases: ['FIN7', 'Carbon Spider'],
        aliases_text: 'FIN7 | Carbon Spider',
        description: 'FIN7 is a financially motivated group that deploys ransomware.'})
CREATE (:Software {uid: 'S0154', name: 'Cobalt Strike', kind: 'tool',
        aliases: ['Cobalt Strike'], aliases_text: 'Cobalt Strike'})
CREATE (:Campaign {uid: 'C0024', name: 'SolarWinds Compromise'})

CREATE (:Tactic {uid: 'TA0001', name: 'Initial Access', shortname: 'initial-access'})
CREATE (:Tactic {uid: 'TA0002', name: 'Execution', shortname: 'execution'})
CREATE (:Tactic {uid: 'TA0040', name: 'Impact', shortname: 'impact'})

CREATE (:Technique {uid: 'T1190', name: 'Exploit Public-Facing Application', is_subtechnique: false})
CREATE (:Technique {uid: 'T1133', name: 'External Remote Services', is_subtechnique: false})
CREATE (:Technique {uid: 'T1078', name: 'Valid Accounts', is_subtechnique: false})
CREATE (:Technique {uid: 'T1059.001', name: 'PowerShell', is_subtechnique: true})
CREATE (:Technique {uid: 'T1566.001', name: 'Spearphishing Attachment', is_subtechnique: true})
CREATE (:Technique {uid: 'T1486', name: 'Data Encrypted for Impact', is_subtechnique: false})

CREATE (:Mitigation {uid: 'M1050', name: 'Exploit Protection'})
CREATE (:Mitigation {uid: 'M1030', name: 'Network Segmentation'})
CREATE (:Mitigation {uid: 'M1032', name: 'Multi-factor Authentication'})
CREATE (:Mitigation {uid: 'M1026', name: 'Privileged Account Management'})
CREATE (:Mitigation {uid: 'M1042', name: 'Disable or Remove Feature or Program'})
CREATE (:Mitigation {uid: 'M1038', name: 'Execution Prevention'})

CREATE (:DetectionStrategy {uid: 'DET0001', name: 'Detect edge exploitation and remote access'})
CREATE (:DetectionStrategy {uid: 'DET0002', name: 'Detect PowerShell abuse'})
CREATE (:Analytic {uid: 'AN0001', name: 'Edge and logon analytic', platforms: ['Windows', 'Linux']})
CREATE (:Analytic {uid: 'AN0002', name: 'PowerShell analytic', platforms: ['Linux']})

CREATE (:Vulnerability {uid: 'CVE-2024-3400', name: 'PAN-OS GlobalProtect command injection',
        in_kev: true, ransomware_use: true, epss: 0.94, epss_percentile: 0.99,
        kev_date_added: '2024-04-12'})
CREATE (:Vulnerability {uid: 'CVE-2023-42793', name: 'TeamCity authentication bypass',
        in_kev: true, ransomware_use: false, epss: 0.97, epss_percentile: 0.999,
        kev_date_added: '2023-10-04'})
CREATE (:Vulnerability {uid: 'CVE-2024-0012', name: 'PAN-OS management interface authentication bypass',
        in_kev: true, ransomware_use: false, epss: 0.2, epss_percentile: 0.95,
        kev_date_added: '2024-11-18'})
CREATE (:Weakness {uid: 'CWE-77', name: 'Command Injection'})

CREATE (:Product {uid: 'cpe:paloaltonetworks:pan-os', name: 'PAN-OS'})
CREATE (:Product {uid: 'cpe:jetbrains:teamcity', name: 'TeamCity'})
CREATE (:Asset {uid: 'asset:fw-01', hostname: 'fw-01', criticality: 'critical', synthetic: true})
CREATE (:Asset {uid: 'asset:fw-02', hostname: 'fw-02', criticality: 'high', synthetic: true})
CREATE (:Asset {uid: 'asset:build-01', hostname: 'build-01', criticality: 'medium', synthetic: true})

CREATE (:Sector {uid: 'sector:government', name: 'Government'})
CREATE (:Sector {uid: 'sector:financial-services', name: 'Financial Services'})
CREATE (:Country {uid: 'country:RU', name: 'Russia'})
CREATE (:Country {uid: 'country:US', name: 'United States'})

CREATE (:Document {uid: 'doc:AA24-193A', title: 'APT29 exploits PAN-OS and TeamCity',
        url: 'https://example.invalid/aa24-193a', published: '2024-07-11',
        source_type: 'cisa_advisory'})
CREATE (:Chunk {uid: 'doc:AA24-193A#0', doc_uid: 'doc:AA24-193A', position: 0,
        heading: 'Initial access', token_count: 40,
        text: 'APT29 (Cozy Bear) exploited CVE-2024-3400 in PAN-OS GlobalProtect for initial access, then ran PowerShell (T1059.001) to stage Cobalt Strike.'})
CREATE (:Chunk {uid: 'doc:AA24-193A#1', doc_uid: 'doc:AA24-193A', position: 1,
        heading: 'Ransomware activity', token_count: 40,
        text: 'FIN7 sent spearphishing attachments (T1566.001) and exploited CVE-2023-42793 in TeamCity before encrypting data for impact.'})
CREATE (:Community {uid: 'c:0:1', level: 0, community_id: 1, size: 5, rating: 8.5,
        title: 'APT29 edge-device exploitation',
        summary: 'APT29 exploits CVE-2024-3400 in PAN-OS via T1190 and uses PowerShell for execution.'});

// --- relationships ----------------------------------------------------------------------
// ATT&CK backbone: authoritative, one source.
UNWIND [
  ['G0001', 'T1190'], ['G0001', 'T1133'], ['G0001', 'T1078'], ['G0001', 'T1059.001'],
  ['G0002', 'T1059.001'], ['G0002', 'T1486'], ['G0001', 'S0154'], ['G0002', 'S0154']
] AS e
MATCH (a {uid: e[0]}), (b {uid: e[1]})
CREATE (a)-[:USES {sources: ['attack'], authoritative: true, confidence: 1.0, support_count: 1}]->(b);

// Confirmed by ATT&CK and by an advisory: two sources, chunk evidence.
MATCH (a:ThreatActor {uid: 'G0001'}), (t:Technique {uid: 'T1566.001'})
CREATE (a)-[:USES {sources: ['attack', 'llm'], authoritative: true, confidence: 1.0,
        support_count: 2, evidence: ['doc:AA24-193A#0']}]->(t);
MATCH (a:ThreatActor {uid: 'G0002'}), (t:Technique {uid: 'T1566.001'})
CREATE (a)-[:USES {sources: ['llm'], authoritative: false, confidence: 0.9,
        support_count: 1, evidence: ['doc:AA24-193A#1'],
        procedure: 'sent spearphishing attachments'}]->(t);

UNWIND [
  ['T1190', 'TA0001'], ['T1133', 'TA0001'], ['T1078', 'TA0001'], ['T1566.001', 'TA0001'],
  ['T1059.001', 'TA0002'], ['T1486', 'TA0040']
] AS e
MATCH (t:Technique {uid: e[0]}), (ta:Tactic {uid: e[1]})
CREATE (t)-[:IN_TACTIC {sources: ['attack'], authoritative: true, confidence: 1.0, support_count: 1}]->(ta);

// Set cover over {T1190, T1133, T1078}: M1030 and M1032 tie at 2 (M1030 wins on uid), then
// M1026 and M1032 tie at 1 for T1078 (M1026 wins on uid).
UNWIND [
  ['M1050', 'T1190'], ['M1030', 'T1190'], ['M1030', 'T1133'], ['M1032', 'T1133'],
  ['M1032', 'T1078'], ['M1026', 'T1078'], ['M1042', 'T1059.001'], ['M1038', 'T1059.001']
] AS e
MATCH (m:Mitigation {uid: e[0]}), (t:Technique {uid: e[1]})
CREATE (m)-[:MITIGATES {sources: ['attack'], authoritative: true, confidence: 1.0, support_count: 1}]->(t);

// Coverage: DET0001 (Windows + Linux) covers everything except T1059.001 and T1486;
// DET0002 covers T1059.001 on Linux only. T1486 has no detection at all.
UNWIND [
  ['DET0001', 'T1190'], ['DET0001', 'T1133'], ['DET0001', 'T1078'], ['DET0001', 'T1566.001'],
  ['DET0002', 'T1059.001']
] AS e
MATCH (d:DetectionStrategy {uid: e[0]}), (t:Technique {uid: e[1]})
CREATE (d)-[:DETECTS {sources: ['attack'], authoritative: true, confidence: 1.0, support_count: 1}]->(t);
UNWIND [['DET0001', 'AN0001'], ['DET0002', 'AN0002']] AS e
MATCH (d:DetectionStrategy {uid: e[0]}), (an:Analytic {uid: e[1]})
CREATE (d)-[:HAS_ANALYTIC {sources: ['attack'], authoritative: true, confidence: 1.0, support_count: 1}]->(an);

MATCH (c:Campaign {uid: 'C0024'}), (a:ThreatActor {uid: 'G0001'})
CREATE (c)-[:ATTRIBUTED_TO {sources: ['attack'], authoritative: true, confidence: 1.0, support_count: 1}]->(a);

// Actor geography (MISP).
UNWIND [
  ['G0001', 'TARGETS', 'sector:government'], ['G0001', 'TARGETS', 'country:US'],
  ['G0002', 'TARGETS', 'sector:financial-services']
] AS e
MATCH (a:ThreatActor {uid: e[0]}), (x {uid: e[2]})
CREATE (a)-[:TARGETS {sources: ['misp'], authoritative: true, confidence: 1.0, support_count: 1}]->(x);
MATCH (a:ThreatActor {uid: 'G0001'}), (c:Country {uid: 'country:RU'})
CREATE (a)-[:ORIGINATES_FROM {sources: ['misp'], authoritative: true, confidence: 1.0, support_count: 1}]->(c);

// Exploitation: G0001 -> CVE-2024-3400 is authoritative (org feed); G0002 -> CVE-2023-42793
// is an LLM edge with evidence. CVE-2024-0012 has no known exploiter.
MATCH (a:ThreatActor {uid: 'G0001'}), (v:Vulnerability {uid: 'CVE-2024-3400'})
CREATE (a)-[:EXPLOITS {sources: ['org'], authoritative: true, confidence: 1.0, support_count: 1}]->(v);
MATCH (a:ThreatActor {uid: 'G0002'}), (v:Vulnerability {uid: 'CVE-2023-42793'})
CREATE (a)-[:EXPLOITS {sources: ['llm'], authoritative: false, confidence: 0.7, support_count: 1,
        evidence: ['doc:AA24-193A#1'],
        evidence_text: 'exploited CVE-2023-42793 in TeamCity'}]->(v);

// Vulnerability context: KEV/NVD/CTID.
UNWIND [
  ['CVE-2024-3400', 'cpe:paloaltonetworks:pan-os'], ['CVE-2024-0012', 'cpe:paloaltonetworks:pan-os'],
  ['CVE-2023-42793', 'cpe:jetbrains:teamcity']
] AS e
MATCH (v:Vulnerability {uid: e[0]}), (p:Product {uid: e[1]})
CREATE (v)-[:AFFECTS {sources: ['kev'], authoritative: true, confidence: 1.0, support_count: 1}]->(p);
UNWIND [
  ['CVE-2024-3400', 'T1190'], ['CVE-2024-3400', 'T1059.001'], ['CVE-2023-42793', 'T1190'],
  ['CVE-2024-0012', 'T1190']
] AS e
MATCH (v:Vulnerability {uid: e[0]}), (t:Technique {uid: e[1]})
CREATE (v)-[:ENABLES {sources: ['ctid'], authoritative: true, confidence: 1.0, support_count: 1}]->(t);
MATCH (v:Vulnerability {uid: 'CVE-2024-3400'}), (w:Weakness {uid: 'CWE-77'})
CREATE (v)-[:HAS_WEAKNESS {sources: ['nvd'], authoritative: true, confidence: 1.0, support_count: 1}]->(w);

// Synthetic inventory.
UNWIND [
  ['asset:fw-01', 'cpe:paloaltonetworks:pan-os'], ['asset:fw-02', 'cpe:paloaltonetworks:pan-os'],
  ['asset:build-01', 'cpe:jetbrains:teamcity']
] AS e
MATCH (a:Asset {uid: e[0]}), (p:Product {uid: e[1]})
CREATE (a)-[:RUNS {sources: ['org'], authoritative: true, confidence: 1.0, support_count: 1}]->(p);

// Lexical layer.
MATCH (d:Document {uid: 'doc:AA24-193A'}), (c:Chunk)
WHERE c.doc_uid = d.uid
CREATE (d)-[:HAS_CHUNK {sources: ['derived'], authoritative: true, confidence: 1.0, support_count: 1}]->(c);
MATCH (a:Chunk {uid: 'doc:AA24-193A#0'}), (b:Chunk {uid: 'doc:AA24-193A#1'})
CREATE (a)-[:NEXT_CHUNK {sources: ['derived'], authoritative: true, confidence: 1.0, support_count: 1}]->(b);
MATCH (d:Document {uid: 'doc:AA24-193A'}), (a:ThreatActor {uid: 'G0001'})
CREATE (d)-[:DESCRIBES {sources: ['derived'], authoritative: true, confidence: 1.0, support_count: 1}]->(a);
UNWIND [
  ['doc:AA24-193A#0', 'G0001'], ['doc:AA24-193A#0', 'CVE-2024-3400'], ['doc:AA24-193A#0', 'T1059.001'],
  ['doc:AA24-193A#1', 'G0002'], ['doc:AA24-193A#1', 'CVE-2023-42793'], ['doc:AA24-193A#1', 'T1566.001']
] AS e
MATCH (c:Chunk {uid: e[0]}), (x {uid: e[1]})
CREATE (c)-[:MENTIONS {sources: ['regex'], authoritative: true, confidence: 1.0, support_count: 1}]->(x);

// One level-0 community.
UNWIND ['G0001', 'T1190', 'T1059.001', 'CVE-2024-3400', 'S0154'] AS u
MATCH (m {uid: u}), (c:Community {uid: 'c:0:1'})
CREATE (m)-[:IN_COMMUNITY {sources: ['derived'], authoritative: true, confidence: 1.0, support_count: 1}]->(c);
