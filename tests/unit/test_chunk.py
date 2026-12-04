from datetime import date

from src.corpus.chunk import approx_tokens, chunk_advisory, corpus_batch
from src.corpus.cisa import Advisory, Section
from src.graph.embeddings import embedding_text


def _adv(sections, techs=()):
    return Advisory("AA00-000A", "t", "u", date(2024, 1, 1), sections, set(techs), set())


def test_approx_tokens():
    assert approx_tokens("") == 0 and approx_tokens("abcd") == 1 and approx_tokens("abcde") == 2


def test_chunk_sizes_and_overlap():
    adv = Advisory(
        "AA00-000A", "t", "u", date(2024, 1, 1),
        [Section("Tech", "para one. " * 400 + "\n\n" + "para two. " * 50)], set(), set(),
    )  # fmt: skip
    cs = chunk_advisory(adv, 800, 100)
    assert len(cs) >= 2 and all(c.token_count <= 900 for c in cs) and cs[0].uid == "doc:AA00-000A#0"
    assert cs[0].text.startswith("[AA00-000A] Tech")
    # overlap: the head of chunk 1 repeats the tail of chunk 0
    head = cs[1].text.split("\n", 1)[1][:30]
    assert head in cs[0].text


def test_paragraphs_not_split_and_sections_separate():
    paras = [f"Paragraph {i} " + "word " * 300 + "end" for i in range(4)]
    adv = _adv([Section("A", "\n\n".join(paras)), Section("B", "tail text here")])
    cs = chunk_advisory(adv, 800, 0)
    assert [c.position for c in cs] == list(range(len(cs)))
    for c in cs:
        body = c.text.split("\n", 1)[1]
        for p in body.split("\n\n"):
            assert p in paras or p == "tail text here"
    assert cs[-1].heading == "B" and cs[-1].text == "[AA00-000A] B\ntail text here"
    assert all(c.doc_uid == "doc:AA00-000A" for c in cs)


def test_empty_sections_skipped():
    assert chunk_advisory(_adv([Section("A", "  \n\n ")])) == []


def test_mentions_from_regex():
    adv = Advisory(
        "AA00-000A", "t", "u", date(2024, 1, 1),
        [Section("S", "APT29 used T1190 and CVE-2024-3400.")], {"T1190"}, set(),
    )  # fmt: skip
    b = corpus_batch([adv], chunk_advisory(adv))
    assert {e.dst for e in b.edges if e.type == "MENTIONS"} == {
        ("Technique", "T1190"),
        ("Vulnerability", "CVE-2024-3400"),
    }
    assert all(e.source == "regex" for e in b.edges if e.type == "MENTIONS")


def test_lexical_graph_shape():
    adv = _adv([Section("S", "x " * 3000)], {"T1190", "T1059"})
    cs = chunk_advisory(adv, 200, 20)
    b = corpus_batch([adv], cs)
    doc = next(n for n in b.nodes if n.label == "Document")
    assert doc.uid == "doc:AA00-000A"
    assert doc.props["published"] == "2024-01-01" and doc.props["gold_techniques"] == ["T1059", "T1190"]
    assert doc.props["source_type"] == "cisa_advisory"
    has = [e for e in b.edges if e.type == "HAS_CHUNK"]
    nxt = [e for e in b.edges if e.type == "NEXT_CHUNK"]
    assert len(has) == len(cs) >= 3 and len(nxt) == len(cs) - 1
    assert all(e.source == "derived" for e in has + nxt)
    assert nxt[0].src == ("Chunk", "doc:AA00-000A#0") and nxt[0].dst == ("Chunk", "doc:AA00-000A#1")


def test_embedding_text_per_label():
    tech = {"name": "Phish", "description": "d" * 2000, "_procedures": ["p1", "p2", "p3", "p4"]}
    t = embedding_text("Technique", tech)
    assert t.startswith("Phish") and "d" * 1500 in t and "d" * 1501 not in t
    assert "p1" in t and "p3" in t and "p4" not in t
    actor = {"name": "APT29", "aliases": ["Cozy Bear", "Nobelium"], "description": "russian"}
    a = embedding_text("ThreatActor", actor)
    assert "APT29" in a and "Cozy Bear" in a and "russian" in a
    assert "SUMMARY" in embedding_text("ThreatActor", {**actor, "reported_summary": "SUMMARY"})
    fb = embedding_text("Software", {"name": "X", "reported_summary": None,
                                     "reported_descriptions": ["FIRSTDESC", "second"]})  # fmt: skip
    assert "FIRSTDESC" in fb and "second" not in fb
    v = embedding_text("Vulnerability", {"uid": "CVE-1-1", "kev_name": "Kev", "description": "desc"})
    assert v.split() == ["CVE-1-1", "Kev", "desc"]
    assert embedding_text("Chunk", {"text": "hello"}) == "hello"
    assert embedding_text("Community", {"title": "T", "summary": "S"}) == "T\nS"
