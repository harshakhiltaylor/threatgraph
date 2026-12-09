from datetime import date
from itertools import pairwise

from src.corpus.chunk import approx_tokens, chunk_advisory, corpus_batch
from src.corpus.cisa import Advisory, Section
from src.graph.embeddings import embedding_text


def _adv(sections, techs=()):
    return Advisory(
        "AA00-000A", "t", "u", date(2024, 1, 1), sections, set(techs), set()
    )


def test_approx_tokens():
    assert (
        approx_tokens("") == 0
        and approx_tokens("abcd") == 1
        and approx_tokens("abcde") == 2
    )


def test_chunk_sizes_and_overlap():
    adv = Advisory(
        "AA00-000A", "t", "u", date(2024, 1, 1),
        [Section("Tech", "para one. " * 400 + "\n\n" + "para two. " * 50)], set(), set(),
    )  # fmt: skip
    cs = chunk_advisory(adv, 800, 100)
    assert (
        len(cs) >= 2
        and all(c.token_count <= 900 for c in cs)
        and cs[0].uid == "doc:AA00-000A#0"
    )
    assert cs[0].text.startswith("[AA00-000A] Tech")


def _overlap_chars(prev: str, nxt: str) -> int:
    """Longest k such that the first k chars of ``nxt`` body are the last k of ``prev`` body."""
    p, n = prev.split("\n", 1)[1], nxt.split("\n", 1)[1]
    return max(
        (k for k in range(1, min(len(p), len(n)) + 1) if p.endswith(n[:k])), default=0
    )


def test_overlap_is_real_tail_of_previous_chunk():
    text = " ".join(f"Sentence number {i:04d} ends here." for i in range(300))
    cs = chunk_advisory(_adv([Section("S", text)]), 200, 40)
    assert len(cs) >= 3
    for a, b in pairwise(cs):
        k = _overlap_chars(a.text, b.text)
        assert 20 <= approx_tokens("x" * k) <= 40
        assert b.text.split("\n", 1)[1].startswith("Sentence")  # sentence-aligned carry
    assert all(c.token_count <= 200 for c in cs)


def test_overlap_from_oversized_paragraphs_and_char_fallback():
    paras = "\n\n".join(
        f"P{j} " + "alpha beta gamma. " * 70 for j in range(5)
    )  # ~315 tokens each
    cs = chunk_advisory(_adv([Section("S", paras)]), 800, 100)
    assert len(cs) >= 2 and all(c.token_count <= 800 for c in cs)
    for a, b in pairwise(cs):
        assert _overlap_chars(a.text, b.text) > 100
    one_sentence = " ".join(
        f"w{i}" for i in range(1500)
    )  # no sentence boundary: character tail at a word boundary
    cs = chunk_advisory(_adv([Section("S", one_sentence)]), 300, 50)
    assert len(cs) >= 2 and all(c.token_count <= 300 for c in cs)
    assert all(
        0 < approx_tokens("x" * _overlap_chars(a.text, b.text)) <= 50
        for a, b in pairwise(cs)
    )


def test_no_overlap_across_sections():
    s1 = " ".join(f"Alpha {i:03d} sentence." for i in range(200))
    s2 = " ".join(f"Bravo {i:03d} sentence." for i in range(200))
    cs = chunk_advisory(_adv([Section("A", s1), Section("B", s2)]), 200, 40)
    first_b = next(c for c in cs if c.heading == "B")
    assert "Alpha" not in first_b.text
    prev = cs[cs.index(first_b) - 1]
    assert prev.heading == "A" and _overlap_chars(prev.text, first_b.text) == 0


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
    assert doc.props["published"] == "2024-01-01" and doc.props["gold_techniques"] == [
        "T1059",
        "T1190",
    ]
    assert doc.props["source_type"] == "cisa_advisory"
    has = [e for e in b.edges if e.type == "HAS_CHUNK"]
    nxt = [e for e in b.edges if e.type == "NEXT_CHUNK"]
    assert len(has) == len(cs) >= 3 and len(nxt) == len(cs) - 1
    assert all(e.source == "derived" for e in has + nxt)
    assert nxt[0].src == ("Chunk", "doc:AA00-000A#0") and nxt[0].dst == (
        "Chunk",
        "doc:AA00-000A#1",
    )


def test_embedding_text_per_label():
    tech = {
        "name": "Phish",
        "description": "d" * 2000,
        "_procedures": ["p1", "p2", "p3", "p4"],
    }
    t = embedding_text("Technique", tech)
    assert t.startswith("Phish") and "d" * 1500 in t and "d" * 1501 not in t
    assert "p1" in t and "p3" in t and "p4" not in t
    actor = {
        "name": "APT29",
        "aliases": ["Cozy Bear", "Nobelium"],
        "description": "russian",
    }
    a = embedding_text("ThreatActor", actor)
    assert "APT29" in a and "Cozy Bear" in a and "russian" in a
    assert "SUMMARY" in embedding_text(
        "ThreatActor", {**actor, "reported_summary": "SUMMARY"}
    )
    fb = embedding_text("Software", {"name": "X", "reported_summary": None,
                                     "reported_descriptions": ["FIRSTDESC", "second"]})  # fmt: skip
    assert "FIRSTDESC" in fb and "second" not in fb
    v = embedding_text(
        "Vulnerability", {"uid": "CVE-1-1", "kev_name": "Kev", "description": "desc"}
    )
    assert v.split() == ["CVE-1-1", "Kev", "desc"]
    assert embedding_text("Chunk", {"text": "hello"}) == "hello"
    assert embedding_text("Community", {"title": "T", "summary": "S"}) == "T\nS"
