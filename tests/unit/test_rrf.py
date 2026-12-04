import pytest

from src.embed import OverlapReranker
from src.retrieve import hybrid
from src.retrieve.hybrid import Hit, escape_lucene, fulltext_search, rrf, vector_search
from src.retrieve.rerank import rerank


def H(uid, text="", src="ft:x", label="Chunk", score=0.0):
    return Hit(uid, label, text, score, src)


def test_rrf_order():
    a = [H("x", src="ft"), H("y", src="ft")]
    b = [H("y", src="vec"), H("z", src="vec")]
    assert [h.uid for h in rrf([a, b])][:1] == ["y"]


def test_rrf_score_formula_dedupe_and_first_text():
    a = [H("x", "tx", "ft:a", "Chunk"), H("y", "ty1", "ft:a")]
    b = [H("y", "ty2", "vec:b", "Other"), H("z", "tz", "vec:b")]
    out = {h.uid: h for h in rrf([a, b], k=60)}
    assert len(out) == 3
    assert out["x"].score == pytest.approx(1 / 61)
    assert out["y"].score == pytest.approx(1 / 62 + 1 / 61)
    assert out["z"].score == pytest.approx(1 / 62)
    assert out["y"].text == "ty1" and out["y"].label == "Chunk"
    assert out["y"].source == "ft:a+vec:b"
    assert out["x"].source == "ft:a"


def test_rrf_tie_stable_by_first_appearance():
    a = [H("p"), H("q")]
    b = [H("r"), H("s")]
    # p,r tie at 1/61; q,s tie at 1/62
    assert [h.uid for h in rrf([a, b])] == ["p", "r", "q", "s"]


def test_rrf_empty():
    assert rrf([]) == [] and rrf([[], []]) == []


@pytest.mark.parametrize("ch", list('+-!(){}[]^"~*?:\\/'))
def test_escape_each_special_char(ch):
    assert escape_lucene(f"a{ch}b") == f"a\\{ch}b"


def test_escape_double_ops():
    assert escape_lucene("a&&b||c") == "a\\&\\&b\\|\\|c"


@pytest.mark.parametrize(
    "q,exp",
    [
        ("NOT", "not"),
        ("a AND b OR c NOT d", "a and b or c not d"),
        ("ANDROID ORACLE NOTE", "ANDROID ORACLE NOTE"),
        ("and or not", "and or not"),
        ("CVE-2024-3400", "CVE\\-2024\\-3400"),
        ("T1566.001", "T1566.001"),
        ("APT29 AND (Cozy", "APT29 and \\(Cozy"),
    ],
)
def test_escape_cases(q, exp):
    assert escape_lucene(q) == exp


class _NoDB:
    def run(self, *a, **k):
        raise AssertionError("db must not be called")


@pytest.mark.parametrize("q", ["", "   ", "\n\t", "---", "(*)", "&& ||"])
def test_fulltext_empty_query_no_db_call(q):
    assert fulltext_search(_NoDB(), q, "chunk_text") == []


def test_fulltext_rejects_unknown_index():
    with pytest.raises(ValueError):
        fulltext_search(_NoDB(), "x", "bogus")  # type: ignore[arg-type]


def test_vector_search_converts_to_cosine(monkeypatch):
    monkeypatch.setattr(
        hybrid, "vector_query", lambda db, index, v, k: [("c1", 0.75), ("c2", 0.5)]
    )

    class DB:
        def run(self, q, **kw):
            return [
                {"uid": "c1", "labels": ["Chunk"], "text": "one"},
                {"uid": "c2", "labels": ["Chunk"], "text": "two"},
            ]

    from src.embed import HashEmbedder

    hits = vector_search(DB(), HashEmbedder(32), "q", "chunk_emb", k=2)
    assert [h.uid for h in hits] == ["c1", "c2"]
    assert hits[0].score == pytest.approx(0.5) and hits[1].score == pytest.approx(0.0)
    assert hits[0].source == "vec:chunk_emb" and hits[0].text == "one"


def test_rerank_order_and_top_n():
    hits = [
        H("a", "unrelated words"),
        H("b", "spearphishing link attachment"),
        H("c", "other"),
    ]
    out = rerank(OverlapReranker(), "spearphishing link", hits, top_n=2)
    assert len(out) == 2 and out[0].uid == "b"
    assert out[0].score >= out[1].score


def test_rerank_calls_once_and_empty():
    calls = []

    class R:
        def score(self, q, ps):
            calls.append(list(ps))
            return [float(i) for i in range(len(ps))]

    assert rerank(R(), "q", [], 5) == []
    assert calls == []
    out = rerank(R(), "q", [H("a", "1"), H("b", "2"), H("c", "3")], 2)
    assert len(calls) == 1 and calls[0] == ["1", "2", "3"]
    assert [h.uid for h in out] == ["c", "b"]
