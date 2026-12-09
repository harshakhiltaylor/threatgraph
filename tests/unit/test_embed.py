import json
import pathlib
import subprocess
import sys

import numpy as np

from src.embed import (
    BgeEmbedder,
    BgeReranker,
    HashEmbedder,
    OverlapReranker,
    get_embedder,
    get_reranker,
)


def test_hash_embedder():
    e = HashEmbedder(32)
    v = e.embed(["spearphishing link", "spearphishing attachment", "zzz"])
    assert v.shape == (3, 32) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert v.dtype == np.float32
    assert v[0] @ v[1] > v[0] @ v[2]
    assert np.array_equal(e.embed(["a b"]), e.embed(["a b"]))


def test_hash_embedder_case_insensitive():
    e = HashEmbedder(32)
    assert np.array_equal(e.embed(["RDP Access"]), e.embed(["rdp access"]))


def test_hash_embedder_empty_text_is_zero_vector_not_nan():
    v = HashEmbedder(32).embed(["", "!!!"])
    assert v.shape == (2, 32) and not np.isnan(v).any()
    assert np.array_equal(v, np.zeros((2, 32), dtype=np.float32))


def test_hash_embedder_empty_list():
    v = HashEmbedder(32).embed([])
    assert v.shape == (0, 32) and v.dtype == np.float32


def test_hash_embedder_deterministic_across_processes():
    code = (
        "import json; from src.embed import HashEmbedder; "
        "print(json.dumps(HashEmbedder(32).embed(['spearphishing link rdp']).tolist()))"
    )
    outs = []
    for seed in ("1", "2"):
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": seed},
            cwd=pathlib.Path(__file__).parents[2],
        )
        outs.append(json.loads(r.stdout))
    here = HashEmbedder(32).embed(["spearphishing link rdp"]).tolist()
    assert outs[0] == outs[1] == here


def test_overlap_reranker():
    assert (
        OverlapReranker().score("ransomware rdp", ["rdp ransomware access", "dns"])[0]
        > 0
    )


def test_overlap_reranker_values():
    s = OverlapReranker().score("a b", ["a b", "a c", "", "z"])
    assert s == [1.0, 1 / 3, 0.0, 0.0]
    assert OverlapReranker().score("", [""]) == [0.0]
    assert OverlapReranker().score("a", []) == []


def test_get_fake(settings):
    e = get_embedder(settings, fake=True)
    assert isinstance(e, HashEmbedder) and e.dim == 32
    assert isinstance(get_reranker(settings, fake=True), OverlapReranker)


def test_get_real_is_lazy(settings):
    e = get_embedder(settings)
    assert isinstance(e, BgeEmbedder) and e.dim == settings.embed_dim == 1024
    assert e._model is None
    r = get_reranker(settings)
    assert isinstance(r, BgeReranker) and r._model is None
