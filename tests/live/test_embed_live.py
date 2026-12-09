import numpy as np
import pytest

from src.embed import BgeEmbedder, BgeReranker

pytestmark = pytest.mark.live


def test_bge_embedder_dim(settings):
    e = BgeEmbedder(settings.embed_model, device=settings.torch_device)
    v = e.embed(["spearphishing attachment", "ransomware via RDP"])
    assert e.dim == 1024
    assert v.shape == (2, 1024) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)


def test_bge_reranker_orders(settings):
    r = BgeReranker(settings.rerank_model, device=settings.torch_device)
    s = r.score(
        "ransomware spreading over RDP",
        [
            "Attackers used exposed RDP to deploy ransomware.",
            "Chocolate cake recipe with butter and sugar.",
        ],
    )
    assert all(isinstance(x, float) for x in s) and s[0] > s[1]
