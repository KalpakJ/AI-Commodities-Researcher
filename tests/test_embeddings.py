import math

from gasdesk.store.embeddings import DIMENSIONS, FastEmbedder, HashEmbedder, make_embedder


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_is_unit_length_and_deterministic() -> None:
    e = HashEmbedder()
    [v] = e.embed_passages(["Norwegian outage cut pipeline supply"])
    assert len(v) == DIMENSIONS
    assert math.isclose(sum(x * x for x in v), 1.0)
    assert v == e.embed_query("norwegian OUTAGE cut pipeline supply")


def test_hash_embedder_ranks_shared_words_higher() -> None:
    e = HashEmbedder()
    query = e.embed_query("LNG imports")
    near, far = e.embed_passages(["LNG imports rose", "storage withdrawals fell"])
    assert _cosine(query, near) > _cosine(query, far)


def test_empty_text_still_gets_a_unit_vector() -> None:
    [v] = HashEmbedder().embed_passages([""])
    assert math.isclose(sum(x * x for x in v), 1.0)


def test_make_embedder_does_not_load_a_model_until_used() -> None:
    assert isinstance(make_embedder("hash"), HashEmbedder)
    lazy = make_embedder("BAAI/bge-small-en-v1.5", "data/models")
    assert isinstance(lazy, FastEmbedder)
    assert lazy.name == "BAAI/bge-small-en-v1.5"


def test_min_similarity_defaults_and_overrides() -> None:
    assert make_embedder("BAAI/bge-small-en-v1.5").min_similarity == 0.70
    assert make_embedder("BAAI/bge-small-en-v1.5", None, 0.65).min_similarity == 0.65
    assert 0 < HashEmbedder().min_similarity < 1
