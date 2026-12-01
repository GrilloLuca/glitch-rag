from app.qdrant_index import collection_name, point_id


def test_point_id_is_the_hex_id_as_integer():
    assert point_id("a25614abb351") == 0xA25614ABB351
    assert f"{point_id('0000000000ff'):012x}" == "0000000000ff"


def test_collection_name_contains_a_safe_model_name():
    assert collection_name("reviews", "bge-m3") == "reviews-bge-m3"
    assert collection_name("docs", "nomic-embed-text:v1.5") == "docs-nomic-embed-text-v1-5"
