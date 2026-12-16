"""Generic Vietnamese ordinal parsing and item resolution."""
from agent_core.resolution.ordinal import parse_ordinal_indices, resolve_ordinals


def test_parse_single_ordinal():
    assert parse_ordinal_indices("con thứ 2", total=3, nouns=["máy", "thiết bị", "con"]) == ([1], False)
    assert parse_ordinal_indices("máy đầu tiên", total=3, nouns=["máy"]) == ([0], False)
    assert parse_ordinal_indices("máy đầu", total=3, nouns=["máy"]) == ([0], False)
    assert parse_ordinal_indices("cái cuối cùng", total=3, nouns=["cái"]) == ([2], False)
    assert parse_ordinal_indices("thứ ba", total=4) == ([2], False)


def test_parse_multi_ordinal():
    assert parse_ordinal_indices("máy 1 và 2", total=3, nouns=["máy"]) == ([0, 1], False)
    assert parse_ordinal_indices("thứ 1 và thứ 3", total=3) == ([0, 2], False)
    assert parse_ordinal_indices("con 1, 3", total=3, nouns=["con"]) == ([0, 2], False)


def test_parse_slice_ordinal():
    assert parse_ordinal_indices("2 máy đầu", total=4, nouns=["máy"]) == ([0, 1], False)
    assert parse_ordinal_indices("2 máy cuối", total=4, nouns=["máy"]) == ([2, 3], False)


def test_parse_exclusion_ordinal():
    assert parse_ordinal_indices("trừ máy 2", total=3, nouns=["máy"]) == ([0, 2], False)
    assert parse_ordinal_indices("ngoại trừ máy đầu", total=3, nouns=["máy"]) == ([1, 2], False)


def test_parse_out_of_range():
    indices, out_of_range = parse_ordinal_indices("máy thứ 5", total=3, nouns=["máy"])
    assert indices == []
    assert out_of_range is True


def test_resolve_ordinals():
    items = ["DEV-01", "DEV-02", "DEV-03"]
    assert resolve_ordinals("con thứ 2", items, nouns=["con"]) == (["DEV-02"], False)
    assert resolve_ordinals("2 máy đầu", items, nouns=["máy"]) == (["DEV-01", "DEV-02"], False)
    assert resolve_ordinals("máy thứ 10", items, nouns=["máy"]) == ([], True)
