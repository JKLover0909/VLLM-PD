"""Resolution helpers: filler stripping, near candidates and entity memory."""
from agent_core.resolution import (EntityContextManager, find_near_candidates, merge_entities,
                                   strip_fillers)

FILLERS = ("được không", "thôi", "nhé", "nha", "đi", "giúp", "hộ", "với", "nhỉ", "nào", "ạ")


def test_strip_fillers_removes_trailing_words_only():
    assert strip_fillers("nguyễn thị thanh thôi", FILLERS) == "nguyễn thị thanh"
    assert strip_fillers("máy 11 nhé!", FILLERS) == "máy 11"
    assert strip_fillers("cho tôi xem máy 11 giúp ạ", FILLERS) == "cho tôi xem máy 11"
    assert strip_fillers("máy 11 thôi nhé nha", FILLERS) == "máy 11"


def test_strip_fillers_keeps_inner_words_and_empty_input():
    assert strip_fillers("thôi máy 11", FILLERS) == "thôi máy 11"
    assert strip_fillers("", FILLERS) == ""
    assert strip_fillers(None, FILLERS) == ""
    assert strip_fillers("máy 11 nhé", ()) == "máy 11 nhé"


def test_near_candidates_exact_and_partial():
    catalog = ["May11", "May12", "May21", "MM-01", "CNC-05"]

    assert find_near_candidates("may-11", catalog) == ["May11"]
    assert find_near_candidates("mm01", catalog) == ["MM-01"]

    candidates = find_near_candidates("May1", catalog, limit=3)
    assert "May11" in candidates and "May12" in candidates
    assert len(candidates) <= 3


def test_near_candidates_fuzzy_and_empty():
    assert "May11" in find_near_candidates("May1l", ["May11", "May12"], threshold=0.7)
    assert find_near_candidates("zzzz-unknown", ["May11", "May12"]) == []
    assert find_near_candidates("May11", ["May11"], limit=0) == []
    assert find_near_candidates("", ["May11"]) == []


def test_merge_entities_keeps_new_first_and_caps():
    assert merge_entities(["A", "B"], ["B", "C"]) == ["B", "C", "A"]
    assert merge_entities([], ["A", "A", ""]) == ["A"]
    assert len(merge_entities([], [str(i) for i in range(10)], cap=4)) == 4


def test_entity_context_manager_tracks_active_set():
    manager = EntityContextManager()
    manager.remember(["A", "B"])
    assert manager.entities == ["A", "B"]

    entities, active, age = manager.after_turn(last_list=["A", "B"], used_active=False)
    assert entities == ["A", "B"]
    assert active == ["A", "B"] and age == 0

    _, active, age = manager.after_turn(used_active=True)
    assert active == ["A", "B"] and age == 0

    _, active, age = manager.after_turn()
    assert active == ["A", "B"] and age == 1

    for _ in range(3):
        _, active, age = manager.after_turn()
    assert active == [] and age == 0


def test_entity_context_manager_reset():
    manager = EntityContextManager()
    manager.remember(["A"])
    manager.after_turn(last_list=["A"])
    manager.reset()
    assert (manager.entities, manager.active_set, manager.active_age, manager.entity_age) == ([], [], 0, 0)


def test_advance_entities_expires_after_ttl():
    from agent_core.resolution.context import ENTITY_TTL, advance_entities

    ents, age = ["May11"], 0
    for expected_age in range(1, ENTITY_TTL + 1):
        ents, age = advance_entities([], ents, age)
        assert ents == ["May11"] and age == expected_age
    ents, age = advance_entities([], ents, age)
    assert ents == [] and age == 0


def test_advance_entities_resets_age_on_mention():
    from agent_core.resolution.context import advance_entities

    ents, age = advance_entities(["CAL-01"], ["May11"], 2)
    assert ents == ["CAL-01", "May11"] and age == 0


def test_entity_context_manager_expires_entities_after_idle_turns():
    from agent_core.resolution.context import ENTITY_TTL

    manager = EntityContextManager()
    manager.remember(["May11"])
    assert manager.entity_age == 0

    for expected_age in range(1, ENTITY_TTL + 1):
        entities, _, _ = manager.after_turn()
        assert entities == ["May11"]
        assert manager.entity_age == expected_age

    entities, _, _ = manager.after_turn()
    assert entities == []
    assert manager.entity_age == 0

    # Mentioning via after_turn or remember resets age to 0
    manager.after_turn(mentioned=["CAL-01"])
    assert manager.entities == ["CAL-01"] and manager.entity_age == 0
    manager.after_turn()
    assert manager.entity_age == 1
    manager.remember(["May12"])
    assert manager.entities == ["May12", "CAL-01"] and manager.entity_age == 0

