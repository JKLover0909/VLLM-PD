"""Generic multi-turn entity memory: recent entities plus a short-lived active set."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

ENTITY_CAP = 6
ENTITY_TTL = 3
ACTIVE_CAP = 15
ACTIVE_TTL = 3


def dedupe(ids: Iterable[str]) -> list[str]:
    out: list[str] = []
    for i in ids:
        if i and i not in out:
            out.append(i)
    return out


def merge_entities(entities: Iterable[str], new_ids: Iterable[str], cap: int = ENTITY_CAP) -> list[str]:
    """New ids first (order kept, duplicates removed), then older entities, capped."""
    return dedupe(list(new_ids) + list(entities))[:cap]


def advance_entities(mentioned: Iterable[str], entities: Iterable[str], entity_age: int,
                     cap: int = ENTITY_CAP, ttl: int = ENTITY_TTL) -> tuple[list[str], int]:
    """Advance entity memory after a turn: mentions reset age, idle turns expire after ttl."""
    mentioned_list = dedupe(mentioned)
    if mentioned_list:
        return merge_entities(entities, mentioned_list, cap), 0
    current = list(entities)
    if not current:
        return [], 0
    age = entity_age + 1
    if age > ttl:
        return [], 0
    return current[:cap], age


def advance_active(last_list: Iterable[str] | None, active_set: Iterable[str], active_age: int,
                   used_active: bool = False, cap: int = ACTIVE_CAP,
                   ttl: int = ACTIVE_TTL) -> tuple[list[str], int]:
    """Update the active set after a turn: a fresh list resets it, usage refreshes its age."""
    fresh = list(last_list or [])
    if fresh:
        active, age = fresh[:cap], 0
    elif used_active:
        active, age = list(active_set), 0
    else:
        active, age = list(active_set), active_age + 1
    if age > ttl:
        active, age = [], 0
    return active, age


@dataclass
class EntityContextManager:
    """Track which entities the conversation recently mentioned and currently targets."""

    entities: list[str] = field(default_factory=list)
    active_set: list[str] = field(default_factory=list)
    active_age: int = 0
    entity_age: int = 0
    entity_cap: int = ENTITY_CAP
    entity_ttl: int = ENTITY_TTL
    active_cap: int = ACTIVE_CAP
    active_ttl: int = ACTIVE_TTL

    def remember(self, new_ids: Iterable[str]) -> list[str]:
        ids = dedupe(new_ids)
        if ids:
            self.entities = merge_entities(self.entities, ids, self.entity_cap)
            self.entity_age = 0
        return self.entities

    def after_turn(self, last_list: Iterable[str] | None = None,
                   used_active: bool = False,
                   mentioned: Iterable[str] = ()) -> tuple[list[str], list[str], int]:
        self.entities, self.entity_age = advance_entities(
            mentioned, self.entities, self.entity_age,
            cap=self.entity_cap, ttl=self.entity_ttl)
        self.active_set, self.active_age = advance_active(
            last_list, self.active_set, self.active_age, used_active,
            cap=self.active_cap, ttl=self.active_ttl)
        return self.entities, self.active_set, self.active_age

    def reset(self) -> None:
        self.entities = []
        self.active_set = []
        self.active_age = 0
        self.entity_age = 0
