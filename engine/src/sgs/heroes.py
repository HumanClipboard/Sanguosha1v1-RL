"""Scenario identity from the engine roster."""
import json
from typing import Annotated
from pydantic import AfterValidator
from ._native import HEROES_JSON

DUEL_ROSTER = json.loads(HEROES_JSON)
# Keep the original named-general pool for --heroes all.
ROSTER = {key: value for key, value in DUEL_ROSTER.items() if value["general"] != "Blank"}
LEGACY_HERO = "sunjian"


def validate_hero(key: str) -> str:
    if key not in DUEL_ROSTER:
        raise ValueError(f"未知武将 {key}")
    return key


Hero = Annotated[str, AfterValidator(validate_hero)]


def fixed_rival(data, field):
    """Named opponents always start with the catalog HP, regardless of form state."""
    if isinstance(data, dict) and isinstance(key := data.get("rival"), str) and key in DUEL_ROSTER:
        hp = DUEL_ROSTER[key]["hp"]
        return {**data, field: (hp,) if field == "levels" else hp}
    return data


def scenario(seed, seat, hp, hero: Hero = LEGACY_HERO, rival: Hero | None = None):
    if rival is not None:
        validate_hero(rival)
        return (seed, seat, DUEL_ROSTER[rival]["hp"], validate_hero(hero), rival)
    if hero == LEGACY_HERO:
        return (seed, seat, hp)
    return (seed, seat, hp, validate_hero(hero))
