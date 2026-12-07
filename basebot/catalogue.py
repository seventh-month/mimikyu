"""Building catalogue: footprint size (tiles) and category for every building type.

The keys double as detection class names for the YOLO model, so keep them stable.
Add new buildings here when the game adds them; ``training/export_classes.py``
regenerates the model's class list from this file.
"""

from __future__ import annotations

from dataclasses import dataclass

GRID_SIZE = 44  # the home village is a 44x44 tile grid


@dataclass(frozen=True)
class BuildingType:
    key: str
    name: str
    size: int
    category: (
        str  # defense | resource | army | townhall | builder | wall | trap | other
    )


def _b(key: str, name: str, size: int, category: str) -> BuildingType:
    return BuildingType(key, name, size, category)


_TYPES = [
    _b("town_hall", "Town Hall", 4, "townhall"),
    _b("clan_castle", "Clan Castle", 3, "army"),
    # resources
    _b("gold_mine", "Gold Mine", 3, "resource"),
    _b("elixir_collector", "Elixir Collector", 3, "resource"),
    _b("dark_elixir_drill", "Dark Elixir Drill", 3, "resource"),
    _b("gold_storage", "Gold Storage", 3, "resource"),
    _b("elixir_storage", "Elixir Storage", 3, "resource"),
    _b("dark_elixir_storage", "Dark Elixir Storage", 3, "resource"),
    # army / production
    _b("army_camp", "Army Camp", 4, "army"),
    _b("barracks", "Barracks", 3, "army"),
    _b("dark_barracks", "Dark Barracks", 3, "army"),
    _b("squad_barracks", "Squad Barracks", 3, "army"),
    _b("laboratory", "Laboratory", 3, "army"),
    _b("spell_factory", "Spell Factory", 3, "army"),
    _b("dark_spell_factory", "Dark Spell Factory", 3, "army"),
    _b("workshop", "Workshop", 4, "army"),
    _b("pet_house", "Pet House", 3, "army"),
    _b("blacksmith", "Blacksmith", 3, "army"),
    _b("hero_hall", "Hero Hall", 4, "army"),
    _b("hero_banner", "Hero Banner", 2, "army"),
    # builders
    _b("builders_hut", "Builder's Hut", 2, "builder"),
    _b("helper_hut", "Helper Hut", 3, "builder"),
    _b("bobs_hut", "B.O.B's Hut", 2, "builder"),
    # defenses
    _b("cannon", "Cannon", 3, "defense"),
    _b("archer_tower", "Archer Tower", 3, "defense"),
    _b("mortar", "Mortar", 3, "defense"),
    _b("multi_mortar", "Multi Mortar", 3, "defense"),
    _b("air_defense", "Air Defense", 3, "defense"),
    _b("wizard_tower", "Wizard Tower", 3, "defense"),
    _b("air_sweeper", "Air Sweeper", 2, "defense"),
    _b("hidden_tesla", "Hidden Tesla", 2, "defense"),
    _b("bomb_tower", "Bomb Tower", 3, "defense"),
    _b("x_bow", "X-Bow", 3, "defense"),
    _b("inferno_tower", "Inferno Tower", 2, "defense"),
    _b("scattershot", "Scattershot", 3, "defense"),
    _b("monolith", "Monolith", 3, "defense"),
    _b("spell_tower", "Spell Tower", 2, "defense"),
    _b("multi_archer_tower", "Multi-Archer Tower", 3, "defense"),
    _b("ricochet_cannon", "Ricochet Cannon", 3, "defense"),
    _b("multi_gear_tower", "Multi-Gear Tower", 3, "defense"),
    _b("firespitter", "Firespitter", 3, "defense"),
    _b("revenge_tower", "Revenge Tower", 3, "defense"),
    _b("super_wizard_tower", "Super Wizard Tower", 3, "defense"),
    _b("guardian_shrine", "Guardian Shrine", 3, "defense"),
    _b("firecracker_tower", "Firecracker Tower", 3, "defense"),
    _b("spiky_tower", "Spiky Tower", 3, "defense"),
    _b("seasonal_defense", "Seasonal Defense (Crafting Station)", 3, "defense"),
    # walls
    _b("wall", "Wall", 1, "wall"),
    # added later: new types go at the end so existing class numbers (and trained models) stay valid
    _b("giga_bomb", "Giga Bomb", 2, "defense"),
    # traps: never in a scanned layout (hidden in screenshots), but the layout editor wants them
    # all placed before it will save, so the builder puts them in free space at the end
    _b("bomb", "Bomb", 1, "trap"),
    _b("spring_trap", "Spring Trap", 1, "trap"),
    _b("giant_bomb", "Giant Bomb", 2, "trap"),
    _b("air_bomb", "Air Bomb", 1, "trap"),
    _b("seeking_air_mine", "Seeking Air Mine", 1, "trap"),
    _b("skeleton_trap", "Skeleton Trap", 1, "trap"),
    _b("tornado_trap", "Tornado Trap", 1, "trap"),
]

CATALOGUE: dict[str, BuildingType] = {t.key: t for t in _TYPES}
CLASS_NAMES: list[str] = [t.key for t in _TYPES]

# How many of each building a maxed Town Hall 19 base has. The detector keeps at most
# this many of a type (its most confident ones); types not listed here (cannon, archer
# tower, scattershot: gone at TH19) are dropped. Walls are counted separately (WALL_MAX).
TH19_MAX: dict[str, int] = {
    "town_hall": 1,
    "clan_castle": 1,
    "monolith": 1,
    "x_bow": 4,
    "inferno_tower": 3,
    "air_defense": 5,
    "air_sweeper": 2,
    "wizard_tower": 2,
    "mortar": 3,
    "multi_mortar": 1,
    "bomb_tower": 2,
    "hidden_tesla": 4,
    "spell_tower": 2,
    "multi_archer_tower": 3,
    "ricochet_cannon": 3,
    "multi_gear_tower": 1,
    "firespitter": 2,
    "revenge_tower": 1,
    "super_wizard_tower": 2,
    "seasonal_defense": 1,
    "guardian_shrine": 1,
    "firecracker_tower": 2,
    "spiky_tower": 2,
    "gold_mine": 7,
    "elixir_collector": 7,
    "dark_elixir_drill": 3,
    "gold_storage": 4,
    "elixir_storage": 4,
    "dark_elixir_storage": 1,
    "army_camp": 4,
    "barracks": 1,
    "dark_barracks": 1,
    "squad_barracks": 1,
    "laboratory": 1,
    "spell_factory": 1,
    "dark_spell_factory": 1,
    "workshop": 1,
    "pet_house": 1,
    "blacksmith": 1,
    "hero_hall": 1,
    "hero_banner": 4,
    "builders_hut": 5,
    "helper_hut": 1,
    "bobs_hut": 1,
    "giga_bomb": 1,
}
# Walls on a maxed base. Kept out of TH19_MAX, which training/synth uses for building sprites.
WALL_MAX = 350

UNKNOWN = BuildingType("unknown", "Unknown", 1, "other")


def get_type(key: str) -> BuildingType:
    return CATALOGUE.get(key, UNKNOWN)
