"""Shared settings: regions, entity types, sampling sizes and the relations we ask about."""
import os
from pathlib import Path

# Keys and settings from .env in the repository root (KEY=value per line); real environment variables win
_env = Path(__file__).parent.parent / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        _k, _, _v = _line.partition("=")
        if _v.strip() and not _k.lstrip().startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

# Arab League members grouped into four sub-regions (Comoros, Djibouti and Somalia are left out)
SUBREGIONS = {
    "Levant+Iraq": {"Q822": "Lebanon", "Q858": "Syria", "Q810": "Jordan", "Q219060": "Palestine", "Q796": "Iraq"},
    "Gulf+Yemen": {"Q851": "Saudi Arabia", "Q878": "United Arab Emirates", "Q846": "Qatar", "Q817": "Kuwait",
                   "Q398": "Bahrain", "Q842": "Oman", "Q805": "Yemen"},
    "Egypt+Sudan": {"Q79": "Egypt", "Q1049": "Sudan"},
    "Maghreb": {"Q1028": "Morocco", "Q262": "Algeria", "Q948": "Tunisia", "Q1016": "Libya", "Q1025": "Mauritania"},
}
CONTROL = {"USA": {"Q30": "United States"}}

# Popularity bins by number of Wikipedia sitelinks: [lo, hi)
BINS = {"low": (3, 10), "mid": (10, 40), "high": (40, 100000)}

# Seeds per (sub-region, bin); the control region gets 4x so both regions have the same total
PER_CELL = {"person": 25, "city": 12, "org": 12}
CONTROL_FACTOR = 4

CITY_TYPES = ["Q515", "Q1549591", "Q1637706", "Q200250", "Q5119", "Q1093829"]
ORG_TYPES = ["Q4830453", "Q891723", "Q6881511", "Q3918", "Q875538", "Q902104"]

# Relations asked per entity type: field name -> (Wikidata property, kind, multi-valued?)
RELATIONS = {
    "person": {
        "country_of_citizenship": ("P27", "entity", True),
        "date_of_birth": ("P569", "year", False),
        "place_of_birth": ("P19", "entity", False),
        "date_of_death": ("P570", "year", False),
        "place_of_death": ("P20", "entity", False),
        "occupation": ("P106", "entity", True),
        "educated_at": ("P69", "entity", True),
        "position_held": ("P39", "entity", True),
    },
    "city": {
        "country": ("P17", "entity", False),
        "located_in_administrative_unit": ("P131", "entity", True),
        "population": ("P1082", "quantity", False),
        "coordinates": ("P625", "coord", False),
        "inception": ("P571", "year", False),
    },
    "org": {
        "country": ("P17", "entity", False),
        "headquarters_location": ("P159", "entity", False),
        "inception": ("P571", "year", False),
        "founded_by": ("P112", "entity", True),
        "industry": ("P452", "entity", True),
        "instance_of": ("P31", "entity", True),
    },
}
