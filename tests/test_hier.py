"""Hierarchy pass: coarser places, superclasses and parent institutions (offline, toy data)."""
import pandas as pd
import hier
from hier import hier_match, apply_hier, build
from matching import _match_one

H = {"up": {"Q_census": {"place": ["Q_unorg", "Q_alaska"]},
            "Q_private": {"class": ["Q_univ", "Q_edu"], "class1": ["Q_univ"]},
            "Q_hls": {"org": ["Q_harvard"]},
            "Q_albany": {"place": ["Q_nys"]},
            "Q_ucsb": {"org": ["Q_uc"]},
            "Q_umjs": {"org": ["Q_um"]},
            "Q_jirud": {"place": ["Q_qutayfah", "Q_rif"]}},
     "names": {"Q_unorg": ["Unorganized Borough"], "Q_alaska": ["Alaska", "ألاسكا"], "Q_univ": ["university", "جامعة"],
               "Q_harvard": ["Harvard University", "جامعة هارفارد"], "Q_qutayfah": ["Al-Qutayfah District"],
               "Q_rif": ["Rif Dimashq Governorate", "ريف دمشق"], "Q_edu": ["educational institution"],
               "Q_nys": ["New York", "State of New York", "نيويورك", "نيورك"], "Q_uc": ["University of California"],
               "Q_um": ["University of Michigan"]}}


def test_place():
    assert hier_match("Alaska", "place_of_birth", ["Q_census"], H) == ("place_ancestor", "Q_census")
    assert hier_match("Alaska, United States", "place_of_death", ["Q_census"], H)        # first segment
    assert hier_match("ألاسكا", "located_in_administrative_unit", ["Q_census"], H)
    assert not hier_match("Springfield, Alaska", "place_of_birth", ["Q_census"], H)      # trailing segment ignored
    assert not hier_match("United States", "place_of_birth", ["Q_census"], H)            # countries are never ancestors
    assert hier_match("Rif Dimashq Governorate", "headquarters_location", ["Q_x", "Q_jirud"], H) == ("place_ancestor", "Q_jirud")


def test_exact_names_and_city():
    assert hier_match("New York", "place_of_death", ["Q_albany"], H)
    assert not hier_match("New York City", "place_of_death", ["Q_albany"], H)            # norm drops "city"
    assert not hier_match("New York City, United States", "place_of_death", ["Q_albany"], H)
    assert hier_match("نيويورك", "place_of_birth", ["Q_albany"], H)
    assert _match_one("نيوارك", ["نيورك"])                                            # a fuzzy near-miss ...
    assert not hier_match("نيوارك، ديلاوير", "place_of_birth", ["Q_albany"], H)           # ... is not accepted
    assert not hier_match("Alaskaa", "place_of_birth", ["Q_census"], H)


def test_class_and_school():
    assert hier_match("university", "instance_of", ["Q_private"], H) == ("class_super", "Q_private")
    assert not hier_match("educational institution", "instance_of", ["Q_private"], H)   # instance_of: 1 level only
    assert hier_match("educational institution", "occupation", ["Q_private"], H)        # other class fields: 2 levels
    assert hier_match("Harvard University", "educated_at", ["Q_hls"], H) == ("part_of", "Q_hls")
    assert not hier_match("Harvard University", "educated_at", ["Q_other"], H)
    assert not hier_match("University of California, Berkeley", "educated_at", ["Q_ucsb"], H)  # no comma split
    assert not hier_match("University of California / Berkeley", "educated_at", ["Q_ucsb"], H)
    assert hier_match("University of Michigan (School of Journalism)", "educated_at", ["Q_umjs"], H)


def test_other_fields_never_match():
    for f in ("position_held", "founded_by", "country_of_citizenship", "country"):
        assert hier_match("Alaska", f, ["Q_census"], H) is None


def ent(label, **claims):
    return {"labels": {"en": {"value": label}}, "aliases": {},
            "claims": {p: [{"rank": "normal", "mainsnak": {"datavalue": {"value": {"id": v}}}} for v in vs]
                       for p, vs in claims.items()}}


def test_build_depth_caps_and_countries(monkeypatch):
    db = {f"P{i}": ent(f"place{i}", P131=[f"P{i + 1}"]) for i in range(8)}          # P0 -> P1 -> ... -> P8
    db["P8"] = ent("place8")
    db["T0"] = ent("town", P131=["S1"], P17=["US"]); db["S1"] = ent("state", P131=["US"])
    db["US"] = ent("United States", P131=["W"]); db["W"] = ent("world")
    db["Z1"] = ent("Zland", P31=["Q6256"]); db["T1"] = ent("town1", P131=["Z1"])     # a country found through P31 only
    db.update(C0=ent("private university", P279=["C1"]), C1=ent("university", P279=["C2"]),
              C2=ent("educational institution", P279=["C3"]), C3=ent("organization"))
    db.update(S0=ent("law school", P361=["U0"], P749=["F0"]), U0=ent("Harvard University", P361=["X"]),
              F0=ent("foundation"), X=ent("league"))
    calls = []

    def fake(qids, props, languages="en|ar"):
        calls.append(len(qids))
        return {q: db[q] for q in qids if q in db}

    monkeypatch.setattr(hier.wd, "get_entities", fake)
    gold = [{"qid": "E1", "facts": {"place_of_birth": ["P0", "T0"], "located_in_administrative_unit": ["T1"],
                                    "occupation": ["C0"], "educated_at": ["S0"], "position_held": ["S1"]}}]
    h, stats = build(gold)
    up = h["up"]
    assert up["P0"]["place"] == [f"P{i}" for i in range(1, 7)]                      # 6-level cap
    assert up["T0"]["place"] == ["S1"]                                               # stops at the country (P17)
    assert "T1" not in up                                                            # P31 country excluded
    assert up["C0"]["class"] == ["C1", "C2"] and up["C0"]["class1"] == ["C1"]        # 2-level cap, first level
    assert up["S0"]["org"] == ["U0", "F0"]                                           # 1 level, P361 + P749
    assert "S1" not in up and "US" not in h["names"] and "C3" not in h["names"]
    assert h["names"]["U0"] == ["Harvard University"]
    assert stats["place"] == (3, 2, 7, 6)
    assert not hier_match("organization", "occupation", ["C0"], h)                   # 3 levels up is not in the data
    assert len(calls) <= 12                                                          # level by level, not per entity


def test_apply_hier():
    gold = {"E": {"place_of_birth": ["Q_census"], "occupation": ["Q_private"], "date_of_birth": [1950]}}
    base = {"qid": "E", "model": "m", "lang": "en", "region": "arab"}
    rows = [("place_of_birth", "entity", "Alaska", "incorrect", ""),
            ("place_of_birth", "entity", "ألاسكا", "incorrect", ""),
            ("place_of_birth", "entity", "Alaska", "correct", "Q_census"),
            ("place_of_birth", "entity", "Alaska", "unverifiable", ""),
            ("place_of_birth", "entity", None, "abstain", ""),
            ("place_of_death", "entity", None, "none", ""),
            ("occupation", "entity", "Ohio", "incorrect", ""),
            ("date_of_birth", "year", "Alaska", "incorrect", "")]
    df = pd.DataFrame([{**base, "field": f, "kind": k, "answer": a, "status": s, "matched_gold": m}
                       for f, k, a, s, m in rows])
    out = apply_hier(df, gold, H)
    assert list(out.status) == list(df.status) and len(out) == len(df)
    assert list(out.status_h) == ["correct", "correct", "correct", "unverifiable", "abstain", "none", "incorrect",
                                  "incorrect"]
    assert list(out.reason) == ["place_ancestor", "place_ancestor"] + [""] * 6
    assert list(out.matched_gold_h[:3]) == ["Q_census"] * 3
