"""Prompt variants: native prompts are unchanged and leak no gold facts; both/desc add only what they should."""
import json
from prompts import build_prompt, TYPE_WORD
from conftest import ROOT

SEEDS = [json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")]
HARB = SEEDS[0]  # Q1089252, person
EN_HARB = ('Give facts about the person "Chucrallah Harb".\nReturn a JSON object with exactly these keys:\n'
           '- "country_of_citizenship": list of countries\n- "date_of_birth": year (integer)\n'
           '- "place_of_birth": city/place\n- "date_of_death": year (integer), null if alive\n'
           '- "place_of_death": city/place, null if alive\n- "occupation": list\n'
           '- "educated_at": list of schools/universities\n- "position_held": list of positions/offices\n'
           "Use null (not a sentence) for anything you do not know, and do not guess wildly. Write all values in English.")


def user(e, lang, **kw):
    return build_prompt(e, lang, **kw)[1]["content"]


def test_native_pinned():
    assert build_prompt(HARB, "en") == [
        {"role": "system", "content": "You answer factual questions from your own knowledge. Reply with a single JSON object only."},
        {"role": "user", "content": EN_HARB}]
    city = next(e for e in SEEDS if e["type"] == "city")
    assert user(city, "ar").startswith('اذكر معلومات عن المدينة "مخيم الشهيد عزمي المفتي".\n'
                                       "أعد كائن JSON يحتوي على هذه المفاتيح بالضبط")
    assert user(city, "ar").endswith("اكتب جميع القيم باللغة العربية.")


def test_native_has_name_and_no_gold():
    gold = {g["qid"]: g["facts"] for g in map(json.loads, open(ROOT / "data" / "gold.jsonl", encoding="utf-8"))}
    labels = json.load(open(ROOT / "data" / "labels.json", encoding="utf-8"))
    for etype in ("person", "city", "org"):
        ents = [e for e in SEEDS if e["type"] == etype]
        assert ents
        for e in ents:
            for lang in ("en", "ar"):
                p, name = user(e, lang), e[f"label_{lang}"]
                assert f'"{name}"' in p and p == user(e, lang, name="native")
                for vs in gold[e["qid"]].values():
                    for v in vs:
                        s = str(v) if isinstance(v, int) else (labels.get(v, {}).get(lang) or [""])[0] if isinstance(v, str) else ""
                        if s and s not in name and s not in TYPE_WORD[lang][etype]:  # "organization" is the type word, not a fact
                            assert s not in p, (e["qid"], lang, s)


def test_both():
    assert user(HARB, "en", name="both") == EN_HARB
    assert user(HARB, "ar", name="both").startswith('اذكر معلومات عن الشخص "شكرالله حرب (Chucrallah Harb)".\n')


def test_desc():
    assert user(HARB, "en", name="desc") == EN_HARB.replace(
        '"Chucrallah Harb".', '"Chucrallah Harb" (Maronite Bishop (1923-2019)).')
    assert user(HARB, "ar", name="desc").startswith(
        'اذكر معلومات عن الشخص "شكرالله حرب" (Chucrallah Harb, Maronite Bishop (1923-2019)).\n')


def test_desc_fallback_without_description():
    for e in ({k: v for k, v in HARB.items() if k != "description_en"}, {**HARB, "description_en": ""}):
        assert user(e, "en", name="desc") == user(e, "en")
        assert user(e, "ar", name="desc") == user(e, "ar", name="both")
