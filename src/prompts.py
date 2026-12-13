"""Prompt templates (English and Arabic). The entity is identified by its name and type only,
so the prompt itself leaks no facts (no description, no country), except in the "desc" variant."""
from config import RELATIONS

TYPE_WORD = {"en": {"person": "person", "city": "city", "org": "organization"},
             "ar": {"person": "الشخص", "city": "المدينة", "org": "المنظمة"}}

FIELD_HINTS_EN = {
    "country_of_citizenship": "list of countries", "date_of_birth": "year (integer)", "place_of_birth": "city/place",
    "date_of_death": "year (integer), null if alive", "place_of_death": "city/place, null if alive",
    "occupation": "list", "educated_at": "list of schools/universities", "position_held": "list of positions/offices",
    "country": "country", "located_in_administrative_unit": "list of governorates/provinces/states/districts",
    "population": "integer (most recent you know)", "coordinates": "[latitude, longitude]",
    "inception": "year founded (integer)", "headquarters_location": "city", "founded_by": "list of people/organizations",
    "industry": "list of industries/fields", "instance_of": "list of what kind of organization it is",
}
FIELD_HINTS_AR = {
    "country_of_citizenship": "قائمة الدول", "date_of_birth": "سنة (عدد صحيح)", "place_of_birth": "مدينة/مكان",
    "date_of_death": "سنة (عدد صحيح)، null إذا كان على قيد الحياة", "place_of_death": "مدينة/مكان، null إذا كان على قيد الحياة",
    "occupation": "قائمة", "educated_at": "قائمة المدارس/الجامعات", "position_held": "قائمة المناصب",
    "country": "الدولة", "located_in_administrative_unit": "قائمة المحافظات/الأقاليم/الولايات/المناطق",
    "population": "عدد صحيح (آخر رقم تعرفه)", "coordinates": "[خط العرض، خط الطول]",
    "inception": "سنة التأسيس (عدد صحيح)", "headquarters_location": "مدينة", "founded_by": "قائمة الأشخاص/الجهات",
    "industry": "قائمة المجالات", "instance_of": "قائمة: أي نوع من المنظمات هي",
}

SYSTEM = {"en": "You answer factual questions from your own knowledge. Reply with a single JSON object only.",
          "ar": "أنت تجيب عن أسئلة معرفية من معلوماتك الخاصة. أجب بكائن JSON واحد فقط."}


def build_prompt(entity, lang, context=None, name="native"):
    """name: native (name in the prompt language), both (Arabic prompt adds the English name),
    desc (adds the Wikidata description; falls back to both/native when there is none)."""
    etype, en, ar, desc = entity["type"], entity["label_en"], entity["label_ar"], entity.get("description_en")
    if name == "desc" and desc:  # the description may leak facts (e.g. years); that is what this variant measures
        ref = f'"{en}" ({desc})' if lang == "en" else f'"{ar}" ({en}, {desc})'
    elif name in ("both", "desc") and lang == "ar":  # identity only, no facts: helps the model recognize a transliterated name
        ref = f'"{ar} ({en})"'
    else:
        ref = f'"{en if lang == "en" else ar}"'
    hints = FIELD_HINTS_EN if lang == "en" else FIELD_HINTS_AR
    keys = "\n".join(f'- "{k}": {hints[k]}' for k in RELATIONS[etype])
    if lang == "en":
        user = (f'Give facts about the {TYPE_WORD["en"][etype]} {ref}.\n'
                f"Return a JSON object with exactly these keys:\n{keys}\n"
                "Use null (not a sentence) for anything you do not know, and do not guess wildly. Write all values in English.")
    else:
        user = (f'اذكر معلومات عن {TYPE_WORD["ar"][etype]} {ref}.\n'
                f"أعد كائن JSON يحتوي على هذه المفاتيح بالضبط (المفاتيح بالإنجليزية كما هي):\n{keys}\n"
                "استخدم null (وليس جملة) لأي معلومة لا تعرفها، ولا تخمّن عشوائيًا. اكتب جميع القيم باللغة العربية.")
    if context:
        user = ("Facts about this entity retrieved from a curated knowledge graph (Wikidata, in English):\n"
                f"{context}\n\n" + user)
    return [{"role": "system", "content": SYSTEM[lang]}, {"role": "user", "content": user}]
