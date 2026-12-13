"""Normalization and matching of answers against Wikidata names (English and Arabic)."""
from matching import norm, as_list, is_null, string_match, to_int, to_coord, km


def test_norm_arabic():
    assert norm("القَاهِرَة") == norm("القاهره") == "قاهره"          # diacritics, taa marbuta, article
    assert norm("أحمد") == norm("احمد") and norm("إسكندرية") == norm("اسكندريه")  # alef forms
    assert norm("مصطفى") == norm("مصطفي")                              # alef maqsura
    assert norm("١٩٥٢") == "1952"                                      # Arabic-Indic digits
    assert norm("ال") == "ال"                                          # a bare article is not stripped


def test_norm_english():
    assert norm("The City of São Paulo") == "sao paulo"
    assert norm("Cairo Governorate") == "cairo"
    assert norm("U.S.") == "u s"


def test_nulls():
    assert as_list(None) == [] and as_list("Unknown") == [] and as_list("غير معروف") == []
    assert as_list(["Cairo", None, "N/A", "no information available"]) == ["Cairo"]
    assert as_list("Cairo") == ["Cairo"] and as_list(0) == [0]
    assert is_null("لا يوجد") and not is_null("Nablus")


def test_string_match():
    names = ["University of California, Berkeley", "UC Berkeley", "جامعة كاليفورنيا، بركلي"]
    assert string_match("UC Berkeley", names)
    assert string_match("University of California Berkeley", names)       # punctuation
    assert string_match("Berkeley, University of California", names)       # word order
    assert string_match("Sidon (Saida)", ["Saida"])                        # a bracketed part may match
    assert string_match("القاهرة", ["Cairo", "القاهرة"])
    assert not string_match("Stanford University", names)
    assert not string_match("", names) and not string_match("Cairo", [])


def test_numbers():
    assert to_int("1,234,567") == 1234567 and to_int("١٩٥٢") == 1952
    assert to_int("2.5 million") == 2500000 and to_int("٣ مليون") == 3000000
    assert to_int("about 12 thousand") == 12000 and to_int("born 1935 in Beirut") == 1935
    assert to_int(None) is None and to_int("unknown") is None


def test_coordinates():
    assert to_coord([33.89, 35.5]) == (33.89, 35.5)
    assert to_coord({"lat": 30.04, "lon": 31.24}) == (30.04, 31.24)
    assert to_coord("33.89, 35.50") == (33.89, 35.5)
    assert to_coord("unknown") is None and to_coord(None) is None and to_coord([1]) is None
    assert 180 < km((33.89, 35.5), (31.95, 35.93)) < 230   # Beirut - Amman, about 220 km
    assert km((30.0, 31.0), (30.0, 31.0)) == 0
