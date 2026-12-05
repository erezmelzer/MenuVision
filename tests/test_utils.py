import pytest
from utils import extract_slug, extract_city_coords, is_hebrew, is_dessert_query, filter_zero_price

@pytest.mark.parametrize("suffix", ["", "/", "?ref=123"])
def test_extract_slug(suffix):
    assert extract_slug("https://wolt.com/he/isr/tel-aviv/restaurant/cafe-noir" + suffix) == "cafe-noir"

def test_known_city():
    assert extract_city_coords("https://wolt.com/en/isr/herzliya/restaurant/example") == ("32.166313", "34.843810")

def test_unknown_city_fallback():
    assert extract_city_coords("https://wolt.com/en/isr/unknown/restaurant/example") == ("32.081171", "34.780663")

@pytest.mark.parametrize("text,expected", [("שלום", True), ("hello", False)])
def test_is_hebrew(text, expected):
    assert is_hebrew(text) == expected

@pytest.mark.parametrize("text,expected", [("something sweet", True), ("קינוח", True), ("grilled chicken", False)])
def test_dessert_query(text, expected):
    assert is_dessert_query(text) == expected

def test_filter_zero_price():
    valid = {"name": "Soup", "price_ils": 5}
    assert filter_zero_price([valid, {"name": "Water", "price_ils": 0}, {"name": "123", "price_ils": 20}]) == [valid]
