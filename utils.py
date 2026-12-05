"""Independent menu and text helpers."""

import re

def extract_slug(wolt_url):
    """
    Extract venue slug from any Wolt restaurant URL format.
    Handles language variants (/he/, /en/, /ar/), query strings, trailing slashes.
    e.g. https://wolt.com/he/isr/tel-aviv/restaurant/cafe-noir?srsltid=xyz -> 'cafe-noir'
    """
    url_clean = wolt_url.split('?')[0]   # strip query string
    return url_clean.rstrip('/').split('/')[-1]

CITY_COORDINATES = {
    'tel-aviv'          : ('32.081171', '34.780663'),
    'herzliya'          : ('32.166313', '34.843810'),
    'jerusalem'         : ('31.768319', '35.213710'),
    'haifa'             : ('32.794044', '34.989571'),
    'raanana'           : ('32.184768', '34.873122'),
    'petah-tikva'       : ('32.084041', '34.887784'),
    'rishon-lezion'     : ('31.971556', '34.789684'),
    'rehovot'           : ('31.894901', '34.811290'),
    'netanya'           : ('32.332798', '34.859897'),
    'beer-sheva'        : ('31.252973', '34.791462'),
    'ashdod'            : ('31.804697', '34.655182'),
    'holon'             : ('32.011413', '34.779268'),
    'bnei-brak'         : ('32.085568', '34.833775'),
    'ramat-gan'         : ('32.068852', '34.822617'),
    'givatayim'         : ('32.071090', '34.810710'),
    'kfar-saba'         : ('32.175064', '34.906807'),
    'modiin'            : ('31.893790', '35.010040'),
    'bat-yam'           : ('32.023480', '34.751190'),
}

DEFAULT_LAT = '32.081171'  # Tel Aviv fallback
DEFAULT_LON = '34.780663'


def extract_city_coords(wolt_url):
    """
    Extract city from Wolt URL and return matching coordinates.
    e.g. https://wolt.com/en/isr/herzliya/restaurant/nammos -> herzliya coords
    Falls back to Tel Aviv if city not recognized.
    """
    parts = wolt_url.lower().split('/')
    # URL structure: /lang/country/city/restaurant/slug
    try:
        restaurant_idx = parts.index('restaurant')
        city           = parts[restaurant_idx - 1]
        lat, lon       = CITY_COORDINATES.get(city, (DEFAULT_LAT, DEFAULT_LON))
        if city not in CITY_COORDINATES:
            print(f'  ⚠️  City "{city}" not in coordinates map — using Tel Aviv')
        return lat, lon
    except ValueError:
        return DEFAULT_LAT, DEFAULT_LON

DESSERT_KEYWORDS = {
    'fudge', 'dessert', 'cake', 'ice cream', 'cookie', 'brownie',
    'cheesecake', 'waffle', 'pancake', 'donut', 'pastry',
    'chocolate', 'candy', 'pudding', 'mousse', 'sorbet',
    'crème brûlée', 'creme brulee', 'panna cotta', 'tiramisu',
    'ברולה', 'קרם ברולה', 'טירמיסו',
}

def is_hebrew(text):
    return bool(re.search(r'[\u05d0-\u05ea]', text))


def is_hebrew_menu(dishes, threshold=0.30):
    if not dishes:
        return False
    return sum(1 for d in dishes if is_hebrew(d['name'])) / len(dishes) >= threshold


def is_dessert(name):
    return any(kw in name.lower() for kw in DESSERT_KEYWORDS)


def filter_zero_price(dishes):
    """Remove zero/near-zero price items. Price < ₪5 = almost certainly not a dish."""
    cleaned = []
    dropped = []
    for d in dishes:
        if d['price_ils'] < 5:
            dropped.append((d['name'], f'price < 5 (₪{d["price_ils"]:.0f})'))
            continue
        if not re.search(r'[a-zA-Z\u05d0-\u05ea]', d['name']):
            dropped.append((d['name'], 'no letters'))
            continue
        cleaned.append(d)
    if dropped:
        print(f'  Dropped {len(dropped)} zero/near-zero price items:')
        for name, reason in dropped:
            print(f'    ✗ {name[:40]} — {reason}')
    return cleaned

DESSERT_QUERY_KEYWORDS = {
    'dessert', 'sweet', 'cake', 'ice cream', 'chocolate', 'cookie',
    'brownie', 'pastry', 'pudding', 'something sweet', 'treat',
    'fudge', 'waffle', 'donut', 'cheesecake', 'mousse', 'sorbet',
    'קינוח', 'מתוק', 'עוגה', 'גלידה', 'שוקולד',
}

def is_dessert_query(user_preference):
    return any(kw in user_preference.lower() for kw in DESSERT_QUERY_KEYWORDS)
