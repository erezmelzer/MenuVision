"""
MenuVision — Hugging Face Space application.

Extracted from the Part 5 development notebook. Runtime pipeline only:
  Wolt fetch -> translate/classify/describe (Groq) -> semantic enrichment
  against the MenuVision dataset -> RecSys ranking -> personalized
  explanations (Groq) -> Gradio UI.

Secrets (set under Space Settings -> Variables and secrets):
  GROQ_API_KEY  (required)
  HF_TOKEN      (only if the dataset repo is private)
"""

import spaces  # ZeroGPU: MUST be imported before torch / any CUDA-related package

import os
import re
import json
import time
import warnings

import numpy as np
import pandas as pd
import requests
import torch

from itertools import combinations
from groq import Groq
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity as cos_sim

warnings.filterwarnings('ignore')

# ── Credentials / config ──────────────────────────────────────────────────────
GROQ_API_KEY = os.environ["GROQ_API_KEY"]          # Space secret
GROQ_MODEL   = 'llama-3.1-8b-instant'
groq_client  = Groq(api_key=GROQ_API_KEY)

HF_TOKEN        = os.environ.get('HF_TOKEN')        # optional (private repo only)
HF_DATASET_NAME = 'erezmelzer/MenuVision'

# ── Load dataset ──────────────────────────────────────────────────────────────
print('Loading dataset...')
ds = load_dataset(HF_DATASET_NAME, token=HF_TOKEN)
df = ds['train'].to_pandas()
print(f'Dataset: {len(df):,} dishes, {len(df.columns)} columns')

# ── Load pre-computed embeddings (bundled in this Space repo, from Part 3) ─────
# Per the Part 5 spec, the embeddings file lives in the Space repo and is read
# locally — no runtime dependency on the dataset repo for embeddings.
print('Loading embeddings...')
emb_df          = pd.read_parquet('dish_embeddings.parquet')
dish_embeddings = emb_df.drop(columns=['dish_id']).values.astype(np.float32)
print(f'Embeddings: {dish_embeddings.shape}')

# ── Load embedding model metadata (bundled in this Space repo) ────────────────
with open('embedding_metadata.json') as f:
    metadata = json.load(f)
WINNER_NAME = metadata['model_name']
IS_ARCTIC   = metadata['is_arctic']
device      = 'cpu'   # ZeroGPU: small model runs fine on CPU; no GPU allocation needed

# ── Load winning embedding model (paraphrase-multilingual-mpnet-base-v2) ──────
print(f'Loading {WINNER_NAME}...')
embedding_model = SentenceTransformer(WINNER_NAME, device=device)
print(f'Device: {device} | Dim: {embedding_model.get_sentence_embedding_dimension()}')
print('All resources loaded.')


# ── ZeroGPU requirement ───────────────────────────────────────────────────────
# ZeroGPU Spaces refuse to start unless at least one @spaces.GPU-decorated
# function is registered at import time. This app runs its small embedding model
# on CPU (all heavy generation is offloaded to Groq's API), so it has no real GPU
# workload — this function exists solely to satisfy the scheduler's check.
@spaces.GPU
def _zerogpu_warmup():
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Wolt menu fetcher
# ──────────────────────────────────────────────────────────────────────────────
WOLT_HEADERS    = {
    'user-agent': (
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_14_6) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/86.0.4240.68 Safari/537.36'
    )
}
WOLT_SEARCH_URL = 'https://restaurant-api.wolt.com/v1/pages/search'
TEL_AVIV_LAT    = '32.081171'
TEL_AVIV_LON    = '34.780663'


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

SLUG_STOPWORDS = {
    'new', 'the', 'cafe', 'restaurant', 'bar', 'kitchen', 'co', 'and',
    'tel', 'aviv', 'hod', 'hasharon', 'grill', 'house', 'il', 'isr',
}


def _slug_tokens(slug):
    """Meaningful tokens of a slug (drops short/stopword parts like 'new')."""
    return [t for t in re.split(r'[-_]', slug.lower())
            if len(t) >= 3 and t not in SLUG_STOPWORDS]


def _venue_matches_slug(slug, venue_name):
    """Lenient check that a returned venue plausibly matches the requested slug.
    True if either name contains the other, or they share any meaningful token.
    Loose on purpose — avoids rejecting valid venues whose display name differs
    from the URL slug — while still catching a completely unrelated result."""
    if not venue_name:
        return False
    v_norm    = re.sub(r'[^a-z0-9]+', '-', venue_name.lower())
    slug_norm = slug.lower()
    if slug_norm in v_norm or v_norm in slug_norm:
        return True
    return any(t in v_norm for t in _slug_tokens(slug))


def fetch_wolt_menu(wolt_url, max_items=60):
    """
    Fetch raw dish list from a Wolt restaurant URL.
    Validates results belong to the requested restaurant via slug matching —
    the search endpoint occasionally returns results from a different restaurant
    if the slug keyword matches something else (e.g. 'silly' matching 'Silly Panda').
    Returns: {venue_name, slug, dishes, raw_count, error}
    """
    slug         = extract_slug(wolt_url)
    # Wolt's search treats the raw hyphenated slug as one token and often matches
    # nothing (e.g. 'agadir-hod-hasharon-new'). Search on space-separated words so
    # multi-token restaurant slugs return their items.
    search_query = slug.replace('-', ' ')
    lat, lon     = extract_city_coords(wolt_url)

    # Retry up to 3 times with linear backoff — a Space must degrade
    # gracefully on a slow/failed Wolt response instead of hanging the UI.
    r = None
    last_err = None
    for attempt in range(3):
        try:
            r = requests.post(
                WOLT_SEARCH_URL,
                headers={**WOLT_HEADERS, 'Content-Type': 'application/json'},
                json={'q': search_query, 'target': 'items',
                      'lat': lat, 'lon': lon},
                timeout=10
            )
            break
        except requests.exceptions.Timeout:
            last_err = 'Request timed out'
        except requests.exceptions.RequestException as e:
            last_err = str(e)
        time.sleep(1.5 * (attempt + 1))
    if r is None:
        return {'venue_name': None, 'slug': slug, 'dishes': [],
                'raw_count': 0, 'error': last_err}

    if r.status_code != 200 or not r.text:
        return {'venue_name': None, 'slug': slug, 'dishes': [],
                'raw_count': 0, 'error': f'HTTP {r.status_code} or empty response'}

    data      = r.json()
    sections  = data.get('sections', [])
    if not sections:
        return {'venue_name': None, 'slug': slug, 'dishes': [],
                'raw_count': 0, 'error': 'No menu sections found'}

    all_items = sections[0].get('items', [])
    raw_count = len(all_items)

    # Filter to items from the correct restaurant
    correct_items = [
        item for item in all_items
        if _venue_matches_slug(
            slug, item.get('menu_item', {}).get('venue_name', ''))
    ] or all_items

    venue_name = None
    dishes     = []
    for item in correct_items[:max_items]:
        mi = item.get('menu_item', {})
        if venue_name is None:
            venue_name = mi.get('venue_name', slug)
        name = mi.get('name', '').strip()
        if not name:
            continue
        dishes.append({
            'name'      : name,
            'price_ils' : mi.get('price', 0) / 100,
            'wolt_id'   : mi.get('id', ''),
        })

    if venue_name and not _venue_matches_slug(slug, venue_name):
        return {'venue_name': None, 'slug': slug, 'dishes': [],
                'raw_count': raw_count,
                'error': (f'That URL didn\'t lead to a matching restaurant menu — '
                          f'Wolt returned "{venue_name}". Double-check the link, '
                          f'or try one of the Quick Starters.')}

    return {'venue_name': venue_name, 'slug': slug,
            'dishes': dishes, 'raw_count': raw_count, 'error': None}


# ──────────────────────────────────────────────────────────────────────────────
# Menu preparation: translate / classify / describe (Groq)
# ──────────────────────────────────────────────────────────────────────────────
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


def translate_single_dish(name, groq_client):
    """Per-dish fallback translation when batch fails."""
    try:
        r = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{'role': 'user',
                       'content': f'Translate this dish name to English, '
                                  f'return only the translation: {name}'}],
            max_tokens=30, temperature=0.1,
        )
        return r.choices[0].message.content.strip()
    except Exception:
        return name


def translate_dish_names(dishes, groq_client, max_retries=2):
    """
    Translate Hebrew dish names to English via a single Groq batch call.
    Retries on count mismatch, falls back to per-dish if all retries fail.
    """
    if not is_hebrew_menu(dishes):
        print('  Menu is already in English — skipping translation.')
        return dishes

    names    = [d['name'] for d in dishes]
    numbered = '\n'.join(f'{i+1}. {name}' for i, name in enumerate(names))
    prompt   = (
        f'Translate these {len(names)} Israeli restaurant dish names to English. '
        f'Return EXACTLY {len(names)} lines, one translation per line, '
        f'with the same number prefix. No extra lines, no explanations.\n\n'
        f'{numbered}'
    )

    translations = None
    for attempt in range(1, max_retries + 1):
        print(f'  Translating {len(names)} dish names (attempt {attempt})...')
        t0 = time.time()
        try:
            response  = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=500, temperature=0.1,
            )
            raw_lines = [
                l.strip() for l in
                response.choices[0].message.content.strip().split('\n')
                if l.strip()
            ]
            parsed = [re.sub(r'^\d+\.\s*', '', l).strip() for l in raw_lines]
            if len(parsed) == len(names):
                translations = parsed
                print(f'  Translated in {time.time()-t0:.2f}s ✅')
                break
            else:
                print(f'  ⚠️  Count mismatch ({len(parsed)} vs {len(names)}) — retrying...')
        except Exception as e:
            print(f'  ⚠️  Attempt {attempt} failed: {e}')

    if translations is None:
        print('  Falling back to per-dish translation...')
        translations = [
            translate_single_dish(n, groq_client) if is_hebrew(n) else n
            for n in names
        ]

    return [
        {**dish, 'name_original': dish['name'], 'name': eng}
        for dish, eng in zip(dishes, translations)
    ]


def _parse_classification(line):
    """Map one raw Groq output line to a category by keyword, tolerant of
    extra text / formatting. Unparseable lines default to 'main' so a dish is
    never silently dropped just because the model added stray words."""
    s = re.sub(r'^\d+[\.\):]?\s*', '', line).strip().lower()
    for cat in ('beverage', 'other', 'side', 'main'):
        if cat in s:
            return cat
    return 'main'


def classify_dishes(dishes, venue_name, groq_client, max_retries=2):
    """
    Classify every dish as: main | side | beverage | other
    Single Groq batch call — works for any language, any restaurant.
    Replaces NON_DISH_KEYWORDS and BEVERAGE_KEYWORDS which were brittle
    and required constant maintenance per restaurant.

    Sides kept with is_side=True (score penalty at ranking time).
    Beverages and other hard-removed from pool.
    """
    names    = [d['name'] for d in dishes]
    prices   = [d['price_ils'] for d in dishes]
    numbered = '\n'.join(
        f'{i+1}. {name} — ₪{price:.0f}'
        for i, (name, price) in enumerate(zip(names, prices))
    )
    prompt = (
        f'Restaurant: {venue_name}\n\n'
        f'Classify each menu item as exactly one of: main | side | beverage | other\n\n'
        f'main     = complete dish ordered as a meal (burger, curry, wings, pasta, steak)\n'
        f'side     = small accompaniment not eaten alone (fries, coleslaw, dip, sauce, bread)\n'
        f'beverage = any drink (soda, juice, beer, wine, water, cider, coffee, tea, lemonade)\n'
        f'other    = non-food items (cutlery, stickers, merchandise, packaging)\n\n'
        f'Use price as a clue — cheap items (under ₪20) at a restaurant '
        f'where mains cost ₪40+ are likely sides or beverages.\n\n'
        f'Return EXACTLY {len(names)} lines, one classification per line, '
        f'with the same number prefix. No explanations.\n\n'
        f'{numbered}'
    )

    classifications = None
    for attempt in range(1, max_retries + 1):
        print(f'  Classifying {len(names)} items (attempt {attempt})...')
        t0 = time.time()
        try:
            response  = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=300, temperature=0.0,
            )
            raw_lines = [
                l.strip() for l in
                response.choices[0].message.content.strip().split('\n')
                if l.strip()
            ]
            parsed = [_parse_classification(l) for l in raw_lines]
            if len(parsed) == len(names):
                classifications = parsed
                counts = {c: parsed.count(c)
                          for c in ['main', 'side', 'beverage', 'other']}
                print(f'  Classified in {time.time()-t0:.2f}s ✅ — '
                      f'main:{counts["main"]} side:{counts["side"]} '
                      f'beverage:{counts["beverage"]} other:{counts["other"]}')
                break
            else:
                print(f'  ⚠️  Count mismatch ({len(parsed)} vs {len(names)}) — retrying...')
        except Exception as e:
            print(f'  ⚠️  Attempt {attempt} failed: {e}')

    if classifications is None:
        print('  ⚠️  Classification failed — keeping all items as mains')
        classifications = ['main'] * len(names)

    filtered_out = [
        (dishes[i]['name'], classifications[i])
        for i in range(len(dishes))
        if classifications[i] not in ('main', 'side')
    ]
    if filtered_out:
        print(f'  Removed {len(filtered_out)} non-main items:')
        for name, category in filtered_out:
            print(f'    ✗ {name[:40]} — {category}')

    result = []
    for i, dish in enumerate(dishes):
        cat = classifications[i]
        if cat == 'main':
            result.append({**dish, 'is_side': False})
        elif cat == 'side':
            result.append({**dish, 'is_side': True})
        # beverages and other hard-removed

    # Safety net: if classification removed everything but we started with
    # real dishes, something went wrong (bad model output) — keep them all as
    # mains rather than returning an empty menu.
    if not result and dishes:
        print('  ⚠️  Classification removed all items — keeping all as mains (fallback)')
        result = [{**dish, 'is_side': False} for dish in dishes]

    return result


def generate_dish_descriptions(dishes, venue_name, groq_client,
                                max_retries=2, batch_size=25):
    """
    Generate a concise English description for each dish using restaurant
    context (venue name + price). Processes in batches of batch_size to
    avoid Groq count mismatches on large menus (58+ dishes).
    """
    all_descriptions = []

    for batch_start in range(0, len(dishes), batch_size):
        batch   = dishes[batch_start:batch_start + batch_size]
        names   = [d['name'] for d in batch]
        prices  = [d['price_ils'] for d in batch]
        numbered = '\n'.join(
            f'{i+1}. {name} — ₪{price:.0f}'
            for i, (name, price) in enumerate(zip(names, prices))
        )
        prompt = (
            f'Restaurant: {venue_name}\n\n'
            f'Below is a list of menu items with prices. '
            f'For each item, write a concise 5-8 word English description '
            f'of what the dish actually is (ingredients, cooking style). '
            f'Use the restaurant name and price as context clues. '
            f'Return EXACTLY {len(names)} lines, numbered the same way. '
            f'No extra lines, no explanations, descriptions only.\n\n'
            f'{numbered}'
        )

        descriptions = None
        for attempt in range(1, max_retries + 1):
            print(f'  Generating descriptions batch '
                  f'{batch_start//batch_size + 1} (attempt {attempt})...')
            t0 = time.time()
            try:
                response  = groq_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{'role': 'user', 'content': prompt}],
                    max_tokens=400, temperature=0.1,
                )
                raw_lines = [
                    l.strip() for l in
                    response.choices[0].message.content.strip().split('\n')
                    if l.strip()
                ]
                parsed = [re.sub(r'^\d+\.\s*', '', l).strip()
                          for l in raw_lines]
                if len(parsed) == len(names):
                    descriptions = parsed
                    print(f'  Batch done in {time.time()-t0:.2f}s ✅')
                    break
                else:
                    print(f'  ⚠️  Count mismatch '
                          f'({len(parsed)} vs {len(names)}) — retrying...')
            except Exception as e:
                print(f'  ⚠️  Attempt {attempt} failed: {e}')

        if descriptions is None:
            print(f'  ⚠️  Batch failed — falling back to dish names')
            descriptions = names

        all_descriptions.extend(descriptions)

    return [
        {**dish, 'enrichment_query': desc}
        for dish, desc in zip(dishes, all_descriptions)
    ]


def prepare_menu(wolt_url, groq_client):
    """
    Full Wolt -> zero-price filter -> translate -> classify -> describe pipeline.
    Returns {venue_name, slug, dishes} ready for enrichment.
    Each dish has: name, name_original, price_ils, wolt_id, is_side, enrichment_query.
    """
    print('Fetching menu from Wolt...')
    result = fetch_wolt_menu(wolt_url)
    if result['error']:
        raise ValueError(f'Wolt fetch failed: {result["error"]}')

    print(f'Restaurant : {result["venue_name"]}')
    print(f'Dishes     : {result["raw_count"]} fetched')

    dishes = filter_zero_price(result['dishes'])
    print(f'           : {len(dishes)} after price filter')

    dishes = translate_dish_names(dishes, groq_client)
    dishes = classify_dishes(dishes, result['venue_name'], groq_client)

    n_mains = sum(1 for d in dishes if not d.get('is_side'))
    n_sides = sum(1 for d in dishes if d.get('is_side'))
    print(f'           : {n_mains} mains + {n_sides} sides kept with penalty')

    dishes = generate_dish_descriptions(dishes, result['venue_name'], groq_client)

    return {'venue_name': result['venue_name'],
            'slug': result['slug'], 'dishes': dishes}


# ──────────────────────────────────────────────────────────────────────────────
# Semantic enrichment against the MenuVision dataset
# ──────────────────────────────────────────────────────────────────────────────
def infer_dietary_from_ingredients(ingredients, dish_name, enrichment_query):
    """
    Re-derive dietary tags from three sources in priority order:

    1. enrichment_query (Groq-generated from real dish name + price) — most reliable
       because it was generated with restaurant context and is in plain English
    2. dish_name (real Wolt name) — reliable, directly from the menu
    3. matched ingredients (from dataset match) — least reliable, may be hallucinated

    If source 1 or 2 detects meat/dairy, we trust it unconditionally —
    even if the dataset match says otherwise. This prevents cases like:
    - "Calamari Tempura" matched to a lentil stew → incorrectly tagged vegan
    - "קרם ברולה" (crème brûlée) matched to a fava bean dish → incorrectly tagged vegan

    The dataset match is still used for spice level, flavor, description,
    and cuisine — we just don't trust its dietary tag column.
    """
    primary_text   = (enrichment_query + ' ' + dish_name).lower()
    secondary_text = ingredients.lower()
    full_text      = primary_text + ' ' + secondary_text

    # ── Meat / seafood detection ──────────────────────────────────────────────
    MEAT_WORDS = {
        'beef', 'chicken', 'lamb', 'pork', 'bacon', 'turkey', 'veal',
        'duck', 'shrimp', 'fish', 'tuna', 'salmon', 'anchovy', 'foie gras',
        'meat', 'seafood', 'prawn', 'crab', 'lobster', 'squid', 'calamari',
        'steak', 'ribs', 'chorizo', 'pepperoni', 'salami', 'ham',
        'sushi', 'sashimi', 'maki',   # sushi implies fish
        'wings', 'tender', 'burger', 'kebab', 'shawarma',
    }
    has_meat_primary   = any(w in primary_text   for w in MEAT_WORDS)
    has_meat_secondary = any(w in secondary_text for w in MEAT_WORDS)
    has_meat           = has_meat_primary or has_meat_secondary

    # ── Dairy detection ───────────────────────────────────────────────────────
    DAIRY_WORDS = {
        'cream', 'milk', 'butter', 'cheese', 'yogurt', 'crème', 'creme',
        'brûlée', 'brulee', 'whey', 'lactose', 'ghee', 'custard',
        'brie', 'feta', 'parmesan', 'mozzarella', 'ricotta', 'halloumi',
        'labneh', 'cheesecake',
    }
    has_dairy_primary   = any(w in primary_text   for w in DAIRY_WORDS)
    has_dairy_secondary = any(w in secondary_text for w in DAIRY_WORDS)
    has_dairy           = has_dairy_primary or has_dairy_secondary

    # ── Other allergen detection ──────────────────────────────────────────────
    has_gluten = any(w in full_text for w in {
        'flour', 'bread', 'wheat', 'pasta', 'noodle', 'soy sauce',
        'tortilla', 'pita', 'bun', 'roll', 'crouton', 'barley', 'rye',
        'couscous', 'bulgur', 'semolina', 'tempura', 'breadcrumb',
    })
    has_nuts   = any(w in full_text for w in {
        'peanut', 'almond', 'cashew', 'walnut', 'pistachio',
        'pecan', 'hazelnut', 'pine nut', 'macadamia',
    })
    has_pork    = any(w in full_text for w in {
        'pork', 'bacon', 'ham', 'salami', 'prosciutto', 'lard',
    })
    has_alcohol = any(w in full_text for w in {
        'wine', 'beer', 'sake', 'vodka', 'rum', 'whiskey',
        'brandy', 'liqueur', 'champagne', 'alcohol',
    })

    # ── Derive tags ───────────────────────────────────────────────────────────
    tags = set()
    if not has_meat and not has_dairy:
        tags.add('vegan')
        tags.add('vegetarian')
    elif not has_meat:
        tags.add('vegetarian')
    if not has_dairy:
        tags.add('dairy-free')
    if not has_gluten:
        tags.add('gluten-free')
    if not has_nuts:
        tags.add('nut-free')
    if not has_pork and not has_alcohol:
        tags.add('halal')
        tags.add('kosher')

    return '|'.join(sorted(tags)) if tags else ''


MIN_MATCH_SCORE = 0.50


def enrich_menu_dishes(dishes, df, dish_embeddings, embedding_model,
                       is_arctic=False):
    """
    Enrich Wolt menu dishes with dataset knowledge base profiles.

    Pipeline:
    1. Encode enrichment_query (Groq description) for each dish
    2. Cosine similarity against all 10,037 dataset embeddings
    3. Pull top-1 match profile: spice, flavor, description, cuisine
    4. Re-derive dietary tags from enrichment_query + dish_name + matched
       ingredients — prioritizing real sources over synthetic dataset tags
    5. Flag is_dessert and is_side for score penalty at ranking time

    Why we still use the dataset:
    - Spice level, flavor profile, cuisine, description all come from the match
    - The embedding match determines WHICH type of dish this is
    - Only dietary tags are re-derived because the dataset's tag column
      contained hallucinations from Part 1 generation
    """
    if not dishes:
        return []

    query_texts = [d.get('enrichment_query', d['name']) for d in dishes]

    print(f'  Encoding {len(query_texts)} dish descriptions...')
    t0        = time.time()
    name_vecs = embedding_model.encode(
        query_texts, normalize_embeddings=True, convert_to_numpy=True
    )
    print(f'  Encoded in {time.time()-t0:.2f}s')

    norms        = np.linalg.norm(dish_embeddings, axis=1, keepdims=True)
    norms        = np.where(norms == 0, 1, norms)
    normed_embs  = dish_embeddings / norms
    similarities = name_vecs @ normed_embs.T

    enriched = []
    for i, dish in enumerate(dishes):
        best_idx   = int(np.argmax(similarities[i]))
        best_score = float(similarities[i][best_idx])
        matched    = df.iloc[best_idx]
        confidence = ('high'   if best_score >= 0.60 else
                      'medium' if best_score >= 0.45 else 'low')

        # Re-derive dietary tags from all three sources
        # Priority: enrichment_query > dish_name > dataset ingredients
        final_dietary = infer_dietary_from_ingredients(
            matched['ingredients'],          # dataset (least reliable)
            dish['name'],                    # real Wolt name (reliable)
            dish.get('enrichment_query', '') # Groq description (most reliable)
        )

        enriched.append({
            'name'             : dish['name'],
            'name_original'    : dish.get('name_original', dish['name']),
            'enrichment_query' : dish.get('enrichment_query', dish['name']),
            'price_ils'        : dish['price_ils'],
            'wolt_id'          : dish.get('wolt_id', ''),
            'is_dessert'       : is_dessert(dish['name']) or
                                 is_dessert(dish.get('enrichment_query', '')),
            'is_side'          : dish.get('is_side', False),
            'matched_dish'     : matched['dish_name'],
            'matched_score'    : round(best_score, 3),
            'confidence'       : confidence,
            'description'      : matched['description'],
            'ingredients'      : matched['ingredients'],
            'dietary_tags'     : final_dietary,
            'spice_level'      : matched['spice_level'],
            'flavor_profile'   : matched['flavor_profile'],
            'price_range'      : matched['price_range'],
            'cuisine'          : matched['cuisine'],
        })
    return enriched


# ──────────────────────────────────────────────────────────────────────────────
# Personalized explanation generation (Groq)
# ──────────────────────────────────────────────────────────────────────────────
def detect_language(text):
    return 'en'


def encode_query(model, query, is_arctic=False):
    if is_arctic:
        return model.encode([query], prompt_name='query',
                            normalize_embeddings=True, convert_to_numpy=True)[0]
    return model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]


def generate_explanation(dish_row, user_preference, groq_client,
                         model=GROQ_MODEL, language='en'):
    """
    Generate a personalized 2-3 sentence explanation of why this dish
    matches the user's preference.
    Uses dish_name (Wolt name) as the dish identity, not the dataset match name.
    Grounded strictly to the listed ingredients to prevent hallucination.
    """
    system_msg = (
        'You are a friendly menu advisor. '
        'Write exactly 2-3 sentences explaining why this dish suits the user. '
        'Be specific — reference the actual ingredients and the user\'s words. '
        'Warm, direct, confident tone. No fluff. No bullet points. '
        'Never start with "I think", "I believe", "I feel", or "I\'d be happy". '
        'Never say the dish doesn\'t fit or apologize. '
        'Never contradict yourself — you are recommending this dish because it works. '
        'Respond in English.'
    )
    dietary  = str(dish_row.get('dietary_tags', '')).replace('|', ', ')
    user_msg = (
        f'The user wants: "{user_preference}"\n\n'
        f'You are recommending this dish from the menu:\n'
        f'Name        : {dish_row["dish_name"]}\n'
        f'Description : {dish_row["description"]}\n'
        f'Ingredients : {dish_row["ingredients"]}\n'
        f'Dietary     : {dietary}\n'
        f'Spice level : {dish_row["spice_level"]}\n'
        f'Flavor      : {dish_row["flavor_profile"]}\n\n'
        f'IMPORTANT: Only mention ingredients listed above. '
        f'Do not invent ingredients, sides, or cooking methods not listed. '
        f'Do not say the dish does not fit — you are recommending it because it does.\n\n'
        f'Write 2-3 sentences explaining why this dish is perfect for them.'
    )
    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=[
                {'role': 'system', 'content': system_msg},
                {'role': 'user',   'content': user_msg}
            ],
            max_tokens=120, temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f'Explanation error: {e}')
        return str(dish_row.get('description', 'A delicious dish worth trying.'))


# ──────────────────────────────────────────────────────────────────────────────
# Single-user recommendation pipeline
# ──────────────────────────────────────────────────────────────────────────────
_menu_cache = {}


def get_or_fetch_menu(wolt_url, groq_client):
    """
    Return cached enriched menu if available, otherwise fetch, enrich,
    pre-encode, and cache. Cache key is the venue slug.
    First call: ~20s. Subsequent calls: instant.
    """
    global _menu_cache
    slug = extract_slug(wolt_url)

    if slug in _menu_cache:
        n = len(_menu_cache[slug]['enriched'])
        print(f'  Using cached menu for {slug} ({n} dishes)')
        return _menu_cache[slug]

    menu     = prepare_menu(wolt_url, groq_client)
    enriched = enrich_menu_dishes(
        menu['dishes'], df, dish_embeddings, embedding_model, IS_ARCTIC
    )
    if not enriched:
        raise ValueError("Couldn't read a usable menu for this restaurant — "
                         "its items may not be standard dishes.")

    menu_texts = [
        f"{d['name']}. {d['description']} "
        f"Ingredients: {d['ingredients']}. "
        f"Cuisine: {d['cuisine']}. "
        f"Dietary: {str(d['dietary_tags']).replace('|', ', ')}. "
        f"Spice: {d['spice_level']}. "
        f"Flavor: {d['flavor_profile']}. "
        for d in enriched
    ]
    menu_embs = embedding_model.encode(
        menu_texts, normalize_embeddings=True, convert_to_numpy=True
    )

    cached = {
        'venue_name': menu['venue_name'],
        'slug'      : slug,
        'enriched'  : enriched,
        'embs'      : menu_embs,
    }
    _menu_cache[slug] = cached
    print(f'  Cached {slug} ({len(enriched)} dishes)')
    return cached


# ── Dessert / side penalty system ─────────────────────────────────────────────
#
# Problem: desserts and sides ranked above mains for savory queries because
# their enriched profiles happened to score well against the query vector.
#
# Fix: subtract DESSERT_PENALTY from their scores unless the user explicitly
# asked for a dessert. Sides always get the penalty.
# ─────────────────────────────────────────────────────────────────────────────

DESSERT_QUERY_KEYWORDS = {
    'dessert', 'sweet', 'cake', 'ice cream', 'chocolate', 'cookie',
    'brownie', 'pastry', 'pudding', 'something sweet', 'treat',
    'fudge', 'waffle', 'donut', 'cheesecake', 'mousse', 'sorbet',
    'קינוח', 'מתוק', 'עוגה', 'גלידה', 'שוקולד',
}

DESSERT_PENALTY = 0.3


def is_dessert_query(user_preference):
    return any(kw in user_preference.lower() for kw in DESSERT_QUERY_KEYWORDS)


# ── Positive meat filter ──────────────────────────────────────────────────────
#
# Problem: when a user asks for "rich meat dish", vegan salads were ranking
# in the top results because their enriched profiles scored well semantically.
# The dietary filter is only negative (exclude things) — we also need a
# positive filter: if the user explicitly asked for meat, only show dishes
# that actually contain meat in their ingredient list.
# ─────────────────────────────────────────────────────────────────────────────

MEAT_PREFERENCE_KEYWORDS = {
    'meat', 'beef', 'chicken', 'lamb', 'pork', 'steak',
    'burger', 'wings', 'ribs', 'fish', 'seafood', 'duck',
    'שניצל', 'בשר', 'עוף', 'טלה',
}

MEAT_INGREDIENTS = {
    'beef', 'chicken', 'lamb', 'pork', 'duck', 'shrimp', 'fish',
    'tuna', 'salmon', 'steak', 'turkey', 'veal', 'bacon', 'meat',
    'seafood', 'prawn', 'crab', 'lobster',
}


def wants_meat(preference_text):
    """Returns True if user explicitly asked for a meat dish."""
    return any(kw in preference_text.lower() for kw in MEAT_PREFERENCE_KEYWORDS)


# ── Customizable dish detection ────────────────────────────────────────────────
# Used in the no-match pipeline to find dishes that likely offer protein swaps.
# Wolt's API doesn't expose customization options — we infer from dish style.

CUSTOMIZABLE_STYLES = {
    'curry', 'stir fry', 'stir-fry', 'noodle', 'noodles', 'pad',
    'bowl', 'fried rice', 'wok', 'soup', 'pasta',
    'קארי', 'נודלס', 'מוקפץ',
}

SWAP_PROTEINS = {
    'chicken', 'beef', 'lamb', 'shrimp', 'fish', 'pork', 'duck'
}


def is_customizable(dish_name, enrichment_query, ingredients):
    """
    Returns True if this dish is likely to offer a protein swap.
    Heuristic: dish is a style commonly customized (curry, stir-fry, noodles)
    AND contains exactly one identifiable protein.
    """
    text           = (dish_name + ' ' + enrichment_query).lower()
    ing_lower      = ingredients.lower()
    is_swappable   = any(kw in text for kw in CUSTOMIZABLE_STYLES)
    proteins_found = [p for p in SWAP_PROTEINS if p in ing_lower]
    return is_swappable and len(proteins_found) == 1


def find_customizable_suggestions(menu_df, menu_embs, q_vec, dietary_filter,
                                  dessert_mode, k=3):
    """
    When dietary filter returns 0 results, find the closest semantic matches
    ignoring the filter, then flag which ones are likely customizable.
    """
    scores = menu_embs @ q_vec
    if not dessert_mode:
        dessert_flags = menu_df['is_dessert'].values
        side_flags    = menu_df['is_side'].values
        scores        = scores - (dessert_flags * DESSERT_PENALTY)
        scores        = scores - (side_flags    * DESSERT_PENALTY)

    top_k_local = np.argsort(scores)[::-1][:k]
    suggestions = []
    for idx in top_k_local:
        row = menu_df.iloc[idx]
        suggestions.append({
            'dish_name'      : row['dish_name'],
            'ingredients'    : row['ingredients'],
            'is_customizable': is_customizable(
                row['dish_name'],
                row.get('enrichment_query', ''),
                row['ingredients']
            )
        })
    return suggestions


def build_menu_df(cached, min_match_score=MIN_MATCH_SCORE, user_preference=None):
    """
    Build filtered DataFrame from cached enriched dishes.
    Applies quality threshold, price filter, and determines dessert mode.
    Returns (menu_df, menu_embs, dessert_mode)
    """
    enriched  = cached['enriched']
    menu_embs = cached['embs']

    menu_df            = pd.DataFrame(enriched)
    menu_df['dish_id'] = range(len(menu_df))
    menu_df            = menu_df.rename(columns={'name': 'dish_name'})

    quality_mask = menu_df['matched_score'] >= min_match_score
    n_excluded   = (~quality_mask).sum()
    if n_excluded > 0:
        print(f'  Excluded {n_excluded} low-quality matches (score < {min_match_score})')
    menu_df   = menu_df[quality_mask].reset_index(drop=True)
    menu_embs = menu_embs[quality_mask.values]

    max_reasonable = menu_df['price_ils'].median() * 4
    price_mask     = menu_df['price_ils'] <= max_reasonable
    n_expensive    = (~price_mask).sum()
    if n_expensive > 0:
        print(f'  Excluded {n_expensive} items above ₪{max_reasonable:.0f} (sharing platters)')
    menu_df   = menu_df[price_mask].reset_index(drop=True)
    menu_embs = menu_embs[price_mask.values]

    if 'is_side' not in menu_df.columns:
        menu_df['is_side'] = False

    dessert_mode = is_dessert_query(user_preference) if user_preference else False
    if dessert_mode:
        print('  Dessert query detected — desserts included without penalty')
    else:
        n_d = menu_df['is_dessert'].sum()
        n_s = menu_df['is_side'].sum()
        if n_d > 0:
            print(f'  {n_d} desserts penalized by {DESSERT_PENALTY}')
        if n_s > 0:
            print(f'  {n_s} sides penalized by {DESSERT_PENALTY}')

    return menu_df, menu_embs, dessert_mode


def apply_filters(menu_df, mask, pref_text):
    """
    Apply positive meat filter on top of existing mask.
    If user asked for meat, only show dishes that contain meat in ingredients.
    This prevents vegan salads from ranking for 'rich meat dish' queries.
    """
    if pref_text and wants_meat(pref_text):
        meat_mask = pd.Series([False] * len(menu_df), index=menu_df.index)
        for protein in MEAT_INGREDIENTS:
            meat_mask |= menu_df['ingredients'].str.lower().str.contains(
                protein, na=False)
        mask = mask & meat_mask
        print(f'  Positive meat filter applied — {mask.sum()} dishes contain meat')
    return mask


def run_menuvision(
    wolt_url,
    user_preference,
    dietary_filter=None,
    spice_filter=None,
    exclude_ingredients=None,
    k=3,
):
    """
    Full MenuVision single-user pipeline.

    Returns one of:
    - Normal result:   {venue_name, recommendations, total_time_s, fallback, error}
    - No-match result: {venue_name, no_match, message, suggestions, total_time_s, error}
    - Fallback result: normal but with fallback=True and warning
    """
    t0 = time.time()

    try:
        cached = get_or_fetch_menu(wolt_url, groq_client)
    except ValueError as e:
        return {'venue_name': None, 'recommendations': [],
                'total_time_s': 0, 'fallback': False, 'error': str(e)}

    menu_df, menu_embs, dessert_mode = build_menu_df(
        cached, user_preference=user_preference
    )

    lang  = detect_language(user_preference)
    q_vec = encode_query(embedding_model, user_preference, IS_ARCTIC)

    # Negative filters
    mask = pd.Series([True] * len(menu_df), index=menu_df.index)
    if dietary_filter:
        for tag in dietary_filter:
            mask &= menu_df['dietary_tags'].str.contains(tag, na=False)
    if spice_filter:
        mask &= menu_df['spice_level'].isin(spice_filter)
    if exclude_ingredients:
        for ing in exclude_ingredients:
            mask &= ~menu_df['ingredients'].str.lower().str.contains(
                ing.lower().strip(), na=False)

    # Positive meat filter
    mask = apply_filters(menu_df, mask, user_preference)

    filtered_idx  = menu_df[mask].index.tolist()
    filtered_embs = menu_embs[filtered_idx]

    # No-match pipeline: dietary filter returned nothing
    if len(filtered_idx) == 0 and dietary_filter:
        suggestions  = find_customizable_suggestions(
            menu_df, menu_embs, q_vec, dietary_filter, dessert_mode
        )
        filter_desc  = ', '.join(dietary_filter)
        customizable = [s for s in suggestions if s['is_customizable']]
        custom_names = ', '.join(f'"{s["dish_name"]}"' for s in customizable)
        msg          = (
            f'No {filter_desc} dishes found on this menu. '
            f'This restaurant may not have {filter_desc} options. '
            + (f'These dishes may offer a protein swap: {custom_names}. '
               f'Ask your server.'
               if customizable else '')
        )
        return {
            'venue_name'     : cached['venue_name'],
            'no_match'       : True,
            'message'        : msg,
            'suggestions'    : suggestions,
            'recommendations': [],
            'total_time_s'   : round(time.time() - t0, 2),
            'fallback'       : False,
            'error'          : None,
        }

    # Normal fallback (non-dietary filters returned nothing)
    fallback = False
    if len(filtered_idx) == 0:
        fallback      = True
        filtered_idx  = menu_df.index.tolist()
        filtered_embs = menu_embs

    scores = filtered_embs @ q_vec
    if not dessert_mode:
        dessert_flags = menu_df.loc[filtered_idx, 'is_dessert'].values
        side_flags    = menu_df.loc[filtered_idx, 'is_side'].values
        scores        = scores - (dessert_flags * DESSERT_PENALTY)
        scores        = scores - (side_flags    * DESSERT_PENALTY)

    top_k_local = np.argsort(scores)[::-1][:k]
    top_k_idx   = [filtered_idx[i] for i in top_k_local]

    top_dishes                     = menu_df.iloc[top_k_idx].copy()
    top_dishes['similarity_score'] = scores[top_k_local]
    top_dishes['rank']             = range(1, len(top_dishes) + 1)

    recommendations = []
    for _, row in top_dishes.iterrows():
        explanation = generate_explanation(
            row, user_preference, groq_client, language=lang
        )
        recommendations.append({
            'rank'            : int(row['rank']),
            'dish_name'       : row['dish_name'],
            'price_ils'       : row['price_ils'],
            'cuisine'         : row['cuisine'],
            'description'     : row['description'],
            'ingredients'     : row['ingredients'],
            'dietary_tags'    : row['dietary_tags'],
            'spice_level'     : row['spice_level'],
            'flavor_profile'  : row['flavor_profile'],
            'matched_dish'    : row['matched_dish'],
            'matched_score'   : row['matched_score'],
            'confidence'      : row['confidence'],
            'similarity_score': float(row['similarity_score']),
            'explanation'     : explanation,
        })

    return {
        'venue_name'     : cached['venue_name'],
        'recommendations': recommendations,
        'total_time_s'   : round(time.time() - t0, 2),
        'fallback'       : fallback,
        'no_match'       : False,
        'error'          : None
    }


# ──────────────────────────────────────────────────────────────────────────────
# Multi-diner joint recommendation pipeline
# ──────────────────────────────────────────────────────────────────────────────
def check_dietary_conflict(dietary_filters=None, preferences=None):
    veg_tags      = {'vegan', 'vegetarian'}
    meat_keywords = {'meat', 'beef', 'chicken', 'lamb', 'pork',
                     'burger', 'bbq', 'steak', 'bacon', 'ribs',
                     'fish', 'seafood', 'salmon', 'tuna', 'shrimp',
                     'sushi', 'sashimi'}

    has_veg_filter = has_meat_filter = False
    if dietary_filters:
        has_veg_filter = any(
            tag in veg_tags for f in dietary_filters if f for tag in f
        )
        has_meat_filter = any(
            tag in meat_keywords for f in dietary_filters if f for tag in f
        )

    has_veg_text = has_meat_text = False
    if preferences:
        all_text      = ' '.join(preferences).lower()
        has_veg_text  = any(w in all_text for w in {'vegetarian', 'vegan'})
        has_meat_text = any(w in all_text for w in meat_keywords)

    return (has_veg_filter or has_veg_text) and (has_meat_filter or has_meat_text)


def select_mode(pref_vectors, dietary_filters=None, preferences=None):
    if len(pref_vectors) == 1:
        return 'individual', 1.0, pref_vectors[0]

    pairs   = list(combinations(range(len(pref_vectors)), 2))
    sims    = [
        float(cos_sim(pref_vectors[i].reshape(1,-1),
                      pref_vectors[j].reshape(1,-1))[0][0])
        for i, j in pairs
    ]
    avg_sim = float(np.mean(sims))

    if check_dietary_conflict(dietary_filters, preferences):
        return 'individual', avg_sim, None

    if avg_sim >= 0.75:
        joint_vec = np.mean(pref_vectors, axis=0)
        mode      = 'group'
    elif avg_sim >= 0.50:
        centroid  = np.mean(pref_vectors, axis=0)
        weights   = np.array([
            float(cos_sim(v.reshape(1,-1), centroid.reshape(1,-1))[0][0])
            for v in pref_vectors
        ])
        weights   = weights / weights.sum()
        joint_vec = np.average(pref_vectors, axis=0, weights=weights)
        mode      = 'weighted'
    else:
        joint_vec = None
        mode      = 'individual'

    if joint_vec is not None:
        joint_vec = joint_vec / np.linalg.norm(joint_vec)
    return mode, avg_sim, joint_vec


def run_menuvision_joint(
    wolt_url,
    user_preferences,
    dietary_filters=None,
    spice_filters=None,
    exclude_ingredients=None,
    k=3,
):
    t0 = time.time()

    try:
        cached = get_or_fetch_menu(wolt_url, groq_client)
    except ValueError as e:
        return {'venue_name': None, 'mode': None, 'compatibility': 0,
                'recommendations': [], 'individual_recs': {},
                'total_time_s': 0, 'error': str(e)}

    joint_preference = ' '.join(user_preferences)
    menu_df, menu_embs, dessert_mode = build_menu_df(
        cached, user_preference=joint_preference
    )

    pref_vecs = [
        encode_query(embedding_model, pref, IS_ARCTIC)
        for pref in user_preferences
    ]

    mode, avg_sim, joint_vec = select_mode(
        pref_vecs, dietary_filters, user_preferences
    )
    print(f'  Mode: {mode.upper()} | Compatibility: {avg_sim:.3f}')

    def filter_and_rank(q_vec, d_filter=None, s_filter=None, pref_text=None):
        """Apply hard filters, positive meat filter, dessert/side penalty,
        rank by cosine similarity."""
        mask = pd.Series([True] * len(menu_df), index=menu_df.index)
        if d_filter:
            for tag in d_filter:
                mask &= menu_df['dietary_tags'].str.contains(tag, na=False)
        if s_filter:
            mask &= menu_df['spice_level'].isin(s_filter)
        if exclude_ingredients:
            for ing in exclude_ingredients:
                mask &= ~menu_df['ingredients'].str.lower().str.contains(
                    ing.lower().strip(), na=False)

        # Positive meat filter
        mask = apply_filters(menu_df, mask, pref_text)

        filtered_idx  = menu_df[mask].index.tolist()
        filtered_embs = menu_embs[filtered_idx]

        fallback = False
        if len(filtered_idx) == 0:
            if d_filter:
                return pd.DataFrame(), False, True   # no_match=True
            fallback      = True
            filtered_idx  = menu_df.index.tolist()
            filtered_embs = menu_embs

        scores = filtered_embs @ q_vec

        local_dessert_mode = is_dessert_query(pref_text) if pref_text else dessert_mode
        if not local_dessert_mode:
            dessert_flags = menu_df.loc[filtered_idx, 'is_dessert'].values
            side_flags    = menu_df.loc[filtered_idx, 'is_side'].values
            scores        = scores - (dessert_flags * DESSERT_PENALTY)
            scores        = scores - (side_flags    * DESSERT_PENALTY)

        top_k_local = np.argsort(scores)[::-1][:k]
        top_k_idx   = [filtered_idx[i] for i in top_k_local]
        top         = menu_df.iloc[top_k_idx].copy()
        top['similarity_score'] = scores[top_k_local]
        top['rank']             = range(1, len(top) + 1)
        return top, fallback, False   # no_match=False

    def build_recs(top_dishes, preference):
        lang = detect_language(preference)
        recs = []
        for _, row in top_dishes.iterrows():
            explanation = generate_explanation(
                row, preference, groq_client, language=lang
            )
            recs.append({
                'rank'            : int(row['rank']),
                'dish_name'       : row['dish_name'],
                'price_ils'       : row['price_ils'],
                'cuisine'         : row['cuisine'],
                'description'     : row['description'],
                'ingredients'     : row['ingredients'],
                'dietary_tags'    : row['dietary_tags'],
                'spice_level'     : row['spice_level'],
                'flavor_profile'  : row['flavor_profile'],
                'matched_dish'    : row['matched_dish'],
                'matched_score'   : row['matched_score'],
                'confidence'      : row['confidence'],
                'similarity_score': float(row['similarity_score']),
                'explanation'     : explanation,
            })
        return recs

    if mode in ['group', 'weighted']:
        merged_dietary = None
        if dietary_filters:
            all_tags = [set(f) for f in dietary_filters if f]
            if all_tags:
                inter          = set.intersection(*all_tags)
                merged_dietary = list(inter) if inter else None

        merged_spice = None
        if spice_filters:
            all_spice    = [set(s) for s in spice_filters if s]
            if all_spice:
                merged_spice = list(set.union(*all_spice))

        top_dishes, fallback, no_match = filter_and_rank(
            joint_vec, merged_dietary, merged_spice, pref_text=joint_preference
        )

        if no_match:
            suggestions  = find_customizable_suggestions(
                menu_df, menu_embs, joint_vec, merged_dietary, dessert_mode
            )
            filter_desc  = ', '.join(merged_dietary) if merged_dietary else 'your'
            customizable = [s for s in suggestions if s['is_customizable']]
            custom_names = ', '.join(f'"{s["dish_name"]}"' for s in customizable)
            msg          = (
                f'No {filter_desc} dishes found that suit all diners. '
                + (f'These dishes may offer a protein swap: {custom_names}. '
                   f'Ask your server.'
                   if customizable else '')
            )
            return {
                'venue_name'     : cached['venue_name'],
                'mode'           : mode,
                'compatibility'  : round(avg_sim, 3),
                'recommendations': [],
                'individual_recs': {},
                'no_match'       : True,
                'message'        : msg,
                'suggestions'    : suggestions,
                'fallback'       : False,
                'total_time_s'   : round(time.time() - t0, 2),
                'error'          : None
            }

        recommendations = build_recs(top_dishes, joint_preference)
        return {
            'venue_name'     : cached['venue_name'],
            'mode'           : mode,
            'compatibility'  : round(avg_sim, 3),
            'recommendations': recommendations,
            'individual_recs': {},
            'no_match'       : False,
            'fallback'       : fallback,
            'total_time_s'   : round(time.time() - t0, 2),
            'error'          : None
        }

    else:  # individual mode
        individual_recs = {}
        for i, (pref, vec) in enumerate(zip(user_preferences, pref_vecs)):
            d_filter = dietary_filters[i] if dietary_filters else None
            s_filter = spice_filters[i]   if spice_filters   else None
            top_dishes, fallback, no_match = filter_and_rank(
                vec, d_filter, s_filter, pref_text=pref
            )

            if no_match:
                suggestions  = find_customizable_suggestions(
                    menu_df, menu_embs, vec, d_filter, dessert_mode
                )
                filter_desc  = ', '.join(d_filter) if d_filter else 'your'
                customizable = [s for s in suggestions if s['is_customizable']]
                custom_names = ', '.join(f'"{s["dish_name"]}"' for s in customizable)
                msg          = (
                    f'No {filter_desc} dishes found on this menu. '
                    + (f'These dishes may offer a protein swap: {custom_names}. '
                       f'Ask your server.'
                       if customizable else '')
                )
                individual_recs[f'diner_{i+1}'] = {
                    'preference' : pref,
                    'no_match'   : True,
                    'message'    : msg,
                    'suggestions': suggestions,
                    'fallback'   : False,
                    'recs'       : []
                }
            else:
                individual_recs[f'diner_{i+1}'] = {
                    'preference' : pref,
                    'no_match'   : False,
                    'message'    : '',
                    'suggestions': [],
                    'fallback'   : fallback,
                    'recs'       : build_recs(top_dishes, pref)
                }

        return {
            'venue_name'     : cached['venue_name'],
            'mode'           : 'individual',
            'compatibility'  : round(avg_sim, 3),
            'recommendations': [],
            'individual_recs': individual_recs,
            'no_match'       : False,
            'fallback'       : False,
            'total_time_s'   : round(time.time() - t0, 2),
            'error'          : None
        }


# ──────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────────────────────────────────────
import gradio as gr

DIETARY_OPTIONS = ['None', 'vegan', 'vegetarian', 'gluten-free', 'kosher', 'halal']
SPICE_OPTIONS   = ['Any', 'mild', 'medium', 'hot', 'very hot']

QUICK_STARTERS = [
    {
        'label'   : '🐟 Fresh fish at Nammos',
        'url'     : 'https://wolt.com/en/isr/herzliya/restaurant/nammos',
        'n_diners': 1,
        'names'   : ['', '', '', ''],
        'prefs'   : ['something fresh and light with fish', '', '', ''],
        'dietary' : ['None', 'None', 'None', 'None'],
        'spice'   : ['mild', 'Any', 'Any', 'Any'],
    },
    {
        'label'   : '🌿 Vegan vs fish at Nammos',
        'url'     : 'https://wolt.com/en/isr/herzliya/restaurant/nammos',
        'n_diners': 2,
        'names'   : ['', '', '', ''],
        'prefs'   : ['I want something vegan',
                     'something fresh with fish and bold flavors', '', ''],
        'dietary' : ['vegan', 'None', 'None', 'None'],
        'spice'   : ['Any', 'Any', 'Any', 'Any'],
    },
    {
        'label'   : '🍗 קריספי וחריף ב-Silly Kid',
        'url'     : 'https://wolt.com/en/isr/tel-aviv/restaurant/silly-kid',
        'n_diners': 2,
        'names'   : ['', '', '', ''],
        'prefs'   : ['משהו קריספי וחריף',
                     'something with chicken, not too spicy', '', ''],
        'dietary' : ['None', 'None', 'None', 'None'],
        'spice'   : ['hot', 'mild', 'Any', 'Any'],
    },
]

MAX_DINERS = 4


CARD_FONT = ("font-family:'Inter',system-ui,-apple-system,'Segoe UI',"
             "Roboto,Helvetica,Arial,sans-serif;")


def format_rec_card(rec, rank):
    dietary = rec['dietary_tags'].replace('|', ' · ')
    return f"""
    <div style="border:1px solid #e0e0e0;border-radius:12px;
                padding:16px;margin-bottom:12px;background:#fafafa;
                color:#1a1a1a;{CARD_FONT}">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3 style="margin:0;font-size:17px;color:#1a1a1a;">#{rank} {rec['dish_name']}</h3>
        <span style="font-size:16px;font-weight:600;color:#2d8a4e;">₪{rec['price_ils']:.0f}</span>
      </div>
      <div style="margin:6px 0;font-size:13px;color:#555;">
        🌶 {rec['spice_level'].capitalize()} &nbsp;·&nbsp; Inferred dietary labels: {dietary}
      </div>
      <p style="margin:8px 0 0;font-size:14px;line-height:1.6;color:#333;">{rec['explanation']}</p>
    </div>
    """


def format_no_match_banner(message):
    return (
        f'<div style="background:#fff3cd;border-left:4px solid #ffc107;'
        f'padding:12px;margin-bottom:12px;border-radius:4px;font-size:14px;'
        f'color:#663c00;{CARD_FONT}">'
        f'⚠️ {message}</div>'
    )


def format_results(result, display_names=None):
    if result.get('error'):
        return (
            '<div style="background:#fff3cd;border-left:4px solid #ffc107;'
            f'padding:14px;border-radius:6px;color:#663c00;{CARD_FONT}'
            'font-size:14px;line-height:1.6;">'
            f'⚠️ {result["error"]}<br><br>'
            'You can try one of the Quick Starters above (Taizu, Silly Kid, '
            'Nammos), or paste a different Wolt restaurant URL.'
            '</div>'
        )

    header = (
        f'<h2 style="margin-bottom:4px;">{result["venue_name"]}</h2>'
        f'<p style="color:#888;font-size:13px;margin-top:0;">'
        f'Found in {result["total_time_s"]}s</p>'
    )

    fallback_banner = ''
    if result.get('fallback'):
        fallback_banner = (
            '<div style="background:#fff3cd;border-left:4px solid #ffc107;'
            'padding:10px;margin-bottom:12px;border-radius:4px;color:#663c00;">'
            '⚠️ No dishes matched your filters exactly — '
            'showing closest available options.</div>'
        )

    mode_badge = ''
    if result.get('mode') and result['mode'] != 'single':
        compat = result.get('compatibility', 0)
        colors = {'group': '#2d8a4e', 'weighted': '#e6a817', 'individual': '#c0392b'}
        color  = colors.get(result['mode'], '#666')
        mode_badge = (
            f'<div style="background:{color};color:white;display:inline-block;'
            f'padding:4px 12px;border-radius:20px;font-size:13px;margin-bottom:12px;">'
            f'{result["mode"].upper()} MODE &nbsp;·&nbsp; '
            f'Compatibility: {compat:.0%}</div>'
        )

    # Top-level no-match (group/weighted mode)
    if result.get('no_match') and not result.get('individual_recs'):
        return header + mode_badge + format_no_match_banner(result['message'])

    # Normal single/group/weighted recommendations
    if result.get('recommendations'):
        cards = ''.join(
            format_rec_card(rec, rec['rank'])
            for rec in result['recommendations']
        )
        return header + fallback_banner + mode_badge + cards

    # Individual mode
    if result.get('individual_recs'):
        html = header + fallback_banner + mode_badge
        for idx, (diner_key, data) in enumerate(result['individual_recs'].items()):
            diner_label = (
                display_names[idx]
                if display_names and idx < len(display_names)
                and display_names[idx].strip()
                else f'Diner {idx + 1}'
            )
            html += (
                f'<h3 style="margin-top:16px;margin-bottom:8px;">'
                f'{diner_label} — "{data["preference"]}"</h3>'
            )
            if data.get('no_match'):
                html += format_no_match_banner(data['message'])
            else:
                if data.get('fallback'):
                    html += (
                        '<div style="background:#fff3cd;border-left:4px solid #ffc107;'
                        'padding:8px;margin-bottom:8px;border-radius:4px;font-size:13px;'
                        'color:#663c00;">'
                        '⚠️ No exact match — showing closest available.</div>'
                    )
                html += ''.join(
                    format_rec_card(rec, rec['rank'])
                    for rec in data['recs']
                )
        return html

    return '<p>No recommendations found.</p>'


def run_app(wolt_url, n_diners,
            name1, pref1, dietary1, spice1,
            name2, pref2, dietary2, spice2,
            name3, pref3, dietary3, spice3,
            name4, pref4, dietary4, spice4):
    if not wolt_url:
        return '<p style="color:red;">Please enter a Wolt restaurant URL.</p>'
    if not pref1:
        return '<p style="color:red;">Please enter at least one preference.</p>'

    n         = int(n_diners)
    all_names = [name1, name2, name3, name4][:n]
    all_pref  = [pref1, pref2, pref3, pref4][:n]
    all_diet  = [dietary1, dietary2, dietary3, dietary4][:n]
    all_spice = [spice1, spice2, spice3, spice4][:n]

    display_names = [
        nm.strip() if nm.strip() else f'Diner {i+1}'
        for i, nm in enumerate(all_names)
    ]

    dietary_filters = [[d] if d != 'None' else None for d in all_diet]
    spice_filters   = [[s] if s != 'Any'  else None for s in all_spice]

    if n == 1:
        result = run_menuvision(
            wolt_url        = wolt_url,
            user_preference = all_pref[0],
            dietary_filter  = dietary_filters[0],
            spice_filter    = spice_filters[0],
            k=3
        )
        result['mode'] = 'single'
    else:
        result = run_menuvision_joint(
            wolt_url         = wolt_url,
            user_preferences = all_pref,
            dietary_filters  = dietary_filters,
            spice_filters    = spice_filters,
            k=3
        )

    return format_results(result, display_names=display_names)


def load_starter(idx):
    s = QUICK_STARTERS[idx]
    return (
        s['url'], s['n_diners'],
        s['names'][0], s['prefs'][0], s['dietary'][0], s['spice'][0],
        s['names'][1], s['prefs'][1], s['dietary'][1], s['spice'][1],
        s['names'][2], s['prefs'][2], s['dietary'][2], s['spice'][2],
        s['names'][3], s['prefs'][3], s['dietary'][3], s['spice'][3],
    )


# ── Build UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(title='MenuVision', theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🍽 MenuVision
    **AI-powered dish recommendations from any Wolt restaurant.**
    Paste a Wolt URL, enter your preferences, and get personalized recommendations
    powered by semantic search and Groq — supports multiple diners automatically.
    """)

    gr.Markdown("**Academic prototype — not verified menu information.** Dish descriptions, ingredients and dietary labels are inferred and may be incorrect. Do not rely on this tool for allergies, food safety, dietary restrictions or religious compliance. Confirm directly with the restaurant.")

    gr.Markdown('### ⚡ Quick Starters')
    with gr.Row():
        qs_btns = [gr.Button(qs['label'], variant='secondary', size='sm')
                   for qs in QUICK_STARTERS]

    gr.Markdown('### 🔗 Restaurant')
    wolt_url_input = gr.Textbox(
        label='Wolt restaurant URL',
        placeholder='https://wolt.com/en/isr/herzliya/restaurant/nammos',
        lines=1
    )

    gr.Markdown('### 👥 Number of diners')
    n_diners_input = gr.Slider(
        minimum=1, maximum=MAX_DINERS, value=1, step=1,
        label='How many diners?'
    )

    gr.Markdown('### 🎯 Preferences')
    name_inputs    = []
    pref_inputs    = []
    dietary_inputs = []
    spice_inputs   = []
    diner_rows     = []

    for i in range(MAX_DINERS):
        with gr.Group(visible=(i == 0)) as diner_row:
            gr.Markdown(f'**Diner {i+1}**')
            with gr.Row():
                name = gr.Textbox(
                    label='Name (optional)',
                    placeholder=f'e.g. Diner {i+1}',
                    lines=1, scale=1
                )
                pref = gr.Textbox(
                    label='What are you in the mood for? (English or Hebrew)',
                    placeholder='e.g. something vegan and spicy / משהו קריספי וחריף',
                    lines=1, scale=3
                )
                diet = gr.Dropdown(
                    label='Dietary', choices=DIETARY_OPTIONS,
                    value='None', scale=1
                )
                spice = gr.Dropdown(
                    label='Spice level', choices=SPICE_OPTIONS,
                    value='Any', scale=1
                )
            name_inputs.append(name)
            pref_inputs.append(pref)
            dietary_inputs.append(diet)
            spice_inputs.append(spice)
            diner_rows.append(diner_row)

    def update_diner_rows(n):
        return [gr.update(visible=(i < int(n))) for i in range(MAX_DINERS)]

    n_diners_input.change(
        fn=update_diner_rows,
        inputs=n_diners_input,
        outputs=diner_rows
    )

    recommend_btn = gr.Button('🔍 Find my dishes', variant='primary', size='lg')

    gr.Markdown('### 🏆 Recommendations')
    output_html = gr.HTML()

    recommend_btn.click(
        fn=run_app,
        inputs=[wolt_url_input, n_diners_input] +
               [x for quad in zip(name_inputs, pref_inputs, dietary_inputs, spice_inputs)
                for x in quad],
        outputs=output_html
    )

    all_inputs = [wolt_url_input, n_diners_input] + [
        x for quad in zip(name_inputs, pref_inputs, dietary_inputs, spice_inputs)
        for x in quad
    ]
    for i, btn in enumerate(qs_btns):
        btn.click(
            fn=lambda idx=i: load_starter(idx),
            outputs=all_inputs
        )

    gr.Markdown("""
    ---
    *MenuVision · Reichman University Data Science Course · June 2026*
    *Powered by paraphrase-multilingual-mpnet-base-v2 + Groq llama-3.1-8b-instant*
    """)

demo.queue().launch()
