"""Conservative source-grounded menu helpers."""
import re
import json
import unicodedata

def parse_numbered(lines, count):
    values = {}
    for line in lines:
        if not line.strip():
            continue
        m = re.fullmatch(r'\s*(\d+)\s*[.):]\s*(.+?)\s*', line)
        if not m or int(m[1]) in values:
            raise ValueError("Invalid numbered response")
        values[int(m[1])] = m[2]
    if set(values) != set(range(1, count+1)):
        raise ValueError("Missing or unexpected response indices")
    return [values[i] for i in range(1, count+1)]

def course_category(dish, category, is_dessert):
    name = dish['name']
    if is_dessert(name) or re.search(r'cr[eèé]me br[uû]l[eé]e|קרם ברולה|cheesecake|ice cream', name, re.I):
        return 'dessert'
    if category == 'beverage' and re.search(r'\bsoup\b|מרק', name, re.I):
        return 'side'
    return category

def course_allowed(is_dessert, dessert_requested):
    return bool(is_dessert) == bool(dessert_requested)

def protein_groups(text):
    patterns = {
        'fish': r'\b(?:fish|grouper|yellowtail|salmon|tuna|cod|sea bass|sea bream|sashimi|ceviche)\b|דג|סלמון|טונה|סיבאס|סי בס|דניס',
        'chicken': r'\b(?:chicken|poultry)\b|עוף',
        'beef': r'\b(?:beef|steak|veal)\b|בקר',
        'pork': r'\b(?:pork|bacon|ham)\b',
        'lamb': r'\b(?:lamb|mutton)\b',
        'shellfish': r'\b(?:shrimp|prawn|crab|lobster|scallop|calamari|squid|octopus)s?\b|שרימפס',
    }
    return {k for k,p in patterns.items() if re.search(p, text, re.I)}

def select_candidate(name, candidates, decision):
    if not re.fullmatch(r'[1-5]', str(decision).strip()):
        return None
    idx = int(decision)-1
    if idx >= len(candidates):
        return None
    candidate = candidates[idx]
    if candidate['score'] < 0.5:
        return None
    text = candidate['name'] + ' ' + candidate['description']
    source, target = protein_groups(name), protein_groups(text)
    if source and not source.issubset(target):
        return None
    if target - source and source:
        return None
    if re.search(r'\bvegan\b|\bveget(?:a|e)rian\b|טבעוני|צמחוני', name, re.I) and target:
        return None
    if re.search(r'\bno rice\b|ללא אורז', name, re.I) and re.search(r'\brice\b', text, re.I):
        return None
    return candidate

def dietary_hints(name):
    if protein_groups(name):
        return ''
    if re.search(r'\bvegan\b|טבעוני', name, re.I) and not re.search(r'\b(?:cheese|butter|milk|cream|egg|honey|burrata)\b|גבינה|חמאה|ביצה|דבש', name, re.I):
        return 'vegan|vegetarian'
    if re.search(r'\bveget[ae]rian\b|צמחוני', name, re.I):
        return 'vegetarian'
    return ''

def explanation_text(name, reference, dessert, preference):
    # No unverified recipe, dietary, or safety claim.
    course = 'dessert' if dessert else 'savory dish'
    if reference:
        return f"Menu item: {name}. Estimated {course}; a related culinary reference is {reference}. The actual ingredients and preparation are unverified."
    return f"Menu item: {name}. Estimated {course} based on the menu name; no sufficiently compatible reference was found. Exact ingredients and preparation are unknown."

def parse_choices(raw, count):
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {'choices'}:
        raise ValueError('Invalid choice object')
    values = data['choices']
    if not isinstance(values, list) or len(values) != count or any(type(v) is not int or not 0 <= v <= 5 for v in values):
        raise ValueError('Invalid choices')
    return [str(v) for v in values]

def normalized_name(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text.lower()) if c.isalnum())

def exact_reference(name, candidates):
    for i, c in enumerate(candidates):
        if normalized_name(name) == normalized_name(c['name']):
            if select_candidate(name, candidates, str(i+1)):
                return str(i+1)
    return None

def spice_hint(name, reference_level='unknown'):
    count = name.count('🌶')
    if count:
        return ['mild','medium','hot','very hot'][min(count,4)-1]
    if re.search(r'\b(?:spicy|hot|chili)\b|חריף|צ׳ילי', name, re.I):
        return 'hot'
    return reference_level if reference_level in ('mild','medium','hot','very hot') else 'unknown'

def conflicting_spice(filters):
    sets = [set(x) for x in (filters or []) if x]
    return bool(sets and not set.intersection(*sets))

def requested_proteins(text):
    text = re.sub(r'\b(?:no|without|not)\s+\w+\b', '', text or '', flags=re.I)
    return protein_groups(text)

def protein_allowed(name, preference):
    requested = requested_proteins(preference)
    if requested:
        return bool(protein_groups(name) & requested)
    if re.search(r'\bmeat\b|בשר', preference or '', re.I):
        return bool(protein_groups(name) & {'beef','chicken','pork','lamb'})
    return True

def possible_plant(name):
    if protein_groups(name) or re.search(r'\b(?:cheese|butter|milk|cream|egg|honey|burrata)\b|גבינה|חמאה|ביצה|דבש', name, re.I):
        return False
    return bool(re.search(r'🌱|\b(?:veggie|veggy|vegetarian|vegeterian|vegetable|vegan|avocado|mushroom|cauliflower|rice|fries|salad|tofu)s?\b|טבעוני|צמחוני|אבוקדו|ירקות|פטריות', name,re.I))

def dietary_match(name, tag):
    hints = dietary_hints(name).split('|')
    if tag in hints:
        return True
    return tag in ('vegan','vegetarian') and possible_plant(name)

def reference_decision(name, candidates):
    exact = exact_reference(name,candidates)
    if exact is not None:
        return exact
    # Do not ask the LLM to rescue weak or explicitly conflicting candidates.
    valid = [i for i in range(len(candidates)) if select_candidate(name,candidates,str(i+1))]
    if not valid:
        return '0'
    return None
