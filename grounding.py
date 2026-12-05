"""Conservative source-grounded menu helpers."""
import re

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
    if re.search(r'\bvegan\b|\bveget[ae]rian\b|טבעוני|צמחוני', name, re.I) and target:
        return None
    if re.search(r'\bno rice\b|ללא אורז', name, re.I) and re.search(r'\brice\b', text, re.I):
        return None
    return candidate

def dietary_hints(name):
    if protein_groups(name):
        return ''
    if re.search(r'\bvegan\b|טבעוני', name, re.I):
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
