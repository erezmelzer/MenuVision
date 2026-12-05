"""Group recommendation mode selection."""

from itertools import combinations
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as cos_sim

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
