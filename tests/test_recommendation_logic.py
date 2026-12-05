import numpy as np
import pytest
from recommendation_logic import check_dietary_conflict, select_mode

def test_dietary_conflict():
    assert check_dietary_conflict(preferences=["vegan", "chicken"])
    assert not check_dietary_conflict(preferences=["vegan", "salad"])

def test_single_diner():
    vector = np.array([1., 0.])
    mode, score, joint = select_mode([vector])
    assert mode == "individual" and score == 1.0
    np.testing.assert_array_equal(joint, vector)

@pytest.mark.parametrize("similarity,expected", [(0.8, "group"), (0.6, "weighted"), (0.4, "individual")])
def test_group_modes(similarity, expected):
    vectors = [np.array([1., 0.]), np.array([similarity, np.sqrt(1 - similarity**2)])]
    mode, score, joint = select_mode(vectors)
    assert mode == expected
    assert score == pytest.approx(similarity)
    if expected == "individual":
        assert joint is None
    else:
        assert np.linalg.norm(joint) == pytest.approx(1.)

def test_conflict_overrides_similarity():
    mode, score, joint = select_mode([np.array([1., 0.])] * 2, preferences=["vegan", "chicken"])
    assert mode == "individual" and score == pytest.approx(1.) and joint is None
