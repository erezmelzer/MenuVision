import pytest
from data_alignment import embedding_row_positions

def test_already_aligned():
    assert embedding_row_positions([1, 2, 3], [1, 2, 3]) == [0, 1, 2]

def test_shuffled_reference():
    assert embedding_row_positions([3, 1, 2], [1, 2, 3]) == [1, 2, 0]

@pytest.mark.parametrize("dataset,embeddings", [
    ([1, 1], [1, 2]), ([1, 2], [1, 1]), ([1, 2], [1, 3]),
    ([1, 2], [1]), ([], []), ([1, None], [1, 2]), ([1, 2], [1, float("nan")])
])
def test_invalid_ids(dataset, embeddings):
    with pytest.raises(ValueError):
        embedding_row_positions(dataset, embeddings)
