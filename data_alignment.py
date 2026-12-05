"""Validate reference dish identities and align rows to saved embedding order."""
import math

def embedding_row_positions(dataset_ids, embedding_ids):
    """Return dataset positions in embedding order; reject ambiguous or missing IDs."""
    def validate(ids, label):
        if any(x is None or (isinstance(x, float) and math.isnan(x)) for x in ids):
            raise ValueError(f"{label} contains missing dish_id values")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{label} contains duplicate dish_id values")

    validate(dataset_ids, "Dataset")
    validate(embedding_ids, "Embeddings")
    if not dataset_ids or set(dataset_ids) != set(embedding_ids):
        raise ValueError("Dataset and embeddings must contain the same nonempty dish_id set")
    positions = {dish_id: i for i, dish_id in enumerate(dataset_ids)}
    return [positions[dish_id] for dish_id in embedding_ids]
