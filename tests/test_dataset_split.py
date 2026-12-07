from pathlib import Path

from src.prepare_dataset import split_dataset


def test_split_dataset_is_reproducible_without_losing_pairs():
    pairs = [
        (Path(f"images/{index}.jpg"), Path(f"labels/{index}.txt"))
        for index in range(10)
    ]
    original_pairs = pairs.copy()

    train, val, test = split_dataset(pairs, seed=42)

    assert (len(train), len(val), len(test)) == (8, 1, 1)
    assert set(train + val + test) == set(original_pairs)
    assert pairs == original_pairs
    assert split_dataset(pairs, seed=42) == (train, val, test)