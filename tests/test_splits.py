import pytest

from src.splits import split_indices


def test_split_is_reproducible_and_disjoint():
    first_train, first_validation = split_indices(100, validation_size=20, seed=42)
    second_train, second_validation = split_indices(100, validation_size=20, seed=42)

    assert first_train == second_train
    assert first_validation == second_validation
    assert len(first_train) == 80
    assert len(first_validation) == 20
    assert set(first_train).isdisjoint(first_validation)
    assert set(first_train) | set(first_validation) == set(range(100))


def test_different_seeds_change_the_split():
    _, first_validation = split_indices(50, validation_size=10, seed=1)
    _, second_validation = split_indices(50, validation_size=10, seed=2)

    assert first_validation != second_validation


@pytest.mark.parametrize(
    ("dataset_size", "validation_size"),
    [(1, 0), (10, 0), (10, 10), (10, 11)],
)
def test_invalid_split_sizes_are_rejected(dataset_size, validation_size):
    with pytest.raises(ValueError):
        split_indices(dataset_size, validation_size=validation_size, seed=42)
