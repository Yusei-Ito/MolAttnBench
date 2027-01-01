import numpy
import torch


def validate_standardize(value):
    if not isinstance(value, bool):
        raise ValueError("standardize must be a boolean (true or false).")
    return value


def target_statistics(train_labels, num_targets, standardize):
    """Fit one shift and scale per target. Skip the training scan when disabled."""
    if not standardize:
        return torch.zeros(num_targets), torch.ones(num_targets)

    labels = torch.stack(list(train_labels)).reshape(-1, num_targets)
    mean = labels.mean(dim=0)
    std = labels.std(dim=0) if len(labels) > 1 else torch.ones_like(mean)
    # Constant targets are centered without dividing by zero.
    std = torch.where(std == 0, torch.ones_like(std), std)
    return mean, std


def get_id_train_val_test(
    total_size=1000,
    split_seed=123,
    train_ratio=None,
    val_ratio=0.1,
    test_ratio=0.1,
    n_train=None,
    n_test=None,
    n_val=None,
    keep_data_order=False,
):
    """Get train, val, test IDs."""
    if (
        train_ratio is None
        and val_ratio is not None
        and test_ratio is not None
    ):
        if train_ratio is None:
            assert val_ratio + test_ratio < 1
            train_ratio = 1 - val_ratio - test_ratio
            print("Using rest of the dataset except the test and val sets.")
        else:
            assert train_ratio + val_ratio + test_ratio <= 1
    # indices = list(range(total_size))
    if n_train is None:
        n_train = int(train_ratio * total_size)
    if n_test is None:
        n_test = int(test_ratio * total_size)
    if n_val is None:
        n_val = int(val_ratio * total_size)
    ids = list(numpy.arange(total_size))
    if not keep_data_order:
        ids = list(
            numpy.random.default_rng(split_seed).permutation(total_size)
        )
    if n_train + n_val + n_test > total_size:
        raise ValueError(
            "Check total number of samples.",
            n_train + n_val + n_test,
            ">",
            total_size,
        )

    id_train = ids[:n_train]
    id_val = ids[-(n_val + n_test) : -n_test]  # noqa:E203
    id_test = ids[-n_test:]
    return id_train, id_val, id_test
