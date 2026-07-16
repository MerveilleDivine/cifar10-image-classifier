from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import (
    BATCH_SIZE,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
    VALIDATION_SIZE,
)
from .dip import transform_pil
from .reproducibility import seed_worker
from .splits import split_indices


def build_train_transform():
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.5),
        ]
    )


def build_test_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_dip_test_transform():
    return transforms.Compose(
        [
            transforms.Lambda(transform_pil),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_cifar10_datasets(
    data_dir=DATA_DIR,
    download=True,
    validation_size=VALIDATION_SIZE,
    seed=RANDOM_SEED,
):
    """Build disjoint train, validation, raw-test, and DIP-test datasets.

    The validation subset uses evaluation transforms instead of random training
    augmentation. CIFAR-10's official test set is reserved for final reporting.
    """
    augmented_training_data = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=download,
        transform=build_train_transform(),
    )
    validation_data = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=False,
        transform=build_test_transform(),
    )
    test_data = datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=download,
        transform=build_test_transform(),
    )
    dip_test_data = datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=False,
        transform=build_dip_test_transform(),
    )

    training_indices, validation_indices = split_indices(
        len(augmented_training_data),
        validation_size=validation_size,
        seed=seed,
    )
    training_subset = Subset(augmented_training_data, training_indices)
    validation_subset = Subset(validation_data, validation_indices)
    return training_subset, validation_subset, test_data, dip_test_data


def get_cifar10_loaders(
    batch_size=BATCH_SIZE,
    num_workers=4,
    data_dir=DATA_DIR,
    download=True,
    validation_size=VALIDATION_SIZE,
    seed=RANDOM_SEED,
):
    if batch_size < 1:
        raise ValueError("Batch size must be greater than 0.")
    if num_workers < 0:
        raise ValueError("Number of workers cannot be negative.")

    datasets_by_split = get_cifar10_datasets(
        data_dir=data_dir,
        download=download,
        validation_size=validation_size,
        seed=seed,
    )
    training_data, validation_data, test_data, dip_test_data = datasets_by_split
    generator = torch.Generator().manual_seed(seed)
    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
    }

    train_loader = DataLoader(
        training_data,
        shuffle=True,
        generator=generator,
        **common_options,
    )
    validation_loader = DataLoader(validation_data, shuffle=False, **common_options)
    test_loader = DataLoader(test_data, shuffle=False, **common_options)
    dip_loader = DataLoader(dip_test_data, shuffle=False, **common_options)
    return train_loader, validation_loader, test_loader, dip_loader
