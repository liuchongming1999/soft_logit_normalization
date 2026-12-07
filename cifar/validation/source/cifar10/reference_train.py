"""CIFAR-10 train and validation inputs for the archived CIFAR trainer."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10


MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)
SPLIT_SEED = 12345


class CIFAR10TrainingBatches(CIFAR10):
    # Torchvision normally checks both splits' MD5 hashes at construction.
    # The training process only needs the official training batches.
    test_list = []


def evaluation_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_val_split(targets):
    labels = np.asarray(targets)
    rng = np.random.RandomState(SPLIT_SEED)
    train_parts, val_parts = [], []
    for label in range(10):
        indices = np.flatnonzero(labels == label)
        assert len(indices) == 5000
        rng.shuffle(indices)
        val_parts.append(indices[:500])
        train_parts.append(indices[500:])
    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    assert len(train_idx) == 45000 and len(val_idx) == 5000
    assert np.intersect1d(train_idx, val_idx).size == 0
    return train_idx, val_idx


def loaders(data_root, batch_size, seed, workers):
    training_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    training = CIFAR10TrainingBatches(data_root, train=True, transform=training_transform)
    validation = CIFAR10TrainingBatches(data_root, train=True, transform=evaluation_transform())
    train_idx, val_idx = train_val_split(training.targets)
    generator = torch.Generator().manual_seed(100000 + seed)
    return (
        DataLoader(Subset(training, train_idx), batch_size=batch_size, shuffle=True,
                   generator=generator, num_workers=workers, pin_memory=True,
                   drop_last=True, persistent_workers=workers > 0),
        DataLoader(Subset(validation, val_idx), batch_size=512, shuffle=False,
                   num_workers=2, pin_memory=True),
    )
