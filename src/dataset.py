import numpy as np

from torchvision import datasets, transforms

from torch.utils.data import DataLoader

from config import (
    DATA_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    NUM_WORKERS
)


# Training augmentation

train_transform = transforms.Compose([

    transforms.Resize(
        (IMG_SIZE, IMG_SIZE)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )

])


# Validation / Test transform

eval_transform = transforms.Compose([

    transforms.Resize(
        (IMG_SIZE, IMG_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )

])


def get_datasets():

    train_dataset = datasets.ImageFolder(

        f"{DATA_DIR}/train",

        transform=train_transform
    )


    val_dataset = datasets.ImageFolder(

        f"{DATA_DIR}/val",

        transform=eval_transform
    )


    test_dataset = datasets.ImageFolder(

        f"{DATA_DIR}/test",

        transform=eval_transform
    )


    return (

        train_dataset,
        val_dataset,
        test_dataset

    )


def get_dataloaders():

    train_dataset, val_dataset, test_dataset = (

        get_datasets()

    )


    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        pin_memory=False
    )


    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=False
    )


    test_loader = DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=False
    )


    return (

        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes,
        train_dataset

    )


def get_class_weights(dataset):

    targets = np.array(

        dataset.targets

    )


    class_counts = np.bincount(

        targets

    )


    total_samples = len(

        targets

    )


    num_classes = len(

        class_counts

    )


    weights = (

        total_samples /

        (
            num_classes *

            class_counts
        )

    )


    return weights