import os

import torch
torch.set_num_threads(os.cpu_count())
torch.set_num_interop_threads(1)
import torch.nn as nn
import torch.optim as optim

from dataset import (
    get_dataloaders,
    get_class_weights
)

from models import get_model

from trainer import train_model

from utils import (
    set_seed,
    create_directories,
    save_json
)

from plot_history import plot_history

from config import (
    SEED,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    PATIENCE,
    MODEL_DIR,
    RESULT_DIR
)


def train_experiment(

    model_name,
    num_classes,
    train_loader,
    val_loader,
    class_weights

):

    print(

        f"\nStarting training: "

        f"{model_name.upper()}"

    )


    model = get_model(

        model_name,
        num_classes

    )


    model = model.to(

        DEVICE

    )


    criterion = nn.CrossEntropyLoss(

        weight=class_weights

    )


    optimizer = optim.AdamW(

        filter(

            lambda parameter:

            parameter.requires_grad,

            model.parameters()

        ),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )


    scheduler = (

        optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=2

        )

    )


    checkpoint_path = os.path.join(

        MODEL_DIR,

        f"{model_name}_best.pth"

    )


    history = train_model(

        model=model,

        train_loader=train_loader,

        val_loader=val_loader,

        criterion=criterion,

        optimizer=optimizer,

        scheduler=scheduler,

        device=DEVICE,

        epochs=EPOCHS,

        patience=PATIENCE,

        model_name=model_name,

        checkpoint_path=checkpoint_path

    )


    plot_history(

        history,

        model_name

    )


    history_path = os.path.join(

        RESULT_DIR,

        f"{model_name}_history.json"

    )


    save_json(

        history,

        history_path

    )


    print(

        f"\nFinished: "

        f"{model_name.upper()}"

    )



def main():

    set_seed(

        SEED

    )


    create_directories()


    print(

        "Device:",

        DEVICE

    )


    (

        train_loader,
        val_loader,
        test_loader,
        classes,
        train_dataset

    ) = get_dataloaders()


    print(

        "\nClasses:",

        classes

    )


    print(

        "Number of classes:",

        len(classes)

    )


    weights = get_class_weights(

        train_dataset

    )


    print(

        "Class weights:",

        weights

    )


    class_weights = torch.tensor(

        weights,

        dtype=torch.float32

    ).to(

        DEVICE

    )


    # Train ResNet50

    train_experiment(

        model_name="resnet50",

        num_classes=len(classes),

        train_loader=train_loader,

        val_loader=val_loader,

        class_weights=class_weights

    )


    # Train ViT

    train_experiment(

        model_name="vit",

        num_classes=len(classes),

        train_loader=train_loader,

        val_loader=val_loader,

        class_weights=class_weights

    )


    print(

        "\nAll experiments completed!"

    )


if __name__ == "__main__":

    main()