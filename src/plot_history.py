import os

import matplotlib.pyplot as plt

from config import PLOT_DIR


def plot_history(

    history,
    model_name

):

    epochs = range(

        1,

        len(

            history["train_loss"]

        ) + 1

    )


    # Loss graph

    plt.figure(

        figsize=(8, 5)

    )


    plt.plot(

        epochs,

        history["train_loss"],

        label="Train Loss"

    )


    plt.plot(

        epochs,

        history["val_loss"],

        label="Validation Loss"

    )


    plt.xlabel(

        "Epoch"

    )


    plt.ylabel(

        "Loss"

    )


    plt.title(

        f"{model_name.upper()} Training Loss"

    )


    plt.legend()


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            PLOT_DIR,

            f"{model_name}_loss.png"

        )

    )


    plt.close()



    # Accuracy graph

    plt.figure(

        figsize=(8, 5)

    )


    plt.plot(

        epochs,

        history["train_accuracy"],

        label="Train Accuracy"

    )


    plt.plot(

        epochs,

        history["val_accuracy"],

        label="Validation Accuracy"

    )


    plt.xlabel(

        "Epoch"

    )


    plt.ylabel(

        "Accuracy"

    )


    plt.title(

        f"{model_name.upper()} Accuracy"

    )


    plt.legend()


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            PLOT_DIR,

            f"{model_name}_accuracy.png"

        )

    )


    plt.close()