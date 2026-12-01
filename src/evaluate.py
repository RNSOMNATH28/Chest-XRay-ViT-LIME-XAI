import os

import torch
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from dataset import get_dataloaders

from models import get_model

from config import (
    DEVICE,
    MODEL_DIR,
    PLOT_DIR,
    RESULT_DIR
)


def load_trained_model(

    model_name,
    num_classes

):

    model = get_model(

        model_name,

        num_classes

    )


    checkpoint_path = os.path.join(

        MODEL_DIR,

        f"{model_name}_best.pth"

    )


    checkpoint = torch.load(

        checkpoint_path,

        map_location=DEVICE

    )


    model.load_state_dict(

        checkpoint["model_state_dict"]

    )


    model = model.to(

        DEVICE

    )


    model.eval()


    return model



def evaluate_model(

    model,
    test_loader,
    classes,
    model_name

):

    predictions = []

    true_labels = []


    model.eval()


    with torch.no_grad():


        for images, labels in test_loader:


            images = images.to(

                DEVICE

            )


            outputs = model(

                images

            )


            predicted = torch.argmax(

                outputs,

                dim=1

            )


            predictions.extend(

                predicted.cpu().numpy()

            )


            true_labels.extend(

                labels.numpy()

            )


    accuracy = accuracy_score(

        true_labels,

        predictions

    )


    precision = precision_score(

        true_labels,

        predictions,

        average="weighted",

        zero_division=0

    )


    recall = recall_score(

        true_labels,

        predictions,

        average="weighted",

        zero_division=0

    )


    f1 = f1_score(

        true_labels,

        predictions,

        average="weighted",

        zero_division=0

    )


    report = classification_report(

        true_labels,

        predictions,

        target_names=classes,

        zero_division=0

    )


    print(

        f"\n{'=' * 50}"

    )


    print(

        f"{model_name.upper()} RESULTS"

    )


    print(

        f"Accuracy: {accuracy:.4f}"

    )


    print(

        f"Precision: {precision:.4f}"

    )


    print(

        f"Recall: {recall:.4f}"

    )


    print(

        f"F1 Score: {f1:.4f}"

    )


    print(

        "\nClassification Report:\n"

    )


    print(

        report

    )


    # Confusion matrix

    cm = confusion_matrix(

        true_labels,

        predictions

    )


    plt.figure(

        figsize=(8, 6)

    )


    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        xticklabels=classes,

        yticklabels=classes

    )


    plt.xlabel(

        "Predicted"

    )


    plt.ylabel(

        "Actual"

    )


    plt.title(

        f"{model_name.upper()} Confusion Matrix"

    )


    plt.tight_layout()


    plt.savefig(

        os.path.join(

            PLOT_DIR,

            f"{model_name}_confusion_matrix.png"

        )

    )


    plt.close()


    return {

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1

    }



def main():

    (

        train_loader,
        val_loader,
        test_loader,
        classes,
        train_dataset

    ) = get_dataloaders()


    all_results = []


    for model_name in [

        "resnet50",

        "vit"

    ]:


        print(

            f"\nEvaluating "

            f"{model_name.upper()}"

        )


        model = load_trained_model(

            model_name,

            len(classes)

        )


        result = evaluate_model(

            model,

            test_loader,

            classes,

            model_name

        )


        all_results.append(

            result

        )


    comparison = pd.DataFrame(

        all_results

    )


    comparison.to_csv(

        os.path.join(

            RESULT_DIR,

            "model_comparison.csv"

        ),

        index=False

    )


    print(

        "\nFINAL COMPARISON"

    )


    print(

        comparison

    )


if __name__ == "__main__":

    main()