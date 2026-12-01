import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from lime import lime_image
from skimage.segmentation import slic

from models import get_model
from vit_attention import ViTAttentionRollout


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224

NUM_SEGMENTS = 150
NUM_LIME_SAMPLES = 300
NUM_FEATURES = 10

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "explanations"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"\nDevice: {DEVICE}"
)


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMG_SIZE, IMG_SIZE)
    ),

    transforms.Grayscale(
        num_output_channels=3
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


# ============================================================
# LOAD VIT MODEL
# ============================================================

def load_vit():

    print(
        "\nLoading Vision Transformer..."
    )

    model = get_model(
        "vit",
        2
    )

    checkpoint_path = os.path.join(
        MODEL_DIR,
        "vit_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    print(
        "✓ ViT model loaded"
    )

    return model


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(
    image_path
):

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )

    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    image_np = np.array(
        image
    )

    tensor = transform(
        image
    ).unsqueeze(
        0
    ).to(
        DEVICE
    )

    return (
        image_np,
        tensor
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_model(
    model,
    tensor
):

    with torch.no_grad():

        output = model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

    prediction = int(
        torch.argmax(
            probabilities
        ).item()
    )

    confidence = float(
        probabilities[
            prediction
        ].item()
    )

    return (
        prediction,
        confidence,
        probabilities.cpu().numpy()
    )


# ============================================================
# VIT ATTENTION EXPLANATION
# ============================================================

def generate_vit_explanation(
    model,
    image_np,
    tensor
):

    print(
        "\nGenerating ViT explanation..."
    )

    attention = (
        ViTAttentionRollout(
            model
        )
    )

    attention_map = (
        attention.generate(
            tensor
        )
    )

    attention.remove_hooks()

    # --------------------------------------------------------
    # Create heatmap
    # --------------------------------------------------------

    heatmap = cv2.applyColorMap(
        np.uint8(
            attention_map * 255
        ),
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    original = (
        image_np.astype(
            np.float32
        ) / 255.0
    )

    heatmap_float = (
        heatmap.astype(
            np.float32
        ) / 255.0
    )

    overlay = (
        0.65 * original
        +
        0.35 * heatmap_float
    )

    overlay = np.clip(
        overlay,
        0,
        1
    )

    overlay = np.uint8(
        overlay * 255
    )

    print(
        "✓ ViT explanation generated"
    )

    return (
        attention_map,
        overlay
    )


# ============================================================
# LIME PREDICTION FUNCTION
# ============================================================

def create_lime_predictor(
    model
):

    def predict(
        images
    ):

        tensors = []

        for image in images:

            image = Image.fromarray(
                image.astype(
                    np.uint8
                )
            )

            tensor = transform(
                image
            )

            tensors.append(
                tensor
            )

        batch = torch.stack(
            tensors
        ).to(
            DEVICE
        )

        model.eval()

        with torch.no_grad():

            outputs = model(
                batch
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

        return (
            probabilities.cpu().numpy()
        )

    return predict


# ============================================================
# GENERATE LIME
# ============================================================

def generate_lime_explanation(
    model,
    image_np,
    predicted_class
):

    print(
        "\nGenerating LIME explanation..."
    )

    print(
        f"Using {NUM_LIME_SAMPLES} samples..."
    )

    # --------------------------------------------------------
    # Fine superpixel segmentation
    # --------------------------------------------------------

    segments = slic(
        image_np,

        n_segments=NUM_SEGMENTS,

        compactness=8,

        sigma=1,

        start_label=0,

        channel_axis=-1
    )

    print(
        f"✓ Created "
        f"{len(np.unique(segments))} "
        f"image regions"
    )

    # --------------------------------------------------------
    # LIME
    # --------------------------------------------------------

    explainer = (
        lime_image.LimeImageExplainer()
    )

    predictor = (
        create_lime_predictor(
            model
        )
    )

    explanation = (
        explainer.explain_instance(

            image_np,

            classifier_fn=predictor,

            labels=[
                predicted_class
            ],

            top_labels=2,

            hide_color=0,

            num_samples=NUM_LIME_SAMPLES,

            segmentation_fn=lambda x: segments
        )
    )

    # --------------------------------------------------------
    # Get LIME weights
    # --------------------------------------------------------

    local_exp = (
        explanation.local_exp[
            predicted_class
        ]
    )

    positive_features = [

        (segment_id, weight)

        for segment_id, weight
        in local_exp

        if weight > 0
    ]

    positive_features.sort(
        key=lambda x: x[1],
        reverse=True
    )

    positive_features = (
        positive_features[
            :NUM_FEATURES
        ]
    )

    # --------------------------------------------------------
    # Create importance map
    # --------------------------------------------------------

    lime_map = np.zeros(
        segments.shape,
        dtype=np.float32
    )

    for segment_id, weight in positive_features:

        lime_map[
            segments == segment_id
        ] = weight

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    if lime_map.max() > 0:

        lime_map = (
            lime_map
            /
            lime_map.max()
        )

    # --------------------------------------------------------
    # Smooth
    # --------------------------------------------------------

    lime_map = cv2.GaussianBlur(
        lime_map,
        (0, 0),
        sigmaX=3
    )

    if lime_map.max() > 0:

        lime_map = (
            lime_map
            /
            lime_map.max()
        )

    # --------------------------------------------------------
    # Heatmap
    # --------------------------------------------------------

    heatmap = cv2.applyColorMap(
        np.uint8(
            lime_map * 255
        ),
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Remove weak regions
    # --------------------------------------------------------

    mask = (
        lime_map >= 0.20
    )

    original = (
        image_np.astype(
            np.float32
        ) / 255.0
    )

    heatmap_float = (
        heatmap.astype(
            np.float32
        ) / 255.0
    )

    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = (
        0.65 * original
        +
        0.35 * heatmap_float
    )

    overlay[
        ~mask
    ] = original[
        ~mask
    ]

    overlay = np.clip(
        overlay,
        0,
        1
    )

    overlay = np.uint8(
        overlay * 255
    )

    # --------------------------------------------------------
    # Contours
    # --------------------------------------------------------

    mask_uint8 = np.uint8(
        mask * 255
    )

    contours, _ = cv2.findContours(
        mask_uint8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    final_overlay = overlay.copy()

    cv2.drawContours(
        final_overlay,
        contours,
        -1,
        (255, 0, 0),
        1
    )

    print(
        "✓ LIME explanation generated"
    )

    return (
        lime_map,
        final_overlay
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(

    image_np,

    attention_map,

    vit_overlay,

    lime_map,

    lime_overlay,

    prediction,

    confidence,

    image_path
):

    image_name = os.path.splitext(
        os.path.basename(
            image_path
        )
    )[0]

    # --------------------------------------------------------
    # Individual files
    # --------------------------------------------------------

    original_path = os.path.join(
        OUTPUT_DIR,
        f"{image_name}_original.jpg"
    )

    vit_path = os.path.join(
        OUTPUT_DIR,
        f"{image_name}_vit_explanation.jpg"
    )

    lime_path = os.path.join(
        OUTPUT_DIR,
        f"{image_name}_lime_explanation.jpg"
    )

    comparison_path = os.path.join(
        OUTPUT_DIR,
        f"{image_name}_gradcam_lime_comparison.png"
    )

    # --------------------------------------------------------
    # Save individual images
    # --------------------------------------------------------

    plt.imsave(
        original_path,
        image_np
    )

    plt.imsave(
        vit_path,
        vit_overlay
    )

    plt.imsave(
        lime_path,
        lime_overlay
    )

    # --------------------------------------------------------
    # Create comparison
    # --------------------------------------------------------

    figure, axes = plt.subplots(
        1,
        4,
        figsize=(18, 5)
    )

    # Original

    axes[0].imshow(
        image_np
    )

    axes[0].set_title(
        "Original X-ray",
        fontsize=14,
        fontweight="bold"
    )

    # ViT explanation

    axes[1].imshow(
        vit_overlay
    )

    axes[1].set_title(
        "ViT Attention Explanation",
        fontsize=14,
        fontweight="bold"
    )

    # LIME map

    axes[2].imshow(
        lime_map,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        "LIME Importance Map",
        fontsize=14,
        fontweight="bold"
    )

    # LIME overlay

    axes[3].imshow(
        lime_overlay
    )

    axes[3].set_title(
        "LIME Explanation",
        fontsize=14,
        fontweight="bold"
    )

    for axis in axes:

        axis.axis(
            "off"
        )

    figure.suptitle(
        f"ViT Explainability | "
        f"Prediction: "
        f"{CLASS_NAMES[prediction]} | "
        f"Confidence: "
        f"{confidence * 100:.2f}%",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        comparison_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

    return (
        original_path,
        vit_path,
        lime_path,
        comparison_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n=========================================="
    )

    print(
        "      ViT + LIME XAI EXPLANATION"
    )

    print(
        "=========================================="
    )

    # --------------------------------------------------------
    # Image input
    # --------------------------------------------------------

    image_path = input(
        "\nEnter the path of a chest X-ray image: "
    ).strip().strip('"')

    if not os.path.isfile(
        image_path
    ):

        print(
            "\nERROR: Image file not found."
        )

        return

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_vit()

    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image_np, tensor = load_image(
        image_path
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction, confidence, probabilities = (
        predict_model(
            model,
            tensor
        )
    )

    print(
        "\n=========================================="
    )

    print(
        "PREDICTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Class: "
        f"{CLASS_NAMES[prediction]}"
    )

    print(
        f"Confidence: "
        f"{confidence * 100:.2f}%"
    )

    print(
        f"Normal: "
        f"{probabilities[0] * 100:.2f}%"
    )

    print(
        f"Pneumonia: "
        f"{probabilities[1] * 100:.2f}%"
    )

    # --------------------------------------------------------
    # ViT explanation
    # --------------------------------------------------------

    attention_map, vit_overlay = (
        generate_vit_explanation(
            model,
            image_np,
            tensor
        )
    )

    # --------------------------------------------------------
    # LIME
    # --------------------------------------------------------

    lime_map, lime_overlay = (
        generate_lime_explanation(
            model,
            image_np,
            prediction
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    paths = save_results(

        image_np,

        attention_map,

        vit_overlay,

        lime_map,

        lime_overlay,

        prediction,

        confidence,

        image_path
    )

    print(
        "\n=========================================="
    )

    print(
        "XAI COMPLETED"
    )

    print(
        "=========================================="
    )

    print(
        "\nResults saved:"
    )

    for path in paths:

        print(
            path
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()