import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
import timm


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "vit_best.pth"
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
# SETTINGS
# ============================================================

IMG_SIZE = 224
PATCH_SIZE = 16
BATCH_SIZE = 16

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]

PNEUMONIA_CLASS = 1

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD VIT MODEL
# ============================================================

print("\nLoading Vision Transformer...")

model = timm.create_model(
    "vit_base_patch16_224",
    pretrained=False,
    num_classes=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model = model.to(DEVICE)

model.eval()

print("✓ ViT model loaded")


# ============================================================
# IMAGE TRANSFORM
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
# GET IMAGE
# ============================================================

image_path = input(
    "\nEnter the path of a chest X-ray image: "
).strip().strip('"')


if not os.path.isfile(image_path):

    print("\nERROR: Image not found.")

    raise SystemExit


# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(
    image_path
).convert("RGB")

original_array = np.array(
    image
)

original_array = cv2.resize(
    original_array,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# PREPROCESS ORIGINAL IMAGE
# ============================================================

original_tensor = transform(
    image
).unsqueeze(0)

original_tensor = original_tensor.to(
    DEVICE
)


# ============================================================
# ORIGINAL PREDICTION
# ============================================================

with torch.no_grad():

    original_output = model(
        original_tensor
    )

    original_probability = torch.softmax(
        original_output,
        dim=1
    )[0]

    predicted_class = torch.argmax(
        original_probability
    ).item()

    pneumonia_confidence = (
        original_probability[
            PNEUMONIA_CLASS
        ].item()
    )


print("\n==========================================")
print("ORIGINAL PREDICTION")
print("==========================================")

print(
    f"Prediction: "
    f"{CLASS_NAMES[predicted_class]}"
)

print(
    f"Normal probability: "
    f"{original_probability[0].item() * 100:.2f}%"
)

print(
    f"Pneumonia probability: "
    f"{pneumonia_confidence * 100:.2f}%"
)


# ============================================================
# CREATE PATCHES
# ============================================================

patches_per_side = (
    IMG_SIZE // PATCH_SIZE
)

total_patches = (
    patches_per_side *
    patches_per_side
)

print(
    f"\nGenerating explanation for "
    f"{total_patches} image regions..."
)


# ============================================================
# CREATE OCCLUDED IMAGES
# ============================================================

occluded_images = []

patch_positions = []


for row in range(
    patches_per_side
):

    for col in range(
        patches_per_side
    ):

        modified = original_tensor.clone()

        y1 = row * PATCH_SIZE
        y2 = y1 + PATCH_SIZE

        x1 = col * PATCH_SIZE
        x2 = x1 + PATCH_SIZE

        # Hide one image patch
        modified[
            :,
            :,
            y1:y2,
            x1:x2
        ] = 0

        occluded_images.append(
            modified[0]
        )

        patch_positions.append(
            (
                row,
                col
            )
        )


# ============================================================
# RUN OCCLUSION TEST
# ============================================================

pneumonia_scores = []

model.eval()

with torch.no_grad():

    for start in range(
        0,
        len(occluded_images),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(occluded_images)
        )

        batch = torch.stack(
            occluded_images[
                start:end
            ]
        ).to(DEVICE)

        outputs = model(
            batch
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        scores = probabilities[
            :,
            PNEUMONIA_CLASS
        ]

        pneumonia_scores.extend(
            scores.cpu().numpy()
        )

        print(
            f"Processed "
            f"{end}/{len(occluded_images)} "
            f"regions"
        )


# ============================================================
# CALCULATE PNEUMONIA IMPORTANCE
# ============================================================

pneumonia_scores = np.array(
    pneumonia_scores
)

# If removing a region decreases
# pneumonia probability, that region
# is important for the prediction.

importance = (
    pneumonia_confidence
    -
    pneumonia_scores
)


# ============================================================
# RESHAPE IMPORTANCE MAP
# ============================================================

importance_map = importance.reshape(
    patches_per_side,
    patches_per_side
)


# ============================================================
# REMOVE NEGATIVE IMPORTANCE
# ============================================================

importance_map = np.maximum(
    importance_map,
    0
)


# ============================================================
# NORMALIZE PATCH IMPORTANCE
# ============================================================

if importance_map.max() > 0:

    importance_map = (
        importance_map
        /
        importance_map.max()
    )


# ============================================================
# UPSCALE TO IMAGE SIZE
# ============================================================

importance_map = cv2.resize(
    importance_map,
    (IMG_SIZE, IMG_SIZE),
    interpolation=cv2.INTER_CUBIC
)


# ============================================================
# CREATE CHEST/BODY MASK
# ============================================================

print(
    "\nCreating chest region mask..."
)


# Convert original X-ray to grayscale
gray = cv2.cvtColor(
    original_array,
    cv2.COLOR_RGB2GRAY
)


# Smooth image
gray = cv2.GaussianBlur(
    gray,
    (5, 5),
    0
)


# ------------------------------------------------------------
# BODY MASK
# ------------------------------------------------------------

# Very dark pixels outside the body
# are removed.

_, body_mask = cv2.threshold(
    gray,
    12,
    255,
    cv2.THRESH_BINARY
)


# ------------------------------------------------------------
# MORPHOLOGICAL CLEANING
# ------------------------------------------------------------

kernel = np.ones(
    (9, 9),
    np.uint8
)

body_mask = cv2.morphologyEx(
    body_mask,
    cv2.MORPH_CLOSE,
    kernel
)

body_mask = cv2.morphologyEx(
    body_mask,
    cv2.MORPH_OPEN,
    kernel
)


# ------------------------------------------------------------
# CENTRAL CHEST REGION
# ------------------------------------------------------------

height, width = body_mask.shape

central_mask = np.zeros_like(
    body_mask
)


# Remove extreme outer regions.
#
# This prevents shoulder/background/
# border patches from dominating.

central_mask[
    int(height * 0.08):
    int(height * 0.95),

    int(width * 0.10):
    int(width * 0.90)
] = 255


body_mask = cv2.bitwise_and(
    body_mask,
    central_mask
)


# ============================================================
# REMOVE VERY SMALL MASK REGIONS
# ============================================================

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    body_mask,
    connectivity=8
)

clean_mask = np.zeros_like(
    body_mask
)


# Keep sufficiently large body regions
for i in range(
    1,
    num_labels
):

    area = stats[
        i,
        cv2.CC_STAT_AREA
    ]

    if area > 500:

        clean_mask[
            labels == i
        ] = 255


body_mask = clean_mask


# ============================================================
# SOFTEN CHEST MASK
# ============================================================

body_mask = cv2.GaussianBlur(
    body_mask,
    (0, 0),
    sigmaX=5
)


body_mask = (
    body_mask.astype(
        np.float32
    )
    /
    255.0
)


# ============================================================
# APPLY CHEST MASK
# ============================================================

importance_map = (
    importance_map
    *
    body_mask
)


# ============================================================
# REMOVE VERY WEAK IMPORTANCE
# ============================================================

# Keep only stronger regions.
#
# This prevents the whole image from
# becoming slightly colored.

nonzero_values = importance_map[
    importance_map > 0
]

if len(nonzero_values) > 0:

    threshold = np.percentile(
        nonzero_values,
        65
    )

    importance_map[
        importance_map < threshold
    ] = 0


# ============================================================
# NORMALIZE AFTER MASK
# ============================================================

if importance_map.max() > 0:

    importance_map = (
        importance_map
        /
        importance_map.max()
    )


# ============================================================
# SMOOTH FINAL MAP
# ============================================================

importance_map = cv2.GaussianBlur(
    importance_map,
    (0, 0),
    sigmaX=6
)


# ============================================================
# NORMALIZE FINAL MAP
# ============================================================

if importance_map.max() > 0:

    importance_map = (
        importance_map
        /
        importance_map.max()
    )


# ============================================================
# CREATE HEATMAP
# ============================================================

heatmap = cv2.applyColorMap(
    np.uint8(
        importance_map * 255
    ),
    cv2.COLORMAP_JET
)

heatmap = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# CREATE OVERLAY
# ============================================================

original_float = (
    original_array.astype(
        np.float32
    )
    /
    255.0
)

heatmap_float = (
    heatmap.astype(
        np.float32
    )
    /
    255.0
)


overlay = (
    0.55 * original_float
    +
    0.45 * heatmap_float
)


overlay = np.clip(
    overlay,
    0,
    1
)


overlay = np.uint8(
    overlay * 255
)


# ============================================================
# FILE NAMES
# ============================================================

image_name = os.path.splitext(
    os.path.basename(
        image_path
    )
)[0]


original_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_original.jpg"
)

heatmap_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_pneumonia_heatmap.jpg"
)

overlay_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_pneumonia_overlay.jpg"
)

comparison_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_pneumonia_explanation.jpg"
)


# ============================================================
# SAVE ORIGINAL
# ============================================================

cv2.imwrite(
    original_path,
    cv2.cvtColor(
        original_array,
        cv2.COLOR_RGB2BGR
    )
)


# ============================================================
# SAVE HEATMAP
# ============================================================

cv2.imwrite(
    heatmap_path,
    cv2.cvtColor(
        heatmap,
        cv2.COLOR_RGB2BGR
    )
)


# ============================================================
# SAVE OVERLAY
# ============================================================

cv2.imwrite(
    overlay_path,
    cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )
)


# ============================================================
# CREATE 3-PANEL FIGURE
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5)
)


# ------------------------------------------------------------
# ORIGINAL
# ------------------------------------------------------------

axes[0].imshow(
    original_array
)

axes[0].set_title(
    "Original X-ray",
    fontsize=15,
    fontweight="bold"
)

axes[0].axis(
    "off"
)


# ------------------------------------------------------------
# HEATMAP
# ------------------------------------------------------------

axes[1].imshow(
    importance_map,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    "Pneumonia Importance Map",
    fontsize=15,
    fontweight="bold"
)

axes[1].axis(
    "off"
)


# ------------------------------------------------------------
# OVERLAY
# ------------------------------------------------------------

axes[2].imshow(
    overlay
)

axes[2].set_title(
    "Pneumonia Region Explanation",
    fontsize=15,
    fontweight="bold"
)

axes[2].axis(
    "off"
)


# ============================================================
# MAIN TITLE
# ============================================================

fig.suptitle(
    f"ViT Pneumonia Explanation | "
    f"Prediction: "
    f"{CLASS_NAMES[predicted_class]} | "
    f"Pneumonia Probability: "
    f"{pneumonia_confidence * 100:.2f}%",
    fontsize=16,
    fontweight="bold"
)


plt.tight_layout()


# ============================================================
# SAVE COMPARISON
# ============================================================

plt.savefig(
    comparison_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print(
    "\n=========================================="
)

print(
    "PNEUMONIA EXPLANATION COMPLETED"
)

print(
    "=========================================="
)

print(
    "\nOriginal:"
)

print(
    original_path
)

print(
    "\nHeatmap:"
)

print(
    heatmap_path
)

print(
    "\nOverlay:"
)

print(
    overlay_path
)

print(
    "\nComparison:"
)

print(
    comparison_path
)

print(
    "\n✓ Improved class-specific explanation saved."
)

print(
    "\nInterpretation:"
)

print(
    "Red/yellow regions indicate areas where "
    "removing the image region reduced the "
    "model's PNEUMONIA probability."
)