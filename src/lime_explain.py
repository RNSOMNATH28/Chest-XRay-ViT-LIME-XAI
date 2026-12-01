import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from lime import lime_image
from torchvision import transforms
from skimage.segmentation import slic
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

NUM_SEGMENTS = 150
NUM_SAMPLES = 400
NUM_FEATURES = 12

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD VIT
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
# LOAD IMAGE
# ============================================================

image_path = input(
    "\nEnter the path of a chest X-ray image: "
).strip().strip('"')


if not os.path.isfile(image_path):

    print("\nERROR: Image file not found.")

    raise SystemExit


image = Image.open(
    image_path
).convert("RGB")

image = image.resize(
    (IMG_SIZE, IMG_SIZE)
)

image_np = np.array(
    image
)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict(images):

    tensors = []

    for img in images:

        img = Image.fromarray(
            img.astype(np.uint8)
        )

        tensor = transform(
            img
        )

        tensors.append(
            tensor
        )

    batch = torch.stack(
        tensors
    ).to(DEVICE)

    model.eval()

    with torch.no_grad():

        outputs = model(
            batch
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    return probabilities.cpu().numpy()


# ============================================================
# ORIGINAL PREDICTION
# ============================================================

prediction = predict(
    [image_np]
)[0]

predicted_class = int(
    np.argmax(
        prediction
    )
)

confidence = float(
    prediction[
        predicted_class
    ]
)


print("\n==========================================")
print("PREDICTION")
print("==========================================")

print(
    f"Class: "
    f"{CLASS_NAMES[predicted_class]}"
)

print(
    f"Normal probability: "
    f"{prediction[0] * 100:.2f}%"
)

print(
    f"Pneumonia probability: "
    f"{prediction[1] * 100:.2f}%"
)


# ============================================================
# CREATE APPROXIMATE LUNG-FIELD MASK
# ============================================================

def create_lung_field_mask(image_rgb):

    gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY
    )

    height, width = gray.shape

    # --------------------------------------------------------
    # Remove extreme image borders
    # --------------------------------------------------------

    border_mask = np.zeros_like(
        gray,
        dtype=np.uint8
    )

    border_mask[
        int(height * 0.08):
        int(height * 0.95),

        int(width * 0.12):
        int(width * 0.88)
    ] = 255

    # --------------------------------------------------------
    # Smooth image
    # --------------------------------------------------------

    smooth = cv2.GaussianBlur(
        gray,
        (9, 9),
        0
    )

    # --------------------------------------------------------
    # Adaptive threshold
    # --------------------------------------------------------

    threshold_value = np.percentile(
        smooth,
        55
    )

    dark_regions = np.uint8(
        smooth < threshold_value
    ) * 255

    # --------------------------------------------------------
    # Keep only central chest
    # --------------------------------------------------------

    dark_regions = cv2.bitwise_and(
        dark_regions,
        border_mask
    )

    # --------------------------------------------------------
    # Morphological processing
    # --------------------------------------------------------

    kernel = np.ones(
        (9, 9),
        np.uint8
    )

    dark_regions = cv2.morphologyEx(
        dark_regions,
        cv2.MORPH_CLOSE,
        kernel
    )

    dark_regions = cv2.morphologyEx(
        dark_regions,
        cv2.MORPH_OPEN,
        kernel
    )

    # --------------------------------------------------------
    # Find connected components
    # --------------------------------------------------------

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            dark_regions,
            connectivity=8
        )
    )

    candidate_mask = np.zeros_like(
        gray,
        dtype=np.uint8
    )

    center_x = width / 2

    for i in range(
        1,
        num_labels
    ):

        area = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        x = stats[
            i,
            cv2.CC_STAT_LEFT
        ]

        y = stats[
            i,
            cv2.CC_STAT_TOP
        ]

        w = stats[
            i,
            cv2.CC_STAT_WIDTH
        ]

        h = stats[
            i,
            cv2.CC_STAT_HEIGHT
        ]

        component_center_x = (
            x + w / 2
        )

        # Keep reasonably large regions
        # located within the two lung fields.

        if area > 800:

            if (
                h > height * 0.25
                and
                w > width * 0.10
            ):

                # Exclude tiny central components
                # such as text/markers.

                distance_from_center = abs(
                    component_center_x
                    -
                    center_x
                )

                if distance_from_center > width * 0.05:

                    candidate_mask[
                        labels == i
                    ] = 255

    # --------------------------------------------------------
    # If automatic detection is weak,
    # use a conservative chest-field prior.
    # --------------------------------------------------------

    if np.sum(candidate_mask) < (
        height * width * 0.05
    ):

        candidate_mask = np.zeros_like(
            gray,
            dtype=np.uint8
        )

        # Left lung field

        cv2.ellipse(
            candidate_mask,
            (
                int(width * 0.35),
                int(height * 0.52)
            ),
            (
                int(width * 0.20),
                int(height * 0.37)
            ),
            0,
            0,
            360,
            255,
            -1
        )

        # Right lung field

        cv2.ellipse(
            candidate_mask,
            (
                int(width * 0.65),
                int(height * 0.52)
            ),
            (
                int(width * 0.20),
                int(height * 0.37)
            ),
            0,
            0,
            360,
            255,
            -1
        )

    # --------------------------------------------------------
    # Remove upper shoulder region
    # --------------------------------------------------------

    candidate_mask[
        :int(height * 0.12),
        :
    ] = 0

    # --------------------------------------------------------
    # Remove extreme lower region
    # --------------------------------------------------------

    candidate_mask[
        int(height * 0.94):,
        :
    ] = 0

    # --------------------------------------------------------
    # Smooth mask
    # --------------------------------------------------------

    candidate_mask = cv2.GaussianBlur(
        candidate_mask,
        (0, 0),
        sigmaX=5
    )

    candidate_mask = (
        candidate_mask.astype(
            np.float32
        )
        /
        255.0
    )

    return candidate_mask


print(
    "\nCreating approximate lung-field mask..."
)

lung_mask = create_lung_field_mask(
    image_np
)

print(
    "✓ Lung-field mask created"
)


# ============================================================
# CREATE FINE LIME SUPERPIXELS
# ============================================================

print(
    "\nCreating fine image regions..."
)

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


# ============================================================
# LIME
# ============================================================

print(
    "\nStarting LIME explanation..."
)

print(
    f"Using {NUM_SAMPLES} perturbations."
)

print(
    "This may take some time on CPU..."
)


explainer = lime_image.LimeImageExplainer()


explanation = (
    explainer.explain_instance(

        image_np,

        classifier_fn=predict,

        labels=[
            predicted_class
        ],

        top_labels=2,

        hide_color=0,

        num_samples=NUM_SAMPLES,

        segmentation_fn=lambda x: segments
    )
)


# ============================================================
# GET LIME FEATURE WEIGHTS
# ============================================================

local_explanation = (
    explanation.local_exp[
        predicted_class
    ]
)


positive_features = [

    (segment_id, weight)

    for segment_id, weight
    in local_explanation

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


print(
    f"\n✓ Found "
    f"{len(positive_features)} "
    f"positive regions"
)


# ============================================================
# CREATE LIME IMPORTANCE MAP
# ============================================================

lime_map = np.zeros(
    segments.shape,
    dtype=np.float32
)


for segment_id, weight in positive_features:

    lime_map[
        segments == segment_id
    ] = weight


# ============================================================
# NORMALIZE LIME MAP
# ============================================================

if lime_map.max() > 0:

    lime_map = (
        lime_map
        /
        lime_map.max()
    )


# ============================================================
# APPLY LUNG MASK
# ============================================================

print(
    "\nApplying lung-field restriction..."
)

lime_map = (
    lime_map
    *
    lung_mask
)


# ============================================================
# REMOVE WEAK REGIONS
# ============================================================

nonzero = lime_map[
    lime_map > 0
]

if len(nonzero) > 0:

    threshold = np.percentile(
        nonzero,
        35
    )

    lime_map[
        lime_map < threshold
    ] = 0


# ============================================================
# NORMALIZE AGAIN
# ============================================================

if lime_map.max() > 0:

    lime_map = (
        lime_map
        /
        lime_map.max()
    )


# ============================================================
# SMOOTH LIME MAP
# ============================================================

lime_map = cv2.GaussianBlur(
    lime_map,
    (0, 0),
    sigmaX=4
)


if lime_map.max() > 0:

    lime_map = (
        lime_map
        /
        lime_map.max()
    )


# ============================================================
# CREATE HEATMAP
# ============================================================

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


# ============================================================
# CREATE STRONG-IMPORTANCE MASK
# ============================================================

strong_mask = (
    lime_map >= 0.20
)


# ============================================================
# CREATE OVERLAY
# ============================================================

original_float = (
    image_np.astype(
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
    0.65 * original_float
    +
    0.35 * heatmap_float
)


# Keep original image where
# there is no important region.

overlay[
    ~strong_mask
] = (
    original_float[
        ~strong_mask
    ]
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
# CREATE CONTOURS
# ============================================================

mask_uint8 = np.uint8(
    strong_mask * 255
)

kernel = np.ones(
    (3, 3),
    np.uint8
)

mask_uint8 = cv2.morphologyEx(
    mask_uint8,
    cv2.MORPH_OPEN,
    kernel
)

mask_uint8 = cv2.morphologyEx(
    mask_uint8,
    cv2.MORPH_CLOSE,
    kernel
)


contours, _ = cv2.findContours(
    mask_uint8,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


overlay_with_contours = (
    overlay.copy()
)


cv2.drawContours(
    overlay_with_contours,
    contours,
    -1,
    (255, 0, 0),
    1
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
    f"{image_name}_lime_original.jpg"
)

mask_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_lung_mask.jpg"
)

heatmap_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_lime_lung_heatmap.jpg"
)

overlay_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_lime_lung_overlay.jpg"
)

comparison_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_lime_lung_comparison.jpg"
)


# ============================================================
# SAVE ORIGINAL
# ============================================================

plt.imsave(
    original_path,
    image_np
)


# ============================================================
# SAVE LUNG MASK
# ============================================================

plt.imsave(
    mask_path,
    lung_mask,
    cmap="gray"
)


# ============================================================
# SAVE HEATMAP
# ============================================================

plt.imsave(
    heatmap_path,
    lime_map,
    cmap="jet"
)


# ============================================================
# SAVE OVERLAY
# ============================================================

plt.imsave(
    overlay_path,
    overlay_with_contours
)


# ============================================================
# CREATE 4-PANEL RESULT
# ============================================================

fig, axes = plt.subplots(
    1,
    4,
    figsize=(18, 5)
)


# ------------------------------------------------------------
# ORIGINAL
# ------------------------------------------------------------

axes[0].imshow(
    image_np
)

axes[0].set_title(
    "Original X-ray",
    fontsize=14,
    fontweight="bold"
)

axes[0].axis(
    "off"
)


# ------------------------------------------------------------
# LUNG MASK
# ------------------------------------------------------------

axes[1].imshow(
    lung_mask,
    cmap="gray",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    "Lung-Field Mask",
    fontsize=14,
    fontweight="bold"
)

axes[1].axis(
    "off"
)


# ------------------------------------------------------------
# LIME MAP
# ------------------------------------------------------------

axes[2].imshow(
    lime_map,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[2].set_title(
    "LIME Importance",
    fontsize=14,
    fontweight="bold"
)

axes[2].axis(
    "off"
)


# ------------------------------------------------------------
# OVERLAY
# ------------------------------------------------------------

axes[3].imshow(
    overlay_with_contours
)

axes[3].set_title(
    "LIME Lung Explanation",
    fontsize=14,
    fontweight="bold"
)

axes[3].axis(
    "off"
)


# ============================================================
# TITLE
# ============================================================

fig.suptitle(
    f"LIME Explainability | "
    f"Prediction: "
    f"{CLASS_NAMES[predicted_class]} | "
    f"Confidence: "
    f"{confidence * 100:.2f}%",
    fontsize=17,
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
# FINAL OUTPUT
# ============================================================

print(
    "\n=========================================="
)

print(
    "IMPROVED LIME EXPLANATION COMPLETED"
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
    "\nLung mask:"
)

print(
    mask_path
)

print(
    "\nLIME heatmap:"
)

print(
    heatmap_path
)

print(
    "\nLIME overlay:"
)

print(
    overlay_path
)

print(
    "\nFinal comparison:"
)

print(
    comparison_path
)

print(
    "\n✓ Lung-focused LIME explanation saved."
)

print(
    "\nInterpretation:"
)

print(
    "Highlighted regions represent areas "
    "inside the estimated lung fields that "
    "positively contributed to the model's "
    "prediction."
)