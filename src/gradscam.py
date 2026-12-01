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
# LOAD MODEL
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
# GRAD-CAM VARIABLES
# ============================================================

activations = None


# ============================================================
# FORWARD HOOK
# ============================================================

def save_activation(
    module,
    input_data,
    output
):

    global activations

    activations = output

    # Keep gradients of this tensor
    if output.requires_grad:
        output.retain_grad()


# ============================================================
# TARGET LAYER
# ============================================================

# Final Vision Transformer block
#
# ViT processes:
#
# 224 x 224 image
#       ↓
# 16 x 16 patches
#       ↓
# 14 x 14 = 196 patches
#       ↓
# + CLS token
#       ↓
# 197 tokens
#
# We use the last transformer block.

target_layer = model.blocks[-1].norm1


hook_handle = target_layer.register_forward_hook(
    save_activation
)


# ============================================================
# IMAGE PREPROCESSING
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

    print(
        "\nERROR: Image file not found."
    )

    hook_handle.remove()

    raise SystemExit


# ============================================================
# LOAD ORIGINAL IMAGE
# ============================================================

original_image = Image.open(
    image_path
).convert("RGB")

original_array = np.array(
    original_image
)

original_array = cv2.resize(
    original_array,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# PREPROCESS IMAGE
# ============================================================

input_tensor = transform(
    original_image
).unsqueeze(0)

input_tensor = input_tensor.to(
    DEVICE
)


# ============================================================
# FORWARD PASS
# ============================================================

model.zero_grad()

activations = None

output = model(
    input_tensor
)


# ============================================================
# PREDICTION
# ============================================================

probabilities = torch.softmax(
    output,
    dim=1
)

predicted_class = torch.argmax(
    probabilities,
    dim=1
).item()

confidence = probabilities[
    0,
    predicted_class
].item()


print("\n==========================================")
print("PREDICTION")
print("==========================================")

print(
    f"Class: {CLASS_NAMES[predicted_class]}"
)

print(
    f"Confidence: {confidence * 100:.2f}%"
)


# ============================================================
# BACKWARD PASS
# ============================================================

score = output[
    0,
    predicted_class
]

score.backward()


# ============================================================
# CHECK ACTIVATIONS
# ============================================================

if activations is None:

    print(
        "\nERROR: ViT activations were not captured."
    )

    hook_handle.remove()

    raise SystemExit


gradients = activations.grad


if gradients is None:

    print(
        "\nERROR: ViT gradients were not captured."
    )

    hook_handle.remove()

    raise SystemExit


print(
    f"\nActivation shape: {tuple(activations.shape)}"
)

print(
    f"Gradient shape: {tuple(gradients.shape)}"
)


# ============================================================
# REMOVE CLS TOKEN
# ============================================================

# Shape:
#
# [1, 197, 768]
#
# 197 = 1 CLS token + 196 image patches
#
# Remove CLS token.

activation = activations[
    :, 1:, :
]

gradient = gradients[
    :, 1:, :
]


# ============================================================
# VERIFY PATCH COUNT
# ============================================================

num_patches = activation.shape[1]

grid_size = int(
    np.sqrt(num_patches)
)

if grid_size * grid_size != num_patches:

    print(
        "\nERROR: Patch count is not square."
    )

    hook_handle.remove()

    raise SystemExit


# ============================================================
# GRAD-CAM FOR VISION TRANSFORMER
# ============================================================

# Activation:
#
# [1, 196, 768]
#
# Gradient:
#
# [1, 196, 768]

# Average gradients over feature dimension
weights = gradient.mean(
    dim=2,
    keepdim=True
)


# Weighted activation
cam = (
    activation * weights
).sum(
    dim=2
)


# ReLU
cam = torch.relu(
    cam
)


cam = cam[0]


# ============================================================
# CONVERT TO NUMPY
# ============================================================

cam = cam.detach().cpu().numpy()


# ============================================================
# CHECK CAM
# ============================================================

cam_min = cam.min()
cam_max = cam.max()

print(
    f"CAM minimum: {cam_min:.8f}"
)

print(
    f"CAM maximum: {cam_max:.8f}"
)


# ============================================================
# NORMALIZE
# ============================================================

if cam_max - cam_min < 1e-10:

    print(
        "\nWARNING: Standard Grad-CAM activation is almost zero."
    )

    print(
        "Using gradient-activation magnitude for visualization."
    )

    # Fallback for very weak ViT Grad-CAM signal.
    #
    # This does NOT change the model prediction.
    # It only prevents a completely blank visualization.

    magnitude_cam = (
        torch.abs(
            activation[0]
        )
        *
        torch.abs(
            gradient[0]
        )
    ).mean(
        dim=1
    )

    cam = magnitude_cam.detach().cpu().numpy()

    cam_min = cam.min()
    cam_max = cam.max()


if cam_max - cam_min > 1e-10:

    cam = (
        cam - cam_min
    ) / (
        cam_max - cam_min
    )

else:

    cam = np.zeros_like(
        cam
    )


# ============================================================
# RESHAPE PATCHES
# ============================================================

cam = cam.reshape(
    grid_size,
    grid_size
)


# ============================================================
# UPSCALE TO IMAGE SIZE
# ============================================================

cam = cv2.resize(
    cam,
    (IMG_SIZE, IMG_SIZE),
    interpolation=cv2.INTER_CUBIC
)


# ============================================================
# SMOOTH HEATMAP
# ============================================================

cam = cv2.GaussianBlur(
    cam,
    (0, 0),
    sigmaX=5
)


# ============================================================
# NORMALIZE AGAIN
# ============================================================

cam = (
    cam - cam.min()
) / (
    cam.max() - cam.min() + 1e-8
)


# ============================================================
# CREATE COLORED HEATMAP
# ============================================================

heatmap_bgr = cv2.applyColorMap(
    np.uint8(
        255 * cam
    ),
    cv2.COLORMAP_JET
)

heatmap_rgb = cv2.cvtColor(
    heatmap_bgr,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# CREATE OVERLAY
# ============================================================

original_float = (
    original_array.astype(
        np.float32
    ) / 255.0
)

heatmap_float = (
    heatmap_rgb.astype(
        np.float32
    ) / 255.0
)


# Stronger visualization than the previous version
overlay = (
    0.45 * original_float
    +
    0.55 * heatmap_float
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
    f"{image_name}_vit_gradcam_heatmap.jpg"
)

overlay_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_vit_gradcam_overlay.jpg"
)

comparison_path = os.path.join(
    OUTPUT_DIR,
    f"{image_name}_vit_gradcam_comparison.jpg"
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
        heatmap_rgb,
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
    fontsize=16,
    fontweight="bold"
)

axes[0].axis(
    "off"
)


# ------------------------------------------------------------
# HEATMAP
# ------------------------------------------------------------

heatmap_display = axes[1].imshow(
    cam,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    "Grad-CAM Heatmap",
    fontsize=16,
    fontweight="bold"
)

axes[1].axis(
    "off"
)


# Color bar
colorbar = fig.colorbar(
    heatmap_display,
    ax=axes[1],
    fraction=0.046,
    pad=0.04
)

colorbar.set_label(
    "Importance",
    fontsize=11
)


# ------------------------------------------------------------
# OVERLAY
# ------------------------------------------------------------

axes[2].imshow(
    overlay
)

axes[2].set_title(
    "Grad-CAM Overlay",
    fontsize=16,
    fontweight="bold"
)

axes[2].axis(
    "off"
)


# ------------------------------------------------------------
# MAIN TITLE
# ------------------------------------------------------------

fig.suptitle(
    f"ViT Explainability - Prediction: "
    f"{CLASS_NAMES[predicted_class]} "
    f"({confidence * 100:.2f}%)",
    fontsize=18,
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
# REMOVE HOOK
# ============================================================

hook_handle.remove()


# ============================================================
# FINAL OUTPUT
# ============================================================

print(
    "\n=========================================="
)

print(
    "GRAD-CAM COMPLETED SUCCESSFULLY"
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
    "\n3-Panel Comparison:"
)

print(
    comparison_path
)

print(
    "\n✓ All Grad-CAM files saved."
)