import torch
import numpy as np
import cv2


class ViTAttentionRollout:

    def __init__(self, model):

        self.model = model

        self.attentions = []

        self.hooks = []

        # ====================================================
        # DISABLE FUSED ATTENTION
        # ====================================================

        for block in self.model.blocks:

            if hasattr(
                block.attn,
                "fused_attn"
            ):

                block.attn.fused_attn = False

        # ====================================================
        # REGISTER ATTENTION HOOKS
        # ====================================================

        for block in self.model.blocks:

            hook = (
                block.attn.attn_drop.register_forward_hook(
                    self._hook
                )
            )

            self.hooks.append(
                hook
            )


    def _hook(
        self,
        module,
        input_data,
        output
    ):

        self.attentions.append(
            output.detach()
        )


    def generate(
        self,
        input_tensor
    ):

        self.attentions = []

        self.model.eval()

        with torch.no_grad():

            _ = self.model(
                input_tensor
            )

        if len(self.attentions) == 0:

            raise RuntimeError(
                "No attention maps were captured."
            )

        attention_matrices = []

        # ====================================================
        # PROCESS EACH TRANSFORMER BLOCK
        # ====================================================

        for attention in self.attentions:

            # Expected:
            # [batch, heads, tokens, tokens]

            attention = attention[0]

            # Average across attention heads

            attention = attention.mean(
                dim=0
            )

            attention_matrices.append(
                attention.cpu()
            )

        # ====================================================
        # ATTENTION ROLLOUT
        # ====================================================

        result = torch.eye(
            attention_matrices[0].size(-1)
        )

        for attention in attention_matrices:

            identity = torch.eye(
                attention.size(-1)
            )

            attention = (
                attention
                +
                identity
            )

            attention = (
                attention
                /
                (
                    attention.sum(
                        dim=-1,
                        keepdim=True
                    )
                    +
                    1e-8
                )
            )

            result = torch.matmul(
                attention,
                result
            )

        # ====================================================
        # CLS TOKEN
        # ====================================================

        mask = result[
            0,
            1:
        ]

        num_patches = mask.numel()

        grid_size = int(
            np.sqrt(
                num_patches
            )
        )

        # ====================================================
        # CHECK PATCH NUMBER
        # ====================================================

        if (
            grid_size * grid_size
            != num_patches
        ):

            raise RuntimeError(
                f"Unexpected number of "
                f"ViT patches: "
                f"{num_patches}"
            )

        # ====================================================
        # CREATE 2D ATTENTION MAP
        # ====================================================

        mask = mask.reshape(
            grid_size,
            grid_size
        ).numpy()

        # ====================================================
        # RESIZE
        # ====================================================

        mask = cv2.resize(
            mask,
            (224, 224),
            interpolation=cv2.INTER_CUBIC
        )

        # ====================================================
        # NORMALIZE
        # ====================================================

        mask = (
            mask
            -
            mask.min()
        )

        mask = (
            mask
            /
            (
                mask.max()
                +
                1e-8
            )
        )

        return mask


    def remove_hooks(self):

        for hook in self.hooks:

            hook.remove()



def create_attention_overlay(
    original_image,
    attention_map
):

    # ========================================================
    # HEATMAP
    # ========================================================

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

    # ========================================================
    # ORIGINAL IMAGE
    # ========================================================

    image = (
        np.float32(
            original_image
        )
        /
        255.0
    )

    heatmap = (
        np.float32(
            heatmap
        )
        /
        255.0
    )

    # ========================================================
    # OVERLAY
    # ========================================================

    overlay = (
        0.65 * image
        +
        0.35 * heatmap
    )

    overlay = np.clip(
        overlay,
        0,
        1
    )

    return np.uint8(
        overlay * 255
    )