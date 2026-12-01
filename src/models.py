import torch.nn as nn

from torchvision import models

import timm


def get_resnet50(num_classes):

    model = models.resnet50(

        weights=models.ResNet50_Weights.IMAGENET1K_V2

    )


    # Freeze early layers

    for parameter in model.parameters():

        parameter.requires_grad = False


    # Fine-tune final block

    for parameter in model.layer4.parameters():

        parameter.requires_grad = True


    in_features = model.fc.in_features


    model.fc = nn.Sequential(

        nn.Dropout(0.3),

        nn.Linear(
            in_features,
            256
        ),

        nn.ReLU(),

        nn.Dropout(0.2),

        nn.Linear(
            256,
            num_classes
        )

    )


    return model


def get_vit(num_classes):

    model = timm.create_model(

        "vit_base_patch16_224",

        pretrained=True,

        num_classes=num_classes

    )

    # Disable fused attention where available.
    # This makes attention visualization easier.

    for block in model.blocks:

        if hasattr(block.attn, "fused_attn"):

            block.attn.fused_attn = False


    return model


def get_model(model_name, num_classes):

    model_name = model_name.lower()


    if model_name == "resnet50":

        return get_resnet50(
            num_classes
        )


    elif model_name == "vit":

        return get_vit(
            num_classes
        )


    else:

        raise ValueError(

            f"Unknown model: {model_name}"

        )