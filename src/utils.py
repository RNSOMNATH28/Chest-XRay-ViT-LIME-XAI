import os
import random
import json

import numpy as np
import torch

from config import (
    MODEL_DIR,
    OUTPUT_DIR,
    PLOT_DIR,
    RESULT_DIR,
    EXPLANATION_DIR
)


def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


def create_directories():

    directories = [

        MODEL_DIR,
        OUTPUT_DIR,
        PLOT_DIR,
        RESULT_DIR,
        EXPLANATION_DIR

    ]

    for directory in directories:

        os.makedirs(
            directory,
            exist_ok=True
        )


def save_json(data, path):

    with open(path, "w") as file:

        json.dump(
            data,
            file,
            indent=4
        )