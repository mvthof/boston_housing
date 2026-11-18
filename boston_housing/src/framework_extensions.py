import os
import keras

from keras import Model
from typing import Optional


def load_keras_model(file_path: str) -> Optional[Model]:
    if os.path.isfile(path=file_path):
        return keras.saving.load_model(filepath=file_path)

    return None