import os
import keras


def load_keras_model(file_path: str):
    if os.path.isfile(path=file_path):
        return keras.saving.load_model(filepath=file_path)

    return None