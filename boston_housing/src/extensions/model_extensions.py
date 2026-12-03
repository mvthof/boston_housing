import os
import keras

from keras import Model


# Note: We explicitly do not use @st.cache_resource here since it destroys functionality on the page train_models.py with the use of None checking
def load_keras_model(file_path: str) -> Model | None:
    return keras.saving.load_model(filepath=file_path) if os.path.isfile(path=file_path) else None