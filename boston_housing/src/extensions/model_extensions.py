import os
import keras
import pickle

from keras import Model
from sklearn.base import BaseEstimator


# Note: We explicitly do not use @st.cache_resource here since it destroys functionality on the page train_models.py with the use of None checking
def load_keras_model(file_path: str) -> Model | None:
    return keras.saving.load_model(filepath=file_path) if os.path.isfile(path=file_path) else None

# Note: We explicitly do not use @st.cache_resource here since it destroys functionality on the page train_models.py with the use of None checking
def load_pickle_model(file_path: str) -> BaseEstimator | None:
    if os.path.isfile(path=file_path):
        with open(file_path, 'rb') as file:
            return pickle.load(file=file)
    return None