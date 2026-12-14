import os
import streamlit as st
import keras
import pickle

from keras import Model


# Note: We explicitly do not use @st.cache_resource here since it destroys functionality on the page train_models.py while checking for None
def load_keras_model(file_path: str) -> Model | None:
    return keras.saving.load_model(filepath=file_path) if os.path.isfile(path=file_path) else None

# Note: We explicitly do not use @st.cache_resource here since it destroys functionality on the page train_models.py while checking for None
def load_pickle_model(file_path: str):
    if os.path.isfile(path=file_path):
        with open(file_path, 'rb') as file:
            return pickle.load(file=file)
    return None

# Note: We explicitly use @st.cache_resource here since it doesn't destroy functionality on the page predictions.py while checking for None
@st.cache_resource
def get_cached_model(file_path: str, is_keras_model: bool):
    return load_keras_model(file_path=file_path) if is_keras_model else load_pickle_model(file_path=file_path)