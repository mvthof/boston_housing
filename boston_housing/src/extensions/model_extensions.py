import os
import streamlit as st
import keras
import pickle

from keras import Model
from typing import Any


def load_keras_model(file_path: str) -> Model | None:
    return keras.saving.load_model(filepath=file_path) if os.path.isfile(path=file_path) else None

def load_pickle_model(file_path: str) -> Any | None:
    if os.path.isfile(path=file_path):
        with open(file_path, 'rb') as file:
            return pickle.load(file=file)
    return None

@st.cache_resource
def get_cached_model(file_path: str, is_keras_model: bool) -> Model | Any | None:
    return load_keras_model(file_path=file_path) if is_keras_model else load_pickle_model(file_path=file_path)