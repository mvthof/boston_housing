import os
import streamlit as st
import keras

from keras import Model


@st.cache_resource
def load_keras_model(file_path: str) -> Model | None:
    return keras.saving.load_model(filepath=file_path) if os.path.isfile(path=file_path) else None