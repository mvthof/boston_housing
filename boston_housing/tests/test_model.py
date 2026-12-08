import os
import tensorflow as tf
import joblib

from src.boston_housing import LINEAR_MODEL_KERAS_FILE_NAME, RELU_MODEL_KERAS_FILE_NAME, STANDARD_SCALER_FILE_NAME
from src.extensions.model_extensions import load_keras_model


def test_linear_model():
    linear_model = load_keras_model(file_path=os.path.abspath(LINEAR_MODEL_KERAS_FILE_NAME))
    assert linear_model is not None
    assert isinstance(linear_model, tf.keras.Model)


def test_relu_model():
    relu_model = load_keras_model(file_path=os.path.abspath(RELU_MODEL_KERAS_FILE_NAME))
    assert relu_model is not None
    assert isinstance(relu_model, tf.keras.Model)
    

def test_standard_scaler():
    standard_scaler = joblib.load(filename=os.path.abspath(STANDARD_SCALER_FILE_NAME))
    assert standard_scaler is not None