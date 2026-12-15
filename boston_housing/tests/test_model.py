import os
import tensorflow as tf
import joblib

from src.boston_housing import (
    STANDARD_SCALER_FILE_NAME, 
    LINEAR_MODEL_KERAS_FILE_NAME, 
    RELU_MODEL_KERAS_FILE_NAME, 
    LINEAR_MODEL_SCIKITLEARN_FILE_NAME, 
    LASSO_MODEL_SCIKITLEARN_FILE_NAME, 
    RIDGE_MODEL_SCIKITLEARN_FILE_NAME
)
from src.extensions.model_extensions import load_keras_model, load_pickle_model


def test_standard_scaler():
    standard_scaler = joblib.load(filename=os.path.abspath(STANDARD_SCALER_FILE_NAME))
    assert standard_scaler is not None


def test_linear_keras_model():
    model = load_keras_model(file_path=os.path.abspath(LINEAR_MODEL_KERAS_FILE_NAME))
    assert model is not None
    assert isinstance(model, tf.keras.Model)


def test_relu_keras_model():
    model = load_keras_model(file_path=os.path.abspath(RELU_MODEL_KERAS_FILE_NAME))
    assert model is not None
    assert isinstance(model, tf.keras.Model)


def test_linear_scikitlearn_model():
    model = load_pickle_model(file_path=os.path.abspath(LINEAR_MODEL_SCIKITLEARN_FILE_NAME))
    assert model is not None


def test_lasso_scikitlearn_model():
    model = load_pickle_model(file_path=os.path.abspath(LASSO_MODEL_SCIKITLEARN_FILE_NAME))
    assert model is not None


def test_ridge_scikitlearn_model():
    model = load_pickle_model(file_path=os.path.abspath(RIDGE_MODEL_SCIKITLEARN_FILE_NAME))
    assert model is not None