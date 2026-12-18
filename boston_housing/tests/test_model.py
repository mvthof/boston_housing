import os
import tensorflow as tf
import joblib

from src.boston_housing import (
    STANDARD_SCALER_FILE_NAME,
    LINEAR_MODEL_KERAS_FILE_NAME,
    RELU_MODEL_KERAS_FILE_NAME,
    MLP_MODEL_KERAS_FILE_NAME,
    LINEAR_MODEL_SCIKITLEARN_FILE_NAME,
    LASSO_MODEL_SCIKITLEARN_FILE_NAME,
    RIDGE_MODEL_SCIKITLEARN_FILE_NAME
)
from src.constants import SOURCE_FOLDER_NAME
from src.extensions.model_extensions import load_keras_model, load_pickle_model


def test_standard_scaler() -> None:
    standard_scaler_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, STANDARD_SCALER_FILE_NAME)

    standard_scaler = joblib.load(filename=standard_scaler_file_path)
    
    assert standard_scaler is not None


def test_linear_keras_model() -> None:
    linear_keras_model_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, LINEAR_MODEL_KERAS_FILE_NAME)
    
    model = load_keras_model(file_path=linear_keras_model_file_path)
    
    assert model is not None
    assert isinstance(model, tf.keras.Model)


def test_relu_keras_model() -> None:
    relu_keras_model_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, RELU_MODEL_KERAS_FILE_NAME)
    
    model = load_keras_model(file_path=relu_keras_model_file_path)

    assert model is not None
    assert isinstance(model, tf.keras.Model)


def test_mlp_keras_model() -> None:
    mlp_keras_model_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, MLP_MODEL_KERAS_FILE_NAME)
    
    model = load_keras_model(file_path=mlp_keras_model_file_path)

    assert model is not None
    assert isinstance(model, tf.keras.Model)


def test_linear_scikitlearn_model() -> None:
    linear_scikitlearn_model_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, LINEAR_MODEL_SCIKITLEARN_FILE_NAME)
    
    model = load_pickle_model(file_path=linear_scikitlearn_model_file_path)

    assert model is not None


def test_lasso_scikitlearn_model() -> None:
    lasso_scikitlearn_model_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, LASSO_MODEL_SCIKITLEARN_FILE_NAME)
    
    model = load_pickle_model(file_path=lasso_scikitlearn_model_file_path)

    assert model is not None


def test_ridge_scikitlearn_model() -> None:
    ridge_scikitlearn_model_file_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, RIDGE_MODEL_SCIKITLEARN_FILE_NAME)
    
    model = load_pickle_model(file_path=ridge_scikitlearn_model_file_path)
    
    assert model is not None