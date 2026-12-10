import os
import numpy as np
import streamlit as st
import datetime as datetime
import time
import joblib
import zipfile
import pickle

from io import BytesIO
from pathlib import Path

from boston_housing import execute as train_models
from boston_housing import LINEAR_MODEL_KERAS_FILE_NAME, RELU_MODEL_KERAS_FILE_NAME, STANDARD_SCALER_FILE_NAME, LINEAR_MODEL_SCIKITLEARN_FILE_NAME, RIDGE_MODEL_SCIKITLEARN_FILE_NAME, LASSO_MODEL_SCIKITLEARN_FILE_NAME
from constants import DATETIME_STRING_FORMAT, MAIN_CONTENT_WIDTH
from extensions.model_extensions import load_keras_model
from extensions.logger_extensions import get_logger


METRICS_COUNT = 15

MEAN_SQUARED_ERROR_LABEL = "Mean Squared Error"
MEAN_ABSOLUTE_ERROR_LABEL = "Mean Absolute Error"
R_SQUARED_LABEL = "R squared (R2)"

MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER = "Mean Squared Error (MSE) is a machine learning metric that measures the average squared difference between a model's predicted values and the actual values, where lower values indicate better model performance."
MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER = "Mean Absolute Error (MAE) measures the average absolute difference between a model's predictions and the actual values, with lower values indicating more accurate predictions."
R_SQUARED_METRIC_HELP_PARAMETER = "R² (R-squared) measures the proportion of variation in the target variable that is explained by a machine learning model, where 1.0 means perfect prediction and 0.0 means the model explains none of the variance beyond predicting the mean."

METRICS = "metrics"
DISPLAY_DELETE_SUCCESS_MESSAGE = "display_delete_success_message"

DOWNLOAD_MODELS_BUTTON_WIDTH = 131

BOSTON_HOUSING_MODELS_ZIP_FILE_NAME = "boston_housing_models.zip"

logger = get_logger()

linear_keras_model = load_keras_model(file_path=os.path.abspath(LINEAR_MODEL_KERAS_FILE_NAME))
relu_keras_model = load_keras_model(file_path=os.path.abspath(RELU_MODEL_KERAS_FILE_NAME))

standard_scaler = None

if os.path.isfile(path=os.path.abspath(STANDARD_SCALER_FILE_NAME)):
    standard_scaler = joblib.load(filename=os.path.abspath(STANDARD_SCALER_FILE_NAME))

linear_scikitlearn_model = None
lasso_scikitlearn_model = None
ridge_scikitlearn_model = None

if os.path.isfile(path=os.path.abspath(LINEAR_MODEL_SCIKITLEARN_FILE_NAME)):
    with open(LINEAR_MODEL_SCIKITLEARN_FILE_NAME, 'rb') as file:
        linear_scikitlearn_model = pickle.load(file=file)

if os.path.isfile(path=os.path.abspath(LASSO_MODEL_SCIKITLEARN_FILE_NAME)):
    with open(LASSO_MODEL_SCIKITLEARN_FILE_NAME, 'rb') as file:
        lasso_scikitlearn_model = pickle.load(file=file)

if os.path.isfile(path=os.path.abspath(RIDGE_MODEL_SCIKITLEARN_FILE_NAME)):
    with open(RIDGE_MODEL_SCIKITLEARN_FILE_NAME, 'rb') as file:
        ridge_scikitlearn_model = pickle.load(file=file)

linear_keras_model_file = None
relu_keras_model_file = None
linear_scikitlearn_model_file = None
lasso_scikitlearn_model_file = None
ridge_scikitlearn_model_file = None

if METRICS not in st.session_state:
    st.session_state.metrics = np.zeros(METRICS_COUNT, dtype=int)

if DISPLAY_DELETE_SUCCESS_MESSAGE not in st.session_state:
    st.session_state.display_delete_success_message = None

st.title("🖥️ Train Boston Housing Machine Learning Models")

models_not_available = (
    linear_keras_model is None 
    and relu_keras_model is None
    and linear_scikitlearn_model is None
    and lasso_scikitlearn_model is None
    and ridge_scikitlearn_model is None
)

if models_not_available:
    st.warning("No Models have been trained yet! Train the Models!", width=MAIN_CONTENT_WIDTH)

models_available = (
    linear_keras_model is not None 
    and relu_keras_model is not None
    and linear_scikitlearn_model is not None
    and lasso_scikitlearn_model is not None
    and ridge_scikitlearn_model is not None
)

if models_available:
    st.info("Models already trained! No action needed.", width=MAIN_CONTENT_WIDTH)

if os.path.isfile(path=LINEAR_MODEL_KERAS_FILE_NAME):
    linear_keras_model_file = Path(LINEAR_MODEL_KERAS_FILE_NAME)

if os.path.isfile(path=RELU_MODEL_KERAS_FILE_NAME):
    relu_keras_model_file = Path(RELU_MODEL_KERAS_FILE_NAME)

if os.path.isfile(path=LINEAR_MODEL_SCIKITLEARN_FILE_NAME):
    linear_scikitlearn_model_file = Path(LINEAR_MODEL_SCIKITLEARN_FILE_NAME)

if os.path.isfile(path=LASSO_MODEL_SCIKITLEARN_FILE_NAME):
    lasso_scikitlearn_model_file = Path(LASSO_MODEL_SCIKITLEARN_FILE_NAME)

if os.path.isfile(path=RIDGE_MODEL_SCIKITLEARN_FILE_NAME):
    ridge_scikitlearn_model_file = Path(RIDGE_MODEL_SCIKITLEARN_FILE_NAME)

model_files_available = (
    linear_keras_model_file is not None 
    and relu_keras_model_file is not None
    and linear_scikitlearn_model_file is not None
    and lasso_scikitlearn_model_file is not None
    and ridge_scikitlearn_model_file is not None
)

if model_files_available:
    linear_keras_model_file_last_edited_timestamp =         linear_keras_model_file.stat().st_mtime
    relu_keras_model_file_last_edited_timestamp =           relu_keras_model_file.stat().st_mtime
    linear_scikitlearn_model_file_last_edited_timestamp =   linear_scikitlearn_model_file.stat().st_mtime
    lasso_scikitlearn_model_file_last_edited_timestamp =    lasso_scikitlearn_model_file.stat().st_mtime
    ridge_scikitlearn_model_file_last_edited_timestamp =    ridge_scikitlearn_model_file.stat().st_mtime

    linear_keras_model_file_last_edited =           datetime.datetime.fromtimestamp(timestamp=linear_keras_model_file_last_edited_timestamp)
    relu_keras_model_file_last_edited =             datetime.datetime.fromtimestamp(timestamp=relu_keras_model_file_last_edited_timestamp)
    linear_scikitlearn_model_file_last_edited =     datetime.datetime.fromtimestamp(timestamp=linear_scikitlearn_model_file_last_edited_timestamp)
    lasso_scikitlearn_model_file_last_edited =      datetime.datetime.fromtimestamp(timestamp=lasso_scikitlearn_model_file_last_edited_timestamp)
    ridge_scikitlearn_model_file_last_edited =      datetime.datetime.fromtimestamp(timestamp=ridge_scikitlearn_model_file_last_edited_timestamp)

    linear_keras_model_file_last_edited_date =          linear_keras_model_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    relu_keras_model_file_last_edited_date =            relu_keras_model_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    linear_scikitlearn_model_file_last_edited_date =    linear_scikitlearn_model_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    lasso_scikitlearn_model_file_last_edited_date =     lasso_scikitlearn_model_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    ridge_scikitlearn_model_file_last_edited_date =     ridge_scikitlearn_model_file_last_edited.strftime(DATETIME_STRING_FORMAT)

    st.info(
        body=f"""
            Models last trained on: 
            {linear_keras_model_file_last_edited_date}, 
            {relu_keras_model_file_last_edited_date},
            {linear_scikitlearn_model_file_last_edited_date},
            {lasso_scikitlearn_model_file_last_edited_date},
            {ridge_scikitlearn_model_file_last_edited_date}.
        """, 
        width=MAIN_CONTENT_WIDTH)

train_models_button = st.button(
    label="Train Models", 
    width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if train_models_button:
    with st.spinner("Training Models..."):
        linear_keras_model_mean_squared_error, linear_keras_model_mean_absolute_error, linear_r2_score_keras, relu_keras_model_mean_squared_error, relu_keras_model_mean_absolute_error, relu_r2_score_keras, linear_scikitlearn_model_mean_squared_error, linear_scikitlearn_model_mean_absolute_error, linear_r2_score_scikitlearn, lasso_scikitlearn_model_mean_squared_error, lasso_scikitlearn_model_mean_absolute_error, lasso_r2_score_scikitlearn, ridge_scikitlearn_model_mean_squared_error, ridge_scikitlearn_model_mean_absolute_error, ridge_r2_score_scikitlearn = train_models()    
        
        st.session_state.metrics = np.array([
            round(linear_keras_model_mean_squared_error, 6), round(linear_keras_model_mean_absolute_error, 6), round(linear_r2_score_keras, 6),
            round(relu_keras_model_mean_squared_error, 6), round(relu_keras_model_mean_absolute_error, 6), round(relu_r2_score_keras, 6),
            round(linear_scikitlearn_model_mean_squared_error, 6), round(linear_scikitlearn_model_mean_absolute_error, 6), round(linear_r2_score_scikitlearn, 6),
            round(lasso_scikitlearn_model_mean_squared_error, 6), round(lasso_scikitlearn_model_mean_absolute_error, 6), round(lasso_r2_score_scikitlearn, 6),
            round(ridge_scikitlearn_model_mean_squared_error, 6), round(ridge_scikitlearn_model_mean_absolute_error, 6), round(ridge_r2_score_scikitlearn, 6),
        ])
        
        st.success(
            body=f"""
            Trained Models: {LINEAR_MODEL_KERAS_FILE_NAME},
            {RELU_MODEL_KERAS_FILE_NAME},
            {LINEAR_MODEL_SCIKITLEARN_FILE_NAME},
            {LASSO_MODEL_SCIKITLEARN_FILE_NAME},
            {RIDGE_MODEL_SCIKITLEARN_FILE_NAME}. successfully!
            """, 
            width=MAIN_CONTENT_WIDTH)

@st.dialog(title="Metrics Model Overview", width="large", dismissible=True)
def view_metrics_dialog() -> None:
    st.space("xxsmall")

    st.write("**Linear Model** (Keras - Model #1)")

    columns = st.columns(3)

    with columns[0]:
        st.metric(label=MEAN_SQUARED_ERROR_LABEL, value=st.session_state.metrics[0], help=MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER)

    with columns[1]:
        st.metric(label=MEAN_ABSOLUTE_ERROR_LABEL, value=st.session_state.metrics[1], help=MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER)

    with columns[2]:
        st.metric(label=R_SQUARED_LABEL, value=st.session_state.metrics[2], help=R_SQUARED_METRIC_HELP_PARAMETER)

    st.write("**RELU Model** (Keras - Model #2)")

    columns = st.columns(3)

    with columns[0]:
        st.metric(label=MEAN_SQUARED_ERROR_LABEL, value=st.session_state.metrics[3], help=MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER)

    with columns[1]:
        st.metric(label=MEAN_ABSOLUTE_ERROR_LABEL, value=st.session_state.metrics[4], help=MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER)

    with columns[2]:
        st.metric(label=R_SQUARED_LABEL, value=st.session_state.metrics[5], help=R_SQUARED_METRIC_HELP_PARAMETER)

    st.write("**Linear Model** (Scikitlearn - Model #3)")

    columns = st.columns(3)

    with columns[0]:
        st.metric(label=MEAN_SQUARED_ERROR_LABEL, value=st.session_state.metrics[6], help=MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER)

    with columns[1]:
        st.metric(label=MEAN_ABSOLUTE_ERROR_LABEL, value=st.session_state.metrics[7], help=MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER)

    with columns[2]:
        st.metric(label=R_SQUARED_LABEL, value=st.session_state.metrics[8], help=R_SQUARED_METRIC_HELP_PARAMETER)

    st.write("**Lasso Model** (Scikitlearn - Model #4)")

    columns = st.columns(3)

    with columns[0]:
        st.metric(label=MEAN_SQUARED_ERROR_LABEL, value=st.session_state.metrics[9], help=MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER)

    with columns[1]:
        st.metric(label=MEAN_ABSOLUTE_ERROR_LABEL, value=st.session_state.metrics[10], help=MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER)

    with columns[2]:
        st.metric(label=R_SQUARED_LABEL, value=st.session_state.metrics[11], help=R_SQUARED_METRIC_HELP_PARAMETER)

    st.write("**Ridge Model** (Scikitlearn - Model #5)")

    columns = st.columns(3)

    with columns[0]:
        st.metric(label=MEAN_SQUARED_ERROR_LABEL, value=st.session_state.metrics[12], help=MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER)

    with columns[1]:
        st.metric(label=MEAN_ABSOLUTE_ERROR_LABEL, value=st.session_state.metrics[13], help=MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER)

    with columns[2]:
        st.metric(label=R_SQUARED_LABEL, value=st.session_state.metrics[14], help=R_SQUARED_METRIC_HELP_PARAMETER)

    st.space("xxsmall")
        
metrics_is_not_empty = np.any(st.session_state.metrics != 0)

view_metrics_button = st.button(
    label="View Metrics",
    disabled=not metrics_is_not_empty,
    help="Train Models to enable",
    width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if view_metrics_button:
    view_metrics_dialog()

@st.dialog(title="Confirmation Needed For Delete Action", width="small", dismissible=True)
def delete_models_confirmation_dialog() -> None:
    st.write("Are you sure you want to delete all the trained Models?")
    
    st.space("small")
   
    columns = st.columns(2)

    with columns[0]:
        yes_button = st.button(label="Yes", width=100)

        if yes_button:
            logger.info("User deleted all Models.")

            os.remove(path=LINEAR_MODEL_KERAS_FILE_NAME)
            os.remove(path=RELU_MODEL_KERAS_FILE_NAME)
            os.remove(path=STANDARD_SCALER_FILE_NAME)
            os.remove(path=LINEAR_MODEL_SCIKITLEARN_FILE_NAME)
            os.remove(path=LASSO_MODEL_SCIKITLEARN_FILE_NAME)
            os.remove(path=RIDGE_MODEL_SCIKITLEARN_FILE_NAME)

            st.session_state.display_delete_success_message = True
            
            st.rerun()

    with columns[1]:
        no_button = st.button(label="No", width=100)

        if no_button:
            st.rerun()

def create_model_zip():
    zip_buffer = BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.write(LINEAR_MODEL_KERAS_FILE_NAME)
        zip_file.write(RELU_MODEL_KERAS_FILE_NAME)
        zip_file.write(STANDARD_SCALER_FILE_NAME)
        zip_file.write(LINEAR_MODEL_SCIKITLEARN_FILE_NAME)
        zip_file.write(LASSO_MODEL_SCIKITLEARN_FILE_NAME)
        zip_file.write(RIDGE_MODEL_SCIKITLEARN_FILE_NAME)

    zip_buffer.seek(0)

    return zip_buffer

models_available = (
    linear_keras_model_file is not None 
    and relu_keras_model_file is not None 
    and standard_scaler is not None
    and linear_scikitlearn_model_file is not None
    and lasso_scikitlearn_model_file is not None
    and ridge_scikitlearn_model_file is not None
)

zip_data = create_model_zip().getvalue() if models_available else b""

download_button = st.download_button(
    label="Download Models",
    data=zip_data,
    file_name=BOSTON_HOUSING_MODELS_ZIP_FILE_NAME,
    mime="application/zip",
    disabled=not models_available,
    help="Train Models to enable",
    width="content"
)

if download_button:
    st.success("Downloaded all models successfully!", width=MAIN_CONTENT_WIDTH)

delete_models_button = st.button(label="Delete Models", width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if delete_models_button:
    files_and_models_available = (
        linear_keras_model_file is not None 
        and relu_keras_model_file is not None 
        and standard_scaler is not None
        and linear_scikitlearn_model_file is not None
        and lasso_scikitlearn_model_file is not None
        and ridge_scikitlearn_model_file is not None
    )
    
    if files_and_models_available:
        delete_models_confirmation_dialog()

if st.session_state.display_delete_success_message:
    st.success(f"Deleted all Models successfully!", width=MAIN_CONTENT_WIDTH)
    
    st.session_state.display_delete_success_message = False
    
    time.sleep(2.00)
    
    st.rerun()

clear_cache_button = st.button(label="Clear Cache", width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if clear_cache_button:
    st.session_state.clear()

refresh_button = st.button(label="Refresh", width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if refresh_button:
    st.rerun()