import os
import numpy as np
import streamlit as st
import datetime as datetime
import time
import joblib
import zipfile

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

from boston_housing import execute as train_models
from boston_housing import (
    LINEAR_MODEL_KERAS_FILE_NAME, 
    RELU_MODEL_KERAS_FILE_NAME, 
    MLP_MODEL_KERAS_FILE_NAME,
    STANDARD_SCALER_FILE_NAME, 
    LINEAR_MODEL_SCIKITLEARN_FILE_NAME, 
    RIDGE_MODEL_SCIKITLEARN_FILE_NAME, 
    LASSO_MODEL_SCIKITLEARN_FILE_NAME
)
from constants import (
    DATETIME_STRING_FORMAT, 
    MAIN_CONTENT_WIDTH, 
    LINEAR_MODEL_KERAS_LOSS_PLOT_FILE_PATH,
    MLP_MODEL_KERAS_LOSS_PLOT_FILE_PATH, 
    RELU_MODEL_KERAS_LOSS_PLOT_FILE_PATH, 
    SRC_FOLDER_NAME
)
from extensions.model_extensions import load_keras_model, load_pickle_model
from extensions.logger_extensions import get_logger


METRICS_COUNT = 18
METRIC_COLUMNS_COUNT = 3

MEAN_SQUARED_ERROR_LABEL = "Mean Squared Error"
MEAN_ABSOLUTE_ERROR_LABEL = "Mean Absolute Error"
R_SQUARED_LABEL = "R squared (R2)"

MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER = "Mean Squared Error (MSE) is a machine learning metric that measures the average squared difference between a model's predicted values and the actual values, where lower values indicate better model performance."
MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER = "Mean Absolute Error (MAE) measures the average absolute difference between a model's predictions and the actual values, with lower values indicating more accurate predictions."
R_SQUARED_METRIC_HELP_PARAMETER = "R² (R-squared) measures the proportion of variation in the target variable that is explained by a machine learning model, where 1.0 means perfect prediction and 0.0 means the model explains none of the variance beyond predicting the mean."

DOWNLOAD_MODELS_BUTTON_WIDTH = 131

BOSTON_HOUSING_MODELS_ZIP_FILE_NAME = "boston_housing_models.zip"

ELAPSED_TIME = "elapsed_time"
DISPLAY_ELAPSED_TIME_MESSAGE = "display_elapsed_time_message"
METRICS = "metrics"
DISPLAY_DELETE_SUCCESS_MESSAGE = "display_delete_success_message"


logger = get_logger()

def load_models():    
    standard_scaler = None

    if os.path.isfile(path=os.path.abspath(STANDARD_SCALER_FILE_NAME)):
        standard_scaler = joblib.load(filename=os.path.abspath(STANDARD_SCALER_FILE_NAME))

    logger.info("Loading Keras Models...")

    linear_model_keras = load_keras_model(file_path=os.path.abspath(LINEAR_MODEL_KERAS_FILE_NAME))
    relu_model_keras = load_keras_model(file_path=os.path.abspath(RELU_MODEL_KERAS_FILE_NAME))
    mlp_model_keras = load_keras_model(file_path=os.path.abspath(MLP_MODEL_KERAS_FILE_NAME))

    logger.info("Loading Scikitlearn Models...")

    linear_model_scikitlearn = load_pickle_model(file_path=os.path.abspath(LINEAR_MODEL_SCIKITLEARN_FILE_NAME))
    lasso_model_scikitlearn = load_pickle_model(file_path=os.path.abspath(LASSO_MODEL_SCIKITLEARN_FILE_NAME))
    ridge_model_scikitlearn = load_pickle_model(file_path=os.path.abspath(RIDGE_MODEL_SCIKITLEARN_FILE_NAME))

    return standard_scaler, linear_model_keras, relu_model_keras, mlp_model_keras, linear_model_scikitlearn, lasso_model_scikitlearn, ridge_model_scikitlearn

standard_scaler, linear_model_keras, relu_model_keras, mlp_model_keras, linear_model_scikitlearn, lasso_model_scikitlearn, ridge_model_scikitlearn = load_models()

linear_model_keras_file = None
relu_model_keras_file = None
mlp_model_keras_file = None

linear_model_scikitlearn_file = None
lasso_model_scikitlearn_file = None
ridge_model_scikitlearn_file = None

if ELAPSED_TIME not in st.session_state:
    st.session_state.elapsed_time = None
    
if DISPLAY_ELAPSED_TIME_MESSAGE not in st.session_state:
    st.session_state.display_elapsed_time_message = None

if METRICS not in st.session_state:
    st.session_state.metrics = np.zeros(METRICS_COUNT, dtype=int)

if DISPLAY_DELETE_SUCCESS_MESSAGE not in st.session_state:
    st.session_state.display_delete_success_message = None

st.title("🖥️ Train Boston Housing Machine Learning Models")

models_not_available = (
    linear_model_keras is None 
    and relu_model_keras is None
    and mlp_model_keras is None
    and linear_model_scikitlearn is None
    and lasso_model_scikitlearn is None
    and ridge_model_scikitlearn is None
)

if models_not_available:
    st.warning("No Models have been trained yet! Train the Models!", width=MAIN_CONTENT_WIDTH)

models_available = (
    linear_model_keras is not None 
    and relu_model_keras is not None
    and mlp_model_keras is not None
    and linear_model_scikitlearn is not None
    and lasso_model_scikitlearn is not None
    and ridge_model_scikitlearn is not None
)

if models_available:
    st.info("Models already trained! No action needed.", width=MAIN_CONTENT_WIDTH)

if os.path.isfile(path=LINEAR_MODEL_KERAS_FILE_NAME):
    linear_model_keras_file = Path(LINEAR_MODEL_KERAS_FILE_NAME)

if os.path.isfile(path=RELU_MODEL_KERAS_FILE_NAME):
    relu_model_keras_file = Path(RELU_MODEL_KERAS_FILE_NAME)

if os.path.isfile(path=MLP_MODEL_KERAS_FILE_NAME):
    mlp_model_keras_file = Path(MLP_MODEL_KERAS_FILE_NAME)

if os.path.isfile(path=LINEAR_MODEL_SCIKITLEARN_FILE_NAME):
    linear_model_scikitlearn_file = Path(LINEAR_MODEL_SCIKITLEARN_FILE_NAME)

if os.path.isfile(path=LASSO_MODEL_SCIKITLEARN_FILE_NAME):
    lasso_model_scikitlearn_file = Path(LASSO_MODEL_SCIKITLEARN_FILE_NAME)

if os.path.isfile(path=RIDGE_MODEL_SCIKITLEARN_FILE_NAME):
    ridge_model_scikitlearn_file = Path(RIDGE_MODEL_SCIKITLEARN_FILE_NAME)

model_files_available = (
    linear_model_keras_file is not None 
    and relu_model_keras_file is not None
    and mlp_model_keras_file is not None
    and linear_model_scikitlearn_file is not None
    and lasso_model_scikitlearn_file is not None
    and ridge_model_scikitlearn_file is not None
)

if model_files_available:
    linear_model_keras_file_last_edited_timestamp       = linear_model_keras_file.stat().st_mtime
    relu_model_keras_file_last_edited_timestamp         = relu_model_keras_file.stat().st_mtime
    mlp_model_keras_file_last_edited_timestamp          = mlp_model_keras_file.stat().st_mtime
    linear_model_scikitlearn_file_last_edited_timestamp = linear_model_scikitlearn_file.stat().st_mtime
    lasso_model_scikitlearn_file_last_edited_timestamp  = lasso_model_scikitlearn_file.stat().st_mtime
    ridge_model_scikitlearn_file_last_edited_timestamp  = ridge_model_scikitlearn_file.stat().st_mtime

    linear_model_keras_file_last_edited         = datetime.datetime.fromtimestamp(timestamp=linear_model_keras_file_last_edited_timestamp)
    relu_model_keras_file_last_edited           = datetime.datetime.fromtimestamp(timestamp=relu_model_keras_file_last_edited_timestamp)
    mlp_model_keras_file_last_edited            = datetime.datetime.fromtimestamp(timestamp=mlp_model_keras_file_last_edited_timestamp)
    linear_model_scikitlearn_file_last_edited   = datetime.datetime.fromtimestamp(timestamp=linear_model_scikitlearn_file_last_edited_timestamp)
    lasso_model_scikitlearn_file_last_edited    = datetime.datetime.fromtimestamp(timestamp=lasso_model_scikitlearn_file_last_edited_timestamp)
    ridge_model_scikitlearn_file_last_edited    = datetime.datetime.fromtimestamp(timestamp=ridge_model_scikitlearn_file_last_edited_timestamp)

    linear_model_keras_file_last_edited_date        = linear_model_keras_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    relu_model_keras_file_last_edited_date          = relu_model_keras_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    mlp_model_keras_file_last_edited_date           = mlp_model_keras_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    linear_model_scikitlearn_file_last_edited_date  = linear_model_scikitlearn_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    lasso_model_scikitlearn_file_last_edited_date   = lasso_model_scikitlearn_file_last_edited.strftime(DATETIME_STRING_FORMAT)
    ridge_model_scikitlearn_file_last_edited_date   = ridge_model_scikitlearn_file_last_edited.strftime(DATETIME_STRING_FORMAT)

    st.info(body=f"""
        Models trained on: 
        {linear_model_keras_file_last_edited_date}, 
        {relu_model_keras_file_last_edited_date},
        {mlp_model_keras_file_last_edited_date},
        {linear_model_scikitlearn_file_last_edited_date},
        {lasso_model_scikitlearn_file_last_edited_date},
        {ridge_model_scikitlearn_file_last_edited_date}.
        """, 
        width=MAIN_CONTENT_WIDTH)

@contextmanager
def track_elapsed_time(task_name="Training"):
    start_time = time.perf_counter()
    
    yield
    
    elapsed_time = time.perf_counter() - start_time

    hours, remaining_minutes = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remaining_minutes, 60)
    
    seconds = round(seconds, 4)

    logger.info(f"[{task_name}] Completed in hours: {hours}, minutes: {minutes} and seconds: {seconds}.")

    st.session_state.elapsed_time = np.array([
        [hours, minutes, seconds]
    ])

    st.session_state.display_elapsed_time_message = True

train_models_button = st.button(
    label="Train Models", 
    width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if train_models_button:
    with st.spinner("Training Models..."), track_elapsed_time("Training Models"):
        linear_model_keras_mean_squared_error, linear_model_keras_mean_absolute_error, linear_model_keras_r2_score, relu_model_keras_mean_squared_error, relu_model_keras_mean_absolute_error, relu_model_keras_r2_score, mlp_model_keras_mean_squared_error, mlp_model_keras_mean_absolute_error, mlp_model_keras_r2_score, linear_scikitlearn_model_mean_squared_error, linear_model_scikitlearn_mean_absolute_error, linear_model_scikitlearn_r2_score, lasso_model_scikitlearn_mean_squared_error, lasso_model_scikitlearn_mean_absolute_error, lasso_model_scikitlearn_r2_score, ridge_model_scikitlearn_mean_squared_error, ridge_model_scikitlearn_mean_absolute_error, ridge_model_scikitlearn_r2_score = train_models()
        
        st.session_state.metrics = np.array([
            round(linear_model_keras_mean_squared_error, 6), round(linear_model_keras_mean_absolute_error, 6), round(linear_model_keras_r2_score, 6),
            round(relu_model_keras_mean_squared_error, 6), round(relu_model_keras_mean_absolute_error, 6), round(relu_model_keras_r2_score, 6),
            round(mlp_model_keras_mean_squared_error, 6), round(mlp_model_keras_mean_absolute_error, 6), round(mlp_model_keras_r2_score, 6),
            round(linear_scikitlearn_model_mean_squared_error, 6), round(linear_model_scikitlearn_mean_absolute_error, 6), round(linear_model_scikitlearn_r2_score, 6),
            round(lasso_model_scikitlearn_mean_squared_error, 6), round(lasso_model_scikitlearn_mean_absolute_error, 6), round(lasso_model_scikitlearn_r2_score, 6),
            round(ridge_model_scikitlearn_mean_squared_error, 6), round(ridge_model_scikitlearn_mean_absolute_error, 6), round(ridge_model_scikitlearn_r2_score, 6),
        ])
        
        st.success(
            body=f"""
            Trained Models: 
            {LINEAR_MODEL_KERAS_FILE_NAME},
            {RELU_MODEL_KERAS_FILE_NAME},
            {MLP_MODEL_KERAS_FILE_NAME},
            {LINEAR_MODEL_SCIKITLEARN_FILE_NAME},
            {LASSO_MODEL_SCIKITLEARN_FILE_NAME},
            {RIDGE_MODEL_SCIKITLEARN_FILE_NAME} successfully!
            """,
            width=MAIN_CONTENT_WIDTH)

if st.session_state.display_elapsed_time_message:
    st.info(f"""
        Trained Models in hours: {st.session_state.elapsed_time[0][0]},
        minutes: {st.session_state.elapsed_time[0][1]} and 
        seconds: {st.session_state.elapsed_time[0][2]}.
        """, 
        width=MAIN_CONTENT_WIDTH)
    
    st.session_state.display_elapsed_time_message = False
    
    time.sleep(5.00)
    
    st.rerun()

@st.dialog(title="Model Metrics Overview", width="large", dismissible=True)
def view_metrics_dialog() -> None:
    st.space("xxsmall")

    tab_choice = st.segmented_control(
        label=None,
        options=[
            "Metrics", 
            "Linear Keras Model Loss Visualization", 
            "RELU Keras Model Loss Visualization",
            "MLP Keras Model Loss Visualization",
            "Scikitlearn Models Loss Visualization"
        ],
        default="Metrics")

    if tab_choice == "Metrics":
        metric_indexes = np.arange(0, METRICS_COUNT).reshape(-1, METRIC_COLUMNS_COUNT)

        machine_learning_model_texts = [
            "**Linear Model** (Keras - Model", 
            "**RELU Model** (Keras - Model",
            "**MLP Model** (Keras - Model",
            "**Linear Model** (Scikitlearn - Model",
            "**Lasso Model** (Scikitlearn - Model",
            "**Ridge Model** (Scikitlearn - Model"
        ]

        if len(metric_indexes) != len(machine_learning_model_texts):
            st.error("Setup is incomplete for loading Model Metrics.")
            st.stop()

        metric_labels = [
            MEAN_SQUARED_ERROR_LABEL,
            MEAN_ABSOLUTE_ERROR_LABEL,
            R_SQUARED_LABEL
        ]

        help_parameters = [
            MEAN_SQUARED_ERROR_METRIC_HELP_PARAMETER,
            MEAN_ABSOLUTE_ERROR_METRIC_HELP_PARAMETER,
            R_SQUARED_METRIC_HELP_PARAMETER
        ]

        if len(metric_labels) and len(help_parameters) != METRIC_COLUMNS_COUNT:
            st.error("Setup is incomplete for loading Model Metrics.")
            st.stop()

        for index_i in range(len(machine_learning_model_texts)):
            st.markdown(f"#### {machine_learning_model_texts[index_i]} #{index_i + 1})")

            columns = st.columns(METRIC_COLUMNS_COUNT)

            for index_j in range(len(metric_indexes[index_i])):
                with columns[index_j]:
                    st.metric(
                        label=metric_labels[index_j], 
                        value=st.session_state.metrics[metric_indexes[index_i][index_j]], 
                        help=help_parameters[index_j])

        st.space("xxsmall")

    if tab_choice == "Linear Keras Model Loss Visualization":
        linear_keras_model_loss_visulization_full_path = os.path.abspath(LINEAR_MODEL_KERAS_LOSS_PLOT_FILE_PATH)

        linear_keras_model_loss_visulization_full_path = linear_keras_model_loss_visulization_full_path.replace(os.sep + SRC_FOLDER_NAME, "") 
        
        st.image(linear_keras_model_loss_visulization_full_path, width="content")

    if tab_choice == "RELU Keras Model Loss Visualization":
        relu_keras_model_loss_visulization_full_path = os.path.abspath(RELU_MODEL_KERAS_LOSS_PLOT_FILE_PATH)

        relu_keras_model_loss_visulization_full_path = relu_keras_model_loss_visulization_full_path.replace(os.sep + SRC_FOLDER_NAME, "") 
        
        st.image(relu_keras_model_loss_visulization_full_path, width="content")

    if tab_choice == "MLP Keras Model Loss Visualization":
        mlp_keras_model_loss_visulization_full_path = os.path.abspath(MLP_MODEL_KERAS_LOSS_PLOT_FILE_PATH)

        mlp_keras_model_loss_visulization_full_path = mlp_keras_model_loss_visulization_full_path.replace(os.sep + SRC_FOLDER_NAME, "") 
        
        st.image(mlp_keras_model_loss_visulization_full_path, width="content")

    if tab_choice == "Scikitlearn Models Loss Visualization":
        st.write("Scikitlearn doesn't support a per epoch Loss visualization.")
        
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
        yes_button = st.button(
            label="Yes", 
            width=100)

        if yes_button:
            logger.info("User deleted all Models.")

            os.remove(path=STANDARD_SCALER_FILE_NAME) 
            os.remove(path=LINEAR_MODEL_KERAS_FILE_NAME)
            os.remove(path=RELU_MODEL_KERAS_FILE_NAME)
            os.remove(path=MLP_MODEL_KERAS_FILE_NAME)   
            os.remove(path=LINEAR_MODEL_SCIKITLEARN_FILE_NAME)
            os.remove(path=LASSO_MODEL_SCIKITLEARN_FILE_NAME)
            os.remove(path=RIDGE_MODEL_SCIKITLEARN_FILE_NAME)

            st.session_state.display_delete_success_message = True
            
            st.rerun()

    with columns[1]:
        no_button = st.button(
            label="No", 
            width=100)

        if no_button:
            st.rerun()

def create_model_zip() -> BytesIO:
    zip_buffer = BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.write(STANDARD_SCALER_FILE_NAME)
        zip_file.write(LINEAR_MODEL_KERAS_FILE_NAME)
        zip_file.write(RELU_MODEL_KERAS_FILE_NAME)
        zip_file.write(MLP_MODEL_KERAS_FILE_NAME)
        zip_file.write(LINEAR_MODEL_SCIKITLEARN_FILE_NAME)
        zip_file.write(LASSO_MODEL_SCIKITLEARN_FILE_NAME)
        zip_file.write(RIDGE_MODEL_SCIKITLEARN_FILE_NAME)

    zip_buffer.seek(0)

    return zip_buffer

model_and_files_available = (
    linear_model_keras_file is not None 
    and relu_model_keras_file is not None
    and mlp_model_keras_file is not None
    and linear_model_scikitlearn_file is not None 
    and lasso_model_scikitlearn_file is not None
    and ridge_model_scikitlearn_file is not None 
    and standard_scaler is not None
)

zip_data = (
    create_model_zip().getvalue() if model_and_files_available else b""
)

download_button = st.download_button(
    label="Download Models",
    data=zip_data,
    file_name=BOSTON_HOUSING_MODELS_ZIP_FILE_NAME,
    mime="application/zip",
    disabled=not model_and_files_available,
    help="Train Models to enable",
    width="content"
)

if download_button:
    st.success("Downloaded all models successfully!", width=MAIN_CONTENT_WIDTH)

delete_models_button = st.button(
    label="Delete Models", 
    width=DOWNLOAD_MODELS_BUTTON_WIDTH)

if delete_models_button:
    models_available = (
        linear_model_keras is not None 
        and relu_model_keras is not None
        and mlp_model_keras is not None
        and linear_model_scikitlearn is not None
        and lasso_model_scikitlearn is not None
        and ridge_model_scikitlearn is not None
        and standard_scaler is not None
    )
    
    if models_available:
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