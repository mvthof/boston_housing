import os
import streamlit as st
import numpy as np
import pandas as pd
import joblib

from boston_housing import (
    STANDARD_SCALER_FILE_NAME, 
    LINEAR_MODEL_KERAS_FILE_NAME, 
    RELU_MODEL_KERAS_FILE_NAME,
    MLP_MODEL_KERAS_FILE_NAME,
    LINEAR_MODEL_SCIKITLEARN_FILE_NAME, 
    LASSO_MODEL_SCIKITLEARN_FILE_NAME, 
    RIDGE_MODEL_SCIKITLEARN_FILE_NAME
)
from constants import (
    SOURCE_FOLDER_NAME, 
    FEEDBACK_DATA_FILE_PATH, 
    MAIN_CONTENT_WIDTH
)
from extensions.model_extensions import get_cached_model
from extensions.logger_extensions import get_logger


SELECT_MACHINE_LEARNING_MODEL_LABEL = "Choose Machine Learning Model"

LINEAR_MACHINE_LEARNING_MODEL_KERAS = "Linear Model (Keras)"
RELU_MACHINE_LEARNING_MODEL_KERAS = "RELU Model (Keras)"
MLP_MACHINE_LEARNING_MODEL_KERAS = "MLP Model (Keras)"

LINEAR_MACHINE_LEARNING_MODEL_SCIKITLEARN = "Linear Model (Scikitlearn)"
LASSO_MACHINE_LEARNING_MODEL_SCIKITLEARN = "Lasso Model (Scikitlearn)"
RIDGE_MACHINE_LEARNING_MODEL_SCIKITLEARN = "Ridge Model (Scikitlearn)"

GENERATE_PREDICTION_BUTTON_WIDTH = 150

REASON_COMMENT_MAXIMUM_LENGTH = 150


logger = get_logger()

def load_models():    
    standard_scaler = None

    if os.path.isfile(path=os.path.abspath(STANDARD_SCALER_FILE_NAME)):
        standard_scaler = joblib.load(filename=os.path.abspath(STANDARD_SCALER_FILE_NAME))

    logger.info("Getting Cached Keras Models...")

    linear_model_keras = get_cached_model(file_path=os.path.abspath(LINEAR_MODEL_KERAS_FILE_NAME), is_keras_model=True)
    relu_model_keras = get_cached_model(file_path=os.path.abspath(RELU_MODEL_KERAS_FILE_NAME), is_keras_model=True)
    mlp_model_keras = get_cached_model(file_path=os.path.abspath(MLP_MODEL_KERAS_FILE_NAME), is_keras_model=True)

    logger.info("Getting Cached Scikitlearn Models...")

    linear_model_scikitlearn = get_cached_model(file_path=os.path.abspath(LINEAR_MODEL_SCIKITLEARN_FILE_NAME), is_keras_model=False)
    lasso_model_scikitlearn = get_cached_model(file_path=os.path.abspath(LASSO_MODEL_SCIKITLEARN_FILE_NAME), is_keras_model=False)
    ridge_model_scikitlearn = get_cached_model(file_path=os.path.abspath(RIDGE_MODEL_SCIKITLEARN_FILE_NAME), is_keras_model=False)

    return standard_scaler, linear_model_keras, relu_model_keras, mlp_model_keras, linear_model_scikitlearn, lasso_model_scikitlearn, ridge_model_scikitlearn

standard_scaler, linear_model_keras, relu_model_keras, mlp_model_keras, linear_model_scikitlearn, lasso_model_scikitlearn, ridge_model_scikitlearn = load_models()

DEFAULT_FORM_VALUE = 0.0
FORM_STEP_VALUE = 1.0

FLOAT_PRECISION_FORMAT = "%.9f"

MINIMUM_INPUT_VALUE = 0.0
MAXIMUM_INPUT_VALUE = 10000.0

DEFAULT_HOUSE_PRICE = 5000.0

LOW_PRICE_RANGE = 0.0
AVERAGE_PRICE_RANGE = 25000.0
HIGH_PRICE_RANGE = 80000.0

AVERAGE_PRICE_RANGE_MINUS = AVERAGE_PRICE_RANGE - 0.01
HIGH_PRICE_RANGE_MINUS = HIGH_PRICE_RANGE - 0.01

FORM_INPUT_DATA = "form_input_data"
PREDICTION_PRICE_ROUNDED = "prediction_price_rounded"
MACHINE_LEARNING_MODEL = "machine_learning_model"
DISPLAY_PREDICTION_INFO_MESSAGE = "display_prediction_info_message"


if FORM_INPUT_DATA not in st.session_state:
    st.session_state.form_input_data = None

if PREDICTION_PRICE_ROUNDED not in st.session_state:
    st.session_state.prediction_price_rounded = None

if MACHINE_LEARNING_MODEL not in st.session_state:
    st.session_state.machine_learning_model = None

if DISPLAY_PREDICTION_INFO_MESSAGE not in st.session_state:
    st.session_state.display_prediction_info_message = None

@st.fragment
def input_features_form() -> None:
    with st.form(key="input_features_form", clear_on_submit=False, border=False, width=MAIN_CONTENT_WIDTH):
        first_input = st.number_input(label="CRIM", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Per capita crime rate by town", format=FLOAT_PRECISION_FORMAT, key="first_input", width=MAIN_CONTENT_WIDTH)
        
        second_input = st.number_input(label="ZN", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Proportion of residential land zoned for lots over 25.000 square feet", format=FLOAT_PRECISION_FORMAT, key="second_input", width=MAIN_CONTENT_WIDTH)
        
        third_input = st.number_input(label="INDUS", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Proportion of non-retail business acres per town", format=FLOAT_PRECISION_FORMAT, key="third_input", width=MAIN_CONTENT_WIDTH)
        
        fourth_input = st.number_input(label="CHAS", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Charles river variable", format=FLOAT_PRECISION_FORMAT, key="fourth_input", width=MAIN_CONTENT_WIDTH)
        
        fifth_input = st.number_input(label="NOX", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Nitric oxides concentration (parts per 10 million)", format=FLOAT_PRECISION_FORMAT, key="fifth_input", width=MAIN_CONTENT_WIDTH)
        
        sixth_input = st.number_input(label="RM", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Average number of rooms", format=FLOAT_PRECISION_FORMAT, key="sixth_input", width=MAIN_CONTENT_WIDTH)
        
        seventh_input = st.number_input(label="AGE", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Proportion of owner occupied units built prior to 1940", format=FLOAT_PRECISION_FORMAT, key="seventh_input", width=MAIN_CONTENT_WIDTH)
        
        eighth_input = st.number_input(label="DIS", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Weighted distances to five Boston employment centres", format=FLOAT_PRECISION_FORMAT, key="eighth_input", width=MAIN_CONTENT_WIDTH)
        
        ninth_input = st.number_input(label="RAD", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Index of accessiblity to radial highways", format=FLOAT_PRECISION_FORMAT, key="ninth_input", width=MAIN_CONTENT_WIDTH)
        
        tenth_input = st.number_input(label="TAX", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Full value property tax rate per $10.000", format=FLOAT_PRECISION_FORMAT, key="tenth_input", width=MAIN_CONTENT_WIDTH)
        
        eleventh_input = st.number_input(label="PTRATIO", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Pupil teacher ratio by town", format=FLOAT_PRECISION_FORMAT, key="eleventh_input", width=MAIN_CONTENT_WIDTH)
        
        twelfth_input = st.number_input(label="B", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="1000(Bk - 0.63)^2 where Bk is proportion of part of population by town", format=FLOAT_PRECISION_FORMAT, key="twelfth_input", width=MAIN_CONTENT_WIDTH)   
        
        thirteenth_input = st.number_input(label="LSTAT", value=DEFAULT_FORM_VALUE, step=FORM_STEP_VALUE, help="Lower status of the population", format=FLOAT_PRECISION_FORMAT, key="thirteenth_input", width=MAIN_CONTENT_WIDTH)
    
        selected_model = st.selectbox(
            label=SELECT_MACHINE_LEARNING_MODEL_LABEL, 
            options=[
                LINEAR_MACHINE_LEARNING_MODEL_KERAS, 
                RELU_MACHINE_LEARNING_MODEL_KERAS,
                MLP_MACHINE_LEARNING_MODEL_KERAS,
                LINEAR_MACHINE_LEARNING_MODEL_SCIKITLEARN,
                LASSO_MACHINE_LEARNING_MODEL_SCIKITLEARN,
                RIDGE_MACHINE_LEARNING_MODEL_SCIKITLEARN
            ], 
            width=MAIN_CONTENT_WIDTH)

        generate_prediction_button = st.form_submit_button(
            label="Generate Prediction", 
            width=GENERATE_PREDICTION_BUTTON_WIDTH)

    if generate_prediction_button:
        form_input_data = np.array([[first_input,
                        second_input,
                        third_input,
                        fourth_input, 
                        fifth_input, 
                        sixth_input, 
                        seventh_input, 
                        eighth_input, 
                        ninth_input,
                        tenth_input, 
                        eleventh_input, 
                        twelfth_input,
                        thirteenth_input]])

        st.session_state.form_input_data = form_input_data

        if np.all(form_input_data == 0.0):
            st.error("Form fields can't all be equal to 0.0", width=MAIN_CONTENT_WIDTH)
        elif first_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif first_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif second_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif second_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif third_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif third_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif fourth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif fourth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif fifth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif fifth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif sixth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif sixth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif seventh_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif seventh_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif eighth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif eighth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif ninth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif ninth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif tenth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif tenth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif eleventh_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif eleventh_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif twelfth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif twelfth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif thirteenth_input < MINIMUM_INPUT_VALUE:
            st.error(f"Value can't be less than {MINIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        elif thirteenth_input > MAXIMUM_INPUT_VALUE:
            st.error(f"Value can't be greater than {MAXIMUM_INPUT_VALUE}", width=MAIN_CONTENT_WIDTH)
        else:                    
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
                form_input_data_scaled = standard_scaler.transform(form_input_data)
            
                prediction = None

                if selected_model == LINEAR_MACHINE_LEARNING_MODEL_KERAS:
                    prediction = linear_model_keras.predict(form_input_data_scaled)[0][0] * 1000  
                
                if selected_model == RELU_MACHINE_LEARNING_MODEL_KERAS:
                    prediction = relu_model_keras.predict(form_input_data_scaled)[0][0] * 1000

                if selected_model == MLP_MACHINE_LEARNING_MODEL_KERAS:
                    prediction = mlp_model_keras.predict(form_input_data)[0][0] * 1000

                if selected_model == LINEAR_MACHINE_LEARNING_MODEL_SCIKITLEARN:
                    prediction = linear_model_scikitlearn.predict(form_input_data_scaled)[0] * 1000

                if selected_model == LASSO_MACHINE_LEARNING_MODEL_SCIKITLEARN:
                    prediction = lasso_model_scikitlearn.predict(form_input_data_scaled)[0] * 1000

                if selected_model == RIDGE_MACHINE_LEARNING_MODEL_SCIKITLEARN:
                    prediction = ridge_model_scikitlearn.predict(form_input_data_scaled)[0] * 1000

                machine_learning_model = None

                if selected_model == LINEAR_MACHINE_LEARNING_MODEL_KERAS:
                    machine_learning_model = LINEAR_MACHINE_LEARNING_MODEL_KERAS

                if selected_model == RELU_MACHINE_LEARNING_MODEL_KERAS:
                    machine_learning_model = RELU_MACHINE_LEARNING_MODEL_KERAS

                if selected_model == MLP_MACHINE_LEARNING_MODEL_KERAS:
                    machine_learning_model = MLP_MACHINE_LEARNING_MODEL_KERAS

                if selected_model == LINEAR_MACHINE_LEARNING_MODEL_SCIKITLEARN:
                    machine_learning_model = LINEAR_MACHINE_LEARNING_MODEL_SCIKITLEARN

                if selected_model == LASSO_MACHINE_LEARNING_MODEL_SCIKITLEARN:
                    machine_learning_model = LASSO_MACHINE_LEARNING_MODEL_SCIKITLEARN

                if selected_model == RIDGE_MACHINE_LEARNING_MODEL_SCIKITLEARN:
                    machine_learning_model = RIDGE_MACHINE_LEARNING_MODEL_SCIKITLEARN

                st.session_state.machine_learning_model = machine_learning_model

                st.session_state.form_input_data = np.append(arr=st.session_state.form_input_data, values=machine_learning_model)

                prediction_price_rounded = round(prediction, 2)
            
                # Set house price to default house price since house price can never be 0.0$
                if prediction_price_rounded < 1.0:
                    logger.info("Predicted house price was less than 1 dollar. Prediction house price was set to default $5000.")

                    prediction_price_rounded = DEFAULT_HOUSE_PRICE

                    st.session_state.display_prediction_info_message = True

                if prediction_price_rounded >= 200000:
                    logger.info("Predicted house price was more or equal to 200000 dollars.")

                    st.session_state.display_prediction_info_message = True

                # Set prediction price rounded to string with default $
                st.session_state.form_input_data = np.append(arr=st.session_state.form_input_data, values="$" + str(prediction_price_rounded))

                st.success(f"Estimated House Price: ${prediction_price_rounded:.2f}", width=MAIN_CONTENT_WIDTH)

                house_price_range_text = "Low"

                if prediction_price_rounded >= LOW_PRICE_RANGE and prediction_price_rounded < AVERAGE_PRICE_RANGE:
                    house_price_range_text = "Low"

                if prediction_price_rounded >= AVERAGE_PRICE_RANGE and prediction_price_rounded < HIGH_PRICE_RANGE:
                    house_price_range_text = "Average"

                if prediction_price_rounded >= HIGH_PRICE_RANGE:
                    house_price_range_text = "High"

                st.success(f"Estimated House Price Range: {house_price_range_text}", width=MAIN_CONTENT_WIDTH)

@st.fragment
def feedback_form() -> None:
    with st.form(key="feedback_form", clear_on_submit=True, border=False, width=MAIN_CONTENT_WIDTH):
        st.write("Was the prediction helpful? Please let us know your feedback.")

        feedback_choice = st.radio(
            label="**Option**",
            options=["Correct", "Incorrect", "Unsure"],
            index=0,
            width=MAIN_CONTENT_WIDTH)

        reason_comment = st.text_area(
            label="**Reason**",
            width=MAIN_CONTENT_WIDTH)

        submit_feedback_button = st.form_submit_button(
            label="Submit Feedback", 
            width="content")

    if submit_feedback_button:
        if st.session_state.machine_learning_model is None and st.session_state.prediction_price_rounded is None:
            logger.info("User tried to submit the feedback form before generating a prediction.")
            st.error("First make a prediction above. Then you can submit your feedback.", width=MAIN_CONTENT_WIDTH)
            st.stop()

        if reason_comment != "" and len(reason_comment) > REASON_COMMENT_MAXIMUM_LENGTH:
            st.error("The reason from the feedback form must be specified in less than or equal to 150 characters.", width=MAIN_CONTENT_WIDTH)
            st.stop()

        if reason_comment == "":
            reason_comment = "No Reason Provided"

        st.session_state.form_input_data = np.append(
            arr=st.session_state.form_input_data, 
            values=[feedback_choice, reason_comment])

        st.success("Thank you for your feedback!", width=MAIN_CONTENT_WIDTH)

        feedback_file_full_path = os.path.abspath(FEEDBACK_DATA_FILE_PATH)

        feedback_file_full_path = feedback_file_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "")   
    
        feedback_data_frame_columns = [
            "CRIM", "ZN", "INDUS", 
            "CHAS", "NOX", "RM",
            "AGE", "DIS", "RAD",
            "TAX", "PTRATIO", "B",
            "LSTAT",  "MachineLearningModel", "Prediction",
            "FeedbackChoice", "Comment"
        ]
        
        feedback_data_frame = None

        if os.path.isfile(path=feedback_file_full_path):
            feedback_data_frame = pd.read_csv(filepath_or_buffer=feedback_file_full_path, sep=",", header=0)
        else:
            feedback_data_frame = pd.DataFrame(data=None, columns=feedback_data_frame_columns)

            feedback_data_frame.to_csv(path_or_buf=feedback_file_full_path, sep=",", index=False)

        feedback_data_frame_dictionaries = feedback_data_frame.to_dict("records")

        feedback_data_new_row = {
            feedback_data_frame_columns[0]: st.session_state.form_input_data[0], feedback_data_frame_columns[1]: st.session_state.form_input_data[1], 
            feedback_data_frame_columns[2]: st.session_state.form_input_data[2], feedback_data_frame_columns[3]: st.session_state.form_input_data[3], 
            feedback_data_frame_columns[4]: st.session_state.form_input_data[4], feedback_data_frame_columns[5]: st.session_state.form_input_data[5], 
            feedback_data_frame_columns[6]: st.session_state.form_input_data[6], feedback_data_frame_columns[7]: st.session_state.form_input_data[7], 
            feedback_data_frame_columns[8]: st.session_state.form_input_data[8], feedback_data_frame_columns[9]: st.session_state.form_input_data[9], 
            feedback_data_frame_columns[10]: st.session_state.form_input_data[10], feedback_data_frame_columns[11]: st.session_state.form_input_data[11], 
            feedback_data_frame_columns[12]: st.session_state.form_input_data[12], feedback_data_frame_columns[13]: st.session_state.form_input_data[13], 
            feedback_data_frame_columns[14]: st.session_state.form_input_data[14], feedback_data_frame_columns[15]: st.session_state.form_input_data[15], 
            feedback_data_frame_columns[16]: st.session_state.form_input_data[16]
        }
    
        feedback_data_frame_dictionaries.append(feedback_data_new_row)
    
        new_feedback_data_frame = pd.DataFrame(data=feedback_data_frame_dictionaries)

        new_feedback_data_frame.to_csv(path_or_buf=feedback_file_full_path, index=False)

st.title("🏡 Boston Housing House Price Predictions", width=MAIN_CONTENT_WIDTH)

models_not_available = (
    linear_model_keras is None 
    and relu_model_keras is None
    and mlp_model_keras is None
    and linear_model_scikitlearn is None
    and lasso_model_scikitlearn is None
    and ridge_model_scikitlearn is None
)

if models_not_available:
    st.warning(
        body="No Models have been trained yet! You can't make any predictions just yet. Go to the [Train Models](/) Page to train the models.", 
        width=MAIN_CONTENT_WIDTH)
    st.stop()

st.header("Description")

st.write("""
This app predicts house prices in Boston, USA based on features of a house using a (non-)linear regression model.\n
Complete all parameters of the form below and the machine learning model will predict a house price in dollars ($).
""")

st.header("Boston House Price Ranges")

st.write(f"""
Low Price Range: {LOW_PRICE_RANGE} - {AVERAGE_PRICE_RANGE_MINUS}$\n
Average Price Range: {AVERAGE_PRICE_RANGE} - {HIGH_PRICE_RANGE_MINUS}$\n
High Price Range: {HIGH_PRICE_RANGE}$+
""")

st.header("Model Guide")

st.write("""
1. Linear Model (Keras) is a linear regression model with the framework Keras.
2. RELU Model (Keras) is a (non-)linear regression model with the framework Keras.
3. MLP Model (Keras) is a multilayer perceptron model with the framework Keras.
4. Linear Model (Scikitlearn) is a linear regression model with the framework Scikitlearn.
5. Lasso Model (Scikitlearn) is a linear Lasso regression model with the framework Scikitlearn.
6. Ridge Model (Scikitlearn) is a linear Ridge regression model with the framework Scikitlearn.
""")

st.header("Input Features")

input_features_form()

if st.session_state.display_prediction_info_message:
    st.info(body="Prediction is most likely incorrect.", width=MAIN_CONTENT_WIDTH)

    st.session_state.display_prediction_info_message = False

st.space("xxsmall")

st.header("Feedback")

feedback_form()