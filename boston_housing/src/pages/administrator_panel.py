import streamlit as st
import pandas as pd
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud

from constants import (
    SOURCE_FOLDER_NAME, 
    FEEDBACK_DATA_FILE_PATH, 
    MAIN_CONTENT_WIDTH, 
    CONTACT_US_DATA_FILE_PATH
)
from extensions.logger_extensions import get_logger


LOGOUT_BUTTON_WIDTH = 94

ADMINISTRATOR_PANEL_PASSWORD = "administrator_panel_password"

AUTHENTICATED = "authenticated"

logger = get_logger()


if AUTHENTICATED not in st.session_state:
    st.session_state.authenticated = None

st.title("🛠 Administrator Panel")

if not st.session_state.authenticated:
    st.header("You are not logged in")

    st.space("xxsmall")

    st.write("Your password contains atleast 6 characters.")

    with st.form(key="login_form", clear_on_submit=True, border=False, width=MAIN_CONTENT_WIDTH):        
        password = st.text_input(
            label="Enter your password", 
            type="password", 
            width=MAIN_CONTENT_WIDTH)
        
        submit_password_button = st.form_submit_button(
            label="Submit Password", 
            width="content")

        if submit_password_button:
            if password == "":
                st.error("Please enter a valid password containing atleast 6 characters.")

            if password != st.secrets[ADMINISTRATOR_PANEL_PASSWORD]:
                logger.info("User submittted incorrect password.")
                st.error("Incorrect password. Please try again.")

            if password == st.secrets[ADMINISTRATOR_PANEL_PASSWORD]:
                st.session_state.authenticated = True
                
                st.success("Login successfull!")
                
                time.sleep(0.50)
                
                st.rerun()

def remove_first_character(series: pd.Series) -> pd.Series:
    return series.apply(
        lambda value: value[1:] if isinstance(value, str) and len(value) > 0 else value
    )

if st.session_state.authenticated:    
    st.space("xxsmall")
    
    tabs = st.tabs(
        tabs=["Data Frames", "Visualizations"], 
        width="stretch")

    with tabs[0]:
        feedback_choice_to_filter = st.selectbox(
            label="FeedbackChoice To Filter", 
            options=["Correct", "Incorrect", "Unsure"], 
            index=0, 
            help=None)
    
        feedback_file_full_path = os.path.abspath(FEEDBACK_DATA_FILE_PATH)

        feedback_file_full_path = feedback_file_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "")

        if os.path.isfile(path=feedback_file_full_path):
            feedback_data_frame = pd.read_csv(filepath_or_buffer=feedback_file_full_path, sep=",", header=0)

            if feedback_data_frame.empty:
                st.warning("Feedback Data Frame is empty.", width=MAIN_CONTENT_WIDTH)
            
                st.space("xxsmall")

            if not feedback_data_frame.empty:
                st.header("Feedback Data Frame")

                rows_per_page = 10
                total_pages = (len(feedback_data_frame) + rows_per_page - 1) // rows_per_page

                feedback_data_frame_slot = st.empty()

                with st.container(horizontal_alignment="right"):
                    page = st.pagination(
                        num_pages=total_pages,
                        key="feedback_data_frame")

                start_index = (page - 1) * rows_per_page
                end_index = start_index + rows_per_page
    
                paginated_feedback_data_frame = feedback_data_frame.iloc[start_index:end_index]

                styled_feedback_data_frame = paginated_feedback_data_frame.style.map(
                    lambda value: "background-color: yellow" if isinstance(value, str) and value == feedback_choice_to_filter else "",
                    subset=["FeedbackChoice"])

                feedback_data_frame_slot.dataframe(data=styled_feedback_data_frame)

                st.header("Feedback Data Frame Summary and Statistics")

                feedback_data_frame["Prediction"] = remove_first_character(feedback_data_frame["Prediction"])

                feedback_data_frame["Prediction"] = feedback_data_frame["Prediction"].astype(float)

                feedback_data_frame_summary = feedback_data_frame.describe().T

                st.table(data=feedback_data_frame_summary)

        contact_us_data_full_path = os.path.abspath(CONTACT_US_DATA_FILE_PATH)

        contact_us_data_full_path = contact_us_data_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "")  
    
        if os.path.isfile(path=contact_us_data_full_path):
            contact_us_data_frame = pd.read_csv(filepath_or_buffer=contact_us_data_full_path, sep=",", header=0)

            if contact_us_data_frame.empty:
                st.warning("Contact Us Data Frame is empty.", width=MAIN_CONTENT_WIDTH)
            
                st.space("xxsmall")

            if not contact_us_data_frame.empty:
                st.header("Contact Us Data Frame")

                rows_per_page = 10
                total_pages = (len(contact_us_data_frame) + rows_per_page - 1) // rows_per_page

                contact_us_data_frame_slot = st.empty()

                with st.container(horizontal_alignment="right"):
                    page = st.pagination(
                        num_pages=total_pages,
                        key="contact_us_data_frame")

                start_index = (page - 1) * rows_per_page
                end_index = start_index + rows_per_page
    
                contact_us_data_frame_slot.dataframe(
                    data=contact_us_data_frame.iloc[start_index:end_index])

    with tabs[1]:
        visualization_choice = st.segmented_control(
            label=None,
            options=["Model Performance by Feedback Choice", "Prediction Value Distribution by Feedback", "WordCloud Prediction Feedback"],
            default="Model Performance by Feedback Choice")
        
        feedback_file_full_path = os.path.abspath(FEEDBACK_DATA_FILE_PATH)

        feedback_file_full_path = feedback_file_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "")

        feedback_data_frame = None

        if os.path.isfile(path=feedback_file_full_path):
            feedback_data_frame = pd.read_csv(filepath_or_buffer=feedback_file_full_path, sep=",", header=0)
        
        if visualization_choice == "Model Performance by Feedback Choice":
            if feedback_data_frame is not None:
                figure, axes = plt.subplots(figsize=(10, 6))

                sns.countplot(
                    data=feedback_data_frame,
                    x="MachineLearningModel",
                    hue="FeedbackChoice",
                    palette="Set2")

                plt.title("Model Performance by Feedback Choice")
                
                plt.xlabel(
                    xlabel="Feedback Choice",
                    fontdict={
                        "fontsize": 8
                        })

                plt.ylabel(
                    ylabel="Count",
                    fontdict={
                        "fontsize": 8
                        })

                axes.tick_params(
                    axis='x', 
                    labelsize=8)
                
                plt.legend(title="Prediction Result")
                
                plt.tight_layout()

                st.pyplot(figure)
        elif visualization_choice == "Prediction Value Distribution by Feedback":
            if feedback_data_frame is not None:
                feedback_data_frame["Prediction"] = remove_first_character(feedback_data_frame["Prediction"])
            
                feedback_data_frame["Prediction"] = feedback_data_frame["Prediction"].astype(float)

                figure, axes = plt.subplots(figsize=(10, 6))

                sns.kdeplot(
                    data=feedback_data_frame,
                    x="Prediction",
                    hue="FeedbackChoice",
                    fill=True,
                    common_norm=False,
                    alpha=0.4,
                    ax=axes,
                    warn_singular=False)

                axes.set_title("Prediction Value Distribution by Feedback")
                
                axes.set_xlabel("Predicted House Price")

                axes.set_ylabel("Density")

                st.pyplot(figure)
        elif visualization_choice == "WordCloud Prediction Feedback":
            if feedback_data_frame is not None:
                prediction_comments = feedback_data_frame.loc[feedback_data_frame["FeedbackChoice"].isin(values=["Incorrect", "Unsure"]), "Comment"]

                if len(prediction_comments) == 0:
                    st.error("No words to use for the WordCloud. Couldn't generate visualization.", width=MAIN_CONTENT_WIDTH)

                if len(prediction_comments) > 0:
                    text = " ".join(prediction_comment for prediction_comment in prediction_comments if prediction_comment != "No Reason Provided")

                    wordcloud = WordCloud(
                        width=600,
                        height=1200,
                        background_color="white",
                        colormap="viridis").generate(text)

                    figure, axes = plt.subplots(figsize=(12, 6))
            
                    axes.imshow(wordcloud, interpolation="bilinear")
                    
                    axes.axis("off")
                    
                    axes.set_title("WordCloud Prediction Feedback")

                    st.pyplot(figure)

    logout_button = st.button(
        label="Logout", 
        width=LOGOUT_BUTTON_WIDTH)

    if logout_button:
        st.session_state.authenticated = False
        
        st.rerun()