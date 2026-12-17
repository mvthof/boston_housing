import os
import streamlit as st
import datetime as datetime

from constants import SOURCE_FOLDER_NAME, DATA_FOLDER_NAME 


STREAMLIT_PAGE_TITLE = "Machine Learning Application"

STREAMLIT_STYLE_CSS_FILE_NAME = "streamlit_style.css"

CURRENT_WORKING_DIRECTORY_STREAMLIT_STYLE_CSS_FILE_PATH = os.path.join(os.getcwd(), STREAMLIT_STYLE_CSS_FILE_NAME)

DATA_FOLDER_PATH = os.path.join(os.getcwd().replace(SOURCE_FOLDER_NAME, ""), DATA_FOLDER_NAME)


st.set_page_config(page_title=STREAMLIT_PAGE_TITLE, layout="wide", initial_sidebar_state="expanded")

def read_css_file() -> str:
    if os.path.isfile(path=CURRENT_WORKING_DIRECTORY_STREAMLIT_STYLE_CSS_FILE_PATH):
        with open(CURRENT_WORKING_DIRECTORY_STREAMLIT_STYLE_CSS_FILE_PATH) as file:
            return file.read()
    elif os.path.isfile(path=STREAMLIT_STYLE_CSS_FILE_NAME):
        with open(STREAMLIT_STYLE_CSS_FILE_NAME) as file:
            return file.read()
    return ""

css_file_content = read_css_file()

if css_file_content:
    st.markdown(f"<style>{css_file_content}</style>", unsafe_allow_html=True)

os.makedirs(name=DATA_FOLDER_PATH, mode=511, exist_ok=True)

home_page = st.Page(page="pages/home.py", title="Home", url_path=None)
train_models_page = st.Page(page="pages/train_models.py", title="Train Models", url_path="train-models")
predictions_page = st.Page(page="pages/predictions.py", title="Predictions", url_path="predictions")
data_frame_page = st.Page(page="pages/data_frame.py", title="Data Frame", url_path="data-frame")
visualization_page = st.Page(page="pages/visualizations.py", title="Visualizations", url_path="visualizations")
administrator_panel_page = st.Page(page="pages/administrator_panel.py", title="Administrator Panel", url_path="administrator-panel")
settings_page = st.Page(page="pages/settings.py", title="Settings", url_path="settings")

current_year = datetime.datetime.now().year

with st.sidebar:
    st.logo(image="https://streamlit.io/images/brand/streamlit-mark-color.png", size="large")
    st.write(f"© {current_year} Machine Learning Application")

page = st.navigation(
    pages=[home_page, train_models_page, predictions_page, data_frame_page, visualization_page, administrator_panel_page, settings_page], 
    position="sidebar")

page.run()