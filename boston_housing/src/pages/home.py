import streamlit as st

from constants import MAIN_CONTENT_WIDTH


st.space("xxlarge")

st.space("xxlarge")

columns = st.columns([2, 3, 2])

with columns[1]:
    st.title("🏡 Boston House Price Predictions")

    st.space("xxsmall")

    st.write("Get house price predictions in seconds.")

    st.space("xxsmall")

    get_started_button = st.button(
        label="Get Started",
        width=MAIN_CONTENT_WIDTH)

    if get_started_button:
        st.switch_page(page="pages/train_models.py")