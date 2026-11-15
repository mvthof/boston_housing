import streamlit as st

from constants import FIELD_WIDTH


st.space("xxlarge")

st.space("xxlarge")

column_one, column_two, column_three = st.columns([2, 3, 2])

with column_two:
    st.title("🏡 Boston Housing House Predictions")

    st.space("xxsmall")

    st.write("Get fast house price predictions in seconds.")

    st.space("xxsmall")

    get_started_button = st.button("Get Started", width=FIELD_WIDTH)

    if get_started_button:
        st.switch_page(page="train_models.py")