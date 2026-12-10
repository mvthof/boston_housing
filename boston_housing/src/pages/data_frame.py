import streamlit as st

from boston_housing import get_boston_housing_data_frame
from constants import MAIN_CONTENT_WIDTH


st.title("🏡 Boston Housing Dataset Data Frame")

st.header("Data Frame")

st.space("xsmall")

boston_housing_data_frame = get_boston_housing_data_frame()

if boston_housing_data_frame.empty:
    st.error("Boston Housing Data Frame is empty.", width=MAIN_CONTENT_WIDTH)
    st.stop()

if not boston_housing_data_frame.empty:
    rows_per_page = 10
    total_pages = (len(boston_housing_data_frame) + rows_per_page - 1) // rows_per_page

    data_frame_slot = st.empty()

    with st.container(horizontal_alignment="right"):
        page = st.pagination(
            num_pages=total_pages,
            key="boston_housing_data_frame")

    start_index = (page - 1) * rows_per_page
    end_index = start_index + rows_per_page
    
    data_frame_slot.dataframe(
        data=boston_housing_data_frame.iloc[start_index:end_index])

    with st.expander("Show More Information About Data Frame", expanded=False, width="stretch"):
        st.write("This Data Frame was used to train the Machine Learning Models behind the [Predictions](/predictions) Page.")

    st.header("Data Frame Summary and Statistics")

    st.space("xsmall")

    data_frame_summary = boston_housing_data_frame.describe().T

    st.table(data=data_frame_summary)

    with st.expander("Show More Information About Data Frame Column Names", expanded=False, width="stretch"):
        st.write("""
            View the question mark (?) icons near the specific form fields to get a description of the Data Frame column names on the [Predictions](/predictions) Page.
            """)