import streamlit as st
import pandas as pd

from sklearn.datasets import fetch_openml
from boston_housing import BOSTON_HOUSING_DATASET_NAME, BOSTON_HOUSING_DATASET_VERSION
from constants import MAIN_CONTENT_WIDTH


def get_data_frame()  -> pd.DataFrame:
    # This is Python 3.10 or earlier Python version specific code
    boston_housing = fetch_openml(name=BOSTON_HOUSING_DATASET_NAME, version=BOSTON_HOUSING_DATASET_VERSION)

    data_frame = pd.DataFrame(data=boston_housing.data)

    data_frame["PRICE"] = boston_housing.target

    return data_frame

st.title("🏡 Boston Housing Dataset Data Frame")

st.header("Data Frame")

st.space("xsmall")

data_frame = get_data_frame()

rows_per_page = 10
total_pages = (len(data_frame) + rows_per_page - 1) // rows_per_page

data_frame_slot = st.empty()

with st.container(horizontal_alignment="right"):
    page = st.pagination(num_pages=total_pages)

start_index = (page - 1) * rows_per_page
end_index = start_index + rows_per_page
    
data_frame_slot.dataframe(
    data=data_frame.iloc[start_index:end_index])

with st.expander("Show More Information About Data Frame", expanded=False, width="stretch"):
    st.write("This Data Frame was used to train the Machine Learning Models behind the [Predictions](/predictions) Page.")

st.header("Data Frame Summary and Statistics")

st.space("xsmall")

data_frame_summary = data_frame.describe().T

st.table(data=data_frame_summary)

with st.expander("Show More Information About Data Frame Column Names", expanded=False, width="stretch"):
    st.write("View the question mark (?) icons near the specific form fields to get a description of the Data Frame column names on the [Predictions](/predictions) Page.")