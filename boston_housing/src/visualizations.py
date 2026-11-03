import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pydeck as pdk

from sklearn.datasets import fetch_openml
from boston_housing import BOSTON_HOUSING_DATASET_NAME, BOSTON_HOUSING_DATASET_VERSION
from constants import FIELD_WIDTH


BOSTON_LATITUDE = 42.3601
BOSTON_LONGITUDE = -71.0589


def get_data_frame():
    boston_housing = fetch_openml(name=BOSTON_HOUSING_DATASET_NAME, version=BOSTON_HOUSING_DATASET_VERSION)

    data_frame = pd.DataFrame(data=boston_housing.data)

    data_frame["PRICE"] = boston_housing.target

    return data_frame

st.title("📈 Boston Housing Dataset Visualizations")

tab_one, tab_two = st.tabs(tabs=["Correlation Heatmap", "Boston Map"], width=FIELD_WIDTH)

with tab_one:
    data_frame = get_data_frame()

    data_frame_correlation_matrix = data_frame.corr()

    figure, axes = plt.subplots(figsize=(12, 10))

    sns.heatmap(data_frame_correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=axes)

    st.pyplot(figure)

with tab_two:
    boston_longitude_and_latitude_data_frame = pd.DataFrame({
    "latitude": [BOSTON_LATITUDE],
    "longitude": [BOSTON_LONGITUDE]
    })

    view_state = pdk.ViewState(
        latitude=BOSTON_LATITUDE,
        longitude=BOSTON_LONGITUDE,
        zoom=11,
        pitch=0)

    st.pydeck_chart(
        pdk.Deck(
            initial_view_state=view_state,
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=boston_longitude_and_latitude_data_frame,
                    get_position=["longitude", "latitude"],
                    get_radius=1000,
                    get_fill_color=[255, 0, 0])
                ]
            )
        )