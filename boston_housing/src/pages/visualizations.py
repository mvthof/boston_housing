import os
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pydeck as pdk

from sklearn.datasets import fetch_openml
from boston_housing import BOSTON_HOUSING_DATASET_NAME, BOSTON_HOUSING_DATASET_VERSION
from constants import FIELD_WIDTH, SRC_FOLDER_NAME, SHAP_PLOT_FILE_PATH


LATITUDE = "latitude"
LONGITUDE = "longitude"

BOSTON_LATITUDE = 42.3601
BOSTON_LONGITUDE = -71.0589

CORRELATION_HEATMAP_TAB = "Correlation Heatmap"
SHAP_PLOT_TAB = "Shap Plot"
BOSTON_MAP_TAB = "Boston Map"


def get_data_frame() -> pd.DataFrame:
    # This is Python 3.10 or earlier Python version specific code
    boston_housing = fetch_openml(name=BOSTON_HOUSING_DATASET_NAME, version=BOSTON_HOUSING_DATASET_VERSION)

    data_frame = pd.DataFrame(data=boston_housing.data)

    data_frame["PRICE"] = boston_housing.target

    return data_frame

st.title("📈 Boston Housing Dataset Visualizations")

st.space("xxsmall")

tabs = st.tabs(tabs=[CORRELATION_HEATMAP_TAB, SHAP_PLOT_TAB, BOSTON_MAP_TAB], width=FIELD_WIDTH)

with tabs[0]:
    st.space("xxsmall")
    
    st.markdown("#### Description")
    
    st.write("This visualization is about the Boston housing dataset Data Frame correlation heatmap.")
    
    with st.spinner("Loading visualization..."):
        data_frame = get_data_frame()

        data_frame_correlation_matrix = data_frame.corr()

        figure, axes = plt.subplots(figsize=(12, 10))

        sns.heatmap(data_frame_correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=axes)

        st.pyplot(figure)

with tabs[1]:
    st.space("xxsmall")
    
    st.markdown("#### Description")
    
    st.write("""
    This visualization is about a SHAP feature importances plot based on the Boston Housing dataset.
    Ignore the legend.
    """)
    
    st.space("xxsmall")

    shap_plot_full_path = os.path.abspath(SHAP_PLOT_FILE_PATH)

    shap_plot_full_path = shap_plot_full_path.replace(os.sep + SRC_FOLDER_NAME, "") 

    st.image(shap_plot_full_path, caption=None, width="content")

with tabs[2]:
    st.space("xxsmall")
    
    st.markdown("#### Description")
    
    st.write("This visualization is about a Boston map with the Boston latitude and longitude.")
    
    st.space("xxsmall")

    st.badge(label="Graph not fully implemented", icon=None, color="gray", width="content", help=None)
    
    boston_longitude_and_latitude_data_frame = pd.DataFrame({
        LATITUDE: [BOSTON_LATITUDE],
        LONGITUDE: [BOSTON_LONGITUDE]
    })

    view_state = pdk.ViewState(
        latitude=BOSTON_LATITUDE,
        longitude=BOSTON_LONGITUDE,
        zoom=12,
        pitch=0
    )

    st.pydeck_chart(
        pdk.Deck(
            initial_view_state=view_state,
            layers=[]
        )
    )