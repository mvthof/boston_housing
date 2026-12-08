import os
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pydeck as pdk

from boston_housing import get_boston_housing_data_frame
from constants import MAIN_CONTENT_WIDTH, SRC_FOLDER_NAME, SHAP_PLOT_FILE_PATH


LATITUDE = "latitude"
LONGITUDE = "longitude"

BOSTON_LATITUDE = 42.3601
BOSTON_LONGITUDE = -71.0589

CORRELATION_HEATMAP_TAB = "Correlation Heatmap"
SHAP_PLOT_TAB = "SHAP Plot"
BOSTON_MAP_TAB = "Boston Map"


st.title("📈 Boston Housing Dataset Visualizations")

st.space("xxsmall")

tabs = st.tabs(tabs=[CORRELATION_HEATMAP_TAB, SHAP_PLOT_TAB, BOSTON_MAP_TAB], width="stretch")

with tabs[0]:
    st.space("xxsmall")
    
    st.markdown("#### Description")
    
    st.write("This visualization is about the Boston housing dataset Data Frame correlation heatmap.")
    
    with st.spinner("Loading visualization..."):
        boston_housing_data_frame = get_boston_housing_data_frame()

        boston_housing_data_frame_correlation_matrix = boston_housing_data_frame.corr()

        figure, axes = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            data=boston_housing_data_frame_correlation_matrix, 
            annot=True, 
            cmap="coolwarm", 
            fmt=".2f", 
            square=True, 
            ax=axes)

        st.pyplot(figure)

with tabs[1]:
    st.space("xxsmall")
    
    st.markdown("#### Description")
    
    st.write("""
    This visualization is about a SHAP feature importances plot based on the Boston Housing dataset.
    """)
    
    st.space("xxsmall")

    shap_plot_full_path = os.path.abspath(SHAP_PLOT_FILE_PATH)

    shap_plot_full_path = shap_plot_full_path.replace(os.sep + SRC_FOLDER_NAME, "") 

    st.image(shap_plot_full_path, caption=None, width="content")

with tabs[2]:
    st.space("xxsmall")
    
    st.markdown("#### Description")
    
    st.write("This visualization is about a Boston map with the Boston latitude and longitude.")
    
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