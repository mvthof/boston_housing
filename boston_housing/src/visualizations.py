import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from boston_housing import BOSTON_HOUSING_DATASET_NAME, BOSTON_HOUSING_DATASET_VERSION


def get_data_frame():
    boston_housing = fetch_openml(name=BOSTON_HOUSING_DATASET_NAME, version=BOSTON_HOUSING_DATASET_VERSION)

    data_frame = pd.DataFrame(data=boston_housing.data)

    data_frame["PRICE"] = boston_housing.target

    return data_frame

st.title("📈 Boston Housing Dataset Visualizations")

st.subheader("Correlation Heatmap Visualization")

data_frame = get_data_frame()

data_frame_correlation_matrix = data_frame.corr()

figure, axes = plt.subplots(figsize=(12, 10))

sns.heatmap(data_frame_correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True, ax=axes)

st.pyplot(figure)