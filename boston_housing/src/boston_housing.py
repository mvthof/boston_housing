import numpy as np
import pandas as pd
import tensorflow as tf
import seaborn as sns
import keras
import random
import os
import joblib
import platform
import shap
import streamlit as st
import pickle

from keras.callbacks import EarlyStopping
from keras.layers import Input, Dense, Normalization
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.constants import (
    BOSTON_HOUSING_DATA_FILE_PATH, 
    SOURCE_FOLDER_NAME, 
    SHAP_PLOT_FILE_PATH, 
    LINEAR_MODEL_KERAS_LOSS_PLOT_FILE_PATH, 
    RELU_MODEL_KERAS_LOSS_PLOT_FILE_PATH,
    MLP_MODEL_KERAS_LOSS_PLOT_FILE_PATH
)


os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["PYTHONHASHSEED"] = "0"

pd.set_option('display.max_columns', None)


STANDARD_SCALER_FILE_NAME = "standard_scaler.pkl"

LINEAR_MODEL_KERAS_FILE_NAME = "linear_model.keras"
RELU_MODEL_KERAS_FILE_NAME = "relu_model.keras"
MLP_MODEL_KERAS_FILE_NAME = "mlp_model.keras"

LINEAR_MODEL_SCIKITLEARN_FILE_NAME = "linear_model.pkl"
LASSO_MODEL_SCIKITLEARN_FILE_NAME = "lasso_model.pkl"
RIDGE_MODEL_SCIKITLEARN_FILE_NAME = "ridge_model.pkl"


@st.cache_data
def get_boston_housing_data_frame() -> pd.DataFrame:
    boston_housing_data_full_path = os.path.abspath(BOSTON_HOUSING_DATA_FILE_PATH)
    
    boston_housing_data_full_path = boston_housing_data_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "")  

    return pd.read_csv(filepath_or_buffer=os.path.join(boston_housing_data_full_path), sep=",", header=0)


def execute() -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, float]:    
    python_version = platform.python_version()[:4]

    print(f"Python version: {python_version}")
    print(f"Keras version: {keras.__version__}")
    print(f"Tensorflow version: {tf.__version__}")
    print()

    RANDOM_STATE = 0

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    boston_housing_data_frame = get_boston_housing_data_frame()
    
    boston_housing_data_frame.columns = [
        "CRIM", "ZN", "INDUS", 
        "CHAS", "NOX", "RM", 
        "AGE", "DIS", "RAD", 
        "TAX", "PTRATIO", "B", 
        "LSTAT", "PRICE"
    ]

    # Transform 'category' column to 'float' column for boston_housing_data_frame
    category_columns = boston_housing_data_frame.select_dtypes(include=['category']).columns
    
    for category_column in category_columns:
        boston_housing_data_frame[category_column] = boston_housing_data_frame[category_column].astype(float)

    print()
    print("Dataframe head: ")
    print(boston_housing_data_frame.head())

    print()
    print("Dataframe tail: ")
    print(boston_housing_data_frame.tail())

    print()
    print("Dataframe count: ")
    print(boston_housing_data_frame.count())

    print()
    print("Dataframe head: ")
    print(boston_housing_data_frame.head())

    print()
    print("Dataframe descriptions: ")
    print(boston_housing_data_frame.describe(include="all"))

    print()
    print("Dataframe info: ")
    print(boston_housing_data_frame.info())

    print()
    print("Any duplicates: ", boston_housing_data_frame.duplicated().values.any().item())
    print("Any NaN values: ", boston_housing_data_frame.isna().values.any().item())
    print("Any Null values: ", boston_housing_data_frame.isnull().values.any().item())

    mean_values = []
    minimum_values = []
    maximum_values = []

    for data_frame_column in boston_housing_data_frame.columns:
        mean_values.append(boston_housing_data_frame[data_frame_column].mean().item())
        minimum_values.append(boston_housing_data_frame[data_frame_column].min().item())
        maximum_values.append(boston_housing_data_frame[data_frame_column].max().item())

    print()
    print("Mean values: ", mean_values)
    
    print()
    print("Minimum values: ", minimum_values)
    
    print()
    print("Maximum values: ", maximum_values)

    X = boston_housing_data_frame.drop(labels="PRICE", axis=1).values
    y = boston_housing_data_frame["PRICE"].values

    TEST_SIZE = 0.2

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    print()
    print("X_train shape: ")
    print(X_train.shape) 

    print("X_test shape: ")
    print(X_test.shape) 

    print("y_train shape: ")
    print(y_train.shape) 

    print("y_test shape: ")
    print(y_test.shape)

    standard_scaler = StandardScaler()
    
    X_train_scaled = standard_scaler.fit_transform(X_train)
    X_test_scaled = standard_scaler.transform(X_test)
    
    joblib.dump(
        value=standard_scaler, 
        filename=STANDARD_SCALER_FILE_NAME)

    # Keras

    LEARNING_RATE = 0.001

    def get_linear_model_keras() -> keras.Sequential:
        model = keras.Sequential([
            Input(shape=(X_train_scaled.shape[1],)),
            Dense(units=64, activation=None),
            Dense(units=1, activation="softplus")
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="mse",
            metrics=["mae"]
        )

        return model

    def get_relu_model_keras() -> keras.Sequential:
        model = keras.Sequential([
            Input(shape=(X_train_scaled.shape[1],)),
            Dense(units=64, activation="relu"),
            Dense(units=1, activation="softplus")
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="mse",
            metrics=["mae"]
        )

        return model

    normalization_layer = Normalization(axis=-1)
    
    normalization_layer.adapt(X_train)

    def get_mlp_model_keras() -> keras.Sequential:
        model = keras.Sequential([
            Input(shape=(X_train_scaled.shape[1],)),
            normalization_layer,
            Dense(units=64, activation="relu"),
            Dense(units=32, activation="relu"),
            Dense(units=1, activation="softplus")
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="mse",
            metrics=["mae"]
        )

        return model

    def plot_loss_graph(history, file_path: str) -> None:
        plt.figure(figsize=(20, 5))
        
        plt.plot(history.history["loss"], "g", label="Training Loss")
        plt.plot(history.history["val_loss"], "b", label="Validation Loss")
        
        plt.xlim([0, 50])
        plt.ylim([0, 1000])
        
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        
        plt.legend()
        plt.grid(True)

        plt.savefig(
            file_path,
            bbox_inches="tight"
        )
        
        plt.show()
       
    VERBOSE = 1
    EARLY_STOPPING_CALLBACK_PATIENCE = 15
    VALIDATION_SPLIT = 0.2
    EPOCHS = 50
    BATCH_SIZE = 16

    keras_machine_learning_models = [
        ("Linear", get_linear_model_keras(), True, LINEAR_MODEL_KERAS_FILE_NAME, LINEAR_MODEL_KERAS_LOSS_PLOT_FILE_PATH),
        ("RELU", get_relu_model_keras(), True, RELU_MODEL_KERAS_FILE_NAME, RELU_MODEL_KERAS_LOSS_PLOT_FILE_PATH),
        ("MLP", get_mlp_model_keras(), False, MLP_MODEL_KERAS_FILE_NAME, MLP_MODEL_KERAS_LOSS_PLOT_FILE_PATH)
    ]

    keras_model_results = []

    for model_name, model, needs_standard_scaler, model_file_name, model_visualization_file_name in keras_machine_learning_models:
        print()
        print(model_name)
        
        model.summary()

        early_stopping_callback = EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_CALLBACK_PATIENCE,
            restore_best_weights=True,
            verbose=VERBOSE)

        keras_model_history = model.fit(
            x=X_train_scaled,
            y=y_train,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            callbacks=[early_stopping_callback],
            validation_split=VALIDATION_SPLIT,
            verbose=VERBOSE)

        if early_stopping_callback.stopped_epoch > 0:
            print()
            print(f"Stopped at epoch (0-indexed): {early_stopping_callback.stopped_epoch}.")
            print(f"Total epochs run: {early_stopping_callback.stopped_epoch + 1}.")
        else:
            print()
            print("Training completed all epochs without early stopping.")

        if hasattr(early_stopping_callback, "best_epoch"):
            print(f"Best weights were from epoch (0-indexed): {early_stopping_callback.best_epoch} with weights: {early_stopping_callback.best_weights}")

        keras_model_loss_visualization_full_path = os.path.abspath(model_visualization_file_name)

        keras_model_loss_visualization_full_path = keras_model_loss_visualization_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "") 

        plot_loss_graph(
            history=keras_model_history, 
            file_path=keras_model_loss_visualization_full_path)

        keras_mean_squared_error, keras_mean_absolute_error = model.evaluate(
            x=X_test_scaled, 
            y=y_test, 
            verbose=1)

        print()
        print(f"{model_name} Keras MSE: ", keras_mean_squared_error)
        print(f"{model_name} Keras MAE: ", keras_mean_absolute_error)

        y_pred_keras = model.predict(X_test)

        r2_score_keras = r2_score(y_test, y_pred_keras)

        print()
        print(f"{model_name} Keras R squared (R2): ", r2_score_keras)

        keras_model_weights = model.layers[0].get_weights()

        print(f"{model_name} Keras weights & bias: ")
        
        for value in keras_model_weights:
            print(value)
            print()

        if model_name == "MLP":
            print(f"{model_name} Keras Normalization layer: ")

            normalization_layer = model.get_layer(name="normalization")
            
            print(normalization_layer)

            mean = normalization_layer.mean.numpy()
            variance = normalization_layer.variance.numpy()

            print(f"{model_name} Keras Normalization Layer Mean: ")
            print(mean)

            print(f"{model_name} Keras Normalization Layer Variance: ")
            print(variance)

        model.save(filepath=model_file_name)

        keras_model_results.append({
            "Model Name": model_name,
            "MSE": keras_mean_squared_error,
            "MAE": keras_mean_absolute_error,
            "R2": r2_score_keras
        })
    
    # Scikitlearn

    scikitlearn_machine_learning_models = [
        ("Linear Regression", LinearRegression(), LINEAR_MODEL_SCIKITLEARN_FILE_NAME), 
        ("Lasso Regression", Lasso(random_state=RANDOM_STATE), LASSO_MODEL_SCIKITLEARN_FILE_NAME),
        ("Ridge Regression", Ridge(random_state=RANDOM_STATE), RIDGE_MODEL_SCIKITLEARN_FILE_NAME)
    ]

    scikitlearn_model_results = []

    for model_name, model, model_file_name in scikitlearn_machine_learning_models:
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_train_scaled)

        print()
        print(model_name)

        mean_squared_error_scikitlearn = mean_squared_error(y_train, y_pred)

        print(f"{model_name} Mean squared error: ", mean_squared_error_scikitlearn)

        mean_absolute_error_scikitlearn = mean_absolute_error(y_train, y_pred)
        
        print(f"{model_name} Mean absolute error: ", mean_absolute_error_scikitlearn)
   
        r_squared_scikitlearn = r2_score(y_train, y_pred)

        print(f"{model_name} R squared (R2): ", r_squared_scikitlearn)
        print()

        scikitlearn_model_results.append({
            "Model Name": model_name,
            "MSE": mean_squared_error_scikitlearn,
            "MAE": mean_absolute_error_scikitlearn,
            "R2": r_squared_scikitlearn
        })

        with open(model_file_name, 'wb') as file:
            pickle.dump(model, file)

    samples = [
        np.array([[0.0504123, 0, 1.4, 0.0, 0.25, 3.555, 43.0, 1.90675, 1.0, 133.0, 12.0, 201.191, 4.61]]),
        np.array([[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]),
        np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]),
        np.array([mean_values[:-1]]),
        np.array([minimum_values[:-1]]),
        np.array([maximum_values[:-1]]),
        np.array([list(random.uniform(minimum_values[number], maximum_values[number]) for number in range(X_train_scaled.shape[1]))]),
    ]

    # Keras predictions

    for model_name, model, needs_standard_scaler, model_file_name, model_visualization_file_name in keras_machine_learning_models:
        print(f"Model name: {model_name}")
        print()
        
        for sample in samples:
            sample_scaled = None
            
            prediction = None

            if needs_standard_scaler:
                sample_scaled = standard_scaler.transform(sample)
    
                prediction = model.predict(sample_scaled)
            else:
                prediction = model.predict(sample)

            prediction_price_rounded = round(prediction[0][0] * 1000, 2)
    
            print("Sample: ")
            print(sample)
            
            if sample_scaled is not None:
                print("Sample scaled: ")
                print(sample_scaled)
    
            print("Linear prediction (Price in Dollars): ")
            print(f"${prediction_price_rounded}")

            if prediction_price_rounded < 0:
                print("Prediction (Price in Dollars) is negative!")

            print()

    # Scikitlearn predictions

    for model_name, model, model_file_name in scikitlearn_machine_learning_models:
        print(f"Model name: {model_name}")
        print()
        
        for sample in samples:    
            sample_scaled = standard_scaler.transform(sample)
    
            prediction = model.predict(sample_scaled)

            prediction_price_rounded = round(prediction[0] * 1000, 2)

            print("Sample: ")
            print(sample)
    
            print("Sample scaled: ")
            print(sample_scaled)
    
            print("Prediction (Price in Dollars): ")
            print(f"${prediction_price_rounded}")

            if prediction_price_rounded < 0:
                print("Prediction (Price in Dollars) is negative!")

            print()

    # SHAP Feature importance plot

    explainer = shap.Explainer(
        keras_machine_learning_models[0][1],
        X_train[:100]
    )

    shap_values = explainer(X_train)

    shap.summary_plot(
        shap_values.values,
        X_train,
        feature_names=boston_housing_data_frame.columns,
        color_bar=True,
        show=False
    )

    shap_plot_full_path = os.path.abspath(SHAP_PLOT_FILE_PATH)

    shap_plot_full_path = shap_plot_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "") 

    ax = plt.gca()
    
    legend = ax.get_legend()
    
    if legend:
        legend.remove()

    plt.savefig(
        shap_plot_full_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Correlation matrix heatmap seaborn

    plt.figure(figsize=(14, 10))

    correlation_matrix = boston_housing_data_frame.corr(numeric_only=True)

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        square=True
    )
    
    plt.title("Correlation Heatmap of Housing Dataset", fontsize=16)
    plt.tight_layout()
    plt.show()

    # Feature vs Target Scatter plot with Regression Line

    for feature in boston_housing_data_frame.columns[:-1]:
        target = boston_housing_data_frame.columns[-1]

        plt.figure(figsize=(10, 6))

        sns.regplot(
            x=boston_housing_data_frame[feature],
            y=boston_housing_data_frame[target],
            scatter_kws={"alpha": 0.4},
            line_kws={"color": "red", "linewidth": 2}
        )

        plt.title(f"Feature: {feature} vs {target}", fontsize=16)
        plt.xlabel(feature)
        plt.ylabel(target)
        plt.tight_layout()
        plt.show()

    # Residual plot - Linear Model (Keras)
    
    y_pred = keras_machine_learning_models[0][1].predict(X_test_scaled)

    residuals = y_test - y_pred.flatten()

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        x=y_pred.flatten(),
        y=residuals,
        alpha=0.5
    )

    plt.axhline(0, color='red', linestyle='--', linewidth=2)
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Plot for Linear Regression")
    plt.tight_layout()
    plt.show()

    # Residual Distribution (Histogram + KDE)

    residuals = y_test - y_pred.flatten()

    plt.figure(figsize=(10, 6))

    sns.histplot(
        residuals,
        kde=True,
        bins=40,
        color="steelblue",
        alpha=0.7
    )

    plt.axvline(0, color='red', linestyle='--', linewidth=2)
    plt.title("Distribution of Residuals", fontsize=16)
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    # Outlier detection plot

    plt.figure(figsize=(16, 10))

    sns.boxplot(data=boston_housing_data_frame, orient="h", palette="viridis")
    
    plt.title("Outlier Detection Across Housing Dataset Features")
    plt.xlabel("Value Range")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.show()

    return keras_model_results[0]["MSE"], keras_model_results[0]["MAE"], keras_model_results[0]["R2"], keras_model_results[1]["MSE"], keras_model_results[1]["MAE"], keras_model_results[1]["R2"], keras_model_results[2]["MSE"], keras_model_results[2]["MAE"], keras_model_results[2]["R2"], scikitlearn_model_results[0]["MSE"], scikitlearn_model_results[0]["MAE"], scikitlearn_model_results[0]["R2"], scikitlearn_model_results[1]["MSE"], scikitlearn_model_results[1]["MAE"], scikitlearn_model_results[1]["R2"], scikitlearn_model_results[2]["MSE"], scikitlearn_model_results[2]["MAE"], scikitlearn_model_results[2]["R2"]