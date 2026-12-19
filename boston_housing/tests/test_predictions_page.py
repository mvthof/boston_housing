import os
import numpy as np
import pytest

from pathlib import Path
from streamlit.testing.v1 import AppTest

from constants import SOURCE_FOLDER_NAME, PAGES_FOLDER_NAME


PREDICTIONS_FILE_NAME = "predictions.py"


class DummyModel:
    def predict(self, X):
        return np.array([[7.0]])

class DummyScaler:
    def transform(self, X):
        return X

@pytest.fixture
def predictions_page_app_with_models(monkeypatch) -> None:
    monkeypatch.setattr("extensions.model_extensions.get_cached_model", lambda file_path, is_keras_model: DummyModel())
    monkeypatch.setattr("os.path.isfile", lambda path: True)
    monkeypatch.setattr("joblib.load", lambda filename: DummyScaler())
    
    predictions_file_full_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, PAGES_FOLDER_NAME, PREDICTIONS_FILE_NAME)
    
    predictions_file = None

    if os.path.isfile(path=predictions_file_full_path):
        predictions_file = Path(predictions_file_full_path)
  
    app_test = AppTest.from_file(script_path=predictions_file, default_timeout=5)

    return app_test.run()

def test_predictions_input_features_form_all_input_data_equal_to_zero(predictions_page_app_with_models):
    predictions_page_app_with_models.button[0].click().run()
    
    assert not predictions_page_app_with_models.exception
    assert predictions_page_app_with_models.error[0].value == "Form fields can't all be equal to 0.0"

def test_predictions_input_features_form_input_data_exceeds_lowerbound(predictions_page_app_with_models):
    predictions_page_app_with_models.number_input[0].set_value(-100).run()
    
    predictions_page_app_with_models.button[0].click().run()
    
    assert not predictions_page_app_with_models.exception
    assert predictions_page_app_with_models.error[0].value == "Value can't be less than 0.0"
    

def test_predictions_input_features_form_input_data_exceeds_upperbound(predictions_page_app_with_models):
    predictions_page_app_with_models.number_input[0].set_value(10001).run()
    
    predictions_page_app_with_models.button[0].click().run()
    
    assert not predictions_page_app_with_models.exception
    assert predictions_page_app_with_models.error[0].value == "Value can't be greater than 10000.0"

def test_predictions_feedback_form_form_cant_be_submitted_before_making_predictions(predictions_page_app_with_models):
    predictions_page_app_with_models.button[1].click().run()
    
    assert not predictions_page_app_with_models.exception
    assert predictions_page_app_with_models.error[0].value == "First make a prediction above. Then you can submit your feedback."