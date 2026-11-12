import os

from streamlit.testing.v1 import AppTest

from src.boston_housing import execute as train_models


def test_predictions_form_error():
    train_models()
    
    absolute_path_predictions_page = os.path.abspath("src/predictions.py")

    app_test = AppTest.from_file(script_path=absolute_path_predictions_page)
    
    app_test.run()

    app_test.button[0].click().run()

    assert app_test.warning[0].value == "Form input fields can't all be equal to 0.0"