import os

from pathlib import Path
from streamlit.testing.v1 import AppTest

from constants import SOURCE_FOLDER_NAME, PAGES_FOLDER_NAME


PREDICTIONS_FILE_NAME = "predictions.py"


def test_predictions_validation_logic() -> None:
    predictions_file_full_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, PAGES_FOLDER_NAME, PREDICTIONS_FILE_NAME)
    
    predictions_file = None

    if os.path.isfile(path=predictions_file_full_path):
        predictions_file = Path(predictions_file_full_path)
  
    app_test = AppTest.from_file(script_path=predictions_file, default_timeout=5)

    app_test.run()

    assert not app_test.exception

    # print("Exceptions:", app_test.exception)
    # print("Buttons:", app_test.button)
    # print("Alle elementen:", app_test)

    print(app_test.warning[0].value)

    # app_test.button[0].click().run()

    # assert len(app_test.error) > 0
    # assert app_test.error[0].value == "Form fields can't all be equal to 0.0"