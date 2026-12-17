import os
import sys
import zipfile
import joblib
import numpy as np
import pytest
import stat

from pathlib import Path
from streamlit.testing.v1 import AppTest

from constants import SOURCE_FOLDER_NAME, PAGES_FOLDER_NAME


SRC_PATH = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME)

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import extensions.model_extensions as model_ext


TRAIN_MODELS_FILE_NAME = "train_models.py"


class DummyModel:
    def predict(self, X):
        return np.array([[7.0]])

class DummyScaler:
    def transform(self, X):
        return X

class DummyZipFile:
    def __init__(self, file, *args, **kwargs):
        if hasattr(file, "write"):
            file.write(b"fake_zip")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def write(self, *args, **kwargs):
        pass

@pytest.fixture
def train_models_page_app_with_models(monkeypatch) -> None:
    train_models_file_full_path = os.path.join(os.getcwd(), SOURCE_FOLDER_NAME, PAGES_FOLDER_NAME, TRAIN_MODELS_FILE_NAME)
    
    train_models_file = None

    if os.path.isfile(path=train_models_file_full_path):
        train_models_file = Path(train_models_file_full_path)
    
    original_os_stat = os.stat

    def mock_os_stat(path, *, dir_fd=None, follow_symlinks=True):
        try:
            return original_os_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        except FileNotFoundError:
            return os.stat_result((
                stat.S_IFREG | 0o644,  
                0,                     
                0,                     
                1,                     
                0,                    
                0,                     
                1024,                  
                1700000000.0,          
                1700000000.0,          
                1700000000.0,          
            ))

    original_is_file = os.path.isfile

    def mock_isfile(path):
        path_str = str(path)
        
        if path_str.endswith((".keras", ".pkl", ".h5", ".joblib")):
            return True
        
        return original_is_file(path)

    monkeypatch.setattr(os.path, "isfile", mock_isfile)
    monkeypatch.setattr(model_ext, "load_keras_model", lambda file_path: DummyModel())
    monkeypatch.setattr(model_ext, "load_pickle_model", lambda file_path: DummyModel())
    monkeypatch.setattr(joblib, "load", lambda filename: DummyScaler())
    monkeypatch.setattr(os.path, "isfile", mock_isfile)
    monkeypatch.setattr(Path, "stat", mock_os_stat)
    monkeypatch.setattr(zipfile, "ZipFile", DummyZipFile)

    app_test = AppTest.from_file(script_path=train_models_file, default_timeout=5)

    return app_test.run()

def test_train_models_validation_logic(train_models_page_app_with_models): 
    assert not train_models_page_app_with_models.exception