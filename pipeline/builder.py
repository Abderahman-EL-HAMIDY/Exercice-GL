from typing import Any, Tuple
import pandas as pd
from core.dataset import load_data, prepare_data, split_data
from core.model import create_model, save_model

class VirusDiagnosisSystem:
    """
    The Final Product.
    Represents the complete system with the trained model.
    """
    def __init__(self, model: Any):
        self.model = model

    def predict(self, features: list) -> Any:
        return self.model.predict([features])

class VirusModelBuilder:
    """
    The Builder Class.
    Constructs the model step by step.
    """
    def __init__(self):
        self.data_path = None
        self.model_path = None
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None

    def set_paths(self, data_path: str, model_path: str):
        self.data_path = data_path
        self.model_path = model_path
        return self

    def load_data_step(self):
        if not self.data_path:
            raise ValueError("Data path not set")
        # Uses existing logic from core/dataset.py
        self.df = load_data(self.data_path)
        return self

    def prepare_data_step(self):
        # Uses existing logic from core/dataset.py
        self.X, self.y = prepare_data(self.df)
        return self

    def split_data_step(self):
        # Uses existing logic from core/dataset.py
        self.X_train, self.X_test, self.y_train, self.y_test = split_data(self.X, self.y)
        return self

    def train_model_step(self):
        # Uses existing logic from core/model.py
        self.model = create_model()
        self.model.fit(self.X_train, self.y_train)
        return self

    def save_model_step(self):
        if self.model and self.model_path:
            # Uses existing logic from core/model.py
            save_model(self.model, self.model_path)
        return self

    def get_system(self) -> VirusDiagnosisSystem:
        return VirusDiagnosisSystem(self.model)

    def get_test_data(self) -> Tuple[Any, Any]:
        """Helper to retrieve test data for evaluation in main.py"""
        return self.X_test, self.y_test