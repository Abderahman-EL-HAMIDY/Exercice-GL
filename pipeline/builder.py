from typing import Any, Tuple
from core.dataset import load_data, prepare_data, split_data
from core.model import save_model, ModelStrategy, DecisionTreeStrategy

class VirusDiagnosisSystem:
    def __init__(self, model: Any):
        self.model = model

    def predict(self, features: list) -> Any:
        return self.model.predict([features])

class VirusModelBuilder:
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
        # Stratégie par défaut
        self.strategy: ModelStrategy = DecisionTreeStrategy()

    def set_paths(self, data_path: str, model_path: str):
        self.data_path = data_path
        self.model_path = model_path
        return self

    # Nouvelle méthode pour définir la stratégie
    def set_strategy(self, strategy: ModelStrategy):
        self.strategy = strategy
        return self

    def load_data_step(self):
        if not self.data_path:
            raise ValueError("Data path not set")
        self.df = load_data(self.data_path)
        return self

    def prepare_data_step(self):
        self.X, self.y = prepare_data(self.df)
        return self

    def split_data_step(self):
        self.X_train, self.X_test, self.y_train, self.y_test = split_data(self.X, self.y)
        return self

    def train_model_step(self):
        # Utilisation de la stratégie pour créer le modèle
        self.model = self.strategy.create_model()
        self.model.fit(self.X_train, self.y_train)
        return self

    def save_model_step(self):
        if self.model and self.model_path:
            save_model(self.model, self.model_path)
        return self

    def get_system(self) -> VirusDiagnosisSystem:
        return VirusDiagnosisSystem(self.model)

    def get_test_data(self) -> Tuple[Any, Any]:
        return self.X_test, self.y_test