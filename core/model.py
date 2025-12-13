from abc import ABC, abstractmethod
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import pickle
from pathlib import Path
from typing import Any

# Interface Stratégie
class ModelStrategy(ABC):
    """Interface commune pour toutes les stratégies de création de modèle."""
    
    @abstractmethod
    def create_model(self, random_state: int = 42) -> Any:
        pass

# Stratégies Concrètes
class DecisionTreeStrategy(ModelStrategy):
    def create_model(self, random_state: int = 42) -> Any:
        return DecisionTreeClassifier(random_state=random_state)

class LogisticRegressionStrategy(ModelStrategy):
    def create_model(self, random_state: int = 42) -> Any:
        return LogisticRegression(random_state=random_state)

class SVMStrategy(ModelStrategy):
    def create_model(self, random_state: int = 42) -> Any:
        return SVC(probability=True, random_state=random_state)

class NeuralNetworkStrategy(ModelStrategy):
    def create_model(self, random_state: int = 42) -> Any:
        return MLPClassifier(random_state=random_state, max_iter=500)

# Fonctions utilitaires existantes (gardées pour la persistance)
def save_model(model: Any, filepath: str) -> None:
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_model(filepath: str) -> Any:
    with open(filepath, 'rb') as f:
        return pickle.load(f)