from typing import Tuple
from pipeline.builder import VirusModelBuilder
# On importe les stratégies disponibles
from core.model import DecisionTreeStrategy, LogisticRegressionStrategy, SVMStrategy, NeuralNetworkStrategy

def train_pipeline(data_path: str, model_path: str) -> Tuple:
    
    # 1. Instanciation du Builder
    builder = VirusModelBuilder()
    
    # 2. Choix de la stratégie (C'est ici que le pattern brille : on change juste la classe)
    # Pour l'exercice, essayons la Régression Logistique au lieu de l'Arbre de Décision
    selected_strategy = LogisticRegressionStrategy()
    
    # 3. Construction avec la stratégie définie
    builder.set_paths(data_path, model_path) \
           .set_strategy(selected_strategy) \
           .load_data_step() \
           .prepare_data_step() \
           .split_data_step() \
           .train_model_step() \
           .save_model_step()
    
    # Récupération du résultat
    system = builder.get_system()
    X_test, y_test = builder.get_test_data()
    
    return system.model, X_test, y_test