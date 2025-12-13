from typing import Tuple
from pipeline.builder import VirusModelBuilder

def train_pipeline(data_path: str, model_path: str) -> Tuple:
    
    # Instantiate the Builder
    builder = VirusModelBuilder()
    
    # Chain the steps (Fluent Interface)
    builder.set_paths(data_path, model_path) \
           .load_data_step() \
           .prepare_data_step() \
           .split_data_step() \
           .train_model_step() \
           .save_model_step()
    
    # Retrieve the final system and test data
    system = builder.get_system()
    X_test, y_test = builder.get_test_data()
    
    # Return the raw model to maintain compatibility with app/main.py
    # which expects (model, X_test, y_test)
    return system.model, X_test, y_test