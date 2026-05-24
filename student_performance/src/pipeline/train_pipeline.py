from src.components.data_ingestion import (
    initiate_data_ingestion
)

from src.components.data_transformation import (
    initiate_data_transformation
)

from src.components.model_trainer import (
    initiate_model_trainer
)

train_path, test_path = initiate_data_ingestion()

train_arr, test_arr = initiate_data_transformation(
    train_path,
    test_path
)

initiate_model_trainer(
    train_arr,
    test_arr
)