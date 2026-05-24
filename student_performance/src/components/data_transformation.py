import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

from src.utils import save_object

def initiate_data_transformation(
    train_path,
    test_path
):

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target_column_name = "G3"

    numerical_columns = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2"
   ]
    categorical_columns = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic"
    ]

    num_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder()
            ),
            (
                "scaler",
                StandardScaler(
                    with_mean=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer([
        (
            "num_pipeline",
            num_pipeline,
            numerical_columns
        ),
        (
            "cat_pipeline",
            cat_pipeline,
            categorical_columns
        )
    ])

    X_train = train_df.drop(
        columns=[target_column_name]
    )

    y_train = train_df[target_column_name]

    X_test = test_df.drop(
        columns=[target_column_name]
    )

    y_test = test_df[target_column_name]

    X_train = preprocessor.fit_transform(
        X_train
    )

    X_test = preprocessor.transform(
        X_test
    )

    train_arr = np.c_[X_train, y_train]

    test_arr = np.c_[X_test, y_test]

    save_object(
        "artifacts/preprocessor.pkl",
        preprocessor
    )

    return train_arr, test_arr