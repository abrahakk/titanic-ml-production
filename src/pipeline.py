import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def create_features(df):
    df = df.copy()

    # Create AgeGroup
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[-1, 0, 5, 12, 18, 25, 35, 60, np.inf],
        labels=False
    )

    # Extract title from passenger name
    df["Title"] = df["Name"].str.extract(
        r",\s*([^.]*)\."
    )[0].str.strip()

    # Group rare titles
    df["Title"] = df["Title"].replace(
        [
            "Capt",
            "Col",
            "Don",
            "Dr",
            "Major",
            "Rev",
            "Jonkheer",
            "Dona"
        ],
        "Rare"
    )

    df["Title"] = df["Title"].replace(
        {
            "Mlle": "Miss",
            "Ms": "Miss",
            "Mme": "Mrs"
        }
    )

    # Remove unused columns
    df = df.drop(
        columns=[
            "PassengerId",
            "Survived",
            "Cabin",
            "Ticket",
            "Name",
            "Fare"
        ],
        errors="ignore"
    )

    return df


def create_pipeline():

    numerical_features = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "AgeGroup"
    ]

    categorical_features = [
        "Sex",
        "Embarked",
        "Title"
    ]

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    model = RandomForestClassifier(
        random_state=0
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            )
        ]
    )

    return pipeline