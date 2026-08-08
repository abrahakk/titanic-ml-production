import numpy as np
import pandas as pd


def preprocess_data(df):
    """
    Clean and transform Titanic data.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw Titanic dataset.

    Returns
    -------
    pandas.DataFrame
        Processed features ready for machine learning.
    """

    df = df.copy()

    # Remove columns that are not used by the model
    df = df.drop(columns=["Cabin", "Ticket"], errors="ignore")

    # Fill missing Age values
    df["Age"] = df["Age"].fillna(-0.5)

    # Create AgeGroup
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[-1, 0, 5, 12, 18, 25, 35, 60, np.inf],
        labels=False
    )

    # Fill missing Embarked values
    df["Embarked"] = df["Embarked"].fillna("S")

    # Extract title from Name
    df["Title"] = df["Name"].str.extract(
        r",\s*([^.]*)\."
    )[0].str.strip()

    # Group titles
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

    # Convert Title to numerical values
    title_mapping = {
        "Mr": 1,
        "Miss": 2,
        "Mrs": 3,
        "Master": 4,
        "Rare": 5
    }

    df["Title"] = df["Title"].map(title_mapping).fillna(5)

    # Convert Sex to numerical values
    df["Sex"] = df["Sex"].map(
        {
            "male": 0,
            "female": 1
        }
    )

    # Convert Embarked to numerical values
    df["Embarked"] = df["Embarked"].map(
        {
            "S": 1,
            "C": 2,
            "Q": 3
        }
    )

    # Create FareBand
    df["FareBand"] = pd.qcut(
        df["Fare"],
        4,
        labels=[1, 2, 3, 4],
        duplicates="drop"
    )

    df["FareBand"] = df["FareBand"].astype(float)

    # Drop columns not used by the model
    df = df.drop(
        columns=["Name", "Fare", "Age"],
        errors="ignore"
    )

    return df