import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from pipeline import create_features, create_pipeline


MODEL_PATH = "models/titanic_pipeline.pkl"


def main():

    # Load raw data
    df = pd.read_csv("data/train.csv")

    print("Raw data shape:", df.shape)

    # Create features
    features = create_features(df)

    # Target
    y = df["Survived"]

    print("Feature columns:")
    print(features.columns.tolist())

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        features,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # Create complete preprocessing + model pipeline
    pipeline = create_pipeline()

    # Train
    pipeline.fit(X_train, y_train)

    print("Pipeline training completed.")

    # Predict
    y_pred = pipeline.predict(X_val)

    # Evaluate
    accuracy = accuracy_score(
        y_val,
        y_pred
    )

    print("Validation accuracy:", accuracy)

    # Save complete pipeline
    joblib.dump(
        pipeline,
        MODEL_PATH
    )

    print("Pipeline saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()