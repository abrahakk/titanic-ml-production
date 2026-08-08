import os

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from preprocessing import preprocess_data


def main():

    # 1. Load training data
    train = pd.read_csv("data/train.csv")

    print("Raw data shape:", train.shape)

    # 2. Preprocess data
    processed = preprocess_data(train)

    print("Processed data shape:", processed.shape)

    # 3. Separate features and target
    X = processed.drop(
        columns=["Survived", "PassengerId"]
    )

    y = processed["Survived"]

    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    # 4. Split into training and validation data
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # 5. Create Random Forest model
    model = RandomForestClassifier(
        random_state=0
    )

    # 6. Train the model
    model.fit(X_train, y_train)

    print("Model training completed.")

    # 7. Make validation predictions
    y_pred = model.predict(X_val)

    # 8. Calculate accuracy
    accuracy = accuracy_score(y_val, y_pred)

    print("Validation accuracy:", accuracy)

    # 9. Create models directory if it does not exist
    os.makedirs("models", exist_ok=True)

    # 10. Save trained model
    model_path = "models/titanic_model.pkl"

    joblib.dump(model, model_path)

    print("Model saved to:", model_path)


if __name__ == "__main__":
    main()