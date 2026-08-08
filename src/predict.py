import joblib
import pandas as pd

from preprocessing import preprocess_data


MODEL_PATH = "models/titanic_model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_survival(model, passenger):
    passenger_df = pd.DataFrame([passenger])

    processed = preprocess_data(passenger_df)

    # Remove columns that were not used during training
    X = processed.drop(
        columns=["Survived", "PassengerId"],
        errors="ignore"
    )

    prediction = model.predict(X)

    return int(prediction[0])


def main():

    # Load trained model
    model = load_model()

    print("Model loaded successfully.")

    # Example passenger
    passenger = {
        "PassengerId": 999,
        "Pclass": 3,
        "Name": "Example, Mr. John",
        "Sex": "male",
        "Age": 22,
        "SibSp": 1,
        "Parch": 0,
        "Ticket": "TEST",
        "Fare": 7.25,
        "Cabin": None,
        "Embarked": "S"
    }

    prediction = predict_survival(
        model,
        passenger
    )

    print("Prediction:", prediction)

    if prediction == 1:
        print("Passenger predicted to survive.")
    else:
        print("Passenger predicted not to survive.")


if __name__ == "__main__":
    main()