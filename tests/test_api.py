from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "Titanic ML API is running"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model"] == "loaded"


def test_predict():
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

    response = client.post("/predict", json=passenger)

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "probability_not_surviving" in data
    assert "probability_surviving" in data

    assert data["prediction"] in [0, 1]

    assert 0 <= data["probability_not_surviving"] <= 1
    assert 0 <= data["probability_surviving"] <= 1


def test_invalid_prediction():
    passenger = {
        "PassengerId": 999,
        "Pclass": "hello",
        "Name": "Example",
        "Sex": "male",
        "Age": 22,
        "SibSp": 1,
        "Parch": 0,
        "Ticket": "TEST",
        "Fare": 7.25,
        "Cabin": None,
        "Embarked": "S"
    }

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422