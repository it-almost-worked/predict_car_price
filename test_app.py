import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_health():
    with TestClient(app) as client:
        response = client.get('/health')

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "model_loaded": True,
        }

def load_sample():
    path = Path(__file__).resolve().parent / "sample_request.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_predict_valid():
    payload = load_sample()

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

        assert response.status_code == 200, response.text

        result = response.json()
        assert result["currency"] == "RUB"
        assert isinstance(result["predicted_price"], (int, float))
        assert math.isfinite(result["predicted_price"])


def test_predict_invalid_mileage():
    payload = load_sample()
    payload["mileage"] = -100

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

        assert response.status_code == 422
        assert any(
            error["loc"] == ["body", "mileage"]
            for error in response.json()["detail"]
        )